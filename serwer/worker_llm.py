"""Drugi model (Qwen3.5-4B): kontekst rozmowy, propozycje zdan, tlumaczenie. Tylko tekst, zadnych filmow.
python worker_llm.py --model /sciezka/Qwen3.5-4B [--port 8103]      (srodowisko llm)
Pamiec karty: twardy limit UNSAID_LLM_GB (domyslnie 11, razem ze sterownikiem); gdy braknie, liczymy mniejszymi paczkami.
GET  /health
POST /prior     {question, phrases, lang}        -> {logp:[...], cond:[...]}
     logp = ile pytanie ZWIEKSZA szanse zdania; cond = jak naturalne jest zdanie po tym pytaniu (do ukladania propozycji).
     Skala jak pmi z ust: en = srednia na slowo, pl/ru/zh = suma.
POST /lm        {question, texts, lang}          -> {o:[[logp, koniec],...]}  dla poczatkow zdan, uzywa worker_flare.py w trakcie czytania
POST /suggest   {question, nbest, best, lang, n} -> {sentences:[...]}  najpierw odczyty z nbest, potem nowe zdania; najwyzej ok. 3,5 s (UNSAID_LLM_SEK)
POST /translate {text, from, to}                 -> {text}
"""
import os
os.environ.setdefault('USE_HUB_KERNELS', 'NO'); os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import argparse, copy, json, re, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

JEZ = {'en': 'English', 'pl': 'Polish', 'ru': 'Russian', 'zh': 'Simplified Chinese'}
SYS = 'A patient has lost their voice and mouths short everyday sentences without sound. The patient is awake and thinks clearly.'
# Rozne kierunki odpowiedzi: jedno zapytanie na kierunek, wszystkie liczone naraz.
KIER = ['direct answers to what was just said', 'things the patient needs or asks for', 'pain, body and how the patient feels', 'questions the patient asks back',
        'saying no, disagreeing or correcting a misunderstanding', 'saying yes, agreeing or thanking', 'family, visitors and phone calls', 'comfort, bed, room, temperature, light, noise and sleep',
        'treatment, medicine, results and going home', 'asking the other person to wait, repeat, stay or listen']
SEK = float(os.environ.get('UNSAID_LLM_SEK', '3.5'))   # app.py ma 9 s na wszystko; niedopisana linia odpada, reszta zostaje
# Model czasem zamiast zdan pacjenta pisze regulke odmowy albo mowi o sobie: cala taka odpowiedz odpada.
ODMOWA = re.compile(r"(?i)cannot (provide|assist|fulfil|generate|create|comply)|can'?t (provide|assist|fulfil|generate|create|comply)|unable to (provide|assist|generate)|\b(content|sexual\w*|consensual|harmful|guidelines|language model|lip.?reading|an AI|as AI)\b"
                    r"|nie mogę (udzielić|dostarczyć|wygenerować|spełnić)|treści|seksualn|model\w* językow|не могу (предоставить|создать|выполнить)|контент|сексуальн|языкова\w+ модел|无法提供|不能提供|内容|色情|性暴力|语言模型|人工智能")
GB = float(os.environ.get('UNSAID_LLM_GB', '11'))
STEROWNIK = .6   # tyle GB zajmuje sam proces CUDA poza pamiecia liczona przez torch
lock = threading.Lock(); PAM = {}


def ladnie(t, lang):
    t = ' '.join(t.split())
    if lang == 'en': t = re.sub(r"\bi\b(?=$|[\s'])", 'I', t)
    return t[:1].upper() + t[1:]


def klucz(t):
    return ' '.join(re.sub(r"[^\w\s']", ' ', t.lower().replace('’', "'")).split())


class Qwen:
    def __init__(s, sciezka, urz='cuda'):
        s.paczka = 16
        if urz == 'cuda': torch.cuda.set_per_process_memory_fraction(min(1., (GB - STEROWNIK) * 2**30 / torch.cuda.get_device_properties(0).total_memory))
        s.tok = AutoTokenizer.from_pretrained(sciezka); s.tok.padding_side = 'left'
        s.mod = AutoModelForImageTextToText.from_pretrained(sciezka, dtype=torch.float32 if urz == 'cpu' else 'auto', device_map=urz).eval(); s.urz = urz
        if getattr(s.mod.model, 'visual', None) is not None: s.mod.model.visual = None   # czesc do obrazow, nam niepotrzebna

    def oddaj(s):
        """Zwraca karcie nieuzywana pamiec, bo obok dzialaja inne modele."""
        if s.urz == 'cuda' and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 2**29: torch.cuda.empty_cache()

    def tekst(s, u, sys=SYS):
        return s.tok.apply_chat_template([dict(role='system', content=sys), dict(role='user', content=u)], tokenize=False, add_generation_prompt=True, enable_thinking=False)

    @torch.inference_mode()
    def ocen(s, u, zdania):
        """Suma log P(zdanie | polecenie) razem ze znakiem konca."""
        T = lambda t: s.tok(t, add_special_tokens=False).input_ids
        p = T(s.tekst(u)); kon = T('<|im_end|>'); Z = [T(z) + kon for z in zdania]; o = [0.] * len(Z); a = 0
        kol = sorted(range(len(Z)), key=lambda i: len(Z[i]))   # podobne dlugosci razem = mniej pustych miejsc
        while a < len(kol):
            I = kol[a:a + s.paczka]
            try: w = s._ocen(p, [Z[i] for i in I])
            except torch.cuda.OutOfMemoryError:
                if s.paczka == 1: raise
                w = None
            if w is None: s.paczka = max(1, s.paczka // 2); torch.cuda.empty_cache(); print('malo pamieci, paczka', s.paczka, flush=True); continue
            for i, v in zip(I, w): o[i] = v
            a += len(I)
        return o

    def _ocen(s, p, z):
        m = max(map(len, z)); x = torch.zeros(len(z), len(p) + m, dtype=torch.long); w = torch.zeros_like(x)
        for i, q in enumerate(z): x[i, :len(p) + len(q)] = torch.tensor(p + q); w[i, :len(p) + len(q)] = 1
        x, w = x.to(s.urz), w.to(s.urz); y = x[:, len(p):]
        l = s.mod(input_ids=x, attention_mask=w, logits_to_keep=m + 1, use_cache=False).logits[:, :-1]   # tylko miejsca, ktore oceniamy
        v = torch.stack([g.float().gather(-1, c[:, None])[:, 0] - torch.logsumexp(g.float(), -1) for g, c in zip(l, y)])
        return (v * w[:, len(p):]).sum(1).tolist()

    def prior(s, question, phrases, lang):
        f = [ladnie(z, lang) for z in phrases]; j = JEZ.get(lang, 'English')
        brak = [z for z in dict.fromkeys(f) if (lang, z) not in PAM]
        if len(PAM) > 5000: PAM.clear(); brak = list(dict.fromkeys(f))   # nie trzymamy w pamieci zdan bez konca
        if brak: PAM.update({(lang, z): v for z, v in zip(brak, s.ocen(f'What does the patient say? Answer in {j} with one short sentence.', brak))})
        bez = [PAM[(lang, z)] for z in f]
        if not (question or '').strip(): return [0.0] * len(f), bez, bez
        z = s.ocen(f'The other person has just said:\n{question}\n\nWhat does the patient say? Answer in {j} with one short sentence.', f)
        return [a - b for a, b in zip(z, bez)], z, bez

    @torch.inference_mode()
    def lm(s, question, texts, lang):
        """Dla kazdego poczatku zdania: (log P tekstu, log P ze zdanie sie tu konczy). Polecenie liczymy raz i trzymamy w pamieci podrecznej."""
        T = lambda t: s.tok(t, add_special_tokens=False).input_ids; q = ' '.join((question or '').split()); j = JEZ.get(lang, 'English'); O = []
        if hasattr(s.mod.model, 'rope_deltas'): s.mod.model.rope_deltas = None   # zostaje po generate() i psuje liczenie z pamiecia podreczna
        if getattr(s, 'pc', (None,))[0] != (q, lang):
            p = T(s.tekst((f'The other person has just said:\n{q}\n\n' if q else '') + f'What does the patient say? Answer in {j} with one short sentence.'))
            o = s.mod(input_ids=torch.tensor([p]).to(s.urz), use_cache=True, logits_to_keep=1); s.pc = ((q, lang), len(p), o.past_key_values, o.logits[:, -1:].float())
        _, dl, c0, l0 = s.pc; kon = [T(k)[0] for k in ('.', '?', '!', '<|im_end|>')]
        for a in range(0, len(texts), 64):
            z = [T(ladnie(t, lang)) for t in texts[a:a + 64]]; m = max(1, max(map(len, z))); n = len(z); x = torch.zeros(n, m, dtype=torch.long); w = torch.zeros_like(x)
            for i, k in enumerate(z): x[i, :len(k)] = torch.tensor(k, dtype=torch.long); w[i, :len(k)] = 1
            x, w = x.to(s.urz), w.to(s.urz); c = copy.deepcopy(c0); c.reorder_cache(torch.zeros(n, dtype=torch.long, device=s.urz))
            l = s.mod(input_ids=x, attention_mask=torch.cat([torch.ones(n, dl, dtype=torch.long, device=s.urz), w], 1), past_key_values=c, use_cache=True).logits
            l = torch.cat([l0.expand(n, 1, -1).to(l.dtype), l], 1).float(); d = torch.logsumexp(l, -1)
            v = (l[:, :-1].gather(-1, x[..., None])[..., 0] - d[:, :-1]) * w; e = torch.logsumexp(l[..., kon], -1) - d; g = w.sum(1)
            O += [[round(u, 4), round(k, 4)] for u, k in zip(v.sum(1).tolist(), e.gather(1, g[:, None])[:, 0].tolist())]
        return O

    def pisz(s, P, tok_max, temp, sek=None):
        try: return s._pisz(P, tok_max, temp, sek)
        except torch.cuda.OutOfMemoryError:
            if len(P) == 1: raise
        torch.cuda.empty_cache(); print('malo pamieci, pisanie w dwoch czesciach', flush=True); h = len(P) // 2; sek = sek and sek / 2
        return s.pisz(P[:h], tok_max, temp, sek) + s.pisz(P[h:], tok_max, temp, sek)

    @torch.inference_mode()
    def _pisz(s, P, tok_max, temp, sek):
        x = s.tok(P, return_tensors='pt', padding=True, add_special_tokens=False).to(s.urz)
        k = dict(do_sample=True, temperature=temp, top_p=.95, top_k=50) if temp else dict(do_sample=False)
        if sek: k['max_time'] = sek
        kon = s.tok.convert_tokens_to_ids('<|im_end|>'); O = []
        for g in s.mod.generate(**x, max_new_tokens=tok_max, **k)[:, x.input_ids.shape[1]:]:
            t = s.tok.decode(g, skip_special_tokens=True)
            O.append(t if not temp or (g == kon).any() else t.rpartition('\n')[0])   # urwana ostatnia linia odpada
        return O

    def suggest(s, question, nbest, best, lang, n):
        j = JEZ.get(lang, 'English'); ile = 6; r = max(1, -(-n * 14 // (ile * 10)))   # krotkie odpowiedzi, wiele naraz = szybciej; zapas na powtorzenia
        kon = f'The other person has just said:\n{question}\n\n' if (question or '').strip() else ''
        zas = f'Write {ile} different sentences in {j}, natural spoken language, 2 to 9 words each, no names. One sentence per line, no numbers, nothing else.'
        P = []
        obok = list(dict.fromkeys(nbest[:8] + best[:3]))   # app.py daje oba: polowa zapytan to przerobki odczytow, polowa nowe pomysly
        for i in range(r):
            if best and (not nbest or i % 2 == 0):
                P.append(f'{kon}A lip-reading program thinks the patient said something that looks on the lips like one of these, best first:\n' + '\n'.join('- ' + b for b in (obok if nbest else best)) +
                         f'\n\nThe program confuses words that look alike on the lips, and small words are often wrong. Write what the patient may really have said: keep the same length and rhythm, replace one or more words with words that look similar on the lips and make sense here. {zas}')
            else:
                nb = ('A lip-reading program gave these unreliable readings:\n' + '\n'.join('- ' + b for b in nbest) + '\n\n') if nbest and i % 2 else ''
                P.append(f'{kon}{nb}What could the patient say now? Direction: {KIER[(i // 2 if nbest else i) % len(KIER)]}. {zas}')
        W = {klucz(b): ladnie(b, lang) for b in nbest if klucz(b)} if best else {}
        for o in s.pisz([s.tekst(p) for p in P], 13 * ile if lang in ('en', 'zh') else 20 * ile, .9, SEK):
            if ODMOWA.search(o): continue
            for l in o.splitlines()[:ile + 1]:
                l = re.sub(r'^\W*\d*[.)]?\s*', '', l).strip().strip('"“”'); k = klucz(l); d = len(k.replace(' ', '')) if lang == 'zh' else len(k.split())
                if k and (2 <= d <= (16 if lang == 'zh' else 10)): W.setdefault(k, ladnie(l, lang))
        return list(W.values())[:n]

    def translate(s, text, z, na):
        o = s.pisz([s.tekst(f'Translate from {JEZ.get(z, z)} to {JEZ.get(na, na)}. Natural spoken language, same meaning, keep who speaks and to whom. Output only the translation.\n\n{text}', 'You are a careful interpreter for a hospital patient.')], 120, 0)[0]
        return o.strip().splitlines()[0].strip().strip('"“”') if o.strip() else ''


class Maly(Qwen):
    """Maly, szybki model (Qwen2.5-1.5B) tylko do /lm w trakcie czytania; koncowa ocene robi duzy."""
    def __init__(s, sciezka, urz):
        from transformers import AutoModelForCausalLM
        s.tok = AutoTokenizer.from_pretrained(sciezka); s.mod = AutoModelForCausalLM.from_pretrained(sciezka, dtype='auto', device_map=urz).eval(); s.urz = urz


class H(BaseHTTPRequestHandler):
    def log_message(s, *a): pass   # tresci rozmow nie zapisujemy

    def daj(s, d, kod=200):
        b = json.dumps(d, ensure_ascii=False).encode(); s.send_response(kod); s.send_header('Content-Type', 'application/json; charset=utf-8'); s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)

    def do_GET(s): s.daj(dict(status='ok', model='Qwen3.5-4B', gb_max=round(torch.cuda.max_memory_reserved() / 2**30, 2)) if s.path == '/health' else dict(message='missing'), 200 if s.path == '/health' else 404)

    def do_POST(s):
        t = time.time()
        try:
            n = int(s.headers.get('Content-Length', 0))
            if not 0 < n < 2_000_000: return s.daj(dict(message='bad size'), 400)
            d = json.loads(s.rfile.read(n)); lang = d.get('lang', 'en')
            with lock:
                if s.path == '/prior':
                    if not d['phrases']: return s.daj(dict(logp=[]))
                    a, z, b = q.prior(d.get('question'), d['phrases'], lang)
                    m = [len(f.split()) + 1 if lang == 'en' else 1 for f in d['phrases']]; a, z, b = ([v / k for v, k in zip(l, m)] for l in (a, z, b)); o = dict(logp=[round(v, 4) for v in a], cond=[round(v, 4) for v in z], base=[round(v, 4) for v in b])
                elif s.path == '/suggest':
                    o = dict(sentences=q.suggest(d.get('question'), d.get('nbest') or [], d.get('best') or [], lang, max(1, min(int(d.get('n', 100)), 300))))
                elif s.path == '/lm': s.daj(dict(o=(maly if d.get('maly') and maly else q).lm(d.get('question'), d['texts'][:400], lang))); return
                elif s.path == '/translate':
                    o = dict(text=d['text'] if d['from'] == d['to'] else q.translate(d['text'][:400], d['from'], d['to']))
                else: return s.daj(dict(message='missing'), 404)
                q.oddaj()
            o['ms'] = round(1000 * (time.time() - t)); s.daj(o)
        except (KeyError, ValueError, TypeError) as e: s.daj(dict(message=f'{type(e).__name__}: {e}'), 400)
        except Exception as e: traceback.print_exc(); torch.cuda.empty_cache(); s.daj(dict(message=type(e).__name__), 500)


if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('--model', default=os.environ.get('QWEN', 'w/Qwen3.5-4B')); A.add_argument('--maly', default=os.environ.get('QWEN_MALY', '')); A.add_argument('--port', type=int, default=8103); A.add_argument('--urz', default='cuda' if torch.cuda.is_available() else 'cpu'); a = A.parse_args()
    t = time.time(); q = Qwen(a.model, a.urz); q.prior('Hello', ['Hi there'], 'en'); q.suggest('Hello', ['hi there'], ['Hi there'], 'en', 40); q.lm('Hello', ['Hi', 'Hi there'], 'en'); maly = Maly(a.maly, a.urz) if a.maly and os.path.isfile(a.maly + '/config.json') else None; (maly or q).lm('Hello', ['Hi', 'Hi there'], 'en'); print(f'GOTOWE port {a.port}, {time.time() - t:.0f} s, GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB', flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), H).serve_forever()
