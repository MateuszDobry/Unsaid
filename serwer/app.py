"""Unsaid: jedyny adres, z ktorym rozmawia strona Sashy.

python app.py                                      uruchamia serwer (127.0.0.1:8080)
python app.py prepare --voice NAZWA [--lang zh en ru] [--person OSOBA]
                                                   przygotowuje audio dla calej listy zdan
"""
import argparse, contextlib, difflib, hashlib, json, os, re, subprocess, sys, tempfile, threading, time, uuid
from pathlib import Path
from urllib.parse import quote

import httpx
from fastapi import BackgroundTasks, Body, FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

TU = Path(__file__).resolve().parent
sys.path.insert(0, str(TU))
E = os.environ.get
PORT = int(E('UNSAID_PORT', '8080'))
PROGI = dict.fromkeys(('en', 'pl', 'ru'), 0.85) | {'zh': 0.70}   # od tej pewnosci program mowi sam; zh nizej, bo tak wyszlo w testach (4% bledow po nauce)
if E('UNSAID_PROG'):
    PROGI = dict.fromkeys(PROGI, float(E('UNSAID_PROG')))
WAGA_KONTEKSTU = float(E('UNSAID_WAGA_KONTEKSTU', '0'))   # 0 = pytanie nie zmienia oceny listy, tylko podpowiada propozycje
MAX_MB = float(E('UNSAID_MAX_MB', '30'))
PROG_DLUGIEJ = float(E('UNSAID_PROG_DLUGIEJ', '0.97'))    # zdania z dlugiej listy mowimy od razu tylko przy wiekszej pewnosci
DUZA = E('UNSAID_DUZA_LISTA', '1') == '1'
KORPUS = int(E('UNSAID_KORPUS_ILE', '300'))               # ile podobnych codziennych zdan usta maja jeszcze sprawdzic; 0 = wylaczone
WOLNE, DOPISZ = E('UNSAID_WOLNE_EN', '1') == '1', E('UNSAID_DOPISZ', '1') == '1'   # nowe czytanie dowolnych zdan po angielsku
N_OPCJI = int(E('UNSAID_N_OPCJI', '3'))                  # aplikacja przyjmuje DOKLADNIE 3; ile propozycji pokazujemy, gdy program nie jest pewny
N_PROP = int(E('UNSAID_N_PROPOZYCJI', '40'))             # ile zdan wymysla drugi model, zanim wybierzemy 2 do pokazania
CZAS = 9.0                                                # strona czeka 10 s, wiec konczymy wczesniej
MIN_S, MAX_S = 0.8, 9.0                                   # umowa mowi 1-8 s, maly zapas na guzik
FLARE = E('UNSAID_FLARE_URL', 'http://127.0.0.1:8101')
MULTI = E('UNSAID_MULTI_URL', 'http://127.0.0.1:8102')
LLM = E('UNSAID_LLM_URL', 'http://127.0.0.1:8103')
GLOS = E('UNSAID_GLOS_URL', 'http://127.0.0.1:8000')
GLOS_ORIGIN = E('UNSAID_GLOS_ORIGIN', 'http://127.0.0.1:8000')  # tego adresu wymaga serwer Kirilla
DANE = Path(E('UNSAID_DANE', str(TU / 'dane')))
WEB = Path(E('UNSAID_WEB', str(TU / 'web')))
PROBKA = E('UNSAID_PROBKA_GLOSU', '')                     # plik z nagraniem glosu
GLOS_NAZWA = E('UNSAID_GLOS', 'demo')                     # jak nazywa sie ten glos w aplikacji
TMP = Path(E('UNSAID_TMP') or ('/dev/shm/unsaid' if os.path.isdir('/dev/shm') else os.path.join(tempfile.gettempdir(), 'unsaid_tmp')))

JEZYKI = {'en': 'English', 'zh': 'Chinese', 'ru': 'Russian', 'pl': 'Polish'}
GLOS_JEZYKI = {'en', 'zh', 'ru'}                          # glowny serwer glosu nie zna polskiego
GLOS_PL = E('UNSAID_GLOS_PL_URL', 'http://127.0.0.1:8104')   # polski: worker_polski.py; gdy nie dziala, strona uzyje glosu przegladarki
WORKER = {'en': FLARE, 'zh': MULTI, 'pl': MULTI, 'ru': MULTI}
ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,39}\Z')
KODY = {'no_face', 'too_short', 'too_long', 'bad_video', 'server'}
OPIS = {'no_face': 'No face found', 'too_short': 'The video is too short', 'too_long': 'The video is too long',
        'bad_video': 'The video cannot be read', 'server': 'The lip-reading server is not available'}

for k in ('osoby', 'audio', 'glosy'):
    (DANE / k).mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
WEB.mkdir(parents=True, exist_ok=True)

try:
    from pewnosc import pewnosc
    ZASTEPCZA = False
except Exception:            # brak pewnosc.py albo pewnosc.json
    ZASTEPCZA = True

    def pewnosc(pmi, ntok, lang, dtw=None):
        """ZASTEPCZE: zwykly softmax, NIE jest sprawdzony na danych. Prawdziwa wersja jest w pewnosc.py."""
        import math
        m = max(pmi)
        w = [math.exp(p - m) for p in pmi]
        kol = sorted(range(len(pmi)), key=lambda i: -pmi[i])
        return w[kol[0]] / sum(w), kol

app = FastAPI(title='Unsaid', docs_url=None, redoc_url=None, openapi_url=None)
http = httpx.Client(trust_env=False)
L_LISTA, L_GLOS, L_PROSBY = threading.RLock(), threading.Lock(), threading.Lock()
PROSBY = {}          # request_id -> co pokazano; tylko tekst, w pamieci, 10 minut
AKTYWNY = [None]     # ktory glos jest teraz wgrany na serwer Kirilla
AKTYWNY_PL = [None]


class Blad(Exception):
    def __init__(self, kod, opis=None):
        super().__init__(opis or OPIS.get(kod, kod))
        self.kod, self.opis = kod, opis or OPIS.get(kod, kod)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def norm(t):
    return ' '.join(re.sub(r"[^\w\s']", ' ', t.lower().replace('’', "'")).split())


# ---------- lista zdan ----------
def plik_osoby(osoba):
    if not ID.match(osoba or ''):
        raise Blad('bad_request', 'Bad person name')
    return DANE / 'osoby' / f'{osoba}.json'


def wlasne(p):
    return json.loads(p.read_text(encoding='utf8')) if p.exists() else []


DLUGIE = re.compile(r'x(\d{3}|_)').match


def zdania_duze():
    """Codzienne zdania (zrodlo: lista_en_zh_pl.txt). Bez pliku dziala sama krotka lista."""
    d = TU / 'zdania_duze.json'
    return json.loads(d.read_text(encoding='utf8')) if DUZA and d.is_file() else []


def lista(osoba):
    with L_LISTA:
        duze = zdania_duze()
        w = wlasne(plik_osoby(osoba))
        jest = {norm(z['texts'].get('en') or '') for z in w}
        return json.loads((TU / 'zdania.json').read_text(encoding='utf8')) + w + [z for z in duze if norm(z['texts']['en']) not in jest]


def zapisz(osoba, wpisy):
    p = plik_osoby(osoba)
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(wpisy, ensure_ascii=False, indent=1), encoding='utf8')
    os.replace(t, p)


def znajdz_grupe(z):
    g = z.get('grupa')
    return next(x for x in json.loads((TU / 'zdania.json').read_text(encoding='utf8')) + zdania_duze() if x['phrase_id'] == g) if g else None


def znajdz(phrase_id):
    if not phrase_id:
        return None
    with L_LISTA:
        for z in json.loads((TU / 'zdania.json').read_text(encoding='utf8')) + zdania_duze():
            if z['phrase_id'] == phrase_id:
                b = znajdz_grupe(z)           # inny sposob powiedzenia tego samego: tlumaczenia bierze ze zdania glownego
                return dict(z, texts=dict(b['texts'], **z['texts'])) if b else z
        for p in (DANE / 'osoby').glob('*.json'):
            for z in wlasne(p):
                if z['phrase_id'] == phrase_id:
                    return z


# ---------- film ----------
def dlugosc(sciezka):
    """Sekundy i klatki z samych pakietow, bo webm z przegladarki nie ma wpisanej dlugosci."""
    try:
        r = subprocess.run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-select_streams', 'v:0', '-show_entries', 'packet=pts_time',
                            '-of', 'csv=p=0', str(sciezka)], capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise Blad('bad_video')
    t = [float(x) for x in re.findall(r'^-?\d+\.\d+', r.stdout, re.M)]
    if len(t) < 2:
        raise Blad('bad_video')
    d = max(t) - min(t)
    return d + d / (len(t) - 1), len(t)


KLATKI = threading.local()


@contextlib.contextmanager
def film(upload):
    """Zapisuje film na czas odczytu i ZAWSZE go kasuje."""
    f, nazwa = tempfile.mkstemp(prefix='read_', suffix='.video', dir=TMP)
    try:
        n = 0
        with os.fdopen(f, 'wb') as o:
            while b := upload.file.read(1 << 20):
                n += len(b)
                if n > MAX_MB * 1e6:
                    raise Blad('bad_video', f'The video is bigger than {MAX_MB:.0f} MB')
                o.write(b)
        if n < 1000:
            raise Blad('bad_video', 'The video is empty')
        s, kl = dlugosc(nazwa)
        if s < MIN_S:
            raise Blad('too_short')
        if s > MAX_S:
            raise Blad('too_long')
        if kl / s < 20:
            log(f'UWAGA: tylko {kl / s:.0f} klatek na sekunde, wynik moze byc slaby')
        KLATKI.fps = round(kl / s, 1)
        yield nazwa
    finally:
        for _ in range(20):
            try:
                os.unlink(nazwa)
                break
            except FileNotFoundError:
                break
            except PermissionError:      # Windows, gdy inny proces jeszcze trzyma plik
                time.sleep(.1)
        else:
            log('BLAD: nie udalo sie skasowac filmu')


# ---------- modele ----------
def post(url, dane, limit):
    r = http.post(url, json=dane, timeout=httpx.Timeout(limit, connect=1.0))
    r.raise_for_status()
    return r.json()


def worker(lang, trasa, dane, limit):
    try:
        w = post(WORKER[lang] + trasa, dane, limit)
    except (httpx.HTTPError, ValueError) as e:
        log('worker', lang, trasa, type(e).__name__, str(e)[:200])
        raise Blad('server')
    if w.get('error'):
        k = str(w['error'])
        kod = next((x for x in KODY if x in k), 'server')
        if kod == 'server':
            log('worker zwrocil blad', k[:300])
        raise Blad(kod)
    return w


def llm(trasa, dane, limit):
    """Drugi model jest dodatkiem: gdy go nie ma, zwraca None i wszystko dziala dalej."""
    try:
        return post(LLM + trasa, dane, limit)
    except (httpx.HTTPError, ValueError) as e:
        log('llm', trasa, 'niedostepny:', type(e).__name__)


def teksty(nbest):
    o = []
    for x in nbest or []:
        t = x if isinstance(x, str) else x.get('text') if isinstance(x, dict) else x[0] if x else None
        if t:
            o.append(t)
    return o


def ladnie(t, lang):
    t = ' '.join(t.split())
    if lang == 'en':
        t = re.sub(r"\bi\b", 'I', t)
    return t[:1].upper() + t[1:]


def ocen(sciezka, lang, wpisy, osoba, nbest, limit):
    w = worker(lang, '/score', dict(video_path=str(sciezka), lang=lang, phrases=[z['texts'][lang] for z in wpisy],
                                    phrase_ids=[z['phrase_id'] for z in wpisy], person=osoba, nbest=nbest), max(limit, .5))
    if len(w.get('pmi') or []) != len(wpisy):
        log('worker zwrocil zla liczbe ocen')
        raise Blad('server')
    return w


KROTKIE = set('yes no help water thanks please stop hello goodbye sorry pain doctor nurse'.split())


def wolne_en(sciezka, pytanie, op, koniec):
    """Angielski: usta i drugi model razem (worker_flare /wolne), potem dopisane zdania ocenione ta sama miara. None = nie wyszlo."""
    try:
        a = post(FLARE + '/wolne', dict(video_path=str(sciezka), lang='en', question=pytanie, phrases=[t for _, t in op], n=30, korpus=KORPUS), max(koniec - time.time(), .5))
        naj = [(x[0], x[1]) for x in a['zdania']]
        if not naj:
            return None
        if DOPISZ and koniec - time.time() > 5.2:
            s = llm('/suggest', dict(question=pytanie, nbest=[t for t, _ in naj[:10]], best=[ladnie(t, 'en') for t, _ in naj[:3]], lang='en', n=N_PROP), 4.2)
            nowe = [t for t in teksty((s or {}).get('sentences')) if norm(t) and len(t) <= 120]
            if nowe and koniec - time.time() > .5:
                b = post(FLARE + '/wolne', dict(video_path=str(sciezka), lang='en', question=pytanie, phrases=nowe, szukaj=False, n=60), koniec - time.time())
                naj = sorted(dict(naj + [(x[0], x[1]) for x in b['zdania']]).items(), key=lambda x: -x[1])
        return naj
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        log('wolne nieudane', type(e).__name__)


def podobne(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def propozycje(sciezka, lang, pytanie, wpisy, kol, w, koniec, c=1.):
    """Trzy opcje: pierwsza z listy, reszta to najlepiej pasujace do ust zdania z listy albo od drugiego modelu."""
    op = [(wpisy[i]['phrase_id'], wpisy[i]['texts'][lang]) for i in kol[:3]]
    if lang == 'en' and WOLNE:
        naj = wolne_en(sciezka, pytanie, op, koniec)
        if naj:
            pid = {norm(t): (k, t) for k, t in op}
            o = op[:1] if c >= .4 else []                    # lista wyraznie nie pasuje: kolejnosc ustala sam odczyt z ust
            for t, _ in sorted(naj, key=lambda x: len(norm(x[0]).split()) < 2):      # pojedyncze slowa ("Yes") na koniec
                x = pid.get(norm(t), (None, ladnie(t, lang)))
                n = norm(t)
                if x[0] is None and (len(n.split()) < 3 and n not in KROTKIE or any(c.isdigit() for c in n)):
                    continue                                   # skrawki typu "It", "I stare" albo "exam 40" nie sa zdaniem do wyboru
                if all(podobne(n, norm(y)) < .85 for _, y in o):   # "It's too hot" i "It is too hot" to jedna propozycja
                    o.append(x)
                if len(o) >= N_OPCJI:
                    break
            return (o + [x for x in op if norm(x[1]) not in {norm(y) for _, y in o}])[:N_OPCJI]        # gdy za malo, dopelnia z listy
    wolne = teksty(w.get('nbest'))
    znane = {norm(z['texts'][lang]): z['phrase_id'] for z in wpisy}
    zostalo = koniec - time.time() - 1.5                  # 1,5 s zostawiamy na ponowna ocene
    s = llm('/suggest', dict(question=pytanie, nbest=wolne[:10], best=[t for _, t in op], lang=lang, n=N_PROP), zostalo) if zostalo > .5 else None
    nowe = []
    for t in teksty((s or {}).get('sentences')):
        if norm(t) and norm(t) not in znane and norm(t) not in {norm(x) for x in nowe} and len(t) <= 120:
            nowe.append(t)
    if nowe:
        try:
            kand = op[1:] + [(None, ladnie(t, lang)) for t in nowe]
            q = worker(lang, '/score', dict(video_path=str(sciezka), lang=lang, phrases=[t for _, t in kand],
                                            phrase_ids=[k or '' for k, _ in kand], person='', nbest=0), max(koniec - time.time(), .3))
            p = q['pmi']
            # drugi model jako sedzia: wynik z ust + 0,5 * dopasowanie do pytania (wyniki: kontekst.md)
            g = (llm('/prior', dict(question=pytanie, phrases=[t for _, t in kand], lang=lang), min(1.5, max(koniec - time.time(), .1))) or {}).get('cond')
            if g and len(g) == len(p):
                p = [a + .5 * b for a, b in zip(p, g)]
            r = sorted(range(len(kand)), key=lambda i: -p[i])
            return op[:1] + [kand[i] for i in r[:2]]
        except (Blad, KeyError, IndexError) as e:
            log('ponowna ocena nieudana', e)
    # bez drugiego modelu: dwa zdania z listy i najlepsze zdanie "z dowolnej rozmowy"
    for t in wolne[:1] if lang == 'en' else []:
        if norm(t) and norm(t) not in znane:
            op = op[:2] + [(None, ladnie(t, lang))]
    return op


def zapamietaj(rid, **k):
    with L_PROSBY:
        for r in [r for r, v in PROSBY.items() if time.time() - v['t'] > 600]:
            del PROSBY[r]
        PROSBY[rid] = dict(k, t=time.time())


def blad_json(kod, opis, rid=None):
    return {'request_id': rid or uuid.uuid4().hex[:8], 'status': 'error', 'code': kod, 'message': opis}


def sprawdz(lang):
    if lang not in JEZYKI:
        raise Blad('bad_request', 'lang must be en, zh, pl or ru')


@app.post('/read')
def read(video: UploadFile = File(...), person: str = Form(...), lang: str = Form(...), last_question: str = Form(''), target: str = Form(''), odp: Response = None):
    t0, rid = time.time(), uuid.uuid4().hex[:8]
    try:
        sprawdz(lang)
        # dluga lista tylko dla angielskiego: tam jest sprawdzona, w innych jezykach usta czyta slabszy model
        wpisy = [z for z in lista(person) if z['texts'].get(lang) and (lang == 'en' or not DLUGIE(z['phrase_id']))]
        pytanie = last_question.strip()[:300]
        with film(video) as sciezka:
            w = ocen(sciezka, lang, wpisy, person, 10, CZAS - (time.time() - t0))
            pmi = [float(x) for x in w['pmi']]
            if pytanie and WAGA_KONTEKSTU:
                p = (llm('/prior', dict(question=pytanie, phrases=[z['texts'][lang] for z in wpisy], lang=lang), 1.5) or {}).get('logp')
                if p and len(p) == len(pmi):
                    pmi = [a + WAGA_KONTEKSTU * b for a, b in zip(pmi, p)]
            dtw = w.get('dtw')
            if dtw is not None and all(x is None for x in dtw):
                dtw = None
            naj = {}                                          # z kazdej grupy o tym samym znaczeniu zostaje zdanie najlepiej pasujace do ust
            for i, z in enumerate(wpisy):
                g = z.get('grupa') or z['phrase_id']
                if g not in naj or pmi[i] > pmi[naj[g]]:
                    naj[g] = i
            wyb = sorted(naj.values())
            c, kol = pewnosc([pmi[i] for i in wyb], [w['ntok'][i] for i in wyb], lang, dtw and [dtw[i] for i in wyb])
            c, kol = float(c), [wyb[int(i)] for i in kol]
            o = {'request_id': rid, 'status': 'sure', 'phrase_id': wpisy[kol[0]]['phrase_id'], 'text': wpisy[kol[0]]['texts'][lang],
                 'lang': lang, 'confidence': round(c, 3), 'options': []}
            prog = max(PROGI[lang], PROG_DLUGIEJ) if DLUGIE(wpisy[kol[0]]['phrase_id']) else PROGI[lang]
            if not c >= prog:
                op = propozycje(sciezka, lang, pytanie, wpisy, kol, w, t0 + CZAS, c)
                o.update(status='unsure', phrase_id=None, text=None, options=[{'phrase_id': k, 'text': t} for k, t in op])
                zapamietaj(rid, osoba=person, lang=lang, opcje=op)
        o['ms'] = round(1000 * (time.time() - t0))
        odp.headers['X-Clip-FPS'] = str(getattr(KLATKI, 'fps', 0))
        obraz = dict(w.get('video') or {}, frames=w.get('frames'), fps=getattr(KLATKI, 'fps', None))
        if target:                                           # tylko strona probna wysyla target; aplikacja dostaje stale pola
            o['video'] = obraz
        cel = next((i for i, z in enumerate(wpisy) if target and z['phrase_id'] == target), None)      # proba na zywo: ktore miejsce zajelo zdanie, ktore mialo pasc
        if cel is not None:
            o['target_rank'] = 1 + sum(x > pmi[cel] for x in pmi)
        log('read', lang, o['status'], o['confidence'], o['ms'], 'ms', target, 'miejsce', o.get('target_rank'), 'najlepsze', wpisy[kol[0]]['phrase_id'], obraz)
        return o
    except Blad as e:
        return blad_json(e.kod, e.opis, rid)
    except Exception as e:
        log('read BLAD', type(e).__name__, str(e)[:300])
        return blad_json('server', OPIS['server'], rid)


@app.post('/enroll')
def enroll(video: UploadFile = File(...), person: str = Form(...), lang: str = Form(...), phrase_id: str = Form(...)):
    rid = uuid.uuid4().hex[:8]
    try:
        sprawdz(lang)
        z = next((z for z in lista(person) if z['phrase_id'] == phrase_id and z['texts'].get(lang)), None)
        if not z:
            raise Blad('bad_request', 'Unknown phrase_id for this person and language')
        with film(video) as sciezka:
            worker(lang, '/learn', dict(video_path=str(sciezka), lang=lang, phrase_id=phrase_id, person=person), 10)
        return {'request_id': rid, 'status': 'ok', 'phrase_id': phrase_id, 'text': z['texts'][lang]}
    except Blad as e:
        return blad_json(e.kod, e.opis, rid)


@app.get('/phrases')
def phrases(person: str = 'demo'):
    return [{k: z[k] for k in ('phrase_id', 'texts')} for z in lista(person) if not z.get('grupa')]


def dotlumacz(osoba, pid):
    """Po dodaniu zdania dopisuje pozostale jezyki, jesli drugi model dziala."""
    with L_LISTA:
        z = next((z for z in wlasne(plik_osoby(osoba)) if z['phrase_id'] == pid), None)
    if not z:
        return
    zr, t = next(iter(z['texts'].items()))
    nowe = {}
    for l in JEZYKI:
        if l not in z['texts']:
            q = (llm('/translate', {'text': t, 'from': zr, 'to': l}, 15) or {}).get('text')
            if not q:
                return
            nowe[l] = q.strip()
    with L_LISTA:
        wp = wlasne(plik_osoby(osoba))
        for x in wp:
            if x['phrase_id'] == pid:
                x['texts'].update(nowe)
        zapisz(osoba, wp)


@app.post('/confirm')
def confirm(tlo: BackgroundTasks, d: dict = Body(...)):
    with L_PROSBY:
        p = PROSBY.get(str(d.get('request_id')))
    if not p:
        raise Blad('bad_request', 'Unknown or expired request_id')
    wyb = next(((k, t) for k, t in p['opcje'] if norm(t) == norm(str(d.get('text', '')))), None)
    if not wyb:
        raise Blad('bad_request', 'This text was not one of the options')
    pid, t = wyb
    if pid:
        return {'status': 'ok', 'phrase_id': pid, 'text': t, 'added': False}
    with L_LISTA:
        for z in lista(p['osoba']):
            if norm(z['texts'].get(p['lang'], '')) == norm(t):
                return {'status': 'ok', 'phrase_id': z['phrase_id'], 'text': t, 'added': False}
        pid = 'own_' + uuid.uuid4().hex[:10]
        zapisz(p['osoba'], wlasne(plik_osoby(p['osoba'])) + [{'phrase_id': pid, 'texts': {p['lang']: t}}])
    tlo.add_task(dotlumacz, p['osoba'], pid)
    return {'status': 'ok', 'phrase_id': pid, 'text': t, 'added': True}


# ---------- glos ----------
class BladGlosu(Exception):
    def __init__(self, kod, opis, tekst=None):
        super().__init__(opis)
        self.kod, self.opis, self.tekst = kod, opis, tekst


def glos_post(trasa, limit, **k):
    h = {'Host': GLOS_ORIGIN.split('//')[1], 'Origin': GLOS_ORIGIN, **k.pop('headers', {})}
    try:
        return http.post(GLOS + trasa, headers=h, timeout=httpx.Timeout(limit, connect=1.0), **k)
    except httpx.HTTPError as e:
        AKTYWNY[0] = None
        log('glos', trasa, type(e).__name__)
        raise BladGlosu('voice_down', 'The voice server does not answer')


def probka(glos):
    if not ID.match(glos or ''):
        raise BladGlosu('bad_voice', 'Bad voice name')
    p = Path(PROBKA) if PROBKA and glos == GLOS_NAZWA else next((x for x in (DANE / 'glosy').iterdir() if x.stem == glos and x.is_file()), None)
    if not p or not p.is_file():
        raise BladGlosu('bad_voice', 'There is no sample for this voice')
    return p


def wgraj(glos, raw, znak):
    r = glos_post('/voice/create', 60, content=raw, headers={'Content-Type': 'application/octet-stream'})
    if r.status_code != 200:
        AKTYWNY[0] = None
        log('glos create', r.status_code, r.text[:200])
        raise BladGlosu('voice_failed', 'The voice sample was not accepted')
    AKTYWNY[0] = (glos, znak)


def polski(glos, raw, znak, tekst):
    try:
        if AKTYWNY_PL[0] != (glos, znak):
            http.post(GLOS_PL + '/voice/create', content=raw, timeout=httpx.Timeout(30, connect=1.0)).raise_for_status()
            AKTYWNY_PL[0] = (glos, znak)
        r = http.post(GLOS_PL + '/voice/synthesize', json={'text': tekst}, timeout=httpx.Timeout(30, connect=1.0))
        r.raise_for_status()
        return r
    except httpx.HTTPError as e:
        AKTYWNY_PL[0] = None
        log('glos polski', type(e).__name__)
        raise BladGlosu('unsupported_language', 'The personal voice cannot speak Polish now', tekst)


def powiedz(glos, lang, tekst):
    """Zwraca (wav, czy_z_dysku). Ten sam glos, jezyk i tekst liczymy tylko raz."""
    raw = probka(glos).read_bytes()
    znak = hashlib.sha256(raw).hexdigest()[:12]
    p = DANE / 'audio' / f'{glos}-{znak}' / lang / (hashlib.sha256(tekst.encode()).hexdigest()[:24] + '.wav')
    if p.exists():
        return p.read_bytes(), True
    with L_GLOS:                          # serwer glosu ma jeden glos naraz
        if p.exists():
            return p.read_bytes(), True
        if lang in GLOS_JEZYKI and AKTYWNY[0] != (glos, znak):
            wgraj(glos, raw, znak)
        for proba in (0, 1):
            if lang not in GLOS_JEZYKI:
                r = polski(glos, raw, znak, tekst)
                break
            r = glos_post('/voice/synthesize', 60, json={'text': tekst, 'language': JEZYKI[lang]})
            if r.status_code == 200:
                break
            if proba == 0 and 'Upload your sample' in r.text:   # serwer glosu byl uruchomiony ponownie
                wgraj(glos, raw, znak)
                continue
            log('glos synthesize', r.status_code, r.text[:200])
            raise BladGlosu('voice_failed', 'The voice could not be generated', tekst)
        if r.content[:4] != b'RIFF':
            raise BladGlosu('voice_failed', 'The voice server did not return audio', tekst)
        p.parent.mkdir(parents=True, exist_ok=True)
        t = p.with_suffix('.tmp')
        t.write_bytes(r.content)
        os.replace(t, p)
        return r.content, False


def przetlumacz(tekst, z, na):
    q = (llm('/translate', {'text': tekst, 'from': z, 'to': na}, 6) or {}).get('text')
    if q and q.strip():
        return q.strip()
    if (z, na) == ('en', 'zh'):
        with contextlib.suppress(BladGlosu, ValueError, KeyError):
            r = glos_post('/translate', 20, json={'text': tekst})
            if r.status_code == 200:
                return r.json()['translation'].strip()
    raise BladGlosu('no_translation', 'This sentence could not be translated')


@app.post('/speak')
def speak(d: dict = Body(...)):
    tekst = None
    try:
        t0, z = time.time(), znajdz(d.get('phrase_id'))
        t = ' '.join(str(d.get('text') or '').split())[:280]
        zr, na = d.get('text_lang') or 'en', d.get('speak_lang') or 'en'
        if zr not in JEZYKI or na not in JEZYKI:
            raise BladGlosu('bad_request', 'text_lang and speak_lang must be en, zh, pl or ru')
        tekst = z['texts'].get(na) if z else None
        if not tekst:
            t = t or (z['texts'].get(zr) if z else '')
            if not t:
                raise BladGlosu('bad_request', 'text is missing')
            tekst = t if zr == na else przetlumacz(t, zr, na)
        wav, zd = powiedz(str(d.get('voice') or GLOS_NAZWA), na, tekst)
        log('speak', na, 'z dysku' if zd else 'nowe', round(1000 * (time.time() - t0)), 'ms')
        return Response(wav, media_type='audio/wav', headers={'Cache-Control': 'no-store', 'X-Text': quote(tekst), 'X-Cache': 'hit' if zd else 'miss'})
    except BladGlosu as e:
        kod, opis = e.kod, e.opis
    except Exception as e:
        log('speak BLAD', type(e).__name__, str(e)[:300])
        kod, opis = 'server', 'Voice error'
    return JSONResponse({'code': kod, 'message': opis, 'text': tekst, 'speak_lang': d.get('speak_lang')}, 500)


# ---------- reszta ----------
def zyje(url):
    try:
        http.get(url + '/health', timeout=1)
        return True
    except httpx.HTTPError:
        return False


@app.get('/health')
def health():
    w = {n: zyje(u) for n, u in (('lips_en', FLARE), ('lips_zh_pl_ru', MULTI), ('llm', LLM), ('voice', GLOS))}
    return {'ok': w['lips_en'] or w['lips_zh_pl_ru'], 'services': w, 'threshold': PROGI, 'confidence_is_placeholder': ZASTEPCZA}


@app.exception_handler(Blad)
def _blad(_, e):
    return JSONResponse(blad_json(e.kod, e.opis), 400)


@app.exception_handler(RequestValidationError)
def _zle(_, e):
    pola = ', '.join(sorted({str(x['loc'][-1]) for x in e.errors()}))
    return JSONResponse(blad_json('bad_request', 'Missing or wrong: ' + pola), 400)


@app.middleware('http')
async def rozmiar(req: Request, dalej):
    n = req.headers.get('content-length', '0')
    if n.isdigit() and int(n) > MAX_MB * 1e6 + 1e5:       # nie wczytujemy wcale
        return JSONResponse(blad_json('bad_video', f'The video is bigger than {MAX_MB:.0f} MB'), 200, headers={'Connection': 'close'})
    r = await dalej(req)
    if req.url.path in ('/phrases', '/read', '/enroll'):      # klatki sprawdza serwer, strona nie blokuje nagran na podstawie podgladu
        r.headers['X-Unsaid-FPS-Mode'] = 'strict'
    return r


@app.on_event('startup')
def start():
    for f in TMP.glob('read_*.video'):                    # resztki po naglym wylaczeniu
        f.unlink(missing_ok=True)
    if ZASTEPCZA:
        log('UWAGA: brak pewnosc.py, pewnosc jest ZASTEPCZA i niesprawdzona')

    def glos():
        with contextlib.suppress(BladGlosu):
            raw = probka(GLOS_NAZWA).read_bytes()
            for _ in range(60):                           # serwer glosu laduje sie dluzej niz my
                try:
                    with L_GLOS:
                        if not AKTYWNY[0]:
                            wgraj(GLOS_NAZWA, raw, hashlib.sha256(raw).hexdigest()[:12])
                    return log('glos', GLOS_NAZWA, 'gotowy')
                except BladGlosu as e:
                    if e.kod != 'voice_down':
                        raise
                    time.sleep(5)
    threading.Thread(target=glos, daemon=True).start()


app.mount('/', StaticFiles(directory=WEB, html=True), name='web')


def przygotuj(a):
    zle = 0
    for z in lista(a.person):
        for l in a.lang:
            if l in z['texts']:
                t = time.time()
                try:
                    _, zd = powiedz(a.voice, l, z['texts'][l])
                    print(l, z['phrase_id'], 'juz bylo' if zd else f'{time.time() - t:.1f} s', flush=True)
                except BladGlosu as e:
                    zle += 1
                    print(l, z['phrase_id'], 'BLAD:', e.opis, flush=True)
                    if e.kod in ('voice_down', 'bad_voice'):
                        return 1
    print('GOTOWE, bledow:', zle)
    return int(zle > 0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest='co')
    p = s.add_parser('prepare')
    p.add_argument('--voice', default=GLOS_NAZWA)
    p.add_argument('--lang', nargs='+', default=['zh', 'en', 'ru'], choices=sorted(JEZYKI))
    p.add_argument('--person', default='demo')
    a = ap.parse_args()
    if a.co == 'prepare':
        sys.exit(przygotuj(a))
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=PORT, log_level='warning')
