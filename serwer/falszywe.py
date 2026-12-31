"""Udawane modele i udawany serwer glosu, do testowania strony bez karty graficznej.

python falszywe.py     uruchamia 8101, 8102, 8103 i 8000; potem w drugim oknie: python app.py
Kolejne odczyty daja po kolei: pewne zdanie, niepewne (3 opcje), brak twarzy.
"""
import io, json, math, os, threading, time, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

S = dict(tryb=None, licznik=0, probka=False, syntezy=0, widziane=[], opoznienie=0)   # tryb: None = po kolei


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def daj(self, d, kod=200, typ='application/json'):
        b = d if isinstance(d, bytes) else (d if typ == 'text/plain' else json.dumps(d, ensure_ascii=False)).encode()
        self.send_response(kod)
        self.send_header('Content-Type', typ)
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def cialo(self):
        return self.rfile.read(int(self.headers.get('Content-Length', 0)))

    def do_GET(self):
        self.daj({'ok': True})


class Usta(H):
    def do_POST(self):
        q = json.loads(self.cialo())
        S['widziane'].append((self.path, q, os.path.isfile(q.get('video_path', ''))))
        time.sleep(S['opoznienie'])
        if self.path == '/learn':
            return self.daj({'ok': True, 'error': None})
        n = len(q['phrases'])
        tryb = S['tryb']
        if tryb is None and q['nbest']:
            S['teraz'] = ('sure', 'unsure', 'no_face')[S['licznik'] % 3]
            S['licznik'] += 1
        tryb = tryb or S.get('teraz', 'unsure')
        if tryb == 'no_face':
            return self.daj(dict(pmi=[], raw=[], ntok=[], dtw=[], nbest=[], frames=0, ms={}, error='no_face'))
        en = q['lang'] == 'en'
        pmi = [-(3. if en else 30.) - .01 * i for i in range(n)]
        if q['nbest']:                       # glowna ocena listy
            pmi[2 % n] = (3. if en else 60.) if tryb == 'sure' else pmi[0] + .02
        else:                                # ponowna ocena propozycji: im dalej, tym lepiej
            pmi = pmi[::-1]
        self.daj(dict(pmi=pmi, raw=pmi, ntok=[6] * n, dtw=[None] * n, nbest=[['i need my glasses', -1.0]][:q['nbest']],
                      frames=60, ms={'model': 1}, error=None))


class Llm(H):
    def do_POST(self):
        q = json.loads(self.cialo())
        self.daj({'/prior': lambda: {'logp': [0.] * len(q['phrases'])},
                  '/suggest': lambda: {'sentences': ['please call my family', 'can you hold my hand', 'where are my glasses']},
                  '/translate': lambda: {'text': f"[{q['to']}] {q['text']}"}}[self.path]())


class Glos(H):
    """Zachowuje sie jak voice/unsaid_qwen_v3.py: sprawdza Host i Origin, ma jeden glos, nie zna polskiego."""
    def do_POST(self):
        raw = self.cialo()
        if self.headers.get('Origin') != 'http://127.0.0.1:8000' or self.headers.get('Host') != '127.0.0.1:8000':
            return self.daj('Local requests only', 403, 'text/plain')
        if self.path == '/voice/create':
            S['probka'] = True
            return self.daj('Ready', 200, 'text/plain')
        if self.path != '/voice/synthesize':
            return self.daj('Missing', 404, 'text/plain')
        q = json.loads(raw)
        if not S['probka']:
            return self.daj('Upload your sample first.', 400, 'text/plain')
        if q['language'] not in ('English', 'Chinese', 'Russian'):
            return self.daj('Choose a supported language.', 400, 'text/plain')
        S['syntezy'] += 1
        b = io.BytesIO()
        with wave.open(b, 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b''.join(int(6000 * math.sin(i * .17)).to_bytes(2, 'little', signed=True) for i in range(12800)))
        self.daj(b.getvalue(), 200, 'audio/wav')


def start(klasa, port=0):
    s = ThreadingHTTPServer(('127.0.0.1', port), klasa)
    s.daemon_threads = True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


if __name__ == '__main__':
    for k, p in ((Usta, 8101), (Usta, 8102), (Llm, 8103), (Glos, 8000)):
        start(k, p)
    print('Udawane serwery dzialaja: 8101, 8102, 8103, 8000. Ctrl+C konczy.', flush=True)
    while True:
        time.sleep(3600)
