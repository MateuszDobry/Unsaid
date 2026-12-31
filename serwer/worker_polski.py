"""Polski glos (Chatterbox Multilingual, MIT): glos osoby z krotkiej probki. Port 8104, tylko lokalnie.
GET /health, POST /voice/create (plik audio), POST /voice/synthesize {text} -> audio/wav"""
import io, json, os, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np, soundfile as sf, torch
R = os.environ['UNSAID_ROOT']; blok = threading.Lock(); stan = {'glos': False}
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
_l = torch.load; torch.load = lambda *a, **k: _l(*a, **{'map_location': 'cuda', **k})
M = ChatterboxMultilingualTTS.from_local(Path(R) / 'w/chatterbox', 'cuda')

def przytnij(w, sr):
    """Obcina cisze z poczatku i konca, wyrownuje glosnosc."""
    n = sr // 100; e = np.sqrt(np.mean(w[:len(w) // n * n].reshape(-1, n) ** 2, 1)); ok = np.where(e > max(.01, e.max() * .04))[0]
    if len(ok): w = w[max(0, ok[0] - 5) * n:(ok[-1] + 14) * n]
    return w * (.1 / max(1e-4, float(np.sqrt(np.mean(w ** 2))))) if len(w) else w

def mow(t, exag=.5, cfg=.5, temp=.6):
    t = t.strip(); t += '' if t[-1] in '.?!' else '.'
    with torch.inference_mode(): w = M.generate(t, language_id='pl', exaggeration=exag, cfg_weight=cfg, temperature=temp)
    w = np.clip(przytnij(w.squeeze().float().cpu().numpy(), M.sr), -.98, .98); b = io.BytesIO(); sf.write(b, w, M.sr, format='WAV', subtype='PCM_16'); return b.getvalue(), len(w) / M.sr

class H(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def odp(s, b, typ='application/json', kod=200):
        b = b if isinstance(b, bytes) else json.dumps(b).encode(); s.send_response(kod); s.send_header('Content-Type', typ); s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_GET(s): s.odp({'ok': True, 'voice': stan['glos']})
    def do_POST(s):
        try:
            raw = s.rfile.read(int(s.headers.get('Content-Length', 0)))
            with blok:
                if s.path == '/voice/create':
                    with tempfile.TemporaryDirectory() as f:
                        a, b = f + '/we', f + '/glos.wav'; open(a, 'wb').write(raw)
                        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', a, '-vn', '-t', '20', '-ar', '24000', '-ac', '1', b], check=True, timeout=30); M.prepare_conditionals(b, exaggeration=.5)
                    stan['glos'] = True; return s.odp({'ok': True})
                if s.path == '/voice/synthesize':
                    d = json.loads(raw)
                    if not stan['glos'] or not str(d.get('text') or '').strip(): return s.odp({'error': 'no_voice_or_text'}, kod=400)
                    t0 = time.time(); w, dl = mow(str(d['text'])[:280], **{k: float(d[k]) for k in ('exag', 'cfg', 'temp') if k in d}); print(f"{time.time() - t0:.1f}s -> {dl:.1f}s", flush=True); return s.odp(w, 'audio/wav')
            s.odp({'error': 'not_found'}, kod=404)
        except Exception as e:
            print('BLAD', type(e).__name__, str(e)[:300], flush=True); s.odp({'error': type(e).__name__}, kod=500)

g = os.environ.get('UNSAID_PROBKA_GLOSU') or R + '/glos.wav'
if os.path.isfile(g):
    with torch.inference_mode(): M.prepare_conditionals(g, exaggeration=.5)
    stan['glos'] = True; mow('Dzień dobry')
print('GOTOWE 8104', stan, flush=True); ThreadingHTTPServer(('127.0.0.1', 8104), H).serve_forever()
