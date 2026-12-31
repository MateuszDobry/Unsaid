"""Czytanie z ust po angielsku (FLARE Large, same usta). Port 8101. Srodowisko: flare.
  UNSAID_ROOT=... python worker_flare.py [port]
  python worker_flare.py --twarz   -> pomocnik: punkty twarzy dla worker_multi.py (stdin: sciezka, stdout: npy)
Wspolne funkcje (film, twarz, wycinek ust, wzorce DTW, HTTP) importuje tez worker_multi.py."""
import io, json, os, re, struct, subprocess, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np, cv2

R = os.environ.get("UNSAID_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DANE = os.environ.get("UNSAID_DATA") or os.path.join(R, "dane")
FPS, MIN_KL, MAX_KL = 25, int(os.environ.get("UNSAID_MIN_KL", 12)), int(os.environ.get("UNSAID_MAX_KL", 300))
MAX_BOK, BOK_LM = 960, 960                      # najdluzszy bok filmu i obrazu do szukania twarzy
WATKI = int(os.environ.get("UNSAID_WATKI", min(16, os.cpu_count() or 8)))


class Blad(Exception):
    """Kod bledu dla aplikacji: no_face, too_short, too_long, bad_video."""


# ---------- film i twarz ----------
def _ff(n):
    p = os.path.join(R, "envs/flare/bin", n)
    return p if os.path.exists(p) else n


def czytaj(sciezka):
    """RGB [T,H,W,3], rowne 25 kl./s, bez dzwieku. Obrot z telefonu naklada sam ffmpeg."""
    if not os.path.isfile(sciezka):
        raise Blad("bad_video")
    b = MAX_BOK
    vf = (f"fps={FPS},scale='if(gt(max(iw,ih),{b}),if(gte(iw,ih),{b},-2),trunc(iw/2)*2)':"
          f"'if(gt(max(iw,ih),{b}),if(gte(iw,ih),-2,{b}),trunc(ih/2)*2)'")
    # y4m zamiast ppm: polowa danych i ok. 3 razy szybciej; kolory przelicza cv2 w kilku watkach
    p = subprocess.run([_ff("ffmpeg"), "-v", "error", "-nostdin", "-i", sciezka, "-an", "-vf", vf, "-frames:v", str(MAX_KL + 1),
                        "-f", "yuv4mpegpipe", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    buf, out = p.stdout, []
    if buf[:9] == b"YUV4MPEG2":
        poz = buf.index(b"\n") + 1; g = {x[:1]: x[1:] for x in buf[:poz].split()[1:]}; w, h = int(g[b"W"]), int(g[b"H"])
        n = w * h * 3 // 2; miejsca = []                     # wymiary sa parzyste, pilnuje tego filtr skali
        while poz < len(buf):
            poz = buf.index(b"\n", poz) + 1                  # wiersz "FRAME"
            if poz + n > len(buf):
                break
            miejsca.append(poz); poz += n

        def rgb(a):
            return cv2.cvtColor(np.frombuffer(buf, np.uint8, n, a).reshape(h * 3 // 2, w), cv2.COLOR_YUV2RGB_I420)
        with ThreadPoolExecutor(8) as ex:
            out = list(ex.map(rgb, miejsca))
    if not out:
        raise Blad("bad_video")
    if len(out) < MIN_KL:
        raise Blad("too_short")
    if len(out) > MAX_KL:
        raise Blad("too_long")
    return np.stack(out)


_L, _EX = threading.local(), None


def _punkty1(f):
    import mediapipe as mp
    if not hasattr(_L, "d"):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
        _L.d = FaceLandmarker.create_from_options(FaceLandmarkerOptions(num_faces=1, min_face_detection_confidence=0.5,
            base_options=BaseOptions(model_asset_path=R + "/code/usr2/preprocessing/face_landmarker.task")))
    h, w = f.shape[:2]
    k = min(1.0, BOK_LM / max(h, w))
    g = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else f
    r = _L.d.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(g))).face_landmarks
    return np.array([(p.x * w, p.y * h) for p in r[0]], np.float32) if r else np.full((478, 2), np.nan, np.float32)


def punkty(v):
    """478 punktow MediaPipe na klatke, braki uzupelnione liniowo."""
    global _EX
    _EX = _EX or ThreadPoolExecutor(WATKI)
    a = np.stack(list(_EX.map(_punkty1, v)))
    ok = np.where(~np.isnan(a[:, 0, 0]))[0]
    if len(ok) < max(3, 0.5 * len(a)):
        raise Blad("no_face")
    if len(ok) < len(a):
        t = np.arange(len(a)); q = a.reshape(len(a), -1)
        a = np.stack([np.interp(t, ok, q[ok, j]) for j in range(q.shape[1])], 1).reshape(a.shape).astype(np.float32)
    return a


# MediaPipe -> uklad 68 punktow (jak w code/usr2/preprocessing/landmarks_detector.py)
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 70, 63, 105, 66, 107, 336, 296, 334, 293, 301,
        168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 61, 39, 37, 0, 267, 269, 291,
        321, 314, 17, 84, 91, 78, 82, 13, 312, 308, 317, 14, 87]


def usta(v, p478, folder, margines):
    """Wycinek ust 96x96 (szary) klasa VideoProcess autorow modelu; folder = gdzie lezy jej plik."""
    vp = _VP.get((folder, margines))
    if vp is None:
        import importlib.util
        n = "video_preprocess" if os.path.exists(folder + "/video_preprocess.py") else "video_process"
        s = importlib.util.spec_from_file_location("vp_" + str(len(_VP)), f"{folder}/{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
        vp = _VP[(folder, margines)] = m.VideoProcess(window_margin=margines)
    try:
        x = vp(v, list(p478[:, MP68].astype(np.float64)))
    except Exception:
        raise Blad("no_face")
    if x is None or x.shape[1:3] != (96, 96):
        raise Blad("no_face")
    return x


_VP = {}


# ---------- wzorce (zdania nauczone z nagrania) ----------
def dtw(A, B, dl):
    """Koszt dopasowania A [t,d] do wzorcow B [m,s,d] o dlugosciach dl; mniej = lepiej.
    Koszt na krok razy 100: tyle samo co surowy koszt z kalibracji w pewnosc.json (tam kazdy film ma 50 klatek, 50 + 50 krokow)."""
    import torch, torch.nn.functional as F
    C = 1 - torch.einsum("td,msd->mts", F.normalize(A, dim=-1), F.normalize(B, dim=-1)); m, t, s = C.shape
    G = torch.full((m, t + 1, s + 1), 1e9, device=A.device); G[:, 0, 0] = 0
    for q in range(2, t + s + 1):
        i = torch.arange(max(1, q - s), min(t, q - 1) + 1, device=A.device); j = q - i
        G[:, i, j] = C[:, i - 1, j - 1] + torch.minimum(torch.minimum(G[:, i - 1, j], G[:, i, j - 1]), G[:, i - 1, j - 1])
    dl = torch.as_tensor(dl, device=A.device)
    return (G[torch.arange(m, device=A.device), t, dl] * 100 / (t + dl)).cpu().numpy()


class Wzorce:
    """Tylko cechy z modelu, nigdy film: DANE/wzorce/osoba/jezyk/zdanie__numer.npy"""
    def __init__(s):
        s.c = {}

    @staticmethod
    def _n(x):
        x = str(x or "")
        if not re.fullmatch(r"[\w-]{1,64}", x):
            raise ValueError("zla nazwa: " + x[:64])
        return x

    def _dir(s, osoba, lang):
        return os.path.join(DANE, "wzorce", s._n(osoba), s._n(lang))

    def wez(s, osoba, lang):
        k = (osoba, lang)
        if k not in s.c:
            d = s._dir(osoba, lang); s.c[k] = {}
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if f.endswith(".npy"):
                    s.c[k].setdefault(f[:-4].rsplit("__", 1)[0], []).append(np.load(os.path.join(d, f)).astype(np.float32))
        return s.c[k]

    def dodaj(s, osoba, lang, zdanie, E):
        W = s.wez(osoba, lang); d = s._dir(osoba, lang); os.makedirs(d, mode=0o700, exist_ok=True); zdanie = s._n(zdanie)
        np.save(os.path.join(d, f"{zdanie}__{len(W.get(zdanie, []))}.npy"), E.astype(np.float16)); W.setdefault(zdanie, []).append(E.astype(np.float32))

    def koszty(s, osoba, lang, ids, E):
        """Lista kosztow dla ids (None, gdy zdanie nie ma nagrania). E: tensor [T,d] na GPU."""
        import torch
        W = s.wez(osoba, lang) if osoba else {}
        k = [(i, w) for i in dict.fromkeys(ids or []) if i is not None for w in W.get(str(i), [])]
        if not k:
            return [None] * len(ids or [])
        dl = [len(w) for _, w in k]; mu = np.concatenate([w for q in W.values() for w in q]).mean(0)   # srednia wszystkich nagran tej osoby
        B = np.zeros((len(k), max(dl), k[0][1].shape[1]), np.float32)
        for j, (_, w) in enumerate(k):
            B[j, :len(w)] = w - mu
        c = dtw(E.float() - torch.as_tensor(mu, device=E.device, dtype=torch.float32), torch.tensor(B, device=E.device), dl); naj = {}
        for (i, _), x in zip(k, c):
            naj[i] = min(naj.get(i, 9e9), float(x))
        return [naj.get(i) for i in ids]


# ---------- HTTP ----------
def serwuj(port, jezyki, score, learn, wolne=None):
    import torch
    blok = threading.Lock()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(s, *a):
            pass

        def odp(s, o, kod=200):
            b = json.dumps(o, ensure_ascii=False).encode()
            s.send_response(kod); s.send_header("Content-Type", "application/json; charset=utf-8"); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)

        def do_GET(s):
            s.odp({"ok": True, "langs": jezyki}) if s.path == "/health" else s.odp({"error": "not_found"}, 404)

        def do_POST(s):
            try:
                q = json.loads(s.rfile.read(int(s.headers.get("Content-Length", 0))) or b"{}")
                if s.path not in ("/score", "/learn") and not (wolne and s.path == "/wolne"):
                    return s.odp({"error": "not_found"}, 404)
                if q.get("lang") not in jezyki:
                    return s.odp({"error": "bad_lang"}, 400)
                with blok, torch.no_grad():          # no_grad dziala osobno w kazdym watku
                    o = {"/score": score, "/learn": learn, "/wolne": wolne}[s.path](q)
                s.odp(o)
            except Blad as e:
                s.odp({"ok": False, "error": str(e)} if s.path == "/learn" else
                      {"pmi": [], "raw": [], "ntok": [], "dtw": [], "nbest": [], "frames": 0, "ms": {}, "error": str(e)})
            except Exception as e:
                traceback.print_exc(); s.odp({"ok": False, "error": "server", "message": type(e).__name__}, 500)

    print("GOTOWE", port, jezyki, flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", port), H); srv.daemon_threads = True; srv.serve_forever()


def pomocnik():
    wy = os.dup(1); os.dup2(2, 1)               # biblioteki pisza na stdout, wiec odpowiedz idzie osobnym deskryptorem
    with os.fdopen(wy, "wb") as o:
        for l in sys.stdin:
            b = io.BytesIO()
            try:
                np.save(b, punkty(czytaj(json.loads(l)))); d = b"N" + b.getvalue()
            except Blad as e:
                d = b"E" + str(e).encode()
            except Exception:
                traceback.print_exc(); d = b"E" + b"bad_video"
            o.write(struct.pack("<I", len(d)) + d); o.flush()


def main():
    import argparse
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8101
    sys.argv = [sys.argv[0], str(port)]          # FLARE przy pustym argv wchodzi w tryb debug
    os.environ["UNSAID_ROOT"] = R; sys.path.insert(0, R)
    import torch
    import infer_flare2 as I
    torch.set_grad_enabled(False); D = os.environ.get("UNSAID_DEV", "cuda"); GPU = D.startswith("cuda")
    model, task, _ = I.load_flare(R + "/w/flare_large.pt"); model.to(D)
    gen = task.build_generator([model], argparse.Namespace(beam=20, max_len_a=1.0, max_len_b=0, lenpen=1.0),
                               extra_gen_cls_kwargs={"lm_model": None, "lm_weight": 0})
    d, sp = task.target_dictionary, task.s2s_tokenizer; mean, std = task.cfg.image_mean, task.cfg.image_std
    norm = lambda t: " ".join(re.sub(r"[^\w\s']", " ", t.replace("’", "'").lower()).split())
    kod = lambda t: d.encode_line(sp.encode(norm(t)), append_eos=True, add_if_not_exist=False).long()
    W = Wzorce()

    def wej(l):
        x = torch.from_numpy(((l[:, 4:92, 4:92] / 255.0 - mean) / std).astype(np.float32))[None, None].to(D); m = lambda b: torch.tensor([b]).to(D)
        return dict(source=dict(audio=None, video=(torch.zeros_like(x), x), face_lip_mask=(m(False), m(True)), asr_fea=None, asr_fea_padding_mask=None,
                                clean_mel=None, utt_id=["x"]), padding_mask=torch.zeros(1, len(l), dtype=torch.bool).to(D))

    def ocen(e, T):
        n, L = len(T), max(map(len, T)); tgt = torch.full((n, L), d.pad())
        for i, t in enumerate(T):
            tgt[i, :len(t)] = t
        tgt = tgt.to(D); prev = torch.cat([torch.full((n, 1), d.eos()).to(D), tgt[:, :-1]], 1); o = []
        for a in range(0, n, 256):
            g = tgt[a:a + 256]; eo = model.encoder.reorder_encoder_out(dict(e), torch.zeros(len(g), dtype=torch.long).to(D))
            lp = torch.log_softmax(model.decoder(prev[a:a + 256], encoder_out=eo)[0].float(), -1).gather(-1, g[..., None])[..., 0]; m = g != d.pad()
            o.append((lp * m).sum(1) / m.sum(1))
        return torch.cat(o).cpu().numpy()

    def cechy(e):
        x = e["encoder_out"]; x = x[0] if isinstance(x, (list, tuple)) else x
        return (x[:, 0] if x.shape[1] == 1 else x[0]).float()

    OST = [None, None, None]

    def film(q):
        k = q["video_path"], os.path.getmtime(q["video_path"]) if os.path.isfile(q["video_path"]) else 0
        if OST[0] != k:                            # /score i /wolne dostaja po kolei ten sam film; pamietamy tylko ostatni wycinek
            v = czytaj(q["video_path"]); p = punkty(v); l = usta(v, p, R + "/code/usr2/preprocessing", 12)
            sz = np.linalg.norm(p[:, 61] - p[:, 291], axis=1); otw = np.linalg.norm(p[:, 13] - p[:, 14], axis=1) / np.maximum(sz, 1)   # same liczby, zeby wiedziec, czy film byl dobry
            OST[:] = k, l, dict(mouth_px=round(float(np.median(sz))), opening=round(float(np.percentile(otw, 95) - np.percentile(otw, 5)), 3), light=round(float(l.mean())), size=f"{v.shape[2]}x{v.shape[1]}")
        return OST[1]

    def score(q):
        t0 = time.time(); l = film(q); t1 = time.time(); net = wej(l); e = model.encoder(**net); F = q.get("phrases") or []; raw = pmi = np.zeros(0); T = []
        if F:
            T = [kod(z) for z in F]; raw = ocen(e, T); pmi = raw - ocen(model.encoder(**wej(np.repeat(l[:1], len(l), 0))), T)
        nb, k = [], int(q.get("nbest") or 0)
        if k:
            for h in gen.generate([model], dict(id=torch.tensor([0]).to(D), net_input=net))[0]:
                t = sp.decode(d.string(h["tokens"].int().cpu(), extra_symbols_to_ignore={d.eos(), d.pad()})).strip()
                if t and t not in [a for a, _ in nb]:
                    nb.append([t, round(float(h["score"]), 4)])
        kd = W.koszty(q.get("person"), "en", q.get("phrase_ids") or [None] * len(F), cechy(e))
        return dict(pmi=[round(float(x), 4) for x in pmi], raw=[round(float(x), 4) for x in raw], ntok=[len(t) for t in T],
                    dtw=[None if x is None else round(x, 5) for x in kd], nbest=nb[:k], frames=len(l), video=OST[2],
                    ms=dict(crop=round(1000 * (t1 - t0)), model=round(1000 * (time.time() - t1))), error=None)

    # ---- dowolne zdania: usta i drugi model razem, slowo po slowie (ustawienia i wyniki: kontekst.md)
    LLM = os.environ.get("UNSAID_LLM_URL", "http://127.0.0.1:8103"); SZUK = [float(x) for x in os.environ.get("UNSAID_WOLNE_SZUKANIE", "0.3,0.3,0.5,40,1").split(",")]   # slaba podpowiedz w trakcie: LAM, MU, GAM, wiazka, lustro
    OCENA = [float(x) for x in os.environ.get("UNSAID_WOLNE_OCENA", "0.65,0.5,1.0").split(",")]               # mocna ocena gotowych zdan: LAM, MU, GAM
    CIERPL, WL = int(os.environ.get("UNSAID_WOLNE_CIERPL", "4")), ThreadPoolExecutor(1)
    EOS, V = d.eos(), len(d); POCZ = torch.tensor([d[i].startswith("\u2581") for i in range(V)]).to(D); ZAK = [i for i in range(V) if i == d.pad() or i != EOS and (d[i].startswith("<") or d[i].startswith("madeupword"))]
    tekst = lambda t: sp.decode(d.string(torch.tensor(t).int(), extra_symbols_to_ignore={EOS, d.pad()})).strip() if t else ""

    def lm(pyt, T, pam, maly=False):
        b = [t for t in dict.fromkeys(T) if t and t not in pam]
        if b:
            import urllib.request
            r = json.load(urllib.request.urlopen(urllib.request.Request(LLM + "/lm", json.dumps(dict(question=pyt, texts=b, lang="en", maly=maly)).encode(), {"Content-Type": "application/json"}), timeout=4))
            pam.update(zip(b, r["o"]))
        return [pam[t] if t else (0.0, -9.0) for t in T]

    def razem(E):
        """Skleja kilka zakodowanych filmow tej samej dlugosci w jeden, zeby dekoder liczyl je jednym przebiegiem."""
        if len(E) == 1:
            return E[0]
        o = dict(E[0])
        for k, x in o.items():
            if torch.is_tensor(x):
                o[k] = torch.cat([e[k] for e in E], 1 if k == "encoder_out" else 0)
        return o

    def lpk(R4, n, prev, wsz=False):
        """log P dla n sklejonych filmow: [n, zdania, (kroki,) slownik]."""
        m = len(prev); ix = torch.arange(n).repeat_interleave(m).to(D)
        with torch.autocast("cuda", torch.float16, enabled=D == "cuda" or str(D).startswith("cuda")):
            x = model.decoder(prev.repeat(n, 1), encoder_out=model.encoder.reorder_encoder_out(dict(R4), ix))[0]
        x = torch.log_softmax((x if wsz else x[:, -1]).float(), -1); return x.reshape(n, m, *x.shape[1:])

    def lpr(E, prev, wsz=False):
        """Srednia log P z kilku widokow (film i jego lustro)."""
        return lpk(razem(E), len(E), prev, wsz).mean(0)

    def sumy(E, T):
        g = torch.full((len(T), max(map(len, T)) + 1), d.pad())
        for i, t in enumerate(T):
            g[i, :len(t) + 1] = torch.tensor(t + [EOS])
        g = g.to(D); return (lpr(E, torch.cat([torch.full((len(T), 1), EOS).to(D), g[:, :-1]], 1), True).gather(-1, g[..., None])[..., 0] * (g != d.pad())).sum(1)

    def szukaj(E, E0, pyt, pam, LAM, MU, GAM, K):
        """Wynik zdania = usta - MU*pusty film + LAM*drugi model + GAM*liczba slow."""
        X, A, L, G = [[]], torch.zeros(1).to(D), [0.0], []; R4, n, czolo, stoi = razem(E + E0), len(E), None, 0
        for k in range(28):
            prev = torch.tensor([[EOS] + x for x in X]).to(D); fq = WL.submit(lm, pyt, [tekst(x) for x in X], pam, True) if LAM else None   # drugi model liczy w tym samym czasie
            y = lpk(R4, 2 * n, prev); p = y[:n].mean(0) - MU * y[n:].mean(0); p[:, ZAK] = -1e9; q = fq.result() if fq else [(0.0, 0.0)] * len(X); pel, kon = torch.tensor(q, dtype=torch.float32).to(D).T; sta = torch.tensor(L).to(D)
            s = A[:, None] + p + GAM * POCZ[None]; c = s + LAM * torch.where(POCZ[None], pel[:, None], sta[:, None]); kn = s[:, EOS] + LAM * (pel + kon); c[:, EOS] = -1e9
            if k:
                G += list(zip(kn.tolist(), X))
            v, ix = c.reshape(-1).topk(K); hi, to = (ix // V).tolist(), (ix % V).tolist()
            G = sorted(G, key=lambda a: -a[0]); cz = [x for _, x in G[:5]]; stoi = stoi + 1 if cz == czolo else 0; czolo = cz
            if CIERPL and len(G) >= K and stoi >= CIERPL:      # czolowka od kilku krokow bez zmian
                break
            if len(G) >= K and float(v[0]) < sorted((g for g, _ in G), reverse=True)[K - 1]:
                break
            A = s[ix // V, ix % V]; L = [q[h][0] if POCZ[t] else L[h] for h, t in zip(hi, to)]; X = [X[h] + [t] for h, t in zip(hi, to)]
        o = {}
        for g, x in sorted(G, key=lambda a: -a[0]):
            t = tekst(x)
            if t and t not in o:
                o[t] = x
        return list(o.items())[:K]

    KOR, plik_kor = [], os.environ.get("UNSAID_KORPUS") or R + "/korpus/korpus.npz"
    if os.path.isfile(plik_kor):
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from korpus import Korpus; KOR.append(Korpus(plik_kor)); print("korpus", len(KOR[0].T), flush=True)
        except Exception as e: print("bez korpusu:", type(e).__name__, e, flush=True)

    def wolne(q):
        """{video_path, question, phrases, n}: najlepsze dowolne zdania; phrases (np. z listy albo od drugiego modelu) sa oceniane ta sama miara."""
        t0 = time.time(); l = film(q); pyt = q.get("question") or ""; pam = {}; LAM, MU, GAM, K, LUS = q.get("param") or SZUK; widoki = [l] + ([l[:, :, ::-1].copy()] if LUS else [])
        E = [model.encoder(**wej(x)) for x in widoki]; E0 = [model.encoder(**wej(np.repeat(x[:1], len(x), 0))) for x in widoki]; torch.cuda.synchronize() if torch.cuda.is_available() else None; t1 = time.time()
        F = {norm(z): kod(z)[:-1].tolist() for z in (q.get("phrases") or []) if norm(z)}
        if q.get("szukaj", True):
            F.update({t: x for t, x in szukaj(E, E0, pyt, {}, LAM, MU, GAM, int(K))})
        a, b, c = OCENA
        def ocen(F):
            if not F: return []
            N = list(F); T = [F[t] for t in N]; u, p = sumy(E, T).tolist(), sumy(E0, T).tolist()
            return [[t, round(x - b * y + a * (g + k) + c * len(t.split()), 4), round(x, 3), round(y, 3), round(g + k, 3)] for t, x, y, (g, k) in zip(N, u, p, lm(pyt, N, pam))]
        w = sorted(ocen(F), key=lambda x: -x[1]); kor = q.get("korpus", 0)
        if w and kor and KOR:                          # codzienne zdania podobne do przyblizonego odczytu; usta wybieraja z nich najlepsze
            z = KOR[0].szukaj([(x[0], .97 ** i) for i, x in enumerate(w[:12])], int(kor))
            w = sorted(w + ocen({t: kod(t)[:-1].tolist() for t in map(norm, z) if t and t not in F}), key=lambda x: -x[1])
        w = w[:int(q.get("n") or 40)]
        return dict(zdania=w, ms=dict(film=round(1000 * (t1 - t0)), szukanie=round(1000 * (time.time() - t1))), error=None)   # [zdanie, wynik, usta, pusty film, drugi model]

    def learn(q):
        W.dodaj(q["person"], "en", q["phrase_id"], cechy(model.encoder(**wej(film(q)))).cpu().numpy()); return dict(ok=True, error=None)

    z = np.zeros((50, 96, 96), np.uint8); ocen(model.encoder(**wej(z)), [kod("hello there")] * 4)
    print("PAMIEC GB", round(torch.cuda.max_memory_reserved() / 2**30, 2) if GPU else "cpu", flush=True)
    serwuj(port, ["en"], score, learn, wolne)


if __name__ == "__main__":
    pomocnik() if "--twarz" in sys.argv else main()
