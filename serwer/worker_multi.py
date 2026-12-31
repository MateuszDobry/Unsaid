"""Czytanie z ust po polsku i rosyjsku (MultiVSR) oraz chinsku (CNVSRC 2025). Port 8102. Srodowisko: multivsr.
  UNSAID_ROOT=... python worker_multi.py [port]
Twarz znajduje MediaPipe w pomocniku ze srodowiska flare (zmienna FLARE_PY), bo w multivsr nie ma mediapipe."""
import io, json, os, struct, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from worker_flare import R, Blad, Wzorce, czytaj, serwuj, usta
import numpy as np, cv2, torch, torch.nn.functional as F
from scipy.ndimage import median_filter
from torch.amp import autocast

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8102
sys.argv = sys.argv[:1]                          # repozytoria czytaja argv przy imporcie
torch.set_grad_enabled(False)
D = os.environ.get("UNSAID_DEV", "cuda"); GPU = D.startswith("cuda")
auto = lambda: autocast("cuda", enabled=GPU)     # na CPU (tylko do testow) pelna dokladnosc
FLARE_PY = os.environ.get("FLARE_PY") or R + "/envs/flare/bin/python"


class Twarz:
    """Proces pomocnika; po awarii uruchamia sie ponownie."""
    p = None

    def start(s):
        env = dict(os.environ, UNSAID_ROOT=R, PYTHONNOUSERSITE="1", TF_CPP_MIN_LOG_LEVEL="2", GLOG_minloglevel="2")
        s.p = subprocess.Popen([FLARE_PY, HERE + "/worker_flare.py", "--twarz"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)

    def wyslij(s, f):
        if s.p is None or s.p.poll() is not None:
            s.start()
        s.p.stdin.write((json.dumps(f) + "\n").encode()); s.p.stdin.flush()

    def odbierz(s):
        n = s.p.stdout.read(4)
        if len(n) < 4:
            s.p = None; raise RuntimeError("pomocnik twarzy padl")
        b = s.p.stdout.read(struct.unpack("<I", n)[0])
        if b[:1] == b"E":
            raise Blad(b[1:].decode())
        return np.load(io.BytesIO(b[1:]))


# ---------- MultiVSR (pl, ru) ----------
sys.path[:0] = [R + "/code/multivsr"]
from models import build_model, build_visual_encoder
from dataloader import tokenizer, subsequent_mask
from search import beam_search
MV = build_model()
MV.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in torch.load(R + "/w/multivsr.pth", map_location="cpu", weights_only=True)["state_dict"].items()})
VE = build_visual_encoder()
VE.load_state_dict({k.replace("module.face_encoder.", ""): x for k, x in torch.load(R + "/w/vtp.pth", map_location="cpu", weights_only=True)["state_dict"].items() if "face_encoder" in k})
MV.to(D).eval(); VE.to(D).eval()
SOT, EOT = 50258, tokenizer.eot
LANG = {c: tokenizer.encode(f"<|{c}|>")[0] for c in ("pl", "ru")}
# ramka S3FD odtworzona z punktow MediaPipe (dopasowana na naszych filmach): srodek i polowa boku jako ulamki obrysu twarzy
RAMKA = json.loads(os.environ.get("UNSAID_RAMKA") or '{"x": 0.492, "y": 0.448, "s": 0.557}')


def twarz_mv(v, P):
    x0, y0, x1, y1 = P[..., 0].min(1), P[..., 1].min(1), P[..., 0].max(1), P[..., 1].max(1); H = y1 - y0
    s, x, y = (median_filter(a, 13, mode="nearest") for a in (RAMKA["s"] * H, x0 + RAMKA["x"] * (x1 - x0), y0 + RAMKA["y"] * H)); o = []
    for f, b, cx, cy in zip(v, s, x, y):         # wymiary z run_pipeline.py autorow, potem srodkowe 96 z 160
        p = int(b * 1.8) + 2; f = cv2.copyMakeBorder(f, p, p, p, p, cv2.BORDER_CONSTANT, value=(110, 110, 110)); cx, cy = cx + p, cy + p
        g = f[int(cy - b):int(cy + b * 1.8), int(cx - b * 1.4):int(cx + b * 1.4)]
        o.append(cv2.resize(cv2.resize(g, (224, 224)), (160, 160), interpolation=cv2.INTER_AREA)[32:128, 32:128])
    return torch.from_numpy(np.stack(o)).to(D).float().div(255).permute(3, 0, 1, 2)[None]


def enk_mv(X):
    f = VE(X); return MV.encode(f, torch.ones(1, 1, f.shape[1]).long().to(D))


def ocen_mv(E, M, T, lang):
    """Suma po tokenach tekstu i tokenie konca, tak jak w plru_zapis.py, ktory dal wyniki wzorcowe."""
    o = []
    for a in range(0, len(T), 64):
        g = [[SOT, LANG[lang]] + t + [EOT] for t in T[a:a + 64]]; L = max(map(len, g)); n = len(g)
        x = torch.tensor([t + [EOT] * (L - len(t)) for t in g], device=D); m = torch.tensor([[1 <= j < len(t) - 1 for j in range(L - 1)] for t in g], device=D)
        with auto():
            lp = MV.decode(E.expand(n, -1, -1), M.expand(n, *M.shape[1:]), x[:, :-1], subsequent_mask(L - 1).to(D).long())
        lp = torch.log_softmax(lp.float().reshape(n, L - 1, -1), -1).gather(-1, x[:, 1:, None])[..., 0]
        o.append((lp * m).sum(1))
    return torch.cat(o).cpu().numpy()


# ---------- CNVSRC (zh) ----------
CN = R + "/code/CNVSRC2025/VSR"; sys.path.insert(0, CN)
for _n, _t in (("int", int), ("float", float), ("bool", bool)):
    if _n not in np.__dict__:
        setattr(np, _n, _t)
from omegaconf import OmegaConf
from datamodule.transforms import TextTransform
from espnet.nets.batch_beam_search import BatchBeamSearch
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from espnet.nets.scorers.length_bonus import LengthBonus
TOK = TextTransform().token_list; IX = {t: i for i, t in enumerate(TOK)}
ZH = E2E(len(TOK), OmegaConf.load(CN + "/conf/test_cnvsrc-single.yaml").model.visual_backbone)
_sd = torch.load(R + "/w/cnvsrc25.pth", map_location="cpu", weights_only=True)
ZH.load_state_dict({k[6:]: v for k, v in _sd["state_dict"].items() if k.startswith("model.")} if "state_dict" in _sd else _sd); ZH.to(D).eval(); del _sd
ZE = ZH.odim - 1
_sc = ZH.scorers(); _sc["lm"] = None; _sc["length_bonus"] = LengthBonus(len(TOK))
BS = BatchBeamSearch(beam_size=20, vocab_size=len(TOK), scorers=_sc, sos=ZE, eos=ZE, weights={"decoder": .7, "ctc": .3, "lm": 0., "length_bonus": 0},
                     token_list=TOK, pre_beam_score_key="decoder").to(D).eval()


def enk_zh(l):
    g = torch.from_numpy(np.ascontiguousarray(l[:, 4:92, 4:92])).to(D).float() / 255; return ZH.encoder(((g - .421) / .165)[None, :, None], None)[0]


def ocen_zh(E, T):
    o = []; lp = ZH.ctc.log_softmax(E)[0]
    for a in range(0, len(T), 256):
        g = T[a:a + 256]; n = len(g); L = max(map(len, g)) + 1; tin = torch.full((n, L), ZE, device=D); tout = torch.full((n, L), -1, device=D)
        for i, t in enumerate(g):
            q = torch.tensor(t, device=D); tin[i, 1:len(t) + 1] = q; tout[i, :len(t)] = q; tout[i, len(t)] = ZE
        c = -F.ctc_loss(lp[:, None].expand(-1, n, -1), tout.clamp(min=0), torch.full((n,), len(lp), device=D), torch.tensor([len(t) for t in g], device=D), blank=0, reduction="none")
        m = torch.ones(L, L, dtype=torch.bool, device=D).tril()[None].expand(n, -1, -1)
        q = torch.log_softmax(ZH.decoder(tin, m, E.expand(n, -1, -1), None)[0], -1).gather(2, tout.clamp(min=0)[..., None])[..., 0]
        o.append(.3 * c.clamp(min=-1e4) + .7 * (q * (tout >= 0)).sum(1))
    return torch.cat(o).cpu().numpy()


def znaki(t):
    return [IX.get(c, 1) for c in t if c.isalnum()]


# ---------- wspolne ----------
TW, W, PUSTE, ENKP = Twarz(), Wzorce(), {}, {}


def pusty(lang, T, kl):
    """Ocena zdan dla filmu bez ust, zapamietana dla zdania i dlugosci (zh zawsze 50 klatek, pl/ru dlugosc filmu), jak w kalibracji."""
    n = 50 if lang == "zh" else int(kl); k = ("zh" if lang == "zh" else "mv", n)
    if k not in ENKP:
        if lang == "zh":
            ENKP[k] = ZH.encoder(torch.zeros(1, n, 1, 88, 88, device=D), None)[0]
        else:
            with auto():
                ENKP[k] = enk_mv(torch.zeros(1, 3, n, 96, 96, device=D))
    c = PUSTE.setdefault((lang, n), {}); br = [t for t in dict.fromkeys(map(tuple, T)) if t not in c]
    if br:
        c.update(zip(br, ocen_zh(ENKP[k], list(map(list, br))) if lang == "zh" else ocen_mv(*ENKP[k], list(map(list, br)), lang)))
    return np.array([c[tuple(t)] for t in T])


def film(q):
    f = q["video_path"]
    if not os.path.isfile(f):
        raise Blad("bad_video")
    TW.wyslij(f)
    try:
        v = czytaj(f)
    except Blad:
        try:
            TW.odbierz()                         # odpowiedz pomocnika trzeba zawsze odebrac
        except Blad:
            pass
        raise
    P = TW.odbierz()
    return usta(v, P, CN + "/preparation", 1) if q["lang"] == "zh" else twarz_mv(v, P)


def enkoder(x, lang):
    if lang == "zh":
        E = enk_zh(x); return E, None, E[0].float()
    with auto():
        E, M = enk_mv(x)
    return E, M, E[0].float()


def score(q):
    t0 = time.time(); lang = q["lang"]; x = film(q); t1 = time.time(); E, M, C = enkoder(x, lang); n = len(x) if lang == "zh" else x.shape[2]
    Z = q.get("phrases") or []; T = [znaki(z) for z in Z] if lang == "zh" else [list(tokenizer.encode(z.strip())) for z in Z]; raw = pmi = np.zeros(0)
    if Z:
        raw = ocen_zh(E, T) if lang == "zh" else ocen_mv(E, M, T, lang); pmi = raw - pusty(lang, T, n)
    nb, k = [], int(q.get("nbest") or 0)
    if k and lang == "zh":
        for h in BS(E[0]):
            t = "".join(TOK[int(i)] for i in h.yseq[1:]).replace("<eos>", "").strip()
            if t and t not in [a for a, _ in nb]:
                nb.append([t, round(float(h.score), 4)])
    elif k:
        with auto():
            o, s = beam_search(model=MV, bos_index=[SOT, LANG[lang]], eos_index=EOT, max_output_length=60, pad_index=0, encoder_output=E, src_mask=M, size=10, n_best=10)
        for a, b in zip(o[0], s[0]):
            t = tokenizer.decode([i for i in a.tolist() if i < EOT]).strip()
            if t and t not in [a for a, _ in nb]:
                nb.append([t, round(float(b), 4)])
    d = W.koszty(q.get("person"), lang, q.get("phrase_ids") or [None] * len(Z), C)
    return dict(pmi=[round(float(a), 4) for a in pmi], raw=[round(float(a), 4) for a in raw], ntok=[len(t) + (lang != "zh") for t in T], dtw=[None if a is None else round(a, 5) for a in d],
                nbest=nb[:k], frames=int(n), ms=dict(crop=round(1000 * (t1 - t0)), model=round(1000 * (time.time() - t1))), error=None)


def learn(q):
    W.dodaj(q["person"], q["lang"], q["phrase_id"], enkoder(film(q), q["lang"])[2].cpu().numpy()); return dict(ok=True, error=None)


if __name__ == "__main__":
    TW.start()
    for l, t in (("pl", "dzień dobry"), ("zh", "你好")):  # rozgrzewka
        x = np.zeros((50, 96, 96), np.uint8) if l == "zh" else torch.zeros(1, 3, 50, 96, 96, device=D); enkoder(x, l); pusty(l, [znaki(t) if l == "zh" else list(tokenizer.encode(t))], 50)
    print("PAMIEC GB", round(torch.cuda.max_memory_reserved() / 2**30, 2) if GPU else "cpu", flush=True)
    serwuj(PORT, ["pl", "ru", "zh"], score, learn)
