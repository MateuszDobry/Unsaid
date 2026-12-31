"""Test obu workerow przez localhost na filmach z $UNSAID_ROOT/test (uruchamiac w sbatch na GPU).
  python test_workers.py            (startuje workery sam, konczy je na koncu)"""
import glob, json, os, re, shutil, subprocess, sys, tempfile, time, urllib.request
import numpy as np
R = os.environ["UNSAID_ROOT"]; H = os.path.dirname(os.path.abspath(__file__)); FPY, MPY = R + "/envs/flare/bin/python", R + "/envs/multivsr/bin/python"
TMP = tempfile.mkdtemp(dir=H); env = dict(os.environ, UNSAID_DATA=TMP, PYTHONNOUSERSITE="1", PYTHONIOENCODING="utf-8")


def post(port, sc, **q):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{sc}", json.dumps(q).encode(), {"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(r, timeout=600).read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def czekaj(port, p):
    t = time.time()
    while time.time() - t < 600:
        if p.poll() is not None:
            sys.exit(f"worker {port} padl")
        try:
            return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3).read()), round(time.time() - t)
        except OSError:
            time.sleep(1)
    sys.exit(f"worker {port} nie wstal")


n = lambda t: " ".join(re.sub(r"[^\w\s']", " ", t.lower()).split())
src = open(R + "/lista_plru.py", encoding="utf8").read(); LI = {k.lower(): re.search(k + r'="""(.*?)"""', src, re.S).group(1).split("|") for k in ("PL", "RU")}
LI["en"] = list(json.load(open(R + "/out/lista.json"))); M = []
for z in ("real", "tel", "nv"):
    for l in open(f"{R}/test/{z}/manifest.tsv", encoding="utf8"):
        a = l.rstrip("\n").split("\t")
        if len(a) > 2 and a[1] in LI:
            M.append((z, a[0], a[1], n(a[2]) if a[1] == "en" else a[2]))
for k in LI:
    LI[k] = list(dict.fromkeys(LI[k] + sorted({r for _, _, l, r in M if l == k})))
print({k: len(v) for k, v in LI.items()})
PR = [subprocess.Popen([FPY, H + "/worker_flare.py"], env=env), subprocess.Popen([MPY, H + "/worker_multi.py"], env=env)]
try:
    print("START", czekaj(8101, PR[0]), czekaj(8102, PR[1]), flush=True); ZAP = []; PORT = dict(en=8101, pl=8102, ru=8102, zh=8102); Q = {}
    RUNDY = int(os.environ.get("RUNDY", 2))
    for rd in range(RUNDY):                            # druga runda = czas po rozgrzaniu
        for z, f, l, ref in M:
            t = time.time(); o = post(PORT[l], "/score", video_path=f"{R}/test/{z}/{f}", lang=l, phrases=LI[l], phrase_ids=None, person=None, nbest=0); dt = time.time() - t
            if o.get("error"):
                print("BLAD", z, f, o); continue
            if rd == RUNDY - 1:
                ZAP.append(dict(zb=z, plik=f, lang=l, lista=LI[l], y=LI[l].index(ref), **{a: o[a] for a in ("pmi", "raw", "ntok", "frames", "ms")}))
            p, y = np.array(o["pmi"]), LI[l].index(ref); w = Q.setdefault((l, z), []); 
            if rd == RUNDY - 1:
                w.append((int((p > p[y]).sum()), int((np.array(o["raw"]) > o["raw"][y]).sum()), dt, o["ms"]["crop"], o["ms"]["model"], o["frames"]))
                print(l, z, f, w[-1][:2], round(dt, 2), o["ms"], "|", ref, "=>", LI[l][int(p.argmax())], flush=True)
    json.dump(ZAP, open(H + f"/wyniki_{os.environ.get('SLURM_JOB_ID', 'x')}.json", "w"), ensure_ascii=False)
    for k, w in sorted(Q.items()):
        a = np.array(w); print(f"WYNIK {k} n={len(a)} top1 {(a[:, 0] == 0).sum()} top3 {(a[:, 0] < 3).sum()} | bez poprawki top1 {(a[:, 1] == 0).sum()} | czas sr. {a[:, 2].mean():.2f}s max {a[:, 2].max():.2f}s (wycinek {a[:, 3].mean():.0f} ms, model {a[:, 4].mean():.0f} ms, klatek {a[:, 5].mean():.0f})")
    # nauka: kazdy film do wzorcow, potem ten sam film musi pasowac do siebie; dalej 'nv'/'tel' jako inne nagranie tego samego zdania
    for l in ("en", "pl", "ru"):
        R0 = [(f, r) for z, f, k, r in M if z == "real" and k == l]; L0 = [r for _, r in R0]; ids = [f"z{i}" for i in range(len(R0))]
        for i, (f, _) in zip(ids, R0):
            o = post(PORT[l], "/learn", video_path=f"{R}/test/real/{f}", lang=l, phrase_id=i, person="test"); assert o["ok"], o
        ok = 0
        for j, (f, _) in enumerate(R0):
            d = post(PORT[l], "/score", video_path=f"{R}/test/real/{f}", lang=l, phrases=L0, phrase_ids=ids, person="test", nbest=0)["dtw"]; ok += int(np.argmin(d)) == j and d[j] < 1
        inne = [(z, int((np.array(d) < d[L0.index(r)]).sum()) + 1) for z, f, k, r in M if k == l and z != "real" for d in [post(PORT[l], "/score", video_path=f"{R}/test/{z}/{f}", lang=l, phrases=L0, phrase_ids=ids, person="test", nbest=0)["dtw"]]]
        print("DTW", l, "ten sam film", ok, "/", len(R0), "| inne nagranie, miejsce wsrod 10:", inne)
    for l, f in (("en", "real/en_A_bezglosu_00.mp4"), ("pl", "real/pl_A_bezglosu_04.mp4"), ("ru", "real/ru_B_bezglosu_09.mp4"), ("zh", "real/pl_A_bezglosu_04.mp4")):
        t = time.time(); o = post(PORT[l], "/score", video_path=f"{R}/test/{f}", lang=l, phrases=["我想喝水", "谢谢你"] if l == "zh" else [], nbest=5); print("NBEST", l, round(time.time() - t, 2), o["nbest"], o["ms"], o["error"], o["pmi"])
    # webm ze zmienna liczba klatek, film pionowy z obrotem w metadanych, uszkodzony, za krotki, bez twarzy
    ff, z0 = R + "/envs/flare/bin/ffmpeg", f"{R}/test/tel/pl_A_naglos_02.mp4"; ref = [r for z, f, _, r in M if f == "pl_A_naglos_02.mp4"][0]
    K = {"webm_vfr": ["-i", z0, "-an", "-vf", "select='gt(mod(n,7),0)'", "-fps_mode", "vfr", "-c:v", "libvpx", "-b:v", "4M", "-deadline", "realtime", TMP + "/a.webm"],
         "60fps": ["-i", z0, "-an", "-r", "60", "-c:v", "libx264", TMP + "/b.mp4"], "krotki": ["-i", z0, "-an", "-t", "0.2", TMP + "/d.mp4"],
         "bez_twarzy": ["-f", "lavfi", "-i", "testsrc=d=2:s=640x480", TMP + "/e.mp4"], "dlugi": ["-f", "lavfi", "-i", "testsrc=d=20:s=320x240", TMP + "/g.mp4"]}
    for k, a in K.items():
        p = subprocess.run([ff, "-v", "error", "-y"] + a, capture_output=True, text=True)
        if p.returncode:
            print("FFMPEG", k, p.stderr[-200:])
    subprocess.run([ff, "-v", "error", "-y", "-i", z0, "-an", "-vf", "transpose=1", "-c:v", "libx264", TMP + "/c0.mp4"]); subprocess.run([ff, "-v", "error", "-y", "-display_rotation", "90", "-i", TMP + "/c0.mp4", "-c", "copy", TMP + "/c.mp4"])
    open(TMP + "/f.mp4", "wb").write(b"to nie jest film" * 99)
    for nm, f in (("oryginal", z0), ("webm_vfr", TMP + "/a.webm"), ("60fps", TMP + "/b.mp4"), ("obrot", TMP + "/c.mp4"), ("krotki", TMP + "/d.mp4"), ("bez_twarzy", TMP + "/e.mp4"), ("dlugi", TMP + "/g.mp4"), ("zepsuty", TMP + "/f.mp4"), ("brak", TMP + "/nie_ma.mp4")):
        for l in ("pl", "en"):
            o = post(PORT[l], "/score", video_path=f, lang=l, phrases=LI[l], nbest=0); print("FORMAT", nm, l, "blad", o["error"], "klatek", o["frames"], (LI[l][int(np.argmax(o["pmi"]))], "ma byc: " + ref) if o["pmi"] and l == "pl" else "")
    print(subprocess.run("nvidia-smi --query-compute-apps=pid,used_memory --format=csv; ps -o rss,args -C python | cut -c1-120", shell=True, capture_output=True, text=True).stdout); print("EXIT OK")
finally:
    for p in PR:
        p.terminate()
    shutil.rmtree(TMP, ignore_errors=True)
