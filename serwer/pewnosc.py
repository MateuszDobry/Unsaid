"""Pewnosc wyboru zdania z listy. Sam numpy.

pewnosc(pmi, ntok, lang, dtw=None) -> (pewnosc pierwszego zdania 0..1, kolejnosc indeksow od najlepszego)
status(conf) -> 'sure' albo 'unsure'

pmi: wynik zdania minus wynik dla pustego filmu; en = srednia na token, zh/pl/ru = suma.
ntok: liczba tokenow kazdego zdania. dtw: odleglosci do nauczonych nagran (None albo NaN = nie nauczone).
Stale w pewnosc.json pochodza z testu na publicznych bazach (patrz pole "opis").
"""
import json
import os

import numpy as np

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pewnosc.json"), encoding="utf-8") as _f:
    STALE = json.load(_f)


def _z(x):
    return (x - x.mean()) / max(float(x.std()), 1e-6)


def laczny_wynik(pmi, dtw=None):
    """Ranking: samo pmi albo suma znormalizowanych pmi i -dtw (tylko gdy cala lista jest nauczona)."""
    pmi = np.nan_to_num(np.asarray(pmi, float), nan=-1e6, neginf=-1e6)
    if dtw is None:
        return pmi, False
    d = np.array([np.nan if x is None else x for x in dtw], float)
    if len(d) < 3 or not np.isfinite(d).all():
        return pmi, False
    return _z(pmi) + _z(-d), True


def cechy(pmi, ntok, dtw=None):
    """Cechy dla kalibracji: przewaga nad drugim, przewaga nad srednia, poziom pierwszego, wielkosc listy."""
    w, polaczone = laczny_wynik(pmi, dtw)
    pmi = np.asarray(pmi, float)
    kol = np.argsort(-w, kind="stable")
    a, n = kol[0], len(w)
    s = np.sort(w)[::-1]
    f = [min(s[0] - s[1], 50.0), pmi[a], pmi[a] / max(float(ntok[a]), 1.0), np.log(n)]
    if polaczone:
        d = np.array(dtw, float)
        f += [np.sort(d)[1] - d[a], d[a]]
    return np.array(f, float), kol, polaczone


def pewnosc(pmi, ntok, lang, dtw=None):
    if len(pmi) == 0:
        return 0.0, []
    if len(pmi) == 1:                     # nie ma z czym porownac, wiec nigdy nie mowimy sami
        return 0.0, [0]
    if STALE["jezyk"][lang] + "+dtw" not in STALE["kalibracja"]:    # en: bez nauki, bo nie ma kalibracji
        dtw = None
    f, kol, polaczone = cechy(pmi, ntok, dtw)
    k = STALE["kalibracja"][STALE["jezyk"][lang] + ("+dtw" if polaczone else "")]
    x = (f - np.array(k["srednia"])) / np.array(k["odchylenie"])
    x = np.clip(x, -4, 4)
    logit = float(k["b"] + np.dot(k["w"], x))
    p = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
    remis = 1 / (1 + np.exp(-np.clip(k["T"] * f[0], 0, 30)))   # dwa prawie rowne zdania: najwyzej ok. 0.5
    return float(min(p, remis)), [int(i) for i in kol]


def status(conf, prog=None):
    return "sure" if conf >= (STALE["prog"] if prog is None else prog) else "unsure"
