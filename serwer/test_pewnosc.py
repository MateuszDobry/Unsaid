"""python test_pewnosc.py  (bez danych i bez karty graficznej)"""
import numpy as np
import pewnosc as P

rng = np.random.default_rng(1)
for lang, skala in (("en", 1.0), ("zh", 6.0), ("pl", 6.0), ("ru", 6.0)):
    n = 30
    ntok = rng.integers(3, 12, n)
    slabe = -rng.uniform(0.5, 1.0, n) * skala            # nic nie pasuje do ust
    c0, k0 = P.pewnosc(slabe, ntok, lang)
    mocne = slabe.copy(); mocne[7] = 2.5 * skala         # jedno zdanie pasuje wyraznie
    c1, k1 = P.pewnosc(mocne, ntok, lang)
    remis = mocne.copy(); remis[9] = mocne[7] - 1e-3     # dwa prawie takie same
    c2, _ = P.pewnosc(remis, ntok, lang)
    assert sorted(k1) == list(range(n)) and k1[0] == 7, k1[:3]
    assert 0 <= c0 < c1 <= 1 and c2 < c1, (lang, c0, c2, c1)
    assert P.status(c0) == "unsure" and P.status(c1) == "sure" and P.status(c2) == "unsure", (lang, c0, c2, c1)
    assert P.pewnosc(mocne, ntok, lang, [None] * n) == (c1, k1)           # nic nie nauczone = bez dtw
    czesc = [0.2] * (n - 1) + [None]
    assert P.pewnosc(mocne, ntok, lang, czesc) == (c1, k1)                # czesc nauczona = bez dtw
    print(lang, "slabe %.2f, remis %.2f, mocne %.2f" % (c0, c2, c1))
d = np.full(30, 20.0) + rng.normal(0, .5, 30); d[7] = 8.0
c, k = P.pewnosc(mocne, ntok, "zh", d)
assert k[0] == 7 and 0 <= c <= 1
assert P.pewnosc([], [], "en") == (0.0, []) and P.pewnosc([1.0], [3], "en")[0] == 0.0
assert P.pewnosc([float("nan"), 1, 2], [3, 3, 3], "en")[1][0] == 2
print("OK")
