"""Szuka w duzym zbiorze codziennych zdan (Tatoeba, CC BY 2.0 FR) zdan podobnych do przyblizonego odczytu z ust.
python korpus.py buduj eng.tsv.bz2 korpus.npz   |   Korpus(plik).szukaj([(tekst, waga), ...], n) -> zdania"""
import bz2, collections, re, sys, time
import numpy as np, scipy.sparse as sp
D = 1 << 18
IM = set('tom mary john alice bob jane ken mike jim bill tatoeba esperanto sami layla ziri yanni fadil boston algeria algiers berber kabyle mennad skura rima marie jack jackson australia taro emily nancy susan betty linda dan muslim quran'.split())
n = lambda t: ' '.join(re.sub(r"[^\w\s']", ' ', t.replace('’', "'").lower()).split())
# litery, ktore na ustach wygladaja tak samo (p/b/m, f/v, t/d/n, k/g ...)
USTA = str.maketrans({'b': 'p', 'm': 'p', 'v': 'f', 'd': 't', 'n': 't', 'g': 'k', 'c': 'k', 'q': 'k', 'z': 's', 'x': 's', 'y': 'i'})
def h(s):
    x = 2166136261
    for c in s.encode(): x = (x ^ c) * 16777619 & 0xffffffff
    return x % D
_pam = {}
def cechy(t):
    w = t.split(); o = ['w' + a for a in w] + ['b' + a + ' ' + b for a, b in zip(w, w[1:])]
    for zn, u in (('c', t), ('v', t.translate(USTA))):
        u = f' {u} '; o += [zn + u[i:i + k] for k in (3, 4) for i in range(len(u) - k + 1)]
    for a in o:
        if a not in _pam: _pam[a] = h(a)
    return [_pam[a] for a in o]
def macierz(T):
    p, k = [0], []
    for t in T: k += set(cechy(t)); p.append(len(k))
    return sp.csr_matrix((np.ones(len(k), np.float32), np.array(k, np.int32), np.array(p, np.int64)), (len(T), D))
def buduj(we, wy, ile=250000):
    c = collections.Counter(); T = []
    for l in bz2.open(we, 'rt', encoding='utf8'):
        s = l.rstrip('\n').split('\t')[-1]
        if re.search(r'[\d"()/:;]', s) or len(s) > 70: continue
        t = n(s); w = t.split()
        if 2 <= len(w) <= 11 and t.isascii() and not IM & {a.replace("'s", '') for a in w}: T.append(t)
    T = list(dict.fromkeys(T)); 
    for t in T: c.update(t.split())
    V = {w for w, _ in c.most_common(6000)}; T = [t for t in T if all(w in V for w in t.split())]
    # najpierw zdania z czestych slow i krotsze: to one padaja w zwyklej rozmowie
    r = {w: i for i, (w, _) in enumerate(c.most_common(6000))}; T.sort(key=lambda t: (max(r[w] for w in t.split()) + 60 * len(t.split()))); T = T[:ile]
    M = macierz(T); idf = np.log((1 + len(T)) / (1 + np.asarray((M > 0).sum(0)).ravel())).astype(np.float32); M = M.multiply(idf).tocsr().astype(np.float32)
    nr = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); M = sp.diags(1 / np.maximum(nr, 1e-6)).dot(M).tocsc().astype(np.float32)
    np.savez(wy, d=M.data, i=M.indices, p=M.indptr, s=M.shape, idf=idf, t=np.array('\n'.join(T))); print('zdan', len(T))
class Korpus:
    def __init__(s, plik):
        z = np.load(plik); s.M = sp.csc_matrix((z['d'], z['i'], z['p']), tuple(z['s'])); s.idf = z['idf']; s.T = str(z['t']).split('\n')
    def szukaj(s, zap, ile=300):
        q = np.zeros(D, np.float32); naj = np.zeros(len(s.T), np.float32)
        for t, w in zap:
            k = np.unique(cechy(n(t)))
            if not len(k): continue
            v = s.idf[k]; v = v / max(np.linalg.norm(v), 1e-6); naj = np.maximum(naj, w * np.asarray(s.M[:, k].dot(v)).ravel())
        i = np.argpartition(-naj, ile)[:ile]; return [s.T[j] for j in i[np.argsort(-naj[i])]]
if __name__ == '__main__' and sys.argv[1] == 'buduj': buduj(*sys.argv[2:4])
