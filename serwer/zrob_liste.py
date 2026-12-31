"""Sklada zdania_duze.json z lista_en_zh_pl.txt i warianty_en.txt.  python zrob_liste.py
grupa: zdania o tym samym znaczeniu; app.py nie kaze im rywalizowac ze soba."""
import json, os, re
TU = os.path.dirname(os.path.abspath(__file__)) + '/'; cz = lambda f: [l.strip() for l in open(TU + f, encoding='utf8') if l.strip()]
n = lambda t: ' '.join(re.sub(r"[^\w\s']", ' ', t.lower()).split())
B = {z['phrase_id']: z for z in json.load(open(TU + 'zdania.json', encoding='utf8'))}; jest = {n(z['texts']['en']) for z in B.values()}; W = []
def dodaj(pid, texts, grupa=None):
    if n(texts['en']) in jest: raise SystemExit('powtorka: ' + texts['en'])
    jest.add(n(texts['en'])); W.append(dict(phrase_id=pid, texts=texts, **({'grupa': grupa} if grupa else {})))
for i, l in enumerate(cz('lista_en_zh_pl.txt'), 1):
    e, zh, pl = l.split('|'); w = e.split(' / '); g = f'x{i:03d}'
    if not re.search('[\u4e00-\u9fff]', zh): raise SystemExit('brak chinskiego: ' + l)
    for j, t in enumerate(w): dodaj(g + (f'_{j}' if j else ''), dict(en=t, zh=zh, pl=pl) if not j else dict(en=t), g if j else None)
for l in cz('warianty_en.txt'):
    pid, *w = l.split('|'); B[pid]
    for j, t in enumerate(w, 1): dodaj(f'x_{pid}_{j}', dict(en=t), pid)
json.dump(W, open(TU + 'zdania_duze.json', 'w', encoding='utf8', newline='\n'), ensure_ascii=False, indent=0); print('zdan', len(W), 'w tym innych sposobow', sum('grupa' in z for z in W))
