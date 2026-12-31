"""python test_app.py : sprawdza app.py na udawanych modelach i udawanym glosie. Potrzebuje ffmpeg."""
import os, subprocess, sys, tempfile, time
from pathlib import Path

sys.stdout.reconfigure(encoding='utf8')
D = Path(tempfile.mkdtemp(prefix='unsaid_test_'))
import falszywe as F
usta, multi, lm, gl = F.start(F.Usta), F.start(F.Usta), F.start(F.Llm), F.start(F.Glos)
adr = lambda s: f'http://127.0.0.1:{s.server_address[1]}'
(D / 'probka.wav').write_bytes(b'udawana probka')
os.environ.update(UNSAID_DANE=str(D / 'dane'), UNSAID_TMP=str(D / 'tmp'), UNSAID_WEB=str(D / 'web'), UNSAID_FLARE_URL=adr(usta), UNSAID_MULTI_URL=adr(multi),
                  UNSAID_LLM_URL=adr(lm), UNSAID_GLOS_URL=adr(gl), UNSAID_PROBKA_GLOSU=str(D / 'probka.wav'), UNSAID_GLOS='demo')
import app as A
from fastapi.testclient import TestClient
from urllib.parse import unquote

(A.WEB / 'index.html').write_text('<h1>Unsaid</h1>')
S, NIEMA = F.S, 'http://127.0.0.1:9'


def nagraj(s, ext='webm', fps=30):
    """Jak MediaRecorder: webm strumieniowo, bez wpisanej dlugosci."""
    k = ['-c:v', 'libvpx', '-f', 'webm'] if ext == 'webm' else ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', 'frag_keyframe+empty_moov', '-f', 'mp4']
    return subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'testsrc=s=320x240:r={fps}:d={s}', *k, '-'], capture_output=True, check=True).stdout


F3, KR, DL, MP4 = nagraj(3), nagraj(.4), nagraj(12), nagraj(2, 'mp4')
c = TestClient(A.app)
c.__enter__()
CZYSTO = lambda: not list(A.TMP.iterdir())


def czytaj(film=F3, tryb=None, person='anna', lang='en', **k):
    S['tryb'] = tryb
    r = c.post('/read', files={'video': ('v.webm', film)}, data=dict(person=person, lang=lang, **k))
    assert CZYSTO(), 'film zostal na dysku'
    return r.json()


def t_pewne():
    r = czytaj(tryb='sure')
    assert set(r) == {'request_id', 'status', 'phrase_id', 'text', 'lang', 'confidence', 'options', 'ms'}, r
    assert r['status'] == 'sure' and r['phrase_id'] == 'family' and r['text'] == 'Please call my family' and r['options'] == [] and r['confidence'] >= .85, r
    assert S['widziane'][-1][2], 'model nie dostal pliku'


def t_cztery_jezyki():
    for l in ('en', 'zh', 'pl', 'ru'):
        r = czytaj(tryb='sure', lang=l)
        assert r['status'] == 'sure' and r['text'] == A.znajdz('family')['texts'][l], r


def t_mp4():
    assert czytaj(MP4, 'sure')['status'] == 'sure'


def t_niepewne_z_drugim_modelem():
    r = czytaj(tryb='unsure', last_question='Do you need anything?')
    assert r['status'] == 'unsure' and r['text'] is None and r['phrase_id'] is None and len(r['options']) == 3, r
    assert r['options'][0]['phrase_id'] and len({o['text'].lower() for o in r['options']}) == 3
    assert any(o['phrase_id'] is None for o in r['options']), r


def t_niepewne_bez_drugiego_modelu():
    s, A.LLM = A.LLM, NIEMA
    try:
        r = czytaj(tryb='unsure', last_question='Hello?')
    finally:
        A.LLM = s
    assert r['status'] == 'unsure' and len(r['options']) == 3 and r['options'][2] == {'phrase_id': None, 'text': 'I need my glasses'}, r


def t_no_face():
    r = czytaj(tryb='no_face')
    assert set(r) == {'request_id', 'status', 'code', 'message'} and r['status'] == 'error' and r['code'] == 'no_face', r


def t_model_ust_nie_dziala():
    s, A.WORKER['en'] = A.WORKER['en'], NIEMA
    try:
        r = czytaj()
    finally:
        A.WORKER['en'] = s
    assert r['code'] == 'server', r


def t_model_ust_za_wolny():
    A.CZAS, S['opoznienie'] = 1.0, 3
    try:
        t = time.time()
        r = czytaj(tryb='sure')
        assert r['code'] == 'server' and time.time() - t < 2.5, r
    finally:
        A.CZAS, S['opoznienie'] = 9.0, 0


def t_zle_filmy():
    n = len(S['widziane'])
    assert czytaj(KR)['code'] == 'too_short'
    assert czytaj(DL)['code'] == 'too_long'
    assert czytaj(b'to nie jest film' * 200)['code'] == 'bad_video'
    assert czytaj(b'')['code'] == 'bad_video'
    assert czytaj(b'0' * 32_000_000)['code'] == 'bad_video'
    s, A.MAX_MB = A.MAX_MB, .05                       # limit takze przy zapisie, gdy naglowek klamie
    try:
        assert 'bigger' in czytaj(b'0' * 100_000)['message']
    finally:
        A.MAX_MB = s
    assert len(S['widziane']) == n, 'zly film trafil do modelu'


def t_zle_nazwy():
    n = {p for p in D.rglob('*')}
    for z in ('../x', 'a/b', '..', 'C:x', '', 'x' * 60, 'a\nb'):
        assert czytaj(person=z)['code'] == 'bad_request', z
        assert c.get('/phrases', params={'person': z}).status_code == 400, z
        if z:
            r = c.post('/speak', json=dict(text='Hi', text_lang='en', speak_lang='en', voice=z))
            assert r.status_code == 500 and r.json()['code'] == 'bad_voice', z
    assert c.post('/enroll', files={'video': F3}, data=dict(person='anna', lang='en', phrase_id='../water')).json()['code'] == 'bad_request'
    assert czytaj(lang='de')['code'] == 'bad_request'
    assert c.post('/read', data={'person': 'anna'}).json()['status'] == 'error'
    assert {p for p in D.rglob('*')} == n


A.DUZA = False      # pozostale testy licza na 30 zdan


def t_potwierdzenie():
    r = czytaj(tryb='unsure')
    nowe = next(o for o in r['options'] if o['phrase_id'] is None)
    assert c.post('/confirm', json=dict(request_id=r['request_id'], text='Give me money')).status_code == 400
    assert c.post('/confirm', json=dict(request_id='zzz', text='x')).status_code == 400
    q = c.post('/confirm', json=dict(request_id=r['request_id'], text=nowe['text'])).json()
    assert q['added'] and q['phrase_id'].startswith('own_'), q
    assert not c.post('/confirm', json=dict(request_id=r['request_id'], text=nowe['text'])).json()['added']
    z = [x for x in c.get('/phrases', params={'person': 'anna'}).json() if x['phrase_id'] == q['phrase_id']][0]
    assert z['texts']['en'] == nowe['text'] and set(z['texts']) == set(A.JEZYKI), z
    assert len(c.get('/phrases', params={'person': 'ola'}).json()) == 30
    assert not c.post('/confirm', json=dict(request_id=r['request_id'], text=r['options'][0]['text'])).json()['added']


def t_nauka():
    r = c.post('/enroll', files={'video': F3}, data=dict(person='anna', lang='zh', phrase_id='water')).json()
    assert r['status'] == 'ok' and r['text'] == '我想喝水' and S['widziane'][-1][0] == '/learn' and CZYSTO(), r


def mow(**k):
    return c.post('/speak', json=dict(dict(phrase_id='water', text='I need some water', text_lang='en', speak_lang='zh', voice='demo'), **k))


def t_glos_i_pamiec():
    n = S['syntezy']
    r = mow()
    assert r.status_code == 200 and r.content[:4] == b'RIFF' and r.headers['content-type'] == 'audio/wav' and unquote(r.headers['x-text']) == '我想喝水', r.text[:200]
    r = mow()
    assert r.headers['x-cache'] == 'hit' and S['syntezy'] == n + 1
    r = mow(phrase_id=None, text='Where are my glasses')
    assert unquote(r.headers['x-text']) == '[zh] Where are my glasses', r.headers


def t_glos_po_restarcie():
    S['probka'] = False
    assert mow(phrase_id='hungry').status_code == 200 and S['probka']


def t_glos_po_polsku():
    r = mow(speak_lang='pl')
    assert r.status_code == 500 and r.json()['code'] == 'unsupported_language' and r.json()['text'] == 'Chce mi się pić', r.text


def t_glos_nie_dziala():
    s, A.GLOS = A.GLOS, NIEMA
    try:
        r = mow(phrase_id='doctor')
        assert r.status_code == 500 and r.json()['code'] == 'voice_down' and r.json()['text'] == '请叫医生过来', r.text
        assert mow().status_code == 200, 'gotowe audio powinno dzialac bez serwera glosu'
    finally:
        A.GLOS = s


def t_przygotuj():
    import argparse
    a = argparse.Namespace(voice='demo', lang=['zh', 'en', 'ru'], person='nowa')
    assert A.przygotuj(a) == 0
    n = S['syntezy']
    assert A.przygotuj(a) == 0 and S['syntezy'] == n
    assert all(mow(phrase_id=z['phrase_id'], speak_lang=l).headers['x-cache'] == 'hit' for z in A.lista('nowa') for l in ('zh', 'en', 'ru'))


def t_duza_lista():
    A.DUZA = True
    try:
        z = A.lista('ktos')
        t = [A.norm(x['texts']['en']) for x in z]
        assert len(z) > 150 and len(set(t)) == len(t) and len({x['phrase_id'] for x in z}) == len(z)
        assert all({'en', 'zh', 'pl'} <= set(A.znajdz(x['phrase_id'])['texts']) for x in z)
        w = next(x for x in z if x.get('grupa') == 'water')
        r = mow(phrase_id=w['phrase_id'], text=w['texts']['en'], speak_lang='zh')
        assert unquote(r.headers['x-text']) == '我想喝水', r.headers
        r = czytaj(tryb='sure')
        assert r['status'] == 'sure' and r['phrase_id'] == 'family', r        # udawany model zawsze wskazuje trzecie zdanie
        assert all(set(x) == {'phrase_id', 'texts'} for x in c.get('/phrases', params={'person': 'ktos'}).json())
        r = mow(phrase_id='x001', text='', speak_lang='zh')
        assert r.status_code == 200 and unquote(r.headers['x-text']) == next(x for x in z if x['phrase_id'] == 'x001')['texts']['zh']
    finally:
        A.DUZA = False


def t_dziesiec_razy():
    t = time.time()
    for i in range(10):
        r = czytaj(tryb='sure')
        assert r['status'] == 'sure' and mow(phrase_id=r['phrase_id'], text=r['text']).status_code == 200
    print(f'    10 razy odczyt i glos: {(time.time() - t) / 10:.2f} s na raz (udawane modele)')


def t_zdrowie_i_strona():
    h = c.get('/health').json()
    assert h['ok'] and all(h['services'].values()) and h['threshold'] == {'en': .85, 'pl': .85, 'ru': .85, 'zh': .70}, h
    assert 'Unsaid' in c.get('/').text


zle = 0
for n, f in [(k, v) for k, v in list(globals().items()) if k.startswith('t_')]:
    try:
        f()
        print('OK  ', n[2:])
    except Exception as e:
        zle += 1
        print('BLAD', n[2:], type(e).__name__, str(e)[:400])
c.__exit__(None, None, None)
print('zastepcza pewnosc:', A.ZASTEPCZA, '| bledow:', zle)
sys.exit(zle > 0)
