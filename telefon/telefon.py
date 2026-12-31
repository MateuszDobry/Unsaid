"""Adres https dla telefonu w tej samej sieci (hotspot). Uruchom: python telefon.py ADRES_LAPTOPA
Przekazuje polaczenia do http://127.0.0.1:8080 (tunel do serwera). Certyfikat wlasny, wiec telefon raz pokaze ostrzezenie."""
import asyncio, os, ssl, subprocess, sys
IP, PORT = sys.argv[1], 8443; TU = os.path.dirname(os.path.abspath(__file__)); K, C = os.path.join(TU, 'klucz.pem'), os.path.join(TU, f'cert-{IP}.pem')
if not os.path.isfile(C):
    subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '30', '-keyout', K, '-out', C, '-subj', '/CN=Unsaid', '-addext', f'subjectAltName=IP:{IP}', '-addext', 'extendedKeyUsage=serverAuth'], check=True, env=dict(os.environ, MSYS_NO_PATHCONV='1'), stderr=subprocess.DEVNULL)

async def przelej(r, w):
    try:
        while b := await r.read(65536):
            w.write(b); await w.drain()
    except (OSError, ssl.SSLError, asyncio.IncompleteReadError): pass
    finally:
        try: w.close()
        except Exception: pass

async def gosc(r, w):
    try: r2, w2 = await asyncio.open_connection('127.0.0.1', 8080)
    except OSError: return w.close()
    await asyncio.gather(przelej(r, w2), przelej(r2, w))

async def main():
    s = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); s.load_cert_chain(C, K)
    async with await asyncio.start_server(gosc, IP, PORT, ssl=s) as q:       # tylko ten jeden adres, nie cala siec
        print(f'GOTOWE https://{IP}:{PORT}/', flush=True); await q.serve_forever()
asyncio.run(main())
