# Serwer Unsaid

Strona rozmawia tylko z jednym adresem: `http://localhost:8080`. Resztę łączy `app.py`.

| Proces | Port | Co robi |
|---|---|---|
| `app.py` | 8080 | strona, `/read`, `/speak`, `/phrases`, `/enroll`, `/confirm`, `/health` |
| `worker_flare.py` | 8101 | usta po angielsku |
| `worker_multi.py` | 8102 | usta po polsku, rosyjsku i chińsku |
| `worker_llm.py` | 8103 | propozycje i tłumaczenie; bez niego reszta nadal działa |
| `voice/unsaid_qwen_v3.py` z naszego repozytorium | 8000 | głos, bez zmian w kodzie |

## Próba na laptopie, bez karty graficznej
```
pip install -r requirements.txt
python falszywe.py      # okno 1: udawane modele i głos
python app.py           # okno 2
```
Stronę wrzuć do `web/` (plik `index.html`) i otwórz `http://localhost:8080`. Kolejne filmy dają po kolei: pewne zdanie, 3 opcje, brak twarzy. Potrzebny jest `ffmpeg`. Testy: `python test_app.py`.

## Na serwerze (Ubuntu 22.04, RTX 4090, 100 GB dysku)
1. `sudo apt install ffmpeg curl`
2. Skopiuj do jednego folderu (`UNSAID_ROOT`):
   - `w/`: `flare_large.pt` 4,8 GB, `multivsr.pth` 3,4 GB, `vtp.pth` 1,1 GB, `cnvsrc25.pth` 1,1 GB, `Qwen3.5-4B/` 8,7 GB. Razem ok. 19 GB,
   - `code/` oraz pliki `infer_*.py` i `vsr_common.py`.
3. Środowiska `envs/{flare,multivsr,llm,voice,app}` utwórz na miejscu, nie kopiuj. `app` to `requirements.txt`, `voice` to `voice/requirements.txt`.
4. Model głosu (Qwen3-TTS 0.6B) pobiera się osobno i nie jest wliczony w 19 GB. Hugging Face może nie działać z Chin, więc sprawdź to wcześniej.
5. Uruchom:
```
export UNSAID_ROOT=/sciezka/unsaid_vsr
export UNSAID_GLOS=demo UNSAID_PROBKA_GLOSU=/sciezka/glos.wav   # nagranie głosu, najlepiej 10-15 s
./start.sh
```
6. Gdy pokaże „WSZYSTKO GOTOWE”, w drugim oknie, z tymi samymi `UNSAID_GLOS` i `UNSAID_PROBKA_GLOSU`, przygotuj audio dla całej listy:
```
$UNSAID_ROOT/envs/app/bin/python app.py prepare --voice demo --lang zh en ru
```
Gotowe audio działa potem także bez serwera głosu.

## Laptop na pokazie
Serwer słucha tylko lokalnie, więc łączymy się tunelem:
```
ssh -N -o ServerAliveInterval=15 -L 8080:127.0.0.1:8080 UZYTKOWNIK@ADRES
```
Potem w Chrome: `http://localhost:8080`. Przeglądarka uznaje `localhost` za bezpieczny i włączy kamerę.

## Telefon
Telefon włączy kamerę tylko na `https` albo `localhost`.
- **Android, najprościej:** kabel do laptopa z działającym tunelem, włączone debugowanie USB, `adb reverse tcp:8080 tcp:8080`, a w telefonie `http://localhost:8080`.
- **iPhone:** potrzebny `https`, np. Caddy na laptopie z własnym certyfikatem, który trzeba zaufać w telefonie. Tego jeszcze nie sprawdziliśmy.
- `app.py` nie ma logowania. Nie wystawiaj go wprost do internetu.

## Ustawienia (zmienne środowiska)
| Zmienna | Domyślnie | Znaczenie |
|---|---|---|
| `UNSAID_PROG` | `0.85` | od tej pewności program mówi sam |
| `UNSAID_WAGA_KONTEKSTU` | `0` | jak mocno pytanie rozmówcy zmienia ocenę listy; 0 = pytanie tylko podpowiada propozycje |
| `UNSAID_N_PROPOZYCJI` | `40` | ile zdań wymyśla drugi model, zanim pokażemy 2 najlepsze |
| `UNSAID_DANE` | `dane/` | listy osób i gotowe audio |

Jeśli `/health` pokazuje `"confidence_is_placeholder": true`, brakuje `pewnosc.json` i pewność jest **niesprawdzona**. Nie pokazuj tak aplikacji.

## Prywatność
Film jest kasowany zaraz po odczycie, także po błędzie. Na dysku zostają listy zdań, audio i cechy ust z `/enroll`, które nie są filmem. Folderów `dane/` i `logi/` nie wrzucaj na GitHuba.
