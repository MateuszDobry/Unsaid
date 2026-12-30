# Unsaid: przepływ użytkownika

Postać: osoba przed usunięciem krtani, mówi po polsku, leczy się w Chinach. Postać złożona z kilku przypadków, nie jedna prawdziwa osoba.

## A. Przed operacją (raz)
1. Wybiera język ust (polski) i język głosu (chiński, polski lub inny).
2. Aplikacja pyta: „Co chcesz móc powiedzieć?” i pokazuje gotowe propozycje: ból, prośby, rodzina.
3. Osoba dodaje własne zdania, np. do wnuczki.
4. Każde zdanie mówi raz na głos i dwa razy bezgłośnie, patrząc w kamerę.
5. Jedno nagranie daje trzy rzeczy: **ruch ust, znaczenie i próbkę głosu**.
6. Wybiera znak „tak”, który będzie dla niej wygodny: długie mrugnięcie, dotyk lub kiwnięcie.

## B. Bez przygotowania (operacja już była)
1. Wybiera języki.
2. Nagrywa zdania tylko bezgłośnie, po 2-3 razy.
3. Głos jest standardowy albo odtworzony ze starych nagrań, jeśli osoba się na to zgadza.

## C. Pierwszy raz po operacji
1. Krótka poprawka: 5 zdań bezgłośnie, bo usta mogą ruszać się inaczej.
2. Urządzenie stoi na uchwycie, ręce są wolne.

## D. Codzienna rozmowa
1. Osoba daje znak startu (długie mrugnięcie lub dotyk).
2. Porusza ustami.
3. Aplikacja rozpoznaje zdanie:
   - **pewna:** pokazuje jedno zdanie, osoba potwierdza znakiem „tak”
   - **niepewna:** pokazuje trzy zdania i „żadne z tych”
4. Urządzenie mówi zdanie w wybranym języku, docelowo głosem tej osoby.
5. Druga osoba odpowiada, a aplikacja pokazuje tłumaczenie na ekranie.
6. Jeśli zdania nie ma na liście, osoba wpisuje je raz i dodaje na przyszłość.

## E. Gdy się nie uda
- „Żadne z tych” → powtórz → karty tak/nie i pisanie.
- Brak oddechu lub zagrożenie → **dzwonek**, nie aplikacja.

## Urządzenia
| Urządzenie | Rola |
|---|---|
| Laptop | Demo i praca w tle |
| Tablet na uchwycie | Łóżko szpitalne |
| Telefon | Poza domem |
| Zegarek | Przycisk start i wibracja; zwykle nie ma kamery, więc nie czyta z ust |

## Poziomy mówienia
1. **Własna lista zdań** – robimy teraz.
2. **Zdania z klocków**, np. „Poproszę [ile] [czego]” – następny krok.
3. **Swobodna rozmowa** – cel na przyszłość. Najlepsze modele po angielsku mylą ok. 17-20% słów na popularnym teście LRS3, w którym ludzie mówią na głos. Dla polskiego i rosyjskiego jest model MultiVSR, ale myli ok. 40% słów. Dla chińskiego jest CNVSRC 2025 (ok. 32% błędnych znaków).

## Działanie w tle
- **Laptop:** tak.
- **Android:** możliwe, jeśli usługa kamery zostanie włączona, gdy aplikacja jest na ekranie: https://developer.android.com/develop/background-work/services/fgs/restrictions-bg-start
- **iPhone:** trudne. Kamera może działać w małym okienku na wierzchu, ale z ograniczeniami: https://developer.apple.com/documentation/avkit/adopting-picture-in-picture-for-video-calls
- W tle aplikacja nie mówi sama: krótki dźwięk, znak „tak”, dopiero potem głos.
- Zawsze widać, że kamera działa, i można ją zatrzymać jednym ruchem.
