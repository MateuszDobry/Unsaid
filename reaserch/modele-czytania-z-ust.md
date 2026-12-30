# Modele do czytania z ust

Stan: 31.12.2026. **Wyniki w tabelach podają autorzy modeli, nie my.** Testy autorów to głównie zwykła mowa z filmów, nie mowa bezgłośna pacjentów.

Błąd w słowach (WER) i błąd w znakach (CER) to różne miary. Nie wolno ich porównywać wprost.

## Angielski, dowolne zdania

Zbiór LRS3 to wystąpienia TED, WildVSR to trudniejsze nagrania.

| Model | Parametry | LRS3 WER | WildVSR WER | Wagi |
|---|---|---|---|---|
| FLARE-LLM Large | 342 mln + Qwen2.5-7B | 13,2% | 34,3% | [tak](https://huggingface.co/Anony94/FLARE-checkpoints) |
| FLARE-LLM Base | 117 mln + Qwen2.5-7B | 14,4% | 39,7% | jak wyżej |
| FLARE Large | 342 mln | 15,9% | 36,9% | jak wyżej |
| USR 2.0 Huge | 953 mln | 17,6% | 38,5% | [tak](https://github.com/ahaliassos/usr2) |
| FLARE Base | 117 mln | 18,5% | 41,1% | jak wyżej |
| VALLR | nie sprawdzono | 18,7% | brak | [tak](https://github.com/MarshallT-99/VALLR) |
| Auto-AVSR | 186 mln | 19,1% | 38,6% | [tak](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages) |
| USR 2.0 Large | 503 mln | 21,5% | nie sprawdzono | jak USR |
| USR 2.0 Base+ | 171 mln | 24,8% | nie sprawdzono | jak USR |

- Źródła: [FLARE](https://arxiv.org/abs/2610.19559), [USR 2.0](https://arxiv.org/abs/2602.19316).
- Szybkość FLARE u autorów na karcie Tesla P40: 0,22-0,23 czasu filmu bez modelu językowego, 1,37-1,42 z nim.
- Wagi FLARE opublikowano anonimowo (licencja MIT). Trzeba sprawdzić, czy dają wynik z tabeli i z której wersji treningu pochodzą.
- FLARE nie ma gotowego skryptu „film na tekst”. USR 2.0 go ma (`demo.py`, `modality=v`).

## Inne języki, dowolne zdania

| Język | Model | Błąd | Wagi |
|---|---|---|---|
| Chiński | CNVSRC 2025 baseline | 31,55% CER | [tak, 1,14 GB](https://huggingface.co/ReflectionL/CNVSRC2025Baseline), kod tylko niekomercyjnie |
| Chiński | Ma i in., CMLR | 8,0% CER | [tak](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages); tylko 11 prezenterów wiadomości |
| Rosyjski | MultiVSR | 39,49% WER | [tak, ok. 4,5 GB](https://github.com/Sindhu-Hegde/multivsr), licencji nie podano |
| Polski | MultiVSR | 40,44% WER | jak wyżej |
| Chiński | MultiVSR | 55,54% WER | jak wyżej |

Źródło MultiVSR: [praca z Oksfordu](https://www.robots.ox.ac.uk/~vgg/publications/2025/Prajwal25/prajwal25.pdf), tabela II.

## Ustalone lub własne zdania

| Model | Co umie | Wynik autorów |
|---|---|---|
| [LipLearner](https://github.com/rkmtlab/LipLearner) (MIT) | Własne zdania w dowolnym języku, po kilku nagraniach | 30 poleceń: ok. 82% po 1 nagraniu, 96% po 3 |
| [AVE-Speech](https://github.com/MML-Group/code4AVE-Speech) (kod MIT) | 100 stałych chińskich zdań pacjentów | 95,1% z samych ust |

## Co zmierzyliśmy sami

- LipLearner, zwykła kamera laptopa, 1 osoba, 3 własne zdania: **6 z 6** prób dobrze. To bardzo mała próba.
- LipLearner na procesorze laptopa: 185 ms na 30 klatek, 337 ms na 60 klatek.
- AVE-Speech na procesorze laptopa: ok. 440 ms na zdanie. Skuteczności na chińskim nie potwierdziliśmy.
- Żadnego z modeli do dowolnych zdań jeszcze nie uruchomiliśmy.

## Dlaczego mowa bezgłośna jest trudniejsza

- 11,6% błędów w mowie na głos i 22,6% w bezgłośnej, gdy model uczył się tylko mowy na głos: [Interspeech 2023](https://doi.org/10.21437/Interspeech.2023-370).
- Spadek do 8,5 punktu na mowie bezgłośnej: [ICASSP 2018](https://arxiv.org/abs/1802.06399).

## Plan

1. **LipLearner** dla własnych zdań w każdym języku. To podstawa demo.
2. **FLARE** dla angielskiego, **USR 2.0 Huge** jako plan B.
3. **CNVSRC 2025** dla chińskiego, **MultiVSR** dla rosyjskiego i polskiego.
4. Wspólny model językowy wybiera i poprawia zdanie z kontekstu. Osoba potwierdza przed odtworzeniem głosu.
5. O wyborze decyduje test na nagraniach **bez głosu**, nie tabela.
