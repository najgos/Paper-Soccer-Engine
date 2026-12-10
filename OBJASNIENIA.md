# PilkaAI — jak to działa

Program uczy sieć neuronową grać w piłkarzyki (paper soccer) w wariancie z Kurnika,
metodą **AlphaZero**: bez żadnych partii ludzi, wyłącznie grając sam ze sobą.

## Uruchamianie

- **Skrót „PilkaAI” na pulpicie** albo `start.bat` w `D:\PilkaAI` — otwiera program.
- `setup.bat` — odtwarza środowisko Pythona od zera (potrzebne tylko, gdyby `.venv` się zepsuł).
- Trening bez okienka (np. przez noc, w konsoli):
  `.venv\Scripts\python -m pilka.training --minutes 480`
  — Ctrl+C zatrzymuje go z zapisem postępu.

## Zakładki programu

| Zakładka | Co robi |
|---|---|
| **Trening** | Start / Pauza. Plansze pokazują na żywo partie rozgrywane przez procesy grające (czerwone strzałki = jak MCTS rozkłada symulacje). Kliknięcie planszy włącza powolny podgląd tej partii po prawej. Na dole wykresy: błąd sieci, siła (Elo), wynik z prostym silnikiem, partie na godzinę. |
| **Analiza** | Klikasz kolejne kroki na planszy (białe kółka = dozwolone ruchy), ◀ ▶ cofa/ponawia (też strzałkami na klawiaturze). „Analizuj” → silnik liczy bez końca i pokazuje: ocenę dla obu graczy, najlepszy pełny ruch (przerywana linia, z odbiciami), tabelę kroków. Partię można zapisać jako tekst/plik i wczytać. |
| **Graj** | Partia z silnikiem: wybór strony, przeciwnika (najnowsza sieć, dowolna wcześniejsza wersja albo prosty silnik), czasu namysłu. „Oceniaj moje ruchy” pokazuje, jak Twój ruch zmienił Twoje szanse. |

Kolory: **żółty** = ruchy gracza #1 (broni dolnej bramki, zaczyna), **niebieski** = gracz #2.
Pierścień wokół piłki ma kolor gracza, który jest na ruchu.

## Zasady (odwzorowanie Kurnika)

Plik: `pilka/game.py`, testy: `tests/test_game.py` (`python -m unittest tests.test_game`).

- Boisko 8×10 kratek, bramki 2×1 wystające za linię końcową. Gol = piłka na tylnej linii bramki.
- Ruch o jeden punkt w 8 kierunkach; nie wolno po bandzie ani po narysowanym odcinku.
- Piłka w punkcie, gdzie już coś było (koniec odcinka albo banda) → **odbicie**, ten sam gracz gra dalej.
- Gol samobójczy przegrywa. Gracz bez dozwolonego ruchu przegrywa.

## Jak uczy się sieć — krok po kroku

### 1. Co widzi sieć (`pilka/encoding.py`)
Pozycja to 11 „warstw” 13×9 punktów: 8 warstw narysowanych odcinków (po jednej na kierunek),
pozycja piłki, maska boiska, punkty odbijające. Plansza jest zawsze obrócona tak, żeby gracz
na ruchu atakował **w górę** — sieć uczy się jednej strategii zamiast dwóch.

### 2. Sieć (`pilka/model.py`)
6 bloków rezydualnych po 64 kanały i dwie „głowy”:
- **polityka** — 8 liczb: jak obiecujący jest każdy kierunek,
- **ocena** — liczba od −1 (przegrana) do +1 (wygrana) dla gracza na ruchu.

### 3. Przeszukiwanie MCTS (`pilka/mcts.py`)
Sieć sama gra słabo — jej siła bierze się z połączenia z przeszukiwaniem. Dla każdego kroku
silnik robi ~200 symulacji: schodzi drzewem wariantów, wybierając kroki wzorem PUCT
(ocena + premia za obiecujące, mało sprawdzone kroki), na końcu pyta sieć o ocenę nowej
pozycji i cofa wynik w górę drzewa.
**Specjalność piłkarzyków:** jedna decyzja = jeden krok. Po odbiciu gracz się nie zmienia,
więc drzewo pamięta w każdym węźle, czyj jest ruch, i nie odwraca znaku oceny „co poziom”.

### 4. Partie z samym sobą (`pilka/selfplay.py`)
5 procesów, każdy prowadzi 48 partii naraz. W każdej rundzie z każdej partii wybierany jest
jeden liść drzewa, wszystkie ~240 pozycji idą do sieci jedną paczką (GPU lubi duże paczki).
Do nauki zapisywane jest: pozycja, **rozkład symulacji MCTS** (lepszy niż surowa polityka sieci)
i **wynik partii**. Szum Dirichleta i losowanie ruchów na początku partii zapewniają różnorodność.

### 5. Uczenie (`pilka/server.py`)
Serwer GPU ocenia pozycje dla wszystkich procesów i w przerwach uczy sieć na losowych
pozycjach z bufora (ostatnie 200 tys.), ucząc:
- politykę → żeby przewidywała wynik przeszukiwania MCTS,
- ocenę → żeby przewidywała wynik partii.
Każda pozycja jest losowo odbijana lustrzanie lewo-prawo (darmowe dodatkowe dane).
Lepsza sieć → lepsze MCTS → lepsze partie → jeszcze lepsza sieć. To cała pętla AlphaZero.

### 6. Pomiar siły (`pilka/evalproc.py`)
Co godzinę treningu powstaje nowa wersja (`data/versions/net_vNNNN.pt`) i rozgrywa
mecz kontrolny: 20 partii z poprzednią wersją (→ Elo; v0 = 0) i 20 z prostym silnikiem
(`pilka/baseline.py`: MCTS bez sieci, ocenia tylko odległość od bramki).

## Bezpieczeństwo postępu

- Każda skończona partia jest od razu dopisywana na dysk (`data/games/*.jsonl`).
- Sieć + optymalizator + statystyki zapisują się co 5 minut (`data/checkpoint.pt`) oraz przy
  Pauzie, zamknięciu okna i Ctrl+C.
- Jeśli program główny padnie, procesy treningu same to wykrywają, zapisują stan i kończą.
- Po wznowieniu bufor odbudowuje się z zapisanych partii; trening rusza dokładnie od zapisu.
- Przy nagłym zaniku prądu tracisz co najwyżej partie w toku i ≤5 minut uczenia.

## Czego się spodziewać

Zmierzone na tym komputerze (i5-9600K + GTX 1060, ustawienia domyślne): ok. **200 tys. pozycji
do nauki na godzinę** i ok. 6–7 tys. kroków uczenia na godzinę. Na początku to ~6000 partii/h,
później mniej, bo lepsze partie są dłuższe. Noc treningu (8 h) = ok. 1,5 mln pozycji i 8 wersji sieci.

- Pierwsze wersje grają prawie losowo i przegrywają z prostym silnikiem — to normalne.
- Wykres „Wynik z prostym silnikiem” powinien po kilku–kilkunastu godzinach rosnąć w stronę 100%.
- „Błąd sieci (ocena)” na początku spada szybko, potem może nawet lekko rosnąć — partie stają
  się bardziej wyrównane i trudniejsze do przewidzenia. Ważniejsze są Elo i wynik z prostym silnikiem.
- Elo liczone jest „łańcuchem” (każda wersja względem poprzedniej), więc jest orientacyjne.

## Przeuczenie — jak je rozpoznać

Na wykresie „Błąd sieci” są dwie pary linii:
- **ciągłe** — błąd w nauce (na pozycjach z bufora, które sieć już widziała),
- **przerywane** — błąd na **nowych partiach**: każda skończona partia najpierw jest oceniana
  przez sieć, a dopiero potem trafia do bufora, więc to pozycje, na których sieć się jeszcze nie uczyła.

Jak czytać:
- Linie idą razem, przerywana trochę wyżej → wszystko w porządku (stała, niewielka różnica jest normalna).
- **Ciągła spada, a przerywana stoi albo rośnie, różnica się powiększa → przeuczenie.**
  Najczęściej dotyczy oceny (czerwone linie).
- Uwaga: na nowych partiach błąd może też rosnąć „uczciwie”, gdy sieć gra coraz lepiej, a partie
  stają się trudniejsze. Dlatego patrz na **różnicę** między liniami, nie na samą przerywaną,
  i porównuj z Elo oraz wynikiem z prostym silnikiem.

Dlaczego ocena przeucza się najłatwiej: wszystkie pozycje jednej partii mają ten sam wynik
i różnią się tylko kilkoma kreskami, więc sieć może „wkuć”, że dany układ kresek = wygrana #1.

Ustawienia przeciw przeuczeniu (w `data/settings.json`, potem Pauza → Start):

| Ustawienie | Teraz | Przy przeuczeniu | Co robi |
|---|---|---|---|
| `weight_decay` | 0.05 | 0.1 | kara za duże wagi (AdamW; wartości 0.01–0.1) |
| `value_weight` | 0.5 | 0.25 | jak mocno sieć jest uczona przewidywać wynik partii |
| `value_fraction` | 0.1 | 0.05 | na jakiej części pozycji z partii uczyć ocenę (sposób z AlphaGo; polityka uczy się na wszystkich) |
| `train_ratio` | 6 | 4 | ile razy średnio każda pozycja trafia do nauki |
| `buffer_size` | 400000 | 600000 | ile ostatnich pozycji pamiętamy (około 1,3 KB pamięci RAM na pozycję) |

Uwaga na długość partii: bufor mieści stałą liczbę **pozycji**, nie partii. Gdy sieć gra lepiej,
partie się wydłużają (u nas z około 60 do około 117 kroków), więc w buforze jest mniej różnych
partii, a ocena znów zaczyna wkuwać wyniki. Wtedy pomaga większy `buffer_size`.

Historia zmian w tym projekcie: start z `value_fraction` 1.0 i buforem 200 tys. → po 20 min
przeuczenie oceny → `weight_decay` 0.05, `value_weight` 0.5, `train_ratio` 6 (bez efektu) →
`value_fraction` 0.25 (poprawa) → po 2 h 20 min partie 2× dłuższe, przeuczenie wróciło →
`value_fraction` 0.1 i `buffer_size` 400 tys.

Zmieniaj po jednym–dwóch naraz i obserwuj wykres 15–20 minut. Najlepszą wersję sieci zawsze
można wybrać w zakładkach Graj i Analiza.

## Ustawienia

W zakładce Trening: liczba procesów grających (mniej = komputer lżej obciążony),
symulacje na krok (więcej = lepsze partie, ale wolniej), partie naraz w procesie.
Pozostałe parametry są w `data/settings.json` (tworzony po pierwszym starcie; pełna lista
z opisami w `pilka/config.py`).

## Pliki

```
D:\PilkaAI
├─ start.bat, setup.bat, requirements.txt, OBJASNIENIA.md
├─ pilka\
│  ├─ game.py        zasady gry
│  ├─ encoding.py    pozycja → wejście sieci
│  ├─ model.py       sieć neuronowa
│  ├─ mcts.py        przeszukiwanie drzewa
│  ├─ baseline.py    prosty silnik (punkt odniesienia)
│  ├─ engine.py      silnik do analizy i gry w okienku
│  ├─ selfplay.py    procesy grające
│  ├─ server.py      serwer GPU: ocena pozycji + uczenie + zapisy
│  ├─ evalproc.py    mecze kontrolne i Elo
│  ├─ training.py    start/stop całości (także bez okienka)
│  ├─ storage.py     zapis partii na dysk
│  ├─ config.py      ustawienia i ścieżki
│  └─ gui\           okienko (PySide6): app, board, tab_training, tab_analysis, tab_play
├─ tests\           testy (zob. „Testy i CI”)
├─ .github\workflows\ci.yml   CI na GitHubie
├─ pyproject.toml, .pre-commit-config.yaml, requirements-dev.txt   ruff i pre-commit
├─ data\             checkpoint, wersje sieci, partie, ustawienia (tworzone automatycznie)
└─ .venv\            środowisko Pythona z PyTorch
```

Zacząć od nowa: zamknij program i usuń folder `data`.

## Testy i CI

Projekt jest w repozytorium git (folder `data` i `.venv` są pominięte). Trzy warstwy sprawdzeń:

| Co | Plik | Czas | Co łapie |
|---|---|---|---|
| Ruff | `pyproject.toml` | < 1 s | literówki w nazwach, nieużywany kod, styl (czyta kod, nie uruchamia) |
| Testy jednostkowe | `tests\test_game.py`, `tests\test_core.py` | kilka s | zasady gry i „ciche błędy”: odbicia planszy, znak wyniku w MCTS przy odbiciu, zapis partii, bufor, zapis sieci |
| Testy dymne | `tests\smoke_training.py`, `tests\smoke_gui.py` | ok. 2,5 min | czy cały trening (od zera i po wznowieniu) i okno w ogóle działają |

Uruchamianie ręczne (testy dymne używają folderu tymczasowego, nie dotykają `data`):

```
.venv\Scripts\ruff check .
.venv\Scripts\python -m unittest discover -s tests -p "test_*.py"
.venv\Scripts\python tests\smoke_training.py
.venv\Scripts\python tests\smoke_gui.py
```

Przed każdym commitem pre-commit sam uruchamia ruff i testy jednostkowe.
Na GitHubie (`.github/workflows/ci.yml`) przy każdym wysłaniu zmian: ruff na Linuksie,
potem testy jednostkowe i oba testy dymne na Windowsie (PyTorch w wersji na procesor).
