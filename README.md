# Paper Soccer Engine (PilkaAI)

[![CI](https://github.com/najgos/Paper-Soccer-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/najgos/Paper-Soccer-Engine/actions/workflows/ci.yml)

Silnik do gry w piłkarzyki na kartce (paper soccer) w zasadach jak na Kurniku, uczony od zera
metodą AlphaZero: sieć neuronowa + przeszukiwanie drzewa Monte Carlo (MCTS), gra sama ze sobą.

- **Trening** — samouczenie bez ludzkich partii, z podglądem gier na żywo i wykresami
  (błąd sieci, Elo kolejnych wersji, wynik z prostym silnikiem). Można przerwać w każdej chwili
  bez utraty postępu.
- **Analiza** — dowolna pozycja: najlepszy ruch, szansa wygranej, statystyki przeszukiwania.
- **Graj** — partia z silnikiem (dowolna wersja sieci albo prosty silnik), z oceną własnych ruchów.

Stos: Python 3.11, PyTorch (CUDA), PySide6, pyqtgraph, numpy. Okno w PySide6, działa na Windows.

## Uruchomienie

```
setup.bat     # tworzy .venv i instaluje biblioteki (PyTorch z CUDA 12.6)
start.bat     # otwiera program
```

Trening bez okna: `.venv\Scripts\python -m pilka.training --minutes 60`

## Dokumentacja

Szczegółowe objaśnienia (zasady, jak uczy się sieć, ustawienia, przeuczenie, testy):
[OBJASNIENIA.md](OBJASNIENIA.md).

## Testy

```
.venv\Scripts\python -m unittest discover -s tests -p "test_*.py"
.venv\Scripts\python tests\smoke_training.py
.venv\Scripts\python tests\smoke_gui.py
```

CI na GitHub Actions: ruff, testy jednostkowe i testy dymne (trening w miniaturze, okno offscreen).
