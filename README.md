# Paper Soccer Engine

[![CI](https://github.com/najgos/Paper-Soccer-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/najgos/Paper-Soccer-Engine/actions/workflows/ci.yml)

An engine for paper soccer (the pencil-and-paper game), trained from scratch with the AlphaZero
method: a neural network + Monte Carlo tree search (MCTS), learning only by playing against itself.

- **Training** — self-play learning with no human games, with live game previews and charts
  (network loss, Elo of successive versions, score against a simple engine). It can be paused at any
  moment without losing progress.
- **Analysis** — any position: the best move, the win probability and search statistics.
- **Play** — a game against the engine (any network version or the simple engine), with ratings of your own moves.
- **Match** — any two network versions (or the simple engine) play a series of games; the result comes
  with the Elo difference and its 95% uncertainty range. Several matches can run at once, any game in
  progress can be watched live, and unfinished matches are saved and can be resumed.

Rules: an 8×10 field with 2-wide goals, moves in 8 directions, a bounce off the border or an already
visited point gives an extra move, an own goal or being blocked loses.

Stack: Python 3.11, PyTorch (CUDA), PySide6, pyqtgraph, numpy. The desktop app uses PySide6 and runs on Windows.

## Getting started

```
setup.bat     # creates .venv and installs the libraries (PyTorch with CUDA 12.6)
start.bat     # opens the program
```

Training without a window: `.venv\Scripts\python -m pilka.training --minutes 60`

## Documentation

A detailed guide (rules, how the network learns, settings, overfitting, tests):
[GUIDE.md](GUIDE.md).

## Tests

```
.venv\Scripts\python -m unittest discover -s tests -p "test_*.py"
.venv\Scripts\python tests\smoke_training.py
.venv\Scripts\python tests\smoke_gui.py
```

CI on GitHub Actions: ruff, unit tests and smoke tests (miniature training run, offscreen GUI).
