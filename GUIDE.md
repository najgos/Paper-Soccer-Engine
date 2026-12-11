# PilkaAI — how it works

The program teaches a neural network to play paper soccer with the **AlphaZero** method:
no human games at all, only games against itself.

## Running

- `start.bat` (or a desktop shortcut to it) — opens the program.
- `setup.bat` — rebuilds the Python environment from scratch (only needed if `.venv` breaks).
- Training without a window (e.g. overnight, in a console):
  `.venv\Scripts\python -m pilka.training --minutes 480`
  — Ctrl+C stops it and saves progress.

## Tabs

| Tab | What it does |
|---|---|
| **Training** | Start / Pause. The boards show the games played by the self-play processes live (red arrows = how MCTS spreads its simulations). Clicking a board starts a slow preview of that game on the right. At the bottom: charts of the policy and value loss, strength (Elo), score against the simple engine and games per hour. |
| **Analysis** | Click steps on the board (white circles = legal moves), ◀ ▶ undo/redo (also with the arrow keys). “Analyse” → the engine searches until stopped and shows: the evaluation for both players, the best full move (dashed line, including bounces) and a table of steps. A game can be saved as text or a file and loaded back. |
| **Play** | A game against the engine: choose your side, the opponent (latest network, any earlier version or the simple engine) and the thinking time. “Rate my moves” shows how your move changed your chances. |
| **Match** | Two engines (any network versions or the simple engine) play a series of games against each other, swapping sides. Shows the score, the Elo difference with its 95% uncertainty range and whether that is enough to say which one is stronger. Up to “Games at once” games (default 32) are played at the same time, because their positions share batches on the graphics card; with 1 the games go one by one, several times slower. Up to 4 matches can run at once (each in its own process; they share the graphics card). The list of matches shows each one as running, paused, unfinished (can be resumed) or finished; ⏸ Pause / ▶ Resume and ⏹ Stop act on the selected match only, 🗑 Delete removes it. Each match is saved in `data/matches/` after every finished game, so a match stopped or left running when the window closes can be resumed later: the finished games are kept and the games that were in progress start again. The board shows the selected match live: “Watch live” picks any of its games in progress (or follows them automatically), and a bar above the board says which engine plays #1 and which #2. Every finished game can be viewed on the board (“▶ Back to live view” returns to the live game) or opened in Analysis. Use it to check that a new version really beats several older ones, not just the previous one. |

Colours: **yellow** = moves of player #1 (defends the bottom goal, starts), **blue** = player #2.
The ring around the ball has the colour of the player to move.

## Rules

File: `pilka/game.py`, tests: `tests/test_game.py` (`python -m unittest tests.test_game`).

- Field of 8×10 squares, goals 2×1 sticking out beyond the end lines. Goal = the ball on a goal's back line.
- A step moves the ball one point in 8 directions; no moving along the border or along a drawn segment.
- The ball on a point that was already touched (the end of a segment or the border) → **bounce**, the same player moves again.
- An own goal loses. A player with no legal move loses.

## How the network learns — step by step

### 1. What the network sees (`pilka/encoding.py`)
A position is 11 “planes” of 13×9 points: 8 planes of drawn segments (one per direction),
the ball position, the field mask and the bouncing points. The board is always turned so that
the player to move attacks **upwards** — the network learns one strategy instead of two.

### 2. The network (`pilka/model.py`)
6 residual blocks of 64 channels and two “heads”:
- **policy** — 8 numbers: how promising each direction is,
- **value** — a number from −1 (loss) to +1 (win) for the player to move.

### 3. MCTS search (`pilka/mcts.py`)
The network alone plays weakly — its strength comes from combining it with search. For every step
the engine runs ~200 simulations: it walks down the tree of variations choosing steps with the PUCT
formula (value + a bonus for promising, rarely tried steps), asks the network to evaluate the new
position at the end and backs the result up the tree.
**Paper soccer speciality:** one decision = one step. After a bounce the player does not change,
so every tree node remembers whose move it is, and the value sign is not flipped “every level”.

### 4. Self-play (`pilka/selfplay.py`)
5 processes, each playing 128 games at once. In every round one tree leaf is chosen from every game
and all those positions go to the network in one batch (GPUs like big batches).
Saved for learning: the position, the **MCTS visit distribution** (better than the raw network policy),
the **MCTS evaluation** of the position (Q) and the **game result** (Z). Dirichlet noise and sampled moves at the start of a game provide variety.

### 5. Learning (`pilka/server.py`)
The GPU server evaluates positions for all processes and, in between, trains the network on random
positions from the buffer (the latest 600k), teaching:
- the policy → to predict the result of the MCTS search,
- the value → to predict a mix of the game result Z and the search evaluation Q (see below).
Every position is randomly mirrored left-right (free extra data).
Better network → better MCTS → better games → an even better network. That is the whole AlphaZero loop.

**The value target (Q+Z).** Z is the final result (+1 win, −1 loss for the player to move). It is true
but very noisy for early positions: a game of ~120 steps can be decided by one mistake 90 steps later.
Q is the MCTS evaluation of the position when the move was chosen (200 simulations ahead): it can be
wrong, but it is far less random. The network learns `(1 − q_mix)·Z + q_mix·Q` (`q_mix` = 0.5).
Z keeps the network anchored to real results; Q passes knowledge from positions the network already
understands (near the end of a game) back to earlier ones. Games saved before Q was recorded use Z alone.
The charts always measure the value loss against Z, so the history stays comparable.

### 6. Measuring strength (`pilka/evalproc.py`)
Every hour of training a new version is saved (`data/versions/net_vNNNN.pt`) and plays an
evaluation: 20 games against each of the versions 1, 3 and 6 back (`eval_opponents`) and 20 against the
simple engine (`pilka/baseline.py`: MCTS without a network that only evaluates the distance to the goal).
In these matches a network sends up to 16 positions to the server at once (`eval_leaves`), so an
evaluation takes minutes instead of hours: every request waits in the queue behind the self-play batches.

Elo (v0 = 0) is fitted to all these results together (`fit_elo`, the Elo / Bradley–Terry model): the
values that best explain every score at once. Earlier the program only compared each version with the
previous one and added up the differences (“chain”). The error of every 20-game match then piled up,
and a version that only learned to beat its predecessor looked like progress. In this project the chain
showed v11 about 400 Elo above v7, while 100-game matches in the Match tab gave about +60. A match
against a version 6 back checks the whole gap at once, so a new result can also move the Elo of older
versions. Versions evaluated before this change only have the match against the previous version.

## Progress safety

- Every finished game is appended to disk immediately (`data/games/*.jsonl`).
- Network + optimizer + statistics are saved every 5 minutes (`data/checkpoint.pt`) and on
  Pause, when the window closes and on Ctrl+C.
- If the main program crashes, the training processes notice it, save the state and exit.
- After a resume the buffer is rebuilt from the saved games; training continues exactly from the save.
- After a sudden power cut you lose at most the games in progress and ≤5 minutes of learning.

## What to expect

Measured on an i5-9600K + GTX 1060 with the default settings: about **200k training positions
per hour** and 6–7k learning steps per hour. At first that is ~6000 games/h, later fewer, because better
games are longer. One night of training (8 h) ≈ 1.5 million positions and 8 network versions.

- The very first versions play almost randomly and lose to the simple engine — that is normal.
- “Score vs simple engine” should climb towards 100% after a few to a dozen hours.
- The value loss falls quickly at first and may then even rise slightly — games become more balanced
  and harder to predict. Elo and the score against the simple engine matter more.
- Elo comes from 20-game matches, so every point is uncertain by roughly ±100; look at the trend over
  several versions. To compare two versions precisely, play 100 games in the Match tab.

## Overfitting — how to spot it

The **Policy** and **Value** charts each have two lines:
- **blue** — training loss (on buffer positions the network has already seen),
- **orange** — loss on **fresh games**: every finished game is first evaluated by the network and only
  then goes into the buffer, so these are positions the network has not been trained on yet
  (light orange = raw, dark orange = moving average).

How to read them:
- The lines move together, orange slightly higher → all is well (a small, steady gap is normal).
- **Blue falls while orange stays flat or rises, and the gap keeps growing → overfitting.**
  It usually affects the value head.
- The dashed grey line at 1.0 on the Value chart is the loss of a network that always says “50/50”.
  An orange line above it means the value head currently hurts the search more than it helps.
- Note: the fresh-game loss can also rise “honestly” when the network plays better and games get
  harder. So look at the **gap** between the lines, not just the orange one,
  and compare with Elo and the score against the simple engine.

Why the value head overfits most easily: all positions of one game share the same result and differ
by only a few lines, so the network can “memorise” that a given pattern of lines = a win for #1.

Settings against overfitting (in `data/settings.json`, then Pause → Start):

| Setting | Now | If overfitting | What it does |
|---|---|---|---|
| `weight_decay` | 0.05 | 0.1 | penalty for large weights (AdamW; values 0.01–0.1) |
| `value_weight` | 0.5 | 0.25 | how strongly the network is trained to predict the game result |
| `value_fraction` | 0.1 | 0.05 | fraction of a game's positions used to train the value (AlphaGo trick; the policy learns from all of them) |
| `train_ratio` | 6 | 4 | how many times on average each position is used for learning |
| `q_mix` | 0.5 | — | share of the MCTS evaluation Q in the value target (0 = game result only) |
| `buffer_size` | 600000 | 800000 | how many of the latest positions we keep (about 1.3 KB of RAM per position) |

Mind the game length: the buffer holds a fixed number of **positions**, not games. As the network plays
better, games get longer (here from about 60 to about 117 steps), so the buffer holds fewer different
games and the value head starts memorising results again. A larger `buffer_size` helps then.

History of changes in this project: started with `value_fraction` 1.0 and a 200k buffer → value
overfitting after 20 min → `weight_decay` 0.05, `value_weight` 0.5, `train_ratio` 6 (no effect) →
`value_fraction` 0.25 (improvement) → after 2 h 20 min games were 2× longer and overfitting returned →
`value_fraction` 0.1 and `buffer_size` 400k (fresh-game value loss 1.30 → 1.13, still above 1.0) →
after 3 h 20 min `buffer_size` 600k (gap 0.30, Elo jumped to 900) → after 9 h the fresh-game value loss
plateaued at ~1.10: the value guessed the winner no better than a coin flip in most of the game and did
worse than the simple distance-to-goal rule near the end → Q+Z value target, `q_mix` 0.5 → 100-game
matches showed v12 only ~55 Elo above v7 although the chained Elo said ~400 → Elo fitted to matches
against the versions 1, 3 and 6 back.

Change one or two settings at a time and watch the charts for 15–20 minutes. The best network version
can always be chosen in the Play and Analysis tabs.

## Settings

In the Training tab: the number of self-play processes (fewer = lighter load on the computer),
simulations per step (more = better games, but slower) and games at once per process.
The other parameters are in `data/settings.json` (created at the first start; the full list
with descriptions is in `pilka/config.py`).

## Files

```
PilkaAI
├─ start.bat, setup.bat, requirements.txt, README.md, GUIDE.md
├─ pilka\
│  ├─ game.py        game rules
│  ├─ encoding.py    position → network input
│  ├─ model.py       neural network
│  ├─ mcts.py        tree search
│  ├─ baseline.py    simple engine (reference point)
│  ├─ engine.py      engine for analysis and play in the GUI
│  ├─ selfplay.py    self-play processes
│  ├─ server.py      GPU server: position evaluation + learning + saving
│  ├─ evalproc.py    evaluation matches and Elo
│  ├─ matchproc.py   matches from the Match tab (own process) and Elo intervals
│  ├─ training.py    start/stop of the whole thing (also without a window)
│  ├─ storage.py     saving games to disk
│  ├─ config.py      settings and paths
│  └─ gui\           GUI (PySide6): app, board, tab_training, tab_analysis, tab_play, tab_match
├─ tests\           tests (see “Tests and CI”)
├─ .github\workflows\ci.yml   CI on GitHub
├─ pyproject.toml, .pre-commit-config.yaml, requirements-dev.txt   ruff and pre-commit
├─ data\             checkpoint, network versions, games, settings (created automatically)
└─ .venv\            Python environment with PyTorch
```

To start over: close the program and delete the `data` folder.

## Tests and CI

The project is a git repository (the `data` and `.venv` folders are excluded). Three layers of checks:

| What | File | Time | What it catches |
|---|---|---|---|
| Ruff | `pyproject.toml` | < 1 s | typos in names, unused code, style (reads the code, does not run it) |
| Unit tests | `tests\test_game.py`, `tests\test_core.py` | a few s | game rules and “silent bugs”: board flips, the MCTS result sign on a bounce, saving games, the buffer, saving the network |
| Smoke tests | `tests\smoke_training.py`, `tests\smoke_gui.py` | ~2.5 min | whether the whole training pipeline (from scratch and after a resume) and the window work at all |

Running them by hand (the smoke tests use a temporary folder and do not touch `data`):

```
.venv\Scripts\ruff check .
.venv\Scripts\python -m unittest discover -s tests -p "test_*.py"
.venv\Scripts\python tests\smoke_training.py
.venv\Scripts\python tests\smoke_gui.py
```

Before every commit, pre-commit runs ruff and the unit tests automatically.
On GitHub (`.github/workflows/ci.yml`), every push to `main` runs ruff on Linux,
then the unit tests and both smoke tests on Windows (PyTorch CPU build).
