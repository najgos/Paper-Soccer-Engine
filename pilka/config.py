"""Paths and default settings. The user's settings live in data/settings.json."""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("PILKA_DATA") or os.path.join(ROOT, "data")  # PILKA_DATA: e.g. for tests
GAMES_DIR = os.path.join(DATA, "games")  # every finished training game (jsonl)
VERSIONS_DIR = os.path.join(DATA, "versions")  # saved network versions: net_v0001.pt ...
CHECKPOINT = os.path.join(DATA, "checkpoint.pt")  # current training state (network + optimizer + stats)
SETTINGS_FILE = os.path.join(DATA, "settings.json")
SAVED_GAMES_DIR = os.path.join(DATA, "saved")  # games saved from the Analysis tab

DEFAULTS = {
    # --- network ---
    "channels": 64,  # network width (channels in the residual blocks)
    "blocks": 6,  # number of residual blocks
    # --- training games ---
    "workers": 5,  # self-play processes (each on one CPU core)
    "games_per_worker": 128,  # games played in parallel per process (more = bigger GPU batches)
    "sims": 200,  # MCTS simulations per step
    "temp_steps": 30,  # for this many first steps the move is sampled from the visit counts
    "dirichlet_alpha": 0.6,
    "dirichlet_eps": 0.25,
    "c_puct": 1.5,
    # --- learning ---
    "batch_size": 256,
    "lr": 1e-3,
    "weight_decay": 0.05,  # penalty for large weights (AdamW): protects against overfitting
    "value_weight": 0.5,  # weight of the value loss (less = less memorising of game results)
    "value_fraction": 0.1,  # fraction of a game's positions used to train the value head (AlphaGo trick)
    # value target = (1 - q_mix) * game result + q_mix * MCTS root evaluation (0 = game result only)
    "q_mix": 0.5,
    "buffer_size": 600_000,  # how many of the latest positions we keep for learning
    "min_buffer": 5_000,  # learning starts once the buffer has this many positions
    "train_ratio": 6.0,  # how many times (on average) each position is used for learning
    # --- saving and evaluation ---
    "save_minutes": 5,  # checkpoint saved every this many minutes
    "version_minutes": 60,  # every this many minutes of training: new network version and evaluation match
    "eval_games": 20,  # games in an evaluation match (per opponent)
    "eval_opponents": [1, 3, 6],  # a new version plays the versions this many back (and the simple engine)
    "eval_sims": 100,
    "eval_leaves": 16,  # positions a network sends to the server at once in an evaluation search
    "baseline_sims": 400,  # simple engine simulations in the evaluation match
}


def ensure_dirs():
    for d in (DATA, GAMES_DIR, VERSIONS_DIR, SAVED_GAMES_DIR):
        os.makedirs(d, exist_ok=True)


def load_settings():
    s = dict(DEFAULTS)
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            s.update(json.load(f))
    except (OSError, ValueError):
        pass
    return s


def save_settings(settings):
    ensure_dirs()
    tmp = SETTINGS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)
    os.replace(tmp, SETTINGS_FILE)
