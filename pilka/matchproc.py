"""Matches between engines chosen in the GUI (Match tab).

The match runs in its own process so the window stays responsive. Each finished game is sent
back through a queue; the GUI adds up the score and shows the Elo difference with its uncertainty.
"""

import json
import math
import os
import random
import time
import traceback

from . import config

# 95% confidence
Z95 = 1.96


def score_interval(wins, games, z=Z95):
    """Wilson interval for the score wins/games: (low, high) in 0..1."""
    if games == 0:
        return 0.0, 1.0
    p = wins / games
    d = 1.0 + z * z / games
    centre = (p + z * z / (2 * games)) / d
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def score_to_elo(score):
    """Elo difference that gives this expected score (clamped so 0% and 100% stay finite)."""
    s = min(max(score, 0.005), 0.995)
    return 400.0 * math.log10(s / (1.0 - s))


def elo_estimate(wins, games):
    """(Elo difference, low, high) of A over B from A's wins out of `games`, with a 95% interval."""
    if games == 0:
        return 0.0, -math.inf, math.inf
    lo, hi = score_interval(wins, games)
    return score_to_elo(wins / games), score_to_elo(lo), score_to_elo(hi)


def engine_label(key):
    from .engine import BASELINE, LATEST

    if key == BASELINE:
        return "simple engine"
    if key == LATEST:
        return "latest"
    return f"v{key}"


def match_main(key_a, key_b, games, sims, random_steps, parallel, out_q, stop_ev):
    """Process entry point: plays the match and sends ("game", ...), then ("done",) or ("error", text)."""
    try:
        from .engine import get_evaluator
        from .evalproc import play_games

        evaluators = {"a": get_evaluator(key_a), "b": get_evaluator(key_b)}
        rng = random.Random()
        for m in play_games(
            "a",
            "b",
            games,
            sims,
            sims,
            evaluators,
            stop_ev,
            rng,
            random_steps=random_steps,
            parallel=parallel,
        ):
            st = m["state"]
            out_q.put(("game", m["index"], st.winner == m["side_a"], m["side_a"], m["dirs"], st.reason))
        out_q.put(("done", stop_ev.is_set()))
    except Exception:
        out_q.put(("error", traceback.format_exc()))
    # No cancel_join_thread(): the process waits at exit until everything it sent has reached the GUI.


def history_path():
    return os.path.join(config.DATA, "matches.jsonl")


def save_result(rec):
    config.ensure_dirs()
    with open(history_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(rec, t=round(time.time())), separators=(",", ":")) + "\n")


def load_results():
    out = []
    try:
        with open(history_path(), encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return out
