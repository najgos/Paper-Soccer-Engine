"""Matches between engines chosen in the GUI (Match tab).

The match runs in its own process so the window stays responsive. Each finished game is sent
back through a queue; the GUI adds up the score and shows the Elo difference with its uncertainty.
"""

import glob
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


class LiveView:
    """Live board data: the list of games in progress and the details of the watched game.

    watch.value is the game number the GUI wants to watch, or -1 to follow automatically
    (the same game until it ends, then the lowest-numbered game in progress).
    """

    def __init__(self, out_q, watch=None, every=0.2):
        self.out_q, self.watch, self.every = out_q, watch, every
        self.index = None
        self.last = 0.0

    def __call__(self, live):
        now = time.time()
        if now - self.last < self.every:
            return
        self.last = now
        playing = [g for g in live if not g["state"].over]
        if not playing:
            return
        wanted = self.watch.value if self.watch is not None else -1
        m = next((g for g in playing if g["index"] == wanted), None)
        if m is None:
            m = next((g for g in playing if g["index"] == self.index), None)
        if m is None:
            m = min(playing, key=lambda g: g["index"])
        self.index = m["index"]
        st = m["state"]
        tree = m["trees"][st.to_play]
        summary = sorted((g["index"], len(g["dirs"])) for g in playing)
        detail = (
            m["index"],
            list(m["dirs"]),
            m["side_a"],
            tree.visit_policy(),
            tree.root.q_value(),
            st.to_play,
        )
        self.out_q.put(("live", summary, detail))


def match_main(
    key_a, key_b, games, sims, random_steps, parallel, out_q, stop_ev, pause_ev=None, indices=None, watch=None
):
    """Process entry point: sends ("live", ...) and ("game", ...) messages, then ("done",) or ("error", text)."""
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
            on_progress=LiveView(out_q, watch),
            pause_ev=pause_ev,
            indices=indices,
        ):
            st = m["state"]
            out_q.put(("game", m["index"], st.winner == m["side_a"], m["side_a"], m["dirs"], st.reason))
        out_q.put(("done", stop_ev.is_set()))
    except Exception:
        out_q.put(("error", traceback.format_exc()))
    # No cancel_join_thread(): the process waits at exit until everything it sent has reached the GUI.


# ---------- saved matches ----------
# Every match is one file data/matches/<id>.json, saved after every finished game, so an unfinished
# match (window closed, power cut) can be resumed: the games already finished are kept and the
# games that were in progress are played again from the start.
#   {"id", "created", "status": "unfinished" | "finished", "active_time": seconds played,
#    "spec": {"key_a", "key_b", "a", "b", "games", "sims", "random_steps", "parallel"},
#    "results": [[game_no, a_won, side_a, steps, reason], ...]}


def matches_dir():
    return os.path.join(config.DATA, "matches")


def new_record(spec):
    now = time.time()
    match_id = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{random.randrange(10000):04d}"
    return {
        "id": match_id,
        "created": round(now),
        "status": "unfinished",
        "active_time": 0.0,
        "spec": spec,
        "results": [],
    }


def save_match(rec):
    os.makedirs(matches_dir(), exist_ok=True)
    path = os.path.join(matches_dir(), rec["id"] + ".json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, separators=(",", ":"))
    os.replace(tmp, path)


def delete_match(match_id):
    try:
        os.remove(os.path.join(matches_dir(), match_id + ".json"))
    except OSError:
        pass


def load_matches():
    """All saved matches, oldest first (a matches.jsonl history from older versions is converted first)."""
    _convert_old_history()
    out = []
    for path in glob.glob(os.path.join(matches_dir(), "*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and all(k in rec for k in ("id", "spec", "results", "status")):
            out.append(rec)
    out.sort(key=lambda r: (r.get("created", 0), r["id"]))
    return out


def match_score(rec):
    """(games played, games won by A)."""
    if rec["results"]:
        return len(rec["results"]), sum(1 for r in rec["results"] if r[1])
    old = rec.get("old_score")
    return (old["games"], old["wins_a"]) if old else (0, 0)


def _convert_old_history():
    """Older versions kept only scores in data/matches.jsonl: each line becomes a finished match."""
    old_path = os.path.join(config.DATA, "matches.jsonl")
    if not os.path.exists(old_path):
        return
    with open(old_path, encoding="utf-8") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
            spec = {
                "key_a": None,
                "key_b": None,
                "a": r["a"],
                "b": r["b"],
                "games": r["games"],
                "sims": r["sims"],
                "random_steps": r.get("random_steps", 4),
                "parallel": None,
            }
        except (ValueError, KeyError, TypeError):
            continue
        rec = new_record(spec)
        rec["id"] = f"old_{r.get('t', 0)}_{i:03d}"
        rec["created"] = r.get("t", 0)
        rec["status"] = "finished"
        rec["old_score"] = {"games": r["games"], "wins_a": r["wins_a"]}
        save_match(rec)
    os.replace(old_path, old_path + ".converted")
