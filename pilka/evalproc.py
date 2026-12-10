"""Evaluation matches: the new network version against the previous one and against the simple engine.

Started automatically after every new version is saved. The score against
the previous version is converted to Elo (v0 = 0 Elo).
"""

import math
import queue
import random

from .baseline import heuristic_evaluator
from .game import P1, P2, State
from .mcts import Tree, run_search
from .selfplay import ParentWatch, RemoteEvaluator, lower_priority


def play_match(tag_a, tag_b, games, sims_a, sims_b, evaluators, stop_ev, rng, random_steps=4, watch=None):
    """Plays `games` games of A against B (alternating sides). Returns A's score in 0..1."""
    matches = []
    for g in range(games):
        side_a = P1 if g % 2 == 0 else P2
        trees = {side_a: Tree(State(), key=tag_a), 1 - side_a: Tree(State(), key=tag_b)}
        sims = {side_a: sims_a, 1 - side_a: sims_b}
        matches.append({"trees": trees, "sims": sims, "side_a": side_a, "state": State(), "steps": 0})
    while not stop_ev.is_set():
        live = [m for m in matches if not m["state"].over]
        if not live:
            break
        search = []
        for m in live:
            t = m["trees"][m["state"].to_play]
            if len(t.root.legal) > 1:
                t.target = t.root.n + m["sims"][m["state"].to_play]
                search.append(t)
        run_search(search, evaluators, should_stop=stop_ev.is_set)
        if watch is not None:
            watch.check()
        for m in live:
            mover = m["state"].to_play
            t = m["trees"][mover]
            temp = 1.0 if m["steps"] < random_steps else 0.0
            d = t.choose(temp, rng)
            m["state"].play(d)
            m["steps"] += 1
            for tr in m["trees"].values():
                tr.advance(d)
    done = [m for m in matches if m["state"].over]
    if not done:
        return None
    return sum(1.0 for m in done if m["state"].winner == m["side_a"]) / len(done)


def elo_diff(score):
    s = min(max(score, 0.03), 0.97)
    return 400.0 * math.log10(s / (1.0 - s))


def eval_main(cid, settings, req_q, resp_q, game_q, eval_q, stop_ev):
    lower_priority()
    rng = random.Random()
    watch = ParentWatch(stop_ev)
    try:
        while not stop_ev.is_set():
            watch.check()
            try:
                v = eval_q.get(timeout=0.5)
            except queue.Empty:
                continue
            evaluators = {
                v: RemoteEvaluator(cid, v, req_q, resp_q, stop_ev),
                v - 1: RemoteEvaluator(cid, v - 1, req_q, resp_q, stop_ev),
                "base": heuristic_evaluator,
            }
            n, sims = settings["eval_games"], settings["eval_sims"]
            s_prev = play_match(v, v - 1, n, sims, sims, evaluators, stop_ev, rng, watch=watch)
            s_base = play_match(
                v, "base", n, sims, settings["baseline_sims"], evaluators, stop_ev, rng, watch=watch
            )
            if s_prev is None or s_base is None or stop_ev.is_set():
                break  # interrupted — the match will be replayed after a resume
            game_q.put(("eval", v, s_prev, s_base))
    finally:
        game_q.put(("bye", cid))
        req_q.cancel_join_thread()
