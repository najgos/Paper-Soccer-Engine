"""Evaluation matches: the new network version against the previous one and against the simple engine.

Started automatically after every new version is saved. The score against
the previous version is converted to Elo (v0 = 0 Elo).
"""

import math
import queue
import random
import time

from .baseline import heuristic_evaluator
from .game import P1, P2, State
from .mcts import Tree, run_search
from .selfplay import ParentWatch, RemoteEvaluator, lower_priority


def play_games(
    tag_a,
    tag_b,
    games,
    sims_a,
    sims_b,
    evaluators,
    stop_ev,
    rng,
    random_steps=4,
    watch=None,
    parallel=None,
    on_progress=None,
    pause_ev=None,
    indices=None,
):
    """Plays `games` games of A against B (A alternates sides: #1 in even games, #2 in odd ones).

    At most `parallel` games are in progress at once (all of them if None), so their positions go to
    the network in shared batches. Yields every finished game as a dict with "index", "side_a",
    "state" and "dirs". Stops early when stop_ev is set.
    on_progress(live_games) is called during the search and after every step (for a live view).
    While pause_ev is set, the games wait between steps (no search is cut short).
    indices: which game numbers to play (default: 0..games-1), e.g. the ones left when a match is resumed.
    """
    todo = list(range(games) if indices is None else indices)
    parallel = len(todo) if parallel is None else max(1, parallel)
    todo.reverse()  # popped from the end: lowest numbers first
    live = []
    while not stop_ev.is_set():
        if pause_ev is not None and pause_ev.is_set():
            if watch is not None:
                watch.check()
            time.sleep(0.1)
            continue
        while len(live) < parallel and todo:
            next_game = todo.pop()
            side_a = P1 if next_game % 2 == 0 else P2
            trees = {side_a: Tree(State(), key=tag_a), 1 - side_a: Tree(State(), key=tag_b)}
            sims = {side_a: sims_a, 1 - side_a: sims_b}
            live.append(
                {
                    "index": next_game,
                    "trees": trees,
                    "sims": sims,
                    "side_a": side_a,
                    "state": State(),
                    "dirs": [],
                }
            )
        if not live:
            break
        search = []
        for m in live:
            t = m["trees"][m["state"].to_play]
            if len(t.root.legal) > 1:
                t.target = t.root.n + m["sims"][m["state"].to_play]
                search.append(t)
        on_round = (lambda games=live: on_progress(games)) if on_progress is not None else None
        run_search(search, evaluators, should_stop=stop_ev.is_set, on_round=on_round)
        if watch is not None:
            watch.check()
        if stop_ev.is_set():
            break
        for m in live:
            mover = m["state"].to_play
            t = m["trees"][mover]
            temp = 1.0 if len(m["dirs"]) < random_steps else 0.0
            d = t.choose(temp, rng)
            m["state"].play(d)
            m["dirs"].append(d)
            for tr in m["trees"].values():
                tr.advance(d)
        if on_progress is not None:
            on_progress(live)
        finished = [m for m in live if m["state"].over]
        live = [m for m in live if not m["state"].over]
        yield from finished


def play_match(tag_a, tag_b, games, sims_a, sims_b, evaluators, stop_ev, rng, random_steps=4, watch=None):
    """Plays `games` games of A against B (alternating sides). Returns A's score in 0..1."""
    done = list(
        play_games(tag_a, tag_b, games, sims_a, sims_b, evaluators, stop_ev, rng, random_steps, watch=watch)
    )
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
