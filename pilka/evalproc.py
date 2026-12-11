"""Evaluation matches: the new network version against several older versions and the simple engine.

Started automatically after every new version is saved. Each new version plays the versions
1, 3 and 6 back (setting eval_opponents). The Elo of every version is then fitted to all these
results together (fit_elo, v0 = 0 Elo). Comparing only with the previous version, as before,
added up the error of every step; a match against an older version checks the whole gap at once.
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
    leaves=None,
):
    """Plays `games` games of A against B (A alternates sides: #1 in even games, #2 in odd ones).

    At most `parallel` games are in progress at once (all of them if None), so their positions go to
    the network in shared batches. Yields every finished game as a dict with "index", "side_a",
    "state" and "dirs". Stops early when stop_ev is set.
    on_progress(live_games) is called during the search and after every step (for a live view).
    While pause_ev is set, the games wait between steps (no search is cut short).
    indices: which game numbers to play (default: 0..games-1), e.g. the ones left when a match is resumed.
    leaves: {tag: leaves per search round} (see run_search; default 1 for every engine).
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
        run_search(
            search, evaluators, leaves_per_tree=leaves or 1, should_stop=stop_ev.is_set, on_round=on_round
        )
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


def play_match(
    tag_a, tag_b, games, sims_a, sims_b, evaluators, stop_ev, rng, random_steps=4, watch=None, leaves=None
):
    """Plays `games` games of A against B (alternating sides). Returns A's score in 0..1."""
    done = list(
        play_games(
            tag_a,
            tag_b,
            games,
            sims_a,
            sims_b,
            evaluators,
            stop_ev,
            rng,
            random_steps,
            watch=watch,
            leaves=leaves,
        )
    )
    if not done:
        return None
    return sum(1.0 for m in done if m["state"].winner == m["side_a"]) / len(done)


def elo_diff(score):
    s = min(max(score, 0.03), 0.97)
    return 400.0 * math.log10(s / (1.0 - s))


def eval_opponents(v, offsets):
    """The older versions version v plays in its evaluation (offsets = how many versions back)."""
    return sorted({v - o for o in offsets if o > 0 and v - o >= 0}, reverse=True)


def match_results(entry, default_games=20):
    """[[opponent, score, games], ...] of one entry of the Elo history.

    Entries from older versions of the program only have "prev" (the score against v-1).
    """
    if entry.get("vs") is not None:
        return entry["vs"]
    if entry.get("prev") is not None:
        return [[entry["v"] - 1, entry["prev"], default_games]]
    return []


def fit_elo(entries, default_games=20):
    """Elo of every version that best explains all evaluation results together (v0 = 0).

    The Bradley-Terry / Elo model: A scores 1 / (1 + 10^(-(Ra - Rb) / 400)) against B on average.
    Every result counts with its number of games plus one virtual draw, so a 20:0 score does not
    give an infinite difference. Solved by Newton steps on one version at a time.
    """
    k = math.log(10) / 400.0
    links = {}  # version -> [(opponent, score, games)] from that version's point of view
    for e in entries:
        for o, score, n in match_results(e, default_games):
            s = (score * n + 0.5) / (n + 1)
            links.setdefault(e["v"], []).append((o, s, n + 1))
            links.setdefault(o, []).append((e["v"], 1.0 - s, n + 1))
    elo = {v: 0.0 for v in links}
    elo[0] = 0.0
    order = sorted(links)
    for _ in range(500):
        biggest = 0.0
        for v in order:
            if v == 0:
                continue
            g = h = 0.0
            for o, s, n in links[v]:
                p = 1.0 / (1.0 + 10.0 ** (-(elo[v] - elo[o]) / 400.0))
                g += n * (s - p) * k
                h += n * p * (1.0 - p) * k * k
            step = max(-400.0, min(400.0, g / h)) if h > 0 else 0.0
            elo[v] += step
            biggest = max(biggest, abs(step))
        if biggest < 0.01:
            break
    return elo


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
            n, sims = settings["eval_games"], settings["eval_sims"]
            evaluators = {"base": heuristic_evaluator}
            results = []
            # Networks: several leaves per request, since every request waits in the server's queue
            # behind the self-play batches. The simple engine runs here, so it keeps 1 (as in Analysis).
            leaves = {}
            for o in [v, *eval_opponents(v, settings["eval_opponents"])]:
                evaluators[o] = RemoteEvaluator(cid, o, req_q, resp_q, stop_ev)
                leaves[o] = settings["eval_leaves"]
            for o in eval_opponents(v, settings["eval_opponents"]):
                score = play_match(v, o, n, sims, sims, evaluators, stop_ev, rng, watch=watch, leaves=leaves)
                if score is None:
                    break
                results.append([o, score, n])
            s_base = play_match(
                v,
                "base",
                n,
                sims,
                settings["baseline_sims"],
                evaluators,
                stop_ev,
                rng,
                watch=watch,
                leaves=leaves,
            )
            if s_base is None or stop_ev.is_set():
                break  # interrupted — the match will be replayed after a resume
            game_q.put(("eval", v, results, s_base))
    finally:
        game_q.put(("bye", cid))
        req_q.cancel_join_thread()
