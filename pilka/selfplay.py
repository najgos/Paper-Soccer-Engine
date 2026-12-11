"""Self-play process: plays dozens of games of the network against itself at once.

It does not load torch — it asks the GPU server for position evaluations through a queue.
Every finished game goes to the server (which saves it to disk and trains the network on it).
"""

import queue
import random
import time

import numpy as np

from .encoding import actual_to_canonical, canonical_to_actual, encode, encode_batch
from .game import State
from .mcts import Tree, add_dirichlet_noise, expand, run_search


def lower_priority():
    """Lowers the process priority so the computer stays usable during training."""
    try:
        import ctypes

        BELOW_NORMAL = 0x00004000
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL)
    except Exception:
        pass


class ParentWatch:
    """If the main program disappears (e.g. the window crashes), the process stops by itself (with a save)."""

    def __init__(self, stop_ev):
        import multiprocessing as mp

        self.parent = mp.parent_process()
        self.stop_ev = stop_ev
        self.last = 0.0

    def check(self):
        now = time.time()
        if now - self.last > 1.0:
            self.last = now
            if self.parent is not None and not self.parent.is_alive():
                self.stop_ev.set()


class RemoteEvaluator:
    """Evaluator that sends positions to the GPU server and waits for the answer."""

    def __init__(self, cid, tag, req_q, resp_q, stop_ev):
        self.cid, self.tag = cid, tag
        self.req_q, self.resp_q, self.stop_ev = req_q, resp_q, stop_ev

    def __call__(self, states):
        planes = encode_batch(states)
        self.req_q.put((self.cid, self.tag, planes))
        while True:
            try:
                probs, vals = self.resp_q.get(timeout=0.5)
                break
            except queue.Empty:
                if self.stop_ev.is_set():
                    return [np.ones(8, np.float32)] * len(states), [0.0] * len(states)
        priors = [canonical_to_actual(probs[i], s.to_play) for i, s in enumerate(states)]
        return priors, vals.tolist()


class Slot:
    """One game played by a self-play process."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.tree = Tree(State(), key="cur")
        self.dirs = []
        self.planes, self.pis, self.movers, self.pi_steps = [], [], [], []
        self.qs = []  # MCTS root evaluation for the player to move (part of the value target)
        self.noised = False
        self.started = time.time()


def worker_main(wid, settings, req_q, resp_q, game_q, live_q, stop_ev):
    lower_priority()
    rng = random.Random()
    ev = RemoteEvaluator(wid, "cur", req_q, resp_q, stop_ev)
    evaluators = {"cur": ev}
    K = settings["games_per_worker"]
    sims = settings["sims"]
    temp_steps = settings["temp_steps"]
    alpha, eps, c_puct = settings["dirichlet_alpha"], settings["dirichlet_eps"], settings["c_puct"]
    slots = [Slot() for _ in range(K)]
    game_no = [0]
    last_live = [0.0]
    watch = ParentWatch(stop_ev)

    def send_live(force=False):
        watch.check()
        now = time.time()
        if not force and now - last_live[0] < 0.25:
            return
        last_live[0] = now
        s = slots[0]
        r = s.tree.root
        try:
            live_q.put_nowait(
                ("live", wid, game_no[0], list(s.dirs), s.tree.visit_policy(), r.q_value(), r.to_play, r.n)
            )
        except queue.Full:
            pass

    try:
        while not stop_ev.is_set():
            # 1. Evaluate unexpanded roots in one batch and add Dirichlet noise (exploration).
            need = [s for s in slots if not s.tree.root.expanded and len(s.tree.root.legal) > 1]
            if need:
                priors, vals = ev([s.tree.root.state for s in need])
                for s, p, v in zip(need, priors, vals, strict=True):
                    expand(s.tree.root, p, v)
            for s in slots:
                if not s.noised and s.tree.root.expanded:
                    add_dirichlet_noise(s.tree.root, alpha, eps, rng)
                    s.noised = True
            # 2. Simulations in all games that have a choice (more than 1 move).
            search = []
            for s in slots:
                if len(s.tree.root.legal) > 1:
                    s.tree.target = sims
                    search.append(s.tree)
            run_search(search, evaluators, c_puct=c_puct, should_stop=stop_ev.is_set, on_round=send_live)
            if stop_ev.is_set():
                break
            # 3. Every game plays one step.
            for i, s in enumerate(slots):
                r = s.tree.root
                if len(r.legal) == 1:
                    d = r.legal[0]  # forced move: not recorded for learning
                else:
                    pi = np.array(s.tree.visit_policy(), np.float32)
                    s.planes.append(encode(r.state))
                    s.pis.append(actual_to_canonical(pi, r.to_play))
                    s.movers.append(r.to_play)
                    s.pi_steps.append(len(s.dirs))
                    s.qs.append(r.q_value())
                    temp = 1.0 if len(s.dirs) < temp_steps else 0.0
                    d = s.tree.choose(temp, rng)
                s.tree.advance(d)
                s.dirs.append(d)
                s.noised = False
                end = s.tree.root.state
                if end.winner is not None:
                    _finish(wid, s, end, game_q)
                    if i == 0:
                        try:
                            live_q.put_nowait(("end", wid, game_no[0], list(s.dirs), end.winner, end.reason))
                        except queue.Full:
                            pass
                        game_no[0] += 1
                    s.reset()
            send_live()
    finally:
        game_q.put(("bye", wid))
        live_q.cancel_join_thread()
        req_q.cancel_join_thread()


def _finish(wid, slot, end, game_q):
    if slot.planes:
        zs = np.array([1.0 if m == end.winner else -1.0 for m in slot.movers], np.float32)
        planes = np.stack(slot.planes)
        pis = np.stack(slot.pis).astype(np.float32)
        qs = np.array(slot.qs, np.float32)
    else:
        zs = np.zeros(0, np.float32)
        planes = np.zeros((0,), np.uint8)
        pis = np.zeros((0, 8), np.float32)
        qs = np.zeros(0, np.float32)
    game_q.put(("game", wid, list(slot.dirs), end.winner, end.reason, slot.pi_steps, planes, pis, zs, qs))
