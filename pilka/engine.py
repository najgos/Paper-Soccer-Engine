"""Engine for analysis and play in the GUI: one MCTS tree, time-limited search.

Runs in the GUI process (in a separate thread), with its own copy of the network on the GPU
or with the simple engine without a network.
"""

import glob
import os
import threading
import time

from . import config
from .baseline import heuristic_evaluator
from .game import replay
from .mcts import Tree, run_search

BASELINE = "baseline"
LATEST = "latest"

_model_cache = {}
_cache_lock = threading.Lock()


def available_engines():
    """List of (key, label) engines to choose from in the GUI."""
    out = []
    if os.path.exists(config.CHECKPOINT):
        out.append((LATEST, "Latest network (from training)"))
    for path in sorted(glob.glob(os.path.join(config.VERSIONS_DIR, "net_v*.pt")), reverse=True):
        v = int(os.path.basename(path)[5:9])
        out.append((v, f"Version v{v}"))
    out.append((BASELINE, "Simple engine (no network)"))
    return out


def version_path(v):
    return os.path.join(config.VERSIONS_DIR, f"net_v{v:04d}.pt")


def get_evaluator(key):
    """Returns the evaluation function for an engine (networks are loaded once and kept in memory)."""
    if key == BASELINE:
        return heuristic_evaluator
    from .model import NetEvaluator, load_model_file, pick_device

    path = config.CHECKPOINT if key == LATEST else version_path(key)
    mtime = os.path.getmtime(path)
    with _cache_lock:
        cached = _model_cache.get(key)
        if cached is None or cached[0] != mtime:
            device = pick_device()
            model, _ = load_model_file(path, device)
            cached = (mtime, NetEvaluator(model, device))
            _model_cache[key] = cached
    return cached[1]


class Engine:
    def __init__(self, key=BASELINE):
        self.key = key
        self.evaluator = get_evaluator(key)
        self.tree = None
        self.tree_dirs = None
        self.c_puct = 1.5

    def sync(self, dirs):
        """Moves the tree to the position after steps `dirs`, reusing earlier computation."""
        dirs = list(dirs)
        if self.tree is not None and dirs[: len(self.tree_dirs)] == self.tree_dirs:
            for d in dirs[len(self.tree_dirs) :]:
                self.tree.advance(d)
        else:
            state, _ = replay(dirs)
            self.tree = Tree(state, key="e")
        self.tree_dirs = dirs

    def think(self, dirs, max_time=2.0, max_sims=10**9, stop_event=None, progress=None, progress_every=0.25):
        """Searches until max_time seconds pass (or max_sims simulations, or stop_event).

        progress(info) is called every progress_every seconds. Returns the final info.
        """
        self.sync(dirs)
        tree = self.tree
        if tree.root.terminal:
            return self.info(0, 0.0)
        start = time.perf_counter()
        start_n = tree.root.n
        last = [start]
        tree.target = tree.root.n + max_sims
        leaves = 1 if self.key == BASELINE else 16

        def should_stop():
            now = time.perf_counter()
            if progress is not None and now - last[0] >= progress_every:
                last[0] = now
                progress(self.info(tree.root.n - start_n, now - start))
            return (now - start >= max_time) or (stop_event is not None and stop_event.is_set())

        run_search(
            [tree], {"e": self.evaluator}, c_puct=self.c_puct, leaves_per_tree=leaves, should_stop=should_stop
        )
        return self.info(tree.root.n - start_n, time.perf_counter() - start)

    def info(self, sims, elapsed):
        tree = self.tree
        r = tree.root
        return {
            "sims": sims,
            "total": r.n,
            "nps": sims / elapsed if elapsed > 0 else 0.0,
            "value": r.q_value(),  # for the player to move, -1..1
            "to_play": r.to_play,
            "stats": tree.stats() if r.expanded else [],
            "pv": tree.pv(),
            "best_move": tree.best_full_move(),
            "best": tree.choose(0.0) if r.expanded and r.legal else None,
            "dirs": list(self.tree_dirs),
        }


def win_percent(value):
    return 50.0 * (value + 1.0)
