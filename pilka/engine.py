"""Silnik do analizy i gry w okienku: jedno drzewo MCTS, przeszukiwanie z limitem czasu.

Działa w procesie okienka (w osobnym wątku), z własną kopią sieci na GPU
albo z prostym silnikiem bez sieci.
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
    """Lista (klucz, opis) silników do wyboru w okienku."""
    out = []
    if os.path.exists(config.CHECKPOINT):
        out.append((LATEST, "Najnowsza sieć (z treningu)"))
    for path in sorted(glob.glob(os.path.join(config.VERSIONS_DIR, "net_v*.pt")), reverse=True):
        v = int(os.path.basename(path)[5:9])
        out.append((v, f"Wersja v{v}"))
    out.append((BASELINE, "Prosty silnik (bez sieci)"))
    return out


def version_path(v):
    return os.path.join(config.VERSIONS_DIR, f"net_v{v:04d}.pt")


def get_evaluator(key):
    """Zwraca funkcję oceniającą dla danego silnika (sieci ładowane raz i trzymane w pamięci)."""
    if key == BASELINE:
        return heuristic_evaluator
    import torch  # import tutaj: prosty silnik nie potrzebuje torch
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
        """Ustawia drzewo na pozycję po krokach `dirs`, wykorzystując wcześniejsze obliczenia."""
        dirs = list(dirs)
        if self.tree is not None and dirs[:len(self.tree_dirs)] == self.tree_dirs:
            for d in dirs[len(self.tree_dirs):]:
                self.tree.advance(d)
        else:
            state, _ = replay(dirs)
            self.tree = Tree(state, key="e")
        self.tree_dirs = dirs

    def think(self, dirs, max_time=2.0, max_sims=10**9, stop_event=None, progress=None, progress_every=0.25):
        """Szuka do upływu max_time sekund (albo max_sims symulacji, albo stop_event).

        progress(info) jest wołane co progress_every sekund. Zwraca końcowe info.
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

        run_search([tree], {"e": self.evaluator}, c_puct=self.c_puct, leaves_per_tree=leaves,
                   should_stop=should_stop)
        return self.info(tree.root.n - start_n, time.perf_counter() - start)

    def info(self, sims, elapsed):
        tree = self.tree
        r = tree.root
        return {
            "sims": sims,
            "total": r.n,
            "nps": sims / elapsed if elapsed > 0 else 0.0,
            "value": r.q_value(),              # dla gracza na ruchu, -1..1
            "to_play": r.to_play,
            "stats": tree.stats() if r.expanded else [],
            "pv": tree.pv(),
            "best_move": tree.best_full_move(),
            "best": tree.choose(0.0) if r.expanded and r.legal else None,
            "dirs": list(self.tree_dirs),
        }


def win_percent(value):
    return 50.0 * (value + 1.0)
