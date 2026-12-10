"""Uruchamianie i zatrzymywanie treningu (procesy: serwer GPU, procesy grające, mecze kontrolne).

Używane przez okienko, ale można też trenować bez okienka:
    .venv\\Scripts\\python -m pilka.training --minutes 30
"""

import multiprocessing as mp
import queue
import time

from . import config


class TrainingManager:
    def __init__(self):
        self.procs = []
        self.stop_ev = None
        self.server = None
        self.running = False

    def start(self, settings):
        if self.running:
            return
        config.ensure_dirs()
        ctx = mp.get_context("spawn")
        n_workers = int(settings["workers"])
        n_clients = n_workers + 1  # + proces meczów kontrolnych
        self.stop_ev = ctx.Event()
        self.req_q = ctx.Queue()
        self.resp_qs = [ctx.Queue() for _ in range(n_clients)]
        self.game_q = ctx.Queue()
        self.stat_q = ctx.Queue(maxsize=1000)
        self.live_q = ctx.Queue(maxsize=500)
        self.eval_q = ctx.Queue()

        from .evalproc import eval_main
        from .selfplay import worker_main
        from .server import server_main

        self.server = ctx.Process(
            target=server_main,
            name="pilka-server",
            args=(
                settings,
                self.req_q,
                self.resp_qs,
                self.game_q,
                self.stat_q,
                self.eval_q,
                self.stop_ev,
                n_clients,
            ),
            daemon=True,
        )
        self.server.start()
        self.procs = [self.server]
        for wid in range(n_workers):
            p = ctx.Process(
                target=worker_main,
                name=f"pilka-worker-{wid}",
                args=(wid, settings, self.req_q, self.resp_qs[wid], self.game_q, self.live_q, self.stop_ev),
                daemon=True,
            )
            p.start()
            self.procs.append(p)
        p = ctx.Process(
            target=eval_main,
            name="pilka-eval",
            args=(
                n_workers,
                settings,
                self.req_q,
                self.resp_qs[n_workers],
                self.game_q,
                self.eval_q,
                self.stop_ev,
            ),
            daemon=True,
        )
        p.start()
        self.procs.append(p)
        self.running = True
        self.stopping = False

    def request_stop(self):
        if self.running and self.stop_ev is not None:
            self.stop_ev.set()
            self.stopping = True

    def poll(self):
        """Zwraca (komunikaty statystyk, komunikaty podglądu) od ostatniego wywołania."""
        stats, live = [], []
        if not self.procs:
            return stats, live
        for q, out in ((self.stat_q, stats), (self.live_q, live)):
            for _ in range(2000):
                try:
                    out.append(q.get_nowait())
                except (queue.Empty, OSError, ValueError):
                    break
        if self.running and self.server is not None and not self.server.is_alive():
            self._cleanup()
        return stats, live

    def wait_stopped(self, timeout=40):
        """Blokuje do zakończenia procesów (zbierając komunikaty, żeby kolejki się nie zapchały)."""
        end = time.time() + timeout
        msgs = []
        while self.running and time.time() < end:
            s, _ = self.poll()
            msgs.extend(s)
            time.sleep(0.05)
        if self.running:
            for p in self.procs:
                if p.is_alive():
                    p.terminate()
            self._cleanup()
        return msgs

    def _cleanup(self):
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.procs = []
        self.running = False
        self.stopping = False


def _cli():
    import argparse

    ap = argparse.ArgumentParser(description="Trening PilkaAI bez okienka")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--set", nargs="*", default=[], help="np. workers=2 sims=50")
    a = ap.parse_args()
    settings = config.load_settings()
    for kv in a.set:
        k, v = kv.split("=", 1)
        if isinstance(config.DEFAULTS[k], (int, float)):
            settings[k] = float(v) if "." in v else int(v)
        else:
            settings[k] = v
    m = TrainingManager()
    m.start(settings)
    end = time.time() + a.minutes * 60
    last_print = 0
    try:
        while time.time() < end and m.running:
            stats, _ = m.poll()
            for s in stats:
                if s["type"] in ("status", "error"):
                    print(s["text"], flush=True)
                elif s["type"] == "stats" and time.time() - last_print > 10:
                    last_print = time.time()
                    print(
                        {
                            k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in s.items()
                            if k != "type"
                        },
                        flush=True,
                    )
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("Ctrl+C — zatrzymuję i zapisuję…", flush=True)
    m.request_stop()
    for s in m.wait_stopped():
        if s["type"] in ("status", "error"):
            print(s["text"], flush=True)


if __name__ == "__main__":
    _cli()
