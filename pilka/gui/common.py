"""Shared GUI parts: running the engine in the background and choosing the engine."""

import threading
import traceback

from PySide6.QtCore import QObject, Signal

from ..engine import Engine, available_engines, win_percent
from ..game import DIR_ARROWS, P1, split_into_turns


class EngineRunner(QObject):
    """Runs Engine.think in a separate thread; results arrive as signals in the GUI thread."""

    progress = Signal(object)  # (job_no, info)
    finished = Signal(object)  # (job_no, info)
    error = Signal(str)

    def __init__(self):
        super().__init__()
        self.engine = None
        self.key = None
        self.thread = None
        self.stop_ev = threading.Event()
        self.job = 0

    def set_engine(self, key):
        self.stop()
        if key != self.key or self.engine is None:
            self.engine = Engine(key)
            self.key = key

    def start(self, dirs, max_time, progress_every=0.25):
        self.stop()
        self.job += 1
        job = self.job
        ev = threading.Event()
        self.stop_ev = ev
        self.thread = threading.Thread(
            target=self._run, args=(list(dirs), max_time, job, ev, progress_every), daemon=True
        )
        self.thread.start()
        return job

    def _run(self, dirs, max_time, job, ev, every):
        try:
            info = self.engine.think(
                dirs,
                max_time=max_time,
                stop_event=ev,
                progress=lambda i: self.progress.emit((job, i)),
                progress_every=every,
            )
            self.finished.emit((job, info))
        except Exception:
            self.error.emit(traceback.format_exc())

    def stop(self):
        if self.thread is not None and self.thread.is_alive():
            self.stop_ev.set()
            self.thread.join()
        self.thread = None

    def busy(self):
        return self.thread is not None and self.thread.is_alive()


def fill_engine_combo(combo, keep=None):
    combo.blockSignals(True)
    combo.clear()
    sel = 0
    for i, (key, label) in enumerate(available_engines()):
        combo.addItem(label, key)
        if key == keep:
            sel = i
    combo.setCurrentIndex(sel)
    combo.blockSignals(False)


def arrows_text(dirs):
    return " ".join(DIR_ARROWS[d] for d in dirs) if dirs else "—"


def turns_lines(dirs):
    out = []
    for i, (who, steps) in enumerate(split_into_turns(dirs), 1):
        out.append((f"{i}. {'#1' if who == P1 else '#2'}: {arrows_text(steps)}", steps))
    return out


def value_text(value, to_play):
    """Evaluation in percent for both players."""
    p = win_percent(value)
    p1 = p if to_play == P1 else 100 - p
    return f"#1: {p1:.0f}%   #2: {100 - p1:.0f}%"
