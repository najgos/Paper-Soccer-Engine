"""GUI smoke test: opens the application without a screen and clicks through the tabs.

- Training: the tab opens and draws the charts (without starting training),
- Analysis: a few steps, network analysis for a moment, undo / redo,
- Play: a full game against the simple engine, then a rematch (sides swapped) against the network,
- Match: a short match of the network against the simple engine in its own process.

Data goes to a temporary folder (PILKA_DATA), with a small v1 network saved at the start.
Run: .venv\\Scripts\\python tests\\smoke_gui.py   (about 1 minute)
"""

import os
import random
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Labels contain symbols such as ⏸ that a Windows console code page cannot print.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
# Only the main process creates the folder. Processes started by the GUI (spawn) import this file
# again as "__mp_main__"; they inherit PILKA_DATA and must not switch to a new, empty folder.
if __name__ == "__main__":
    TMP = tempfile.TemporaryDirectory()
    os.environ["PILKA_DATA"] = TMP.name  # before importing pilka.config
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, ROOT)

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from pilka import config  # noqa: E402

ERRORS = []


def excepthook(etype, value, tb):
    ERRORS.append("".join(traceback.format_exception(etype, value, tb)))
    sys.__excepthook__(etype, value, tb)


def check(cond, msg):
    if not cond:
        print(f"FAIL: {msg}")
        for e in ERRORS:
            print(e)
        sys.exit(1)
    print(f"ok: {msg}")


def wait(app, seconds, until=None):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if until and until():
            return True
        time.sleep(0.01)
    return until() if until else True


def select_engine(combo, key):
    i = combo.findData(key)
    check(i >= 0, f"engine {key} is listed")
    combo.setCurrentIndex(i)


def play_game(app, tab, rng, timeout=180):
    tab.new_game()
    end = time.time() + timeout
    while tab.phase != "over" and time.time() < end:
        wait(app, 0.05)
        if tab.phase == "user":
            tab.user_step(rng.choice(tab.board.state.legal_moves()))
    return tab.phase == "over"


def main():
    sys.excepthook = excepthook
    config.ensure_dirs()
    import torch

    from pilka.engine import BASELINE
    from pilka.model import PilkaNet, save_model_file

    torch.manual_seed(0)
    save_model_file(PilkaNet(16, 1), os.path.join(config.VERSIONS_DIR, "net_v0001.pt"), {"version": 1})

    app = QApplication([])
    from PySide6.QtWidgets import QMessageBox

    # Message boxes would wait forever without a screen: record them as errors instead.
    def message_box(_parent, title, text, *_args, **_kw):
        ERRORS.append(f"message box '{title}': {text}")

    QMessageBox.warning = QMessageBox.critical = staticmethod(message_box)
    from pilka.gui.app import MainWindow

    w = MainWindow()
    w.resize(1600, 950)
    w.show()
    wait(app, 0.5)
    rng = random.Random(1)

    # --- Training ---
    w.tabs.setCurrentWidget(w.training)
    wait(app, 0.3)
    check(not w.training.manager.running, "Training tab open, training did not start by itself")

    # --- Analysis ---
    a = w.analysis
    w.tabs.setCurrentWidget(a)
    a.refresh_engines()
    select_engine(a.engine_combo, 1)
    wait(app, 0.5)
    for _ in range(6):
        a.play(rng.choice(a.board.state.legal_moves()))
    check(len(a.dirs) == 6, "Analysis: 6 steps on the board")
    a.analyze_btn.setChecked(True)
    check(wait(app, 15, lambda: a.table.rowCount() > 0), "Analysis: move table filled by the network")
    a.undo()
    a.undo()
    check(len(a.dirs) == 4, "Analysis: two steps undone")
    a.redo_step()
    check(len(a.dirs) == 5, "Analysis: one step redone")
    a.analyze_btn.setChecked(False)
    wait(app, 0.3)

    # --- Play ---
    p = w.play
    w.tabs.setCurrentWidget(p)
    p.time_slider.setValue(p.time_slider.minimum())
    p.feedback_cb.setChecked(True)
    select_engine(p.engine_combo, BASELINE)
    check(play_game(app, p, rng), "Play: full game against the simple engine")
    check(len(p.dirs) > 0 and p.board.state.over, f"Play: game finished after {len(p.dirs)} steps")
    select_engine(p.engine_combo, 1)
    side_before = p.side_combo.currentIndex()
    p.rematch()
    check(p.side_combo.currentIndex() != side_before, "Play: rematch swaps sides")
    end = time.time() + 180
    while p.phase != "over" and time.time() < end:
        wait(app, 0.05)
        if p.phase == "user":
            p.user_step(rng.choice(p.board.state.legal_moves()))
    check(p.phase == "over", "Play: full game against the network (rematch)")

    # --- Match ---
    mt = w.match
    w.tabs.setCurrentWidget(mt)
    mt.refresh_engines()
    select_engine(mt.combo_a, 1)
    select_engine(mt.combo_b, BASELINE)
    mt.games_sb.setValue(4)
    mt.sims_sb.setValue(8)
    mt.random_sb.setValue(2)
    mt.parallel_sb.setValue(2)
    history_before = mt.history.count()
    mt.start()
    check(wait(app, 180, lambda: not mt.running()), "Match: the match finished")
    check(len(mt.results) == 4 and mt.games_list.count() == 4, f"Match: 4 games played ({len(mt.results)})")
    check(mt.history.count() == history_before + 1, "Match: result added to the history")
    check(os.path.exists(os.path.join(config.DATA, "matches.jsonl")), "Match: history saved to disk")
    check("Elo" in mt.lbl_elo.text(), f"Match: Elo shown ({mt.lbl_elo.text()})")
    check(mt.live_updates > 0, f"Match: live board updated ({mt.live_updates} times)")
    mt.games_list.setCurrentRow(0)
    dirs = mt.games_list.item(0).data(Qt.UserRole)
    mt._open_in_analysis()
    wait(app, 0.3)
    check(w.tabs.currentWidget() is a and a.dirs == dirs, "Match: game opened in Analysis")
    w.tabs.setCurrentWidget(mt)
    mt.games_sb.setValue(40)
    mt.sims_sb.setValue(40)
    mt.start()
    check(wait(app, 60, lambda: mt.live_updates > 0), "Match: live view started")
    check(mt.sides_lbl.isVisible() and "#1" in mt.sides_lbl.text(), "Match: sides shown above the board")
    mt.toggle_pause()
    wait(app, 2)  # the games finish their current step
    paused_games, paused_live = len(mt.results), mt.live_updates
    wait(app, 3)
    check(len(mt.results) == paused_games, "Match: no games finish while paused")
    check("Paused" in mt.lbl_progress.text(), f"Match: pause shown ({mt.lbl_progress.text()})")
    check(mt.live_updates - paused_live <= 1, "Match: the live board stops while paused")
    mt.toggle_pause()
    check(wait(app, 30, lambda: mt.live_updates > paused_live + 2), "Match: games continue after Resume")
    mt.stop()
    check(wait(app, 60, lambda: not mt.running()), "Match: a running match can be stopped")
    a.analyze_btn.setChecked(False)

    w.close()
    wait(app, 0.5)
    check(not ERRORS, "no exceptions in the GUI")
    check(not os.path.exists(os.path.join(config.DATA, "error.log")), "no error.log")
    print("GUI SMOKE TEST: OK")


if __name__ == "__main__":
    try:
        main()
    finally:
        try:
            TMP.cleanup()
        except OSError:
            pass  # Windows: a file may still be open
