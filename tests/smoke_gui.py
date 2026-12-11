"""GUI smoke test: opens the application without a screen and clicks through the tabs.

- Training: the tab opens and draws the charts (without starting training),
- Analysis: a few steps, network analysis for a moment, undo / redo,
- Play: a full game against the simple engine, then a rematch (sides swapped) against the network,
- Match: matches in their own processes (two at once), live view of a chosen game, pause, closing and resuming, deleting.

Data goes to a temporary folder (PILKA_DATA), with a small v1 network saved at the start.
Run: .venv\\Scripts\\python tests\\smoke_gui.py   (about 1 minute)
"""

import os
import random
import sys
import tempfile
import time
import traceback
from unittest import mock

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
    from pilka.gui.tab_match import MatchTab
    from pilka.matchproc import load_matches

    mt = w.match
    w.tabs.setCurrentWidget(mt)
    mt.refresh_engines()
    select_engine(mt.combo_a, 1)
    select_engine(mt.combo_b, BASELINE)
    mt.games_sb.setValue(4)
    mt.sims_sb.setValue(8)
    mt.random_sb.setValue(2)
    mt.parallel_sb.setValue(2)
    mt.start_new()
    first = mt.run()
    check(wait(app, 180, lambda: not first.running()), "Match: the match finished")
    check(
        len(first.results) == 4 and mt.games_list.count() == 4,
        f"Match: 4 games played ({len(first.results)})",
    )
    check(first.finished() and "finished" in mt.match_list.currentItem().text(), "Match: marked as finished")
    saved = {r["id"]: r for r in load_matches()}
    check(saved.get(first.id, {}).get("status") == "finished", "Match: saved to disk")
    check("Elo" in mt.lbl_elo.text(), f"Match: Elo shown ({mt.lbl_elo.text()})")
    mt.games_list.setCurrentRow(0)
    dirs = mt.games_list.item(0).data(Qt.UserRole)
    mt._open_in_analysis()
    wait(app, 0.3)
    check(w.tabs.currentWidget() is a and a.dirs == dirs, "Match: game opened in Analysis")
    w.tabs.setCurrentWidget(mt)

    # two matches at once; the second one is watched, paused, and a chosen game is followed
    # The tiny test network loses to the simple engine in a few steps, so on a fast CI machine a match
    # can play hundreds of games in a minute: both long matches get the maximum so they never end here.
    mt.games_sb.setValue(1000)
    mt.sims_sb.setValue(40)
    mt.parallel_sb.setValue(8)
    mt.start_new()
    long1 = mt.run()
    mt.start_new()
    long2 = mt.run()
    check(mt.running_count() == 2 and long1.running(), "Match: two matches run at once")
    live0 = mt.live_updates
    check(wait(app, 60, lambda: mt.live_updates > live0), "Match: live view started")
    check(
        wait(app, 5, lambda: mt.sides_lbl.isVisible() and "#1" in mt.sides_lbl.text()),
        "Match: sides shown above the board",
    )
    check(wait(app, 30, lambda: mt.watch_combo.count() > 2), "Match: the games in progress can be chosen")
    pick = mt.watch_combo.itemData(mt.watch_combo.count() - 1)
    mt.watch_combo.setCurrentIndex(mt.watch_combo.count() - 1)
    check(
        wait(app, 10, lambda: (long2.detail or [None])[0] == pick or pick not in dict(long2.summary)),
        f"Match: the chosen game {pick + 1} is shown live",
    )
    mt.pause_or_resume()
    wait(app, 2)  # the games finish their current step
    paused_games, paused_live = len(long2.results), mt.live_updates
    wait(app, 3)
    check(len(long2.results) == paused_games, "Match: no games finish while paused")
    check("Paused" in mt.lbl_progress.text(), f"Match: pause shown ({mt.lbl_progress.text()})")
    check(mt.live_updates - paused_live <= 1, "Match: the live board stops while paused")
    mt.pause_or_resume()
    check(
        wait(app, 60, lambda: len(long2.results) > paused_games or mt.live_updates > paused_live + 1),
        f"Match: games continue after Resume ({mt.live_updates - paused_live} updates, live={mt.live_mode}, "
        f"paused={long2.paused()}, running={long2.running()}, games={len(long2.results)}, "
        f"in progress={long2.summary}, watched={(long2.detail or [None])[0]}, new={long2.detail_new})",
    )
    check(wait(app, 180, lambda: len(long2.results) > 0), "Match: a game finished during the match")
    mt.games_list.setCurrentRow(0)
    check(not mt.live_mode and mt.live_btn.isEnabled(), "Match: a picked game stops the live view")
    before = mt.live_updates
    wait(app, 1)
    check(mt.live_updates == before, "Match: the picked game stays on the board")
    mt.live_btn.click()
    check(wait(app, 30, lambda: mt.live_updates > before), "Match: Back to live view follows the games again")

    # closing the window (here: the tab) keeps both matches as unfinished; a new tab resumes one
    mt.pause_or_resume()  # paused when closed
    mt.shutdown()
    played = {long1.id: len(long1.results), long2.id: len(long2.results)}  # incl. games ended while closing
    check(not long1.running() and not long2.running(), "Match: closing stops all matches")
    saved = {r["id"]: r for r in load_matches()}
    check(
        all(saved[i]["status"] == "unfinished" and len(saved[i]["results"]) == n for i, n in played.items()),
        f"Match: unfinished matches saved with their games "
        f"({[(saved[i]['status'], len(saved[i]['results']), n) for i, n in played.items()]})",
    )
    mt2 = MatchTab()
    mt2.show()
    texts = [mt2.match_list.item(i).text() for i in range(mt2.match_list.count())]
    check(sum("can be resumed" in t for t in texts) == 2, "Match: unfinished matches listed after a restart")
    check(any("· finished" in t for t in texts), "Match: the finished match is listed as finished")
    mt2.selected = long2.id
    mt2._rebuild_match_list()
    mt2._show_selected()
    check(mt2.pause_btn.isEnabled() and "Resume" in mt2.pause_btn.text(), "Match: Resume offered")
    mt2.pause_or_resume()
    resumed = mt2.run()
    check(resumed.running(), "Match: resumed")
    n0 = len(resumed.results)
    check(wait(app, 180, lambda: len(resumed.results) > n0), "Match: the resumed match plays on")
    numbers = [r[0] for r in resumed.results]
    check(len(numbers) == len(set(numbers)), "Match: no game is played twice")
    mt2.stop_selected()
    check(wait(app, 60, lambda: not resumed.running()), "Match: a running match can be stopped")
    with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        mt2.delete_selected()
    check(resumed.id not in {r["id"] for r in load_matches()}, "Match: a deleted match is gone from the disk")
    check(mt2.match_list.count() == len(texts) - 1, "Match: and from the list")
    mt2.shutdown()
    mt2.deleteLater()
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
