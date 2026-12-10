"""Test dymny okna: otwiera aplikację bez ekranu i klika po zakładkach.

- Trening: zakładka się otwiera i rysuje wykresy (bez startu treningu),
- Analiza: kilka kroków, analiza siecią przez chwilę, cofnij / ponów,
- Graj: pełna partia z prostym silnikiem, potem rewanż (zamiana stron) z siecią.

Dane idą do folderu tymczasowego (PILKA_DATA), z małą siecią v1 zapisaną na start.
Uruchomienie: .venv\\Scripts\\python tests\\smoke_gui.py   (około 1 minuty)
"""

import os
import random
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.TemporaryDirectory()
os.environ["PILKA_DATA"] = TMP.name  # przed importem pilka.config
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, ROOT)

from PySide6.QtWidgets import QApplication  # noqa: E402

from pilka import config  # noqa: E402

ERRORS = []


def excepthook(etype, value, tb):
    ERRORS.append("".join(traceback.format_exception(etype, value, tb)))
    sys.__excepthook__(etype, value, tb)


def check(cond, msg):
    if not cond:
        print(f"BŁĄD: {msg}")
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
    check(i >= 0, f"silnik {key} na liście")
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
    from pilka.gui.app import MainWindow

    w = MainWindow()
    w.resize(1600, 950)
    w.show()
    wait(app, 0.5)
    rng = random.Random(1)

    # --- Trening ---
    w.tabs.setCurrentWidget(w.training)
    wait(app, 0.3)
    check(not w.training.manager.running, "zakładka Trening otwarta, trening nie ruszył sam")

    # --- Analiza ---
    a = w.analysis
    w.tabs.setCurrentWidget(a)
    a.refresh_engines()
    select_engine(a.engine_combo, 1)
    wait(app, 0.5)
    for _ in range(6):
        a.play(rng.choice(a.board.state.legal_moves()))
    check(len(a.dirs) == 6, "Analiza: 6 kroków na planszy")
    a.analyze_btn.setChecked(True)
    check(wait(app, 15, lambda: a.table.rowCount() > 0), "Analiza: tabela ruchów wypełniona przez sieć")
    a.undo()
    a.undo()
    check(len(a.dirs) == 4, "Analiza: cofnięcie dwóch kroków")
    a.redo_step()
    check(len(a.dirs) == 5, "Analiza: ponowienie kroku")
    a.analyze_btn.setChecked(False)
    wait(app, 0.3)

    # --- Graj ---
    p = w.play
    w.tabs.setCurrentWidget(p)
    p.time_slider.setValue(p.time_slider.minimum())
    p.feedback_cb.setChecked(True)
    select_engine(p.engine_combo, BASELINE)
    check(play_game(app, p, rng), "Graj: pełna partia z prostym silnikiem")
    check(len(p.dirs) > 0 and p.board.state.over, f"Graj: partia skończona po {len(p.dirs)} krokach")
    select_engine(p.engine_combo, 1)
    side_before = p.side_combo.currentIndex()
    p.rematch()
    check(p.side_combo.currentIndex() != side_before, "Graj: rewanż zamienia strony")
    end = time.time() + 180
    while p.phase != "over" and time.time() < end:
        wait(app, 0.05)
        if p.phase == "user":
            p.user_step(rng.choice(p.board.state.legal_moves()))
    check(p.phase == "over", "Graj: pełna partia z siecią (rewanż)")

    w.close()
    wait(app, 0.5)
    check(not ERRORS, "brak wyjątków w okienku")
    check(not os.path.exists(os.path.join(config.DATA, "error.log")), "brak error.log")
    print("TEST DYMNY OKNA: OK")


if __name__ == "__main__":
    try:
        main()
    finally:
        try:
            TMP.cleanup()
        except OSError:
            pass  # Windows: plik może być jeszcze otwarty
