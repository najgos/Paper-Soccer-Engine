"""Match tab: two engines (network versions or the simple engine) play a series of games against each other."""

import multiprocessing as mp
import queue
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..game import P1
from ..matchproc import elo_estimate, engine_label, load_results, match_main, save_result
from .board import REASONS, BoardWidget
from .common import fill_engine_combo

PARALLEL = 32  # games in progress at once (their positions share network batches)


def elo_text(wins, games):
    """Elo difference with its 95% range; with all games won (or lost) only a bound is known."""
    elo, lo, hi = elo_estimate(wins, games)
    if wins == games:
        return f"at least {lo:+.0f} Elo (95% certain)"
    if wins == 0:
        return f"at most {hi:+.0f} Elo (95% certain)"
    return f"{elo:+.0f} Elo   (95% certain: {lo:+.0f} … {hi:+.0f})"


def result_line(r):
    """One line of the match history."""
    stopped = " (stopped)" if r.get("stopped") else ""
    return (
        f"{r['a']} – {r['b']}: {r['wins_a']}:{r['games'] - r['wins_a']}{stopped}   "
        f"{elo_text(r['wins_a'], r['games'])},  {r['sims']} sims"
    )


class MatchTab(QWidget):
    openInAnalysis = Signal(object)  # list of steps

    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc = None
        self.out_q = None
        self.stop_ev = None
        self.results = []  # (index, a_won, side_a, dirs, reason)
        self.spec = None
        self.started = 0.0

        self.board = BoardWidget(interactive=False)

        side = QVBoxLayout()
        g = QGroupBox("Match settings")
        form = QFormLayout(g)
        self.combo_a = QComboBox()
        self.combo_b = QComboBox()
        refresh = QPushButton("↻ Refresh the list of network versions")
        refresh.clicked.connect(self.refresh_engines)
        form.addRow("Engine A:", self.combo_a)
        form.addRow("Engine B:", self.combo_b)
        form.addRow(refresh)
        self.games_sb = QSpinBox()
        self.games_sb.setRange(2, 1000)
        self.games_sb.setSingleStep(10)
        self.games_sb.setValue(100)
        self.games_sb.setToolTip("Each engine plays half of the games as #1 and half as #2.")
        self.sims_sb = QSpinBox()
        self.sims_sb.setRange(8, 1600)
        self.sims_sb.setSingleStep(25)
        self.sims_sb.setValue(200)
        self.sims_sb.setToolTip("MCTS simulations each engine runs before every step (the same for both).")
        self.random_sb = QSpinBox()
        self.random_sb.setRange(0, 30)
        self.random_sb.setValue(4)
        self.random_sb.setToolTip(
            "The first steps of every game are drawn at random from the search results,\n"
            "so the games differ (without it, the same engines would repeat the same game)."
        )
        form.addRow("Games:", self.games_sb)
        form.addRow("Simulations per step:", self.sims_sb)
        form.addRow("Random opening steps:", self.random_sb)
        self.start_btn = QPushButton("▶ Start match")
        self.start_btn.clicked.connect(self.toggle)
        form.addRow(self.start_btn)
        note = QLabel("Uses the graphics card. If training runs at the same time, both are slower.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #666;")
        form.addRow(note)
        side.addWidget(g)

        rg = QGroupBox("Result")
        rl = QVBoxLayout(rg)
        self.lbl_score = QLabel("—")
        self.lbl_score.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.lbl_elo = QLabel("")
        self.lbl_elo.setStyleSheet("font-size: 14px;")
        self.lbl_verdict = QLabel("")
        self.lbl_sides = QLabel("")
        self.lbl_progress = QLabel("")
        for w in (self.lbl_score, self.lbl_elo, self.lbl_verdict, self.lbl_sides, self.lbl_progress):
            w.setWordWrap(True)
            rl.addWidget(w)
        side.addWidget(rg)

        gg = QGroupBox("Games (click one to see it on the board)")
        gl = QVBoxLayout(gg)
        self.games_list = QListWidget()
        self.games_list.currentItemChanged.connect(self._show_game)
        gl.addWidget(self.games_list)
        open_btn = QPushButton("Open the selected game in Analysis")
        open_btn.clicked.connect(self._open_in_analysis)
        gl.addWidget(open_btn)
        side.addWidget(gg, 2)

        hg = QGroupBox("Past matches")
        hl = QVBoxLayout(hg)
        self.history = QListWidget()
        hl.addWidget(self.history)
        side.addWidget(hg, 1)

        lay = QHBoxLayout(self)
        lay.addWidget(self.board, 3)
        sw = QWidget()
        sw.setLayout(side)
        sw.setMaximumWidth(480)
        lay.addWidget(sw, 2)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.refresh_engines()
        for r in reversed(load_results()):
            self.history.addItem(result_line(r))

    # ---------- engines ----------
    def refresh_engines(self):
        fill_engine_combo(self.combo_a, self.combo_a.currentData())
        keep_b = self.combo_b.currentData()
        fill_engine_combo(self.combo_b, keep_b)
        if keep_b is None and self.combo_b.count() > 1:
            self.combo_b.setCurrentIndex(1)

    # ---------- start / stop ----------
    def running(self):
        return self.proc is not None

    def toggle(self):
        if self.running():
            self.stop()
        else:
            self.start()

    def start(self):
        key_a, key_b = self.combo_a.currentData(), self.combo_b.currentData()
        if key_a is None or key_b is None:
            return
        self.spec = {
            "key_a": key_a,
            "key_b": key_b,
            "a": engine_label(key_a),
            "b": engine_label(key_b),
            "games": self.games_sb.value(),
            "sims": self.sims_sb.value(),
            "random_steps": self.random_sb.value(),
        }
        if self.spec["a"] == self.spec["b"]:
            self.spec["b"] += " (B)"
        ctx = mp.get_context("spawn")
        self.out_q = ctx.Queue()
        self.stop_ev = ctx.Event()
        self.proc = ctx.Process(
            target=match_main,
            args=(
                key_a,
                key_b,
                self.spec["games"],
                self.spec["sims"],
                self.spec["random_steps"],
                PARALLEL,
                self.out_q,
                self.stop_ev,
            ),
            daemon=True,
        )
        self.proc.start()
        self.results = []
        self.games_list.clear()
        self.board.set_position([])
        self.started = time.time()
        self._set_controls(running=True)
        self._update_result()
        self.lbl_progress.setText("Loading the engines…")
        self.timer.start(200)

    def stop(self):
        if self.stop_ev is not None:
            self.stop_ev.set()
            self.start_btn.setText("Stopping…")
            self.start_btn.setEnabled(False)

    def _set_controls(self, running):
        for w in (self.combo_a, self.combo_b, self.games_sb, self.sims_sb, self.random_sb):
            w.setEnabled(not running)
        self.start_btn.setEnabled(True)
        self.start_btn.setText("⏹ Stop match" if running else "▶ Start match")

    def _finish(self, stopped, error=None):
        self.timer.stop()
        if self.proc is not None:
            self.proc.join(timeout=5)
            if self.proc.is_alive():
                self.proc.terminate()
        self.proc = self.out_q = self.stop_ev = None
        self._set_controls(running=False)
        if self.results:
            wins = sum(1 for r in self.results if r[1])
            rec = {
                "a": self.spec["a"],
                "b": self.spec["b"],
                "games": len(self.results),
                "wins_a": wins,
                "sims": self.spec["sims"],
                "random_steps": self.spec["random_steps"],
            }
            if stopped:
                rec["stopped"] = True
            save_result(rec)
            self.history.insertItem(0, result_line(rec))
        took = time.time() - self.started
        self.lbl_progress.setText(
            f"{'Stopped' if stopped else 'Finished'} after {took / 60:.1f} min."
            if error is None
            else "Stopped by an error."
        )
        if error is not None:
            QMessageBox.warning(self, "Match error", error[-3000:])

    # ---------- results ----------
    def poll(self):
        if self.out_q is None:
            return
        # Checked BEFORE reading: a process that has already exited has delivered all its messages,
        # so if none of them is "done" or "error", it really ended unexpectedly.
        dead = not self.proc.is_alive()
        while True:
            try:
                msg = self.out_q.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "game":
                _, index, a_won, side_a, dirs, reason = msg
                self.results.append((index, a_won, side_a, dirs, reason))
                self._add_game_item(index, a_won, side_a, dirs, reason)
                self._update_result()
            elif msg[0] == "done":
                self._finish(stopped=msg[1])
                return
            elif msg[0] == "error":
                self._finish(stopped=True, error=msg[1])
                return
        if dead:
            self._finish(stopped=True, error="The match process ended unexpectedly.")

    def _add_game_item(self, index, a_won, side_a, dirs, reason):
        a, b = self.spec["a"], self.spec["b"]
        winner = a if a_won else b
        a_side = "#1" if side_a == P1 else "#2"
        item = QListWidgetItem(
            f"{index + 1}. {winner} won ({REASONS[reason]}), {len(dirs)} steps — {a} played {a_side}"
        )
        item.setData(Qt.UserRole, dirs)
        item.setForeground(Qt.darkGreen if a_won else Qt.darkRed)
        self.games_list.addItem(item)

    def _update_result(self):
        a, b = self.spec["a"], self.spec["b"]
        n = len(self.results)
        wins = sum(1 for r in self.results if r[1])
        self.lbl_score.setText(f"{a}  {wins} : {n - wins}  {b}")
        if n == 0:
            self.lbl_elo.setText("")
            self.lbl_verdict.setText("")
            self.lbl_sides.setText("")
            return
        _, lo, hi = elo_estimate(wins, n)
        self.lbl_elo.setText(f"{a} vs {b}: {elo_text(wins, n)}")
        if lo > 0:
            verdict, color = f"{a} is stronger.", "#2e7d32"
        elif hi < 0:
            verdict, color = f"{b} is stronger.", "#c62828"
        else:
            verdict, color = "Too few games to say which one is stronger.", "#616161"
        self.lbl_verdict.setText(verdict)
        self.lbl_verdict.setStyleSheet(f"color: {color}; font-weight: bold;")
        as1 = [r for r in self.results if r[2] == P1]
        as2 = [r for r in self.results if r[2] != P1]
        self.lbl_sides.setText(
            f"{a} as #1 (starts): {sum(r[1] for r in as1)}/{len(as1)} won,   "
            f"as #2: {sum(r[1] for r in as2)}/{len(as2)} won"
        )
        total = self.spec["games"]
        elapsed = time.time() - self.started
        left = elapsed / n * (total - n)
        self.lbl_progress.setText(f"{n} of {total} games played, about {left / 60:.0f} min left.")

    def _selected_dirs(self):
        item = self.games_list.currentItem()
        return item.data(Qt.UserRole) if item is not None else None

    def _show_game(self, *_):
        dirs = self._selected_dirs()
        if dirs is not None:
            self.board.set_position(dirs)

    def _open_in_analysis(self):
        dirs = self._selected_dirs()
        if dirs is not None:
            self.openInAnalysis.emit(list(dirs))

    def shutdown(self):
        """Stops a running match when the window closes (the games played so far are saved)."""
        if self.proc is None:
            return
        self.stop_ev.set()
        end = time.time() + 10
        while self.proc is not None and time.time() < end:
            self.poll()
            time.sleep(0.05)
        if self.proc is not None:
            self._finish(stopped=True)
