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

from ..engine import win_percent
from ..game import P1, P2
from ..matchproc import elo_estimate, engine_label, load_results, match_main, save_result
from .board import PLAYER_COLORS, REASONS, BoardWidget
from .common import fill_engine_combo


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
        self.live_mode = True  # the board follows a game in progress (until a game is picked from the list)
        self.live_index = None
        self.hold_until = 0.0  # a finished live game stays on the board for a moment
        self.live_updates = 0
        self.pause_ev = None
        self.paused_at = None  # when the current pause started
        self.paused_total = 0.0  # seconds spent paused (not counted in the time estimates)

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
        self.parallel_sb = QSpinBox()
        self.parallel_sb.setRange(1, 64)
        self.parallel_sb.setValue(32)
        self.parallel_sb.setToolTip(
            "How many games are played at the same time. Their positions go to the graphics card\n"
            "together, so more games at once = a faster match. With 1 the games are played one by one\n"
            "and the board shows every game from start to end, but the match is several times slower."
        )
        form.addRow("Games at once:", self.parallel_sb)
        self.start_btn = QPushButton("▶ Start match")
        self.start_btn.clicked.connect(self.toggle)
        self.pause_btn = QPushButton("⏸ Pause")
        self.pause_btn.setToolTip("The games wait after their current step; Resume continues them.")
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.pause_btn.setEnabled(False)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_btn, 2)
        buttons.addWidget(self.pause_btn, 1)
        form.addRow(buttons)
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

        left = QVBoxLayout()
        # Which engine plays which side, in the colours of the lines on the board.
        self.sides_lbl = QLabel("")
        self.sides_lbl.setStyleSheet(
            "background: #2e6b3a; padding: 6px 10px; font-size: 15px; font-weight: bold; border-radius: 4px;"
        )
        self.sides_lbl.setVisible(False)
        left.addWidget(self.sides_lbl)
        left.addWidget(self.board, 1)
        row = QHBoxLayout()
        self.live_btn = QPushButton("▶ Live")
        self.live_btn.setToolTip("Follow a game in progress again")
        self.live_btn.clicked.connect(self.go_live)
        self.live_btn.setEnabled(False)
        row.addWidget(self.live_btn)
        hint = QLabel("Red arrows: how the engine to move spreads its simulations.")
        hint.setStyleSheet("color: #666;")
        row.addWidget(hint, 1)
        left.addLayout(row)
        lay = QHBoxLayout(self)
        lay.addLayout(left, 3)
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
            "parallel": self.parallel_sb.value(),
        }
        if self.spec["a"] == self.spec["b"]:
            self.spec["b"] += " (B)"
        ctx = mp.get_context("spawn")
        self.out_q = ctx.Queue()
        self.stop_ev = ctx.Event()
        self.pause_ev = ctx.Event()
        self.proc = ctx.Process(
            target=match_main,
            args=(
                key_a,
                key_b,
                self.spec["games"],
                self.spec["sims"],
                self.spec["random_steps"],
                self.spec["parallel"],
                self.out_q,
                self.stop_ev,
                self.pause_ev,
            ),
            daemon=True,
        )
        self.proc.start()
        self.results = []
        self.games_list.clear()
        self.board.set_position([])
        self.board.set_overlay()
        self.board.set_caption("")
        self.sides_lbl.setVisible(False)
        self.live_mode, self.live_index, self.hold_until = True, None, 0.0
        self.live_updates = 0
        self.live_btn.setEnabled(True)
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
            self.pause_btn.setEnabled(False)

    def paused(self):
        return self.paused_at is not None

    def toggle_pause(self):
        if self.pause_ev is None:
            return
        if self.paused():
            self.pause_ev.clear()
            self.paused_total += time.time() - self.paused_at
            self.paused_at = None
            self.pause_btn.setText("⏸ Pause")
        else:
            self.pause_ev.set()
            self.paused_at = time.time()
            self.pause_btn.setText("▶ Resume")
        self._update_progress()

    def _active_time(self):
        """Seconds the match has been playing (pauses excluded)."""
        now = time.time()
        paused = self.paused_total + (now - self.paused_at if self.paused_at is not None else 0.0)
        return now - self.started - paused

    def _set_controls(self, running):
        for w in (self.combo_a, self.combo_b, self.games_sb, self.sims_sb, self.random_sb, self.parallel_sb):
            w.setEnabled(not running)
        self.start_btn.setEnabled(True)
        self.start_btn.setText("⏹ Stop match" if running else "▶ Start match")
        self.pause_btn.setEnabled(running)
        self.pause_btn.setText("⏸ Pause")
        self.paused_at = None
        if running:
            self.paused_total = 0.0

    def _finish(self, stopped, error=None):
        self.timer.stop()
        if self.proc is not None:
            self.proc.join(timeout=5)
            if self.proc.is_alive():
                self.proc.terminate()
        took = self._active_time()
        self.proc = self.out_q = self.stop_ev = self.pause_ev = None
        self._set_controls(running=False)
        self.live_btn.setEnabled(False)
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
            if msg[0] == "live":
                self._show_live(*msg[1:])
            elif msg[0] == "game":
                _, index, a_won, side_a, dirs, reason = msg
                self.results.append((index, a_won, side_a, dirs, reason))
                self._add_game_item(index, a_won, side_a, dirs, reason)
                self._update_result()
                if self.live_mode and index == self.live_index:
                    self.board.set_position(dirs)
                    self.board.set_overlay()
                    self.board.set_caption(f"Game {index + 1}: {self._game_text(a_won, side_a, reason)}")
                    self._show_sides(side_a)
                    self.hold_until = time.time() + 2.0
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
        item.setData(Qt.UserRole + 1, side_a)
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
        self._update_progress()

    def _update_progress(self):
        if self.spec is None or not self.running():
            return
        n, total = len(self.results), self.spec["games"]
        text = f"{n} of {total} games played"
        if n > 0:
            left = self._active_time() / n * (total - n)
            text += f", about {left / 60:.0f} min left"
        self.lbl_progress.setText("⏸ Paused — " + text + "." if self.paused() else text + ".")

    # ---------- board ----------
    def _show_sides(self, side_a):
        """Above the board: which engine plays which side, in the colours of its lines."""
        a, b = self.spec["a"], self.spec["b"]
        first, second = (a, b) if side_a == P1 else (b, a)
        c1, c2 = PLAYER_COLORS[P1].name(), PLAYER_COLORS[P2].name()
        self.sides_lbl.setText(
            f"<span style='color:{c1}'>━━ #1 {first}</span>"
            f"<span style='color:#e0e0e0; font-weight:normal'> (starts, defends the bottom goal)</span>"
            f"&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:{c2}'>━━ #2 {second}</span>"
            f"<span style='color:#e0e0e0; font-weight:normal'> (defends the top goal)</span>"
        )
        self.sides_lbl.setVisible(True)

    def _game_text(self, a_won, side_a, reason):
        a, b = self.spec["a"], self.spec["b"]
        return f"{a if a_won else b} won ({REASONS[reason]}) — {a} played {'#1' if side_a == P1 else '#2'}"

    def _show_live(self, index, dirs, side_a, pol, q, to_play, in_progress):
        if not self.live_mode or time.time() < self.hold_until:
            return
        self.live_index = index
        self.live_updates += 1
        self._show_sides(side_a)
        a, b = self.spec["a"], self.spec["b"]
        mover = a if to_play == side_a else b
        self.board.set_position(dirs)
        self.board.set_overlay({d: w for d, w in enumerate(pol) if w > 0})
        self.board.set_caption(
            f"Live · game {index + 1} · step {len(dirs)} · {mover} to move: {win_percent(q):.0f}%"
            + (
                f"   ({in_progress} games in progress, the board shows one of them)"
                if in_progress > 1
                else ""
            )
        )

    def go_live(self):
        self.live_mode = True
        self.hold_until = 0.0
        self.games_list.blockSignals(True)
        self.games_list.setCurrentItem(None)
        self.games_list.blockSignals(False)
        if not self.running():
            self.live_btn.setEnabled(False)

    def _selected_dirs(self):
        item = self.games_list.currentItem()
        return item.data(Qt.UserRole) if item is not None else None

    def _show_game(self, *_):
        item = self.games_list.currentItem()
        if item is None:
            return
        self.live_mode = False  # a game picked from the list stays on the board
        self.live_btn.setEnabled(self.running())
        self.board.set_position(item.data(Qt.UserRole))
        self._show_sides(item.data(Qt.UserRole + 1))
        self.board.set_overlay()
        self.board.set_caption(item.text())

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
