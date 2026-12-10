"""Play tab: a game of a human against the engine."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..engine import win_percent
from ..game import P1, P2
from .board import REASONS, BoardWidget, player_name
from .common import EngineRunner, fill_engine_combo, turns_lines


class PlayTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.runner = EngineRunner()
        self.runner.finished.connect(self._on_finished)
        self.runner.error.connect(lambda t: QMessageBox.warning(self, "Engine error", t))
        self.jobs = {}
        self.dirs = []
        self.user_side = P1
        self.phase = "idle"
        self.before = None  # the player's chances before their move (%)
        self.await_after = False  # whether we are waiting for the evaluation after the player's move
        self.engine_first_step = True

        self.board = BoardWidget(interactive=True)
        self.board.accept_input = False
        self.board.moveClicked.connect(self.user_step)

        side = QVBoxLayout()
        g = QGroupBox("Game settings")
        gl = QVBoxLayout(g)
        self.side_combo = QComboBox()
        self.side_combo.addItems(
            ["I play as #1 (I start, defending the bottom goal)", "I play as #2 (the engine starts)"]
        )
        gl.addWidget(self.side_combo)
        row = QHBoxLayout()
        self.engine_combo = QComboBox()
        refresh = QPushButton("↻")
        refresh.setFixedWidth(32)
        refresh.setToolTip("Refresh the list of network versions")
        refresh.clicked.connect(lambda: fill_engine_combo(self.engine_combo, self.engine_combo.currentData()))
        row.addWidget(QLabel("Opponent:"))
        row.addWidget(self.engine_combo, 1)
        row.addWidget(refresh)
        gl.addLayout(row)
        self.time_lbl = QLabel()
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(1, 100)
        self.time_slider.setValue(20)
        self.time_slider.valueChanged.connect(self._time_changed)
        gl.addWidget(self.time_lbl)
        gl.addWidget(self.time_slider)
        self.feedback_cb = QCheckBox("Rate my moves")
        self.feedback_cb.setChecked(True)
        gl.addWidget(self.feedback_cb)
        row = QHBoxLayout()
        b_new = QPushButton("New game")
        b_new.clicked.connect(self.new_game)
        b_rev = QPushButton("Rematch (swap sides)")
        b_rev.clicked.connect(self.rematch)
        row.addWidget(b_new)
        row.addWidget(b_rev)
        gl.addLayout(row)
        side.addWidget(g)

        self.status = QLabel("Click “New game”.")
        self.status.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.status.setWordWrap(True)
        side.addWidget(self.status)
        self.feedback = QLabel("")
        self.feedback.setWordWrap(True)
        self.feedback.setStyleSheet("font-size: 14px;")
        side.addWidget(self.feedback)
        side.addWidget(QLabel("Game record:"))
        self.turns = QListWidget()
        side.addWidget(self.turns, 1)

        lay = QHBoxLayout(self)
        lay.addWidget(self.board, 3)
        sw = QWidget()
        sw.setLayout(side)
        sw.setMaximumWidth(420)
        lay.addWidget(sw, 2)

        fill_engine_combo(self.engine_combo)
        self._time_changed()

    def think_time(self):
        return self.time_slider.value() / 10.0

    def _time_changed(self):
        self.time_lbl.setText(f"Engine thinking time: {self.think_time():.1f} s per move")

    # ---------- game flow ----------
    def rematch(self):
        self.side_combo.setCurrentIndex(1 - self.side_combo.currentIndex())
        self.new_game()

    def new_game(self):
        self.runner.stop()
        self.jobs.clear()
        key = self.engine_combo.currentData()
        try:
            self.runner.set_engine(key)
        except Exception as e:
            QMessageBox.warning(self, "Engine", f"Could not load the engine: {e}")
            return
        self.user_side = P1 if self.side_combo.currentIndex() == 0 else P2
        self.dirs = []
        self.before = None
        self.await_after = False
        self.feedback.setText("")
        self._next_turn()

    def _refresh(self):
        self.board.set_position(self.dirs)
        self.turns.clear()
        for text, _ in turns_lines(self.dirs):
            self.turns.addItem(text)
        self.turns.scrollToBottom()

    def _next_turn(self):
        self._refresh()
        s = self.board.state
        if s.over:
            self._game_over()
            return
        if s.to_play == self.user_side:
            self.phase = "user"
            self.board.accept_input = True
            self.board.update()
            self.status.setText(f"Your move ({player_name(self.user_side)})")
            if self.feedback_cb.isChecked():
                self.before = None
                job = self.runner.start(self.dirs, max_time=max(1.0, self.think_time()))
                self.jobs[job] = "pre"
        else:
            self.phase = "engine"
            self.board.accept_input = False
            self.board.update()
            self.status.setText("Engine is thinking…")
            self.engine_first_step = True
            self._engine_step()

    def _engine_step(self):
        t = self.think_time() if self.engine_first_step else max(0.15, self.think_time() / 3)
        job = self.runner.start(self.dirs, max_time=t)
        self.jobs[job] = "move"

    def _on_finished(self, payload):
        job, info = payload
        kind = self.jobs.pop(job, None)
        if kind == "pre":
            if info["dirs"] == self.dirs or info["sims"] > 0:
                self.before = win_percent(info["value"])
        elif kind == "move" and self.phase == "engine":
            if self.engine_first_step and self.await_after:
                self._show_feedback(100.0 - win_percent(info["value"]))
            self.engine_first_step = False
            d = info["best"]
            if d is None:
                return
            QTimer.singleShot(300, lambda: self._apply_engine(d))

    def _apply_engine(self, d):
        if self.phase != "engine":
            return
        self.dirs.append(d)
        self._refresh()
        s = self.board.state
        if s.over or s.to_play == self.user_side:
            self._next_turn()
        else:
            self._engine_step()

    def user_step(self, d):
        if self.phase != "user":
            return
        if self.runner.busy():
            self.runner.stop()  # ends the preliminary evaluation; the result arrives as a signal
        self.dirs.append(d)
        self._refresh()
        s = self.board.state
        if s.over:
            if self.feedback_cb.isChecked():
                self.await_after = True
                self._show_feedback(100.0 if s.winner == self.user_side else 0.0)
            self._game_over()
        elif s.to_play == self.user_side:
            self.board.accept_input = True
            self.board.update()
            self.status.setText(f"Bounce — you move again ({player_name(self.user_side)})")
        else:
            self.await_after = self.feedback_cb.isChecked()
            self._next_turn()

    def _show_feedback(self, after):
        self.await_after = False
        if self.before is None:
            self.feedback.setText(f"Your chances after the move: {after:.0f}%")
            return
        diff = after - self.before
        if diff <= -15:
            verdict, color = "blunder", "#d32f2f"
        elif diff <= -6:
            verdict, color = "inaccuracy", "#ef6c00"
        else:
            verdict, color = "good move", "#2e7d32"
        self.feedback.setText(
            f"Your move: chances {self.before:.0f}% → {after:.0f}% "
            f"({diff:+.0f}) — <span style='color:{color}'><b>{verdict}</b></span>"
        )

    def _game_over(self):
        self.phase = "over"
        self.board.accept_input = False
        self.board.update()
        s = self.board.state
        won = s.winner == self.user_side
        self.status.setText(("You won! 🎉" if won else "You lost.") + f"  ({REASONS[s.reason]})")

    def shutdown(self):
        self.phase = "idle"
        self.runner.stop()
