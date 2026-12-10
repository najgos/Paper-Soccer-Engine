"""Zakładka Graj: partia człowiek kontra silnik."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QComboBox, QLabel,
                               QSlider, QCheckBox, QListWidget, QGroupBox, QMessageBox)

from ..engine import win_percent
from ..game import P1, P2
from .board import BoardWidget, player_name, REASONS
from .common import EngineRunner, fill_engine_combo, turns_lines


class PlayTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.runner = EngineRunner()
        self.runner.finished.connect(self._on_finished)
        self.runner.error.connect(lambda t: QMessageBox.warning(self, "Błąd silnika", t))
        self.jobs = {}
        self.dirs = []
        self.user_side = P1
        self.phase = "idle"
        self.before = None          # szanse gracza przed jego ruchem (%)
        self.await_after = False    # czy czekamy na ocenę po ruchu gracza
        self.engine_first_step = True

        self.board = BoardWidget(interactive=True)
        self.board.accept_input = False
        self.board.moveClicked.connect(self.user_step)

        side = QVBoxLayout()
        g = QGroupBox("Ustawienia partii")
        gl = QVBoxLayout(g)
        self.side_combo = QComboBox()
        self.side_combo.addItems(["Gram jako #1 (zaczynam, bronię dolnej bramki)",
                                  "Gram jako #2 (silnik zaczyna)"])
        gl.addWidget(self.side_combo)
        row = QHBoxLayout()
        self.engine_combo = QComboBox()
        refresh = QPushButton("↻")
        refresh.setFixedWidth(32)
        refresh.setToolTip("Odśwież listę wersji sieci")
        refresh.clicked.connect(lambda: fill_engine_combo(self.engine_combo, self.engine_combo.currentData()))
        row.addWidget(QLabel("Przeciwnik:"))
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
        self.feedback_cb = QCheckBox("Oceniaj moje ruchy")
        self.feedback_cb.setChecked(True)
        gl.addWidget(self.feedback_cb)
        row = QHBoxLayout()
        b_new = QPushButton("Nowa gra")
        b_new.clicked.connect(self.new_game)
        b_rev = QPushButton("Rewanż (zmiana stron)")
        b_rev.clicked.connect(self.rematch)
        row.addWidget(b_new)
        row.addWidget(b_rev)
        gl.addLayout(row)
        side.addWidget(g)

        self.status = QLabel("Kliknij „Nowa gra”.")
        self.status.setStyleSheet("font-size: 16px; font-weight: bold;")
        self.status.setWordWrap(True)
        side.addWidget(self.status)
        self.feedback = QLabel("")
        self.feedback.setWordWrap(True)
        self.feedback.setStyleSheet("font-size: 14px;")
        side.addWidget(self.feedback)
        side.addWidget(QLabel("Przebieg partii:"))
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
        self.time_lbl.setText(f"Czas namysłu silnika: {self.think_time():.1f} s na ruch")

    # ---------- przebieg partii ----------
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
            QMessageBox.warning(self, "Silnik", f"Nie udało się wczytać silnika: {e}")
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
            self.status.setText(f"Twój ruch ({player_name(self.user_side)})")
            if self.feedback_cb.isChecked():
                self.before = None
                job = self.runner.start(self.dirs, max_time=max(1.0, self.think_time()))
                self.jobs[job] = "pre"
        else:
            self.phase = "engine"
            self.board.accept_input = False
            self.board.update()
            self.status.setText("Silnik myśli…")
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
        before_dirs = list(self.dirs)
        if self.runner.busy():
            self.runner.stop()   # kończy wstępną ocenę; wynik przyjdzie sygnałem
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
            self.status.setText(f"Odbicie — grasz dalej ({player_name(self.user_side)})")
        else:
            self.await_after = self.feedback_cb.isChecked()
            self._next_turn()

    def _show_feedback(self, after):
        self.await_after = False
        if self.before is None:
            self.feedback.setText(f"Twoje szanse po ruchu: {after:.0f}%")
            return
        diff = after - self.before
        if diff <= -15:
            verdict, color = "błąd", "#d32f2f"
        elif diff <= -6:
            verdict, color = "niedokładność", "#ef6c00"
        else:
            verdict, color = "dobry ruch", "#2e7d32"
        self.feedback.setText(f"Twój ruch: szanse {self.before:.0f}% → {after:.0f}% "
                              f"({diff:+.0f}) — <span style='color:{color}'><b>{verdict}</b></span>")

    def _game_over(self):
        self.phase = "over"
        self.board.accept_input = False
        self.board.update()
        s = self.board.state
        won = s.winner == self.user_side
        self.status.setText(("Wygrałeś! 🎉" if won else "Przegrałeś.") + f"  ({REASONS[s.reason]})")

    def shutdown(self):
        self.phase = "idle"
        self.runner.stop()
