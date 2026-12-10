"""Zakładka Analiza: budujesz pozycję klikając ruchy, silnik pokazuje najlepszy ruch i ocenę."""

import os
import time

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import config
from ..engine import win_percent
from ..game import DIR_ARROWS, DIR_NAMES, dirs_to_text, split_into_turns, text_to_dirs
from .board import REASONS, BoardWidget, player_name
from .common import EngineRunner, arrows_text, fill_engine_combo, value_text


class AnalysisTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.dirs = []
        self.redo = []
        self.runner = EngineRunner()
        self.runner.progress.connect(self._on_info)
        self.runner.finished.connect(self._on_info)
        self.runner.error.connect(lambda t: QMessageBox.warning(self, "Błąd silnika", t))
        self.cur_job = None

        self.board = BoardWidget(interactive=True)
        self.board.moveClicked.connect(self.play)

        side = QVBoxLayout()
        # silnik
        eg = QGroupBox("Silnik")
        el = QVBoxLayout(eg)
        row = QHBoxLayout()
        self.engine_combo = QComboBox()
        self.engine_combo.currentIndexChanged.connect(self._engine_changed)
        refresh = QPushButton("↻")
        refresh.setToolTip("Odśwież listę wersji sieci")
        refresh.setFixedWidth(32)
        refresh.clicked.connect(self.refresh_engines)
        row.addWidget(self.engine_combo, 1)
        row.addWidget(refresh)
        el.addLayout(row)
        self.analyze_btn = QPushButton("▶ Analizuj")
        self.analyze_btn.setCheckable(True)
        self.analyze_btn.toggled.connect(self._toggle_analysis)
        el.addWidget(self.analyze_btn)
        self.lbl_move = QLabel()
        self.lbl_eval = QLabel("Ocena: —")
        self.lbl_best = QLabel("Najlepszy ruch: —")
        self.lbl_sims = QLabel("Symulacje: —")
        for l in (self.lbl_move, self.lbl_eval, self.lbl_best, self.lbl_sims):
            l.setTextInteractionFlags(Qt.TextSelectableByMouse)
            el.addWidget(l)
        self.lbl_best.setStyleSheet("font-size: 15px; font-weight: bold;")
        self.lbl_eval.setStyleSheet("font-size: 14px;")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Krok", "Odwiedziny", "Szansa", "Sieć"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMaximumHeight(240)
        el.addWidget(self.table)
        side.addWidget(eg)

        # pozycja
        pg = QGroupBox("Pozycja")
        pl = QVBoxLayout(pg)
        row = QHBoxLayout()
        for text, fn in (("Nowa", self.new), ("◀ Cofnij", self.undo), ("Ponów ▶", self.redo_step)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        pl.addLayout(row)
        self.turns = QListWidget()
        self.turns.itemClicked.connect(self._jump_to_turn)
        pl.addWidget(self.turns, 1)
        pl.addWidget(QLabel("Zapis partii (cyfry kierunków 0–7, 0 = ↑, dalej zgodnie z zegarem):"))
        self.record = QLineEdit()
        self.record.returnPressed.connect(self.load_text)
        pl.addWidget(self.record)
        row = QHBoxLayout()
        for text, fn in (
            ("Wczytaj", self.load_text),
            ("Kopiuj", self.copy_text),
            ("Zapisz do pliku", self.save_file),
            ("Otwórz plik", self.open_file),
        ):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        pl.addLayout(row)
        side.addWidget(pg, 1)

        lay = QHBoxLayout(self)
        lay.addWidget(self.board, 3)
        sw = QWidget()
        sw.setLayout(side)
        sw.setMaximumWidth(460)
        lay.addWidget(sw, 2)

        QShortcut(QKeySequence(Qt.Key_Left), self, self.undo)
        QShortcut(QKeySequence(Qt.Key_Right), self, self.redo_step)
        self.refresh_engines()
        self._update()

    # ---------- silnik ----------
    def refresh_engines(self):
        fill_engine_combo(self.engine_combo, self.engine_combo.currentData())
        self._engine_changed()

    def _engine_changed(self):
        key = self.engine_combo.currentData()
        if key is None:
            return
        try:
            self.runner.set_engine(key)
        except Exception as e:
            QMessageBox.warning(self, "Silnik", f"Nie udało się wczytać silnika: {e}")
            return
        self._restart()

    def _toggle_analysis(self, on):
        self.analyze_btn.setText("⏸ Zatrzymaj analizę" if on else "▶ Analizuj")
        if on:
            self._restart()
        else:
            self.runner.stop()
            self.board.set_overlay()

    def _restart(self):
        self.runner.stop()
        self.board.set_overlay()
        if self.analyze_btn.isChecked() and not self.board.state.over and self.runner.engine:
            self.cur_job = self.runner.start(self.dirs, max_time=3600.0, progress_every=0.3)

    def _on_info(self, payload):
        job, info = payload
        if job != self.cur_job or info["dirs"] != self.dirs:
            return
        arrows = {d: frac for d, frac, _, _ in info["stats"]}
        self.board.set_overlay(arrows, info["best_move"])
        me = info["to_play"]
        self.lbl_eval.setText(f"Ocena: {value_text(info['value'], me)}")
        self.lbl_best.setText(f"Najlepszy ruch {player_name(me)}: {arrows_text(info['best_move'])}")
        self.lbl_sims.setText(f"Symulacje: {info['total']:,}  ({info['nps']:,.0f}/s)".replace(",", " "))
        self.table.setRowCount(len(info["stats"]))
        for r, (d, frac, q, prior) in enumerate(info["stats"]):
            chance = f"{win_percent(q):.0f}%" if q is not None else "—"
            for c, text in enumerate(
                (f"{DIR_ARROWS[d]} {DIR_NAMES[d]}", f"{frac * 100:.1f}%", chance, f"{prior * 100:.1f}%")
            ):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, c, it)

    # ---------- pozycja ----------
    def set_dirs(self, dirs, keep_redo=False):
        self.dirs = list(dirs)
        if not keep_redo:
            self.redo = []
        self._update()
        self._restart()

    def play(self, d):
        if self.redo and self.redo[-1] == d:
            self.redo.pop()
            self.set_dirs(self.dirs + [d], keep_redo=True)
        else:
            self.set_dirs(self.dirs + [d])

    def undo(self):
        if self.dirs:
            self.redo.append(self.dirs[-1])
            self.set_dirs(self.dirs[:-1], keep_redo=True)

    def redo_step(self):
        if self.redo:
            d = self.redo.pop()
            self.set_dirs(self.dirs + [d], keep_redo=True)

    def new(self):
        self.set_dirs([])

    def _jump_to_turn(self, item):
        n = item.data(Qt.UserRole)
        full = self.dirs + list(reversed(self.redo))
        self.redo = list(reversed(full[n:]))
        self.set_dirs(full[:n], keep_redo=True)

    def _update(self):
        self.board.set_position(self.dirs)
        s = self.board.state
        if s.over:
            self.lbl_move.setText(f"Koniec: wygrywa {player_name(s.winner)} ({REASONS[s.reason]})")
            self.lbl_eval.setText("Ocena: —")
            self.lbl_best.setText("Najlepszy ruch: —")
            self.table.setRowCount(0)
        else:
            self.lbl_move.setText(f"Na ruchu: {player_name(s.to_play)}   (krok {len(self.dirs)})")
        self.record.setText(dirs_to_text(self.dirs))
        self.turns.clear()
        full = self.dirs + list(reversed(self.redo))
        count = 0
        for i, (who, steps) in enumerate(split_into_turns(full), 1):
            count += len(steps)
            done = count <= len(self.dirs)
            text = f"{i}. {player_name(who)}: {arrows_text(steps)}"
            self.turns.addItem(text if done else f"   ({text})")
            self.turns.item(self.turns.count() - 1).setData(Qt.UserRole, count)
        self.turns.scrollToBottom()

    # ---------- zapis ----------
    def load_text(self):
        try:
            dirs = text_to_dirs(self.record.text())
        except ValueError as e:
            QMessageBox.warning(self, "Zły zapis", f"Tego zapisu nie da się odtworzyć: {e}")
            return
        self.set_dirs(dirs)

    def copy_text(self):
        QGuiApplication.clipboard().setText(dirs_to_text(self.dirs))

    def save_file(self):
        config.ensure_dirs()
        default = os.path.join(config.SAVED_GAMES_DIR, time.strftime("partia_%Y%m%d_%H%M%S.txt"))
        path, _ = QFileDialog.getSaveFileName(self, "Zapisz partię", default, "Partie (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(dirs_to_text(self.dirs) + "\n")

    def open_file(self):
        config.ensure_dirs()
        path, _ = QFileDialog.getOpenFileName(self, "Otwórz partię", config.SAVED_GAMES_DIR, "Partie (*.txt)")
        if path:
            with open(path, encoding="utf-8") as f:
                self.record.setText(f.read().strip())
            self.load_text()

    def shutdown(self):
        self.runner.stop()
