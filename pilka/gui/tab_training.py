"""Zakładka Trening: start/pauza, partie na żywo, powolny podgląd jednej partii, wykresy."""

import os

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .. import config
from ..engine import win_percent
from ..training import TrainingManager
from .board import BoardWidget, player_name

pg.setConfigOptions(antialias=True, background="w", foreground="k")

TRAIN = "#1565c0"  # błąd w nauce
FRESH = "#e65100"  # błąd na nowych partiach (wygładzony)
FRESH_RAW = "#ffcc80"  # błąd na nowych partiach (surowy)
SMOOTH_POINTS = 15  # punkty historii co 50 kroków -> średnia z ok. 750 kroków


def moving_average(ys, k):
    """Średnia z ostatnich k punktów (na początku z tylu, ile już jest)."""
    out, acc = [], 0.0
    for i, y in enumerate(ys):
        acc += y
        if i >= k:
            acc -= ys[i - k]
        out.append(acc / min(i + 1, k))
    return out


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600} h {sec % 3600 // 60:02d} min"


class SlowWatcher:
    """Odtwarza wybraną partię krok po kroku z wybraną prędkością, nie spowalniając treningu.

    Kroki przychodzą z procesu grającego na bieżąco; odtwarzanie może zostać w tyle —
    wtedy po prostu pokazuje partię z opóźnieniem. Przycisk „Na żywo” doskakuje do bieżącej.
    """

    def __init__(self, board, info_label):
        self.board, self.info = board, info_label
        self.wid = None
        self.game = None
        self.known = []
        self.final = None
        self.shown = 0
        self.pause_after_end = 0

    def select(self, wid, latest):
        self.wid = wid
        self.game = None
        self.jump_live(latest)

    def jump_live(self, latest):
        if self.wid is None or self.wid not in latest:
            return
        game, dirs = latest[self.wid]
        self.game, self.known, self.final = game, list(dirs), None
        self.shown = len(self.known)
        self.board.set_position(self.known)

    def on_live(self, wid, game, dirs):
        if wid != self.wid:
            return
        if self.game is None:
            self.game, self.known, self.shown = game, list(dirs), 0
        elif game == self.game and len(dirs) > len(self.known):
            self.known = list(dirs)

    def on_end(self, wid, game, dirs, winner, reason):
        if wid == self.wid and game == self.game:
            self.known = list(dirs)
            self.final = (winner, reason)

    def tick(self, latest):
        if self.wid is None or self.game is None:
            return
        if self.shown < len(self.known):
            self.shown += 1
            self.board.set_position(self.known[: self.shown])
        elif self.final is not None:
            self.pause_after_end += 1
            if self.pause_after_end > 4:  # chwila na zobaczenie wyniku, potem następna partia
                self.pause_after_end = 0
                game, dirs = latest.get(self.wid, (None, []))
                self.game, self.known, self.final, self.shown = game, list(dirs), None, 0
                self.board.set_position([])
        lag = len(self.known) - self.shown
        self.info.setText(
            f"Proces {self.wid + 1}, partia {self.game + 1 if self.game is not None else '-'} — "
            f"krok {self.shown}" + (f" (opóźnienie {lag} kroków)" if lag > 0 else " (na żywo)")
        )


class TrainingTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.manager = TrainingManager()
        self.settings = config.load_settings()
        self.latest = {}  # wid -> (nr partii, kroki)
        self.boards = []

        # --- pasek sterowania ---
        top = QHBoxLayout()
        self.start_btn = QPushButton("▶ Start treningu")
        self.start_btn.setMinimumHeight(36)
        self.start_btn.setStyleSheet("font-size: 15px; font-weight: bold; padding: 0 18px;")
        self.start_btn.clicked.connect(self.toggle)
        top.addWidget(self.start_btn)
        self.workers_sb = self._spin(1, 6, self.settings["workers"], "Procesy grające")
        self.sims_sb = self._spin(25, 1600, self.settings["sims"], "Symulacje na krok", step=25)
        self.gpw_sb = self._spin(4, 128, self.settings["games_per_worker"], "Partie naraz w procesie", step=4)
        for sb in (self.workers_sb, self.sims_sb, self.gpw_sb):
            top.addWidget(QLabel(sb.toolTip() + ":"))
            top.addWidget(sb)
        note = QLabel("(zmiany działają od następnego startu)")
        note.setStyleSheet("color: gray;")
        top.addWidget(note)
        top.addStretch(1)
        self.status_lbl = QLabel("Zatrzymany")
        self.status_lbl.setStyleSheet("font-weight: bold;")
        top.addWidget(self.status_lbl)

        # --- statystyki ---
        stats_box = QGroupBox("Postęp")
        form = QFormLayout(stats_box)
        self.stat_labels = {}
        for key, label in (
            ("version", "Wersja sieci"),
            ("train_time", "Czas treningu"),
            ("games", "Partie rozegrane"),
            ("positions", "Pozycje do nauki"),
            ("steps", "Kroki uczenia"),
            ("buffer", "Bufor"),
            ("gph", "Partie na godzinę"),
            ("nps", "Oceny sieci na sekundę"),
            ("loss", "Błąd w nauce (polityka / ocena)"),
            ("fresh", "Błąd na nowych partiach"),
            ("next", "Następna wersja za"),
            ("elo", "Siła (Elo)"),
            ("base", "Wynik z prostym silnikiem"),
        ):
            l = QLabel("—")
            self.stat_labels[key] = l
            form.addRow(label + ":", l)

        # --- plansze na żywo ---
        grid_box = QGroupBox("Partie na żywo (kliknij planszę, żeby oglądać ją powoli)")
        self.grid = QGridLayout(grid_box)
        self.grid.setSpacing(4)

        # --- powolny podgląd ---
        watch_box = QGroupBox("Podgląd jednej partii")
        wl = QVBoxLayout(watch_box)
        self.watch_board = BoardWidget()
        self.watch_info = QLabel("Kliknij planszę po lewej.")
        wl.addWidget(self.watch_board, 1)
        wl.addWidget(self.watch_info)
        row = QHBoxLayout()
        row.addWidget(QLabel("Wolniej"))
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(1, 20)
        self.speed.setValue(6)
        self.speed.valueChanged.connect(self._speed_changed)
        row.addWidget(self.speed, 1)
        row.addWidget(QLabel("Szybciej"))
        live_btn = QPushButton("Na żywo")
        live_btn.clicked.connect(lambda: self.watcher.jump_live(self.latest))
        row.addWidget(live_btn)
        wl.addLayout(row)
        self.watcher = SlowWatcher(self.watch_board, self.watch_info)
        self.watch_timer = QTimer(self)
        self.watch_timer.timeout.connect(lambda: self.watcher.tick(self.latest))
        self._speed_changed()

        # --- wykresy ---
        # Polityka i ocena na osobnych wykresach. Kolor mówi, skąd błąd:
        # niebieski = w nauce (bufor), pomarańczowy = nowe partie (jasny: surowy, ciemny: wygładzony).
        # Legenda jest w tytule, żeby nie zasłaniała linii.
        self.plot_pol = self._plot(self._loss_title("Polityka"), "krok uczenia")
        self.plot_val = self._plot(self._loss_title("Ocena"), "krok uczenia")
        self.curves_loss = {}
        for key, p in (("p", self.plot_pol), ("v", self.plot_val)):
            self.curves_loss[key] = (
                p.plot(pen=pg.mkPen(FRESH_RAW, width=1)),  # nowe partie, surowe (skaczą)
                p.plot(pen=pg.mkPen(FRESH, width=2.5)),  # nowe partie, średnia krocząca
                p.plot(pen=pg.mkPen(TRAIN, width=2)),  # w nauce
            )
        # 1.0 = błąd sieci, która zawsze mówi „50/50” — ocena powyżej tej linii bardziej szkodzi niż pomaga
        guess = pg.InfiniteLine(
            pos=1.0,
            angle=0,
            pen=pg.mkPen("#757575", width=1, style=Qt.DashLine),
            label="50/50",
            labelOpts={"position": 0.03, "color": "#616161"},
        )
        self.plot_val.addItem(guess)
        self.plot_elo = self._plot("Siła (Elo)", "wersja")
        self.curve_elo = self.plot_elo.plot(
            pen=pg.mkPen("#2e7d32", width=2), symbol="o", symbolSize=6, symbolBrush="#2e7d32"
        )
        self.plot_base = self._plot("Wynik z prostym silnikiem (%)", "wersja")
        self.plot_base.setYRange(0, 100)
        self.curve_base = self.plot_base.plot(
            pen=pg.mkPen("#6a1b9a", width=2), symbol="o", symbolSize=6, symbolBrush="#6a1b9a"
        )
        self.plot_gph = self._plot("Partie na godzinę", "godziny treningu")
        self.curve_gph = self.plot_gph.plot(pen=pg.mkPen("#00838f", width=2))
        charts = QWidget()
        cl = QHBoxLayout(charts)
        cl.setContentsMargins(0, 0, 0, 0)
        for p in (self.plot_pol, self.plot_val, self.plot_elo, self.plot_base, self.plot_gph):
            cl.addWidget(p)

        # --- układ ---
        left = QWidget()
        ll = QHBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(stats_box)
        ll.addWidget(grid_box, 1)
        upper = QSplitter(Qt.Horizontal)
        upper.addWidget(left)
        upper.addWidget(watch_box)
        upper.setStretchFactor(0, 3)
        upper.setStretchFactor(1, 2)
        vs = QSplitter(Qt.Vertical)
        vs.addWidget(upper)
        vs.addWidget(charts)
        vs.setStretchFactor(0, 3)
        vs.setStretchFactor(1, 1)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(vs, 1)

        self._make_boards(self.settings["workers"])
        self._load_history_from_disk()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(100)

    def _spin(self, lo, hi, val, tip, step=1):
        sb = QSpinBox()
        sb.setRange(lo, hi)
        sb.setSingleStep(step)
        sb.setValue(int(val))
        sb.setToolTip(tip)
        return sb

    def _plot(self, title, xlabel):
        p = pg.PlotWidget()
        p.setTitle(title, size="9pt")
        p.setLabel("bottom", xlabel)
        p.showGrid(x=True, y=True, alpha=0.3)
        p.setMinimumHeight(170)
        return p

    @staticmethod
    def _loss_title(name):
        """Tytuł wykresu błędu z legendą kolorów (błąd = im niżej, tym lepiej)."""
        return (
            f"{name}: <span style='color:{TRAIN}'>━ nauka</span>&nbsp;&nbsp;"
            f"<span style='color:{FRESH}'>━ nowe partie</span>"
        )

    def _speed_changed(self):
        # 1 -> 2 s na krok, 20 -> 0,05 s na krok
        ms = int(2000 * (0.025 ** ((self.speed.value() - 1) / 19)))
        self.watch_timer.start(max(50, ms))

    def _make_boards(self, n):
        for b in self.boards:
            b.setParent(None)
        self.boards = []
        cols = 3 if n > 4 else 2 if n > 1 else 1
        for wid in range(n):
            b = BoardWidget(compact=True)
            b.set_caption(f"Proces {wid + 1}")
            b.clicked.connect(lambda w=wid: self._select_watch(w))
            self.grid.addWidget(b, wid // cols, wid % cols)
            self.boards.append(b)

    def _select_watch(self, wid):
        for b in self.boards:
            b.set_banner("")
        self.watcher.select(wid, self.latest)

    # ---------- start / pauza ----------
    def toggle(self):
        if self.manager.running:
            self.manager.request_stop()
            self.start_btn.setEnabled(False)
            self.start_btn.setText("Zapisywanie…")
            return
        self.settings = config.load_settings()
        self.settings["workers"] = self.workers_sb.value()
        self.settings["sims"] = self.sims_sb.value()
        self.settings["games_per_worker"] = self.gpw_sb.value()
        config.save_settings(self.settings)
        self._make_boards(self.settings["workers"])
        self.latest = {}
        self.manager.start(self.settings)
        self.start_btn.setText("⏸ Pauza (zapisz postęp)")
        self.status_lbl.setText("Uruchamianie…")
        for sb in (self.workers_sb, self.sims_sb, self.gpw_sb):
            sb.setEnabled(False)

    def _on_stopped(self):
        self.start_btn.setEnabled(True)
        self.start_btn.setText("▶ Start treningu")
        for sb in (self.workers_sb, self.sims_sb, self.gpw_sb):
            sb.setEnabled(True)

    # ---------- odbiór komunikatów ----------
    def poll(self):
        was_running = self.manager.running
        stats, live = self.manager.poll()
        for m in stats:
            t = m["type"]
            if t == "status":
                self.status_lbl.setText(m["text"])
            elif t == "stats":
                self._show_stats(m)
            elif t == "history":
                self._show_history(m["hist"])
            elif t == "error":
                QMessageBox.critical(self, "Błąd treningu", m["text"])
        latest_msg = {}
        for m in live:
            if m[0] == "live":
                _, wid, game, dirs, pol, q, to_play, _n = m
                self.latest[wid] = (game, dirs)
                latest_msg[wid] = m
                self.watcher.on_live(wid, game, dirs)
            elif m[0] == "end":
                _, wid, game, dirs, winner, reason = m
                self.watcher.on_end(wid, game, dirs, winner, reason)
                if wid < len(self.boards):
                    self.boards[wid].set_position(dirs)
                    self.boards[wid].set_overlay()
                    latest_msg.pop(wid, None)
        for wid, m in latest_msg.items():
            if wid >= len(self.boards):
                continue
            _, _, game, dirs, pol, q, to_play, _n = m
            b = self.boards[wid]
            b.set_position(dirs)
            b.set_overlay({d: w for d, w in enumerate(pol) if w > 0})
            b.set_caption(
                f"Proces {wid + 1} · partia {game + 1} · krok {len(dirs)} · "
                f"{player_name(to_play)}: {win_percent(q):.0f}%"
            )
        if was_running and not self.manager.running:
            self._on_stopped()

    def _show_stats(self, m):
        L = self.stat_labels
        L["version"].setText(f"v{m['version']}")
        L["train_time"].setText(fmt_time(m["train_time"]))
        L["games"].setText(f"{m['games']:,}".replace(",", " "))
        L["positions"].setText(f"{m['positions']:,}".replace(",", " "))
        L["steps"].setText(f"{m['steps']:,}".replace(",", " "))
        L["buffer"].setText(f"{m['buffer']:,}".replace(",", " "))
        L["gph"].setText(f"{m['gph']:.0f}")
        if m.get("nps"):
            L["nps"].setText(f"{m['nps']:,.0f}".replace(",", " "))
        if m["loss_p"] is not None:
            L["loss"].setText(f"{m['loss_p']:.3f} / {m['loss_v']:.3f}")
        if m.get("fresh_p") is not None:
            L["fresh"].setText(f"{m['fresh_p']:.3f} / {m['fresh_v']:.3f}")
        L["next"].setText(fmt_time(m["next_version_in"]))

    def _show_history(self, hist):
        loss = hist.get("loss", [])
        fresh = hist.get("fresh", [])
        for col, key in ((1, "p"), (2, "v")):
            raw, smooth, train = self.curves_loss[key]
            if loss:
                train.setData([a[0] for a in loss], [a[col] for a in loss])
            if fresh:
                xs = [a[0] for a in fresh]
                ys = [a[col] for a in fresh]
                raw.setData(xs, ys)
                smooth.setData(xs, moving_average(ys, SMOOTH_POINTS))
        elo = hist.get("elo", [])
        if elo:
            self.curve_elo.setData([e["v"] for e in elo], [e["elo"] for e in elo])
            last = elo[-1]
            self.stat_labels["elo"].setText(f"{last['elo']:.0f} (v{last['v']})")
            base = [e for e in elo if e.get("base") is not None]
            if base:
                self.curve_base.setData([e["v"] for e in base], [100 * e["base"] for e in base])
                self.stat_labels["base"].setText(f"{100 * base[-1]['base']:.0f}% (v{base[-1]['v']})")
        gph = hist.get("gph", [])
        if gph:
            self.curve_gph.setData([a[0] for a in gph], [a[1] for a in gph])

    def _load_history_from_disk(self):
        if not os.path.exists(config.CHECKPOINT):
            return
        try:
            import torch

            data = torch.load(config.CHECKPOINT, map_location="cpu", weights_only=False)
            st = data["stats"]
            self._show_history(st["hist"])
            self._show_stats(
                {
                    "version": st["version"],
                    "train_time": st["train_time"],
                    "games": st["games"],
                    "positions": st["positions"],
                    "steps": st["steps"],
                    "buffer": 0,
                    "gph": 0,
                    "loss_p": None,
                    "loss_v": None,
                    "next_version_in": max(0.0, self.settings["version_minutes"] * 60 - st["version_time"]),
                }
            )
            self.stat_labels["buffer"].setText("— (wczyta się przy starcie)")
        except Exception:
            pass

    def shutdown(self, progress_cb=None):
        """Zatrzymuje trening z zapisem (wołane przy zamykaniu okna)."""
        if not self.manager.running:
            return
        self.manager.request_stop()
        self.manager.wait_stopped(timeout=60)
