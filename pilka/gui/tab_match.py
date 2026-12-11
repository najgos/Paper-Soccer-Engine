"""Match tab: matches between engines (network versions or the simple engine).

Several matches can run at once, each in its own process. Every match is saved after each finished
game, so an unfinished one (stopped, or the window closed) can be resumed later. The board shows any
game in progress of the selected match live, or any of its finished games.
"""

import multiprocessing as mp
import queue
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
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
from ..matchproc import (
    delete_match,
    elo_estimate,
    engine_label,
    load_matches,
    match_main,
    match_score,
    new_record,
    save_match,
)
from .board import PLAYER_COLORS, REASONS, BoardWidget
from .common import fill_engine_combo

MAX_RUNNING = 4  # matches running at the same time (each process needs graphics card memory)
GREEN, RED, ORANGE = QColor("#43a047"), QColor("#e53935"), QColor("#fb8c00")


def elo_text(wins, games):
    """Elo difference with its 95% range; with all games won (or lost) only a bound is known."""
    elo, lo, hi = elo_estimate(wins, games)
    if wins == games:
        return f"at least {lo:+.0f} Elo (95% certain)"
    if wins == 0:
        return f"at most {hi:+.0f} Elo (95% certain)"
    return f"{elo:+.0f} Elo   (95% certain: {lo:+.0f} … {hi:+.0f})"


def side_name(side):
    return "#1" if side == P1 else "#2"


class MatchRun:
    """One match: its saved record and, while it runs, its process and live data."""

    def __init__(self, rec):
        self.rec = rec
        self.proc = self.out_q = self.stop_ev = self.pause_ev = self.watch = None
        self.paused_at = None
        self.paused_total = 0.0
        self.run_started = 0.0
        self.time_before_run = 0.0  # active time of the earlier runs (before the last Resume)
        self.stopping = False
        self.summary = []  # games in progress: [(game_no, steps)]
        self.detail = None  # the watched game: (game_no, steps, side_a, policy, q, to_play)
        self.detail_new = False  # a live message arrived since the board last drew it
        self.error = None

    # ---------- state ----------
    @property
    def id(self):
        return self.rec["id"]

    @property
    def spec(self):
        return self.rec["spec"]

    @property
    def results(self):
        return self.rec["results"]

    def running(self):
        return self.proc is not None

    def paused(self):
        return self.paused_at is not None

    def finished(self):
        return self.rec["status"] == "finished"

    def remaining(self):
        done = {r[0] for r in self.results}
        return [i for i in range(self.spec["games"]) if i not in done]

    def active_time(self):
        """Seconds the match has been playing (pauses excluded), over all its runs."""
        if not self.running():
            return self.rec.get("active_time", 0.0)
        # Not rec["active_time"]: it is rewritten after every game and would count this run again.
        now = time.time()
        paused = self.paused_total + (now - self.paused_at if self.paused_at is not None else 0.0)
        return self.time_before_run + now - self.run_started - paused

    def status_text(self):
        if self.running():
            return "stopping…" if self.stopping else ("paused" if self.paused() else "running")
        return "finished" if self.finished() else "unfinished — can be resumed"

    # ---------- control ----------
    def start(self):
        """Starts (or resumes) the match: plays the games that are not finished yet."""
        s = self.spec
        ctx = mp.get_context("spawn")
        self.out_q = ctx.Queue()
        self.stop_ev = ctx.Event()
        self.pause_ev = ctx.Event()
        self.watch = ctx.Value("i", -1)
        self.proc = ctx.Process(
            target=match_main,
            args=(
                s["key_a"],
                s["key_b"],
                s["games"],
                s["sims"],
                s["random_steps"],
                s.get("parallel") or 32,
                self.out_q,
                self.stop_ev,
                self.pause_ev,
                self.remaining(),
                self.watch,
            ),
            daemon=True,
        )
        self.proc.start()
        self.run_started = time.time()
        self.time_before_run = self.rec.get("active_time", 0.0)
        self.paused_at, self.paused_total = None, 0.0
        self.stopping, self.summary, self.detail, self.error = False, [], None, None

    def set_paused(self, on):
        if not self.running() or on == self.paused():
            return
        if on:
            self.pause_ev.set()
            self.paused_at = time.time()
        else:
            self.pause_ev.clear()
            self.paused_total += time.time() - self.paused_at
            self.paused_at = None
        self.save()

    def stop(self):
        if self.running():
            self.stopping = True
            self.stop_ev.set()

    def set_watch(self, game_no):
        """Which game in progress to send live (None = follow automatically)."""
        if self.watch is not None:
            self.watch.value = -1 if game_no is None else game_no

    def save(self):
        self.rec["active_time"] = self.active_time()
        save_match(self.rec)

    def poll(self):
        """Reads the messages from the match process. Returns (new finished games, whether it ended)."""
        if not self.running():
            return [], False
        # Checked BEFORE reading: a process that has already exited has delivered all its messages.
        dead = not self.proc.is_alive()
        new, ended = [], False
        while True:
            try:
                msg = self.out_q.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "live":
                self.summary, self.detail = msg[1], msg[2]
                self.detail_new = True
            elif msg[0] == "game":
                r = list(msg[1:])
                self.results.append(r)
                new.append(r)
            else:  # "done" or "error"
                if msg[0] == "error":
                    self.error = msg[1]
                ended = True
                break
        if new:
            self.save()
        if dead and not ended:
            ended = True
            self.error = "The match process ended unexpectedly."
        if ended:
            self.close_process()
        return new, ended

    def close_process(self):
        """Ends the match process and saves the match as finished or unfinished."""
        self.proc.join(timeout=5)
        if self.proc.is_alive():
            self.proc.terminate()
        self.rec["active_time"] = self.active_time()
        self.proc = self.out_q = self.stop_ev = self.pause_ev = self.watch = None
        self.paused_at, self.stopping, self.summary, self.detail = None, False, [], None
        self.rec["status"] = "unfinished" if self.remaining() else "finished"
        save_match(self.rec)


class MatchTab(QWidget):
    openInAnalysis = Signal(object)  # list of steps

    def __init__(self, parent=None):
        super().__init__(parent)
        self.runs = {}  # match id -> MatchRun
        self.selected = None  # id of the selected match
        self.live_mode = True  # the board follows a game in progress (until a finished game is picked)
        self.hold_until = 0.0  # a game that just ended stays on the board for a moment
        self.live_updates = 0
        self.closing = False

        # ---------- left: board ----------
        self.board = BoardWidget(interactive=False)
        # Which engine plays which side, in the colours of the lines on the board.
        self.sides_lbl = QLabel("")
        self.sides_lbl.setStyleSheet(
            "background: #2e6b3a; padding: 6px 10px; font-size: 15px; font-weight: bold; border-radius: 4px;"
        )
        self.sides_lbl.setVisible(False)
        self.watch_combo = QComboBox()
        self.watch_combo.setMinimumWidth(260)
        self.watch_combo.currentIndexChanged.connect(self._watch_changed)
        left = QVBoxLayout()
        left.addWidget(self.sides_lbl)
        left.addWidget(self.board, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Watch live:"))
        row.addWidget(self.watch_combo)
        hint = QLabel("Red arrows: how the engine to move spreads its simulations.")
        hint.setStyleSheet("color: #888;")
        row.addWidget(hint, 1)
        left.addLayout(row)

        # ---------- right: new match ----------
        side = QVBoxLayout()
        g = QGroupBox("New match")
        form = QFormLayout(g)
        self.combo_a = QComboBox()
        self.combo_b = QComboBox()
        refresh = QPushButton("↻ Refresh the list of network versions")
        refresh.clicked.connect(self.refresh_engines)
        form.addRow("Engine A:", self.combo_a)
        form.addRow("Engine B:", self.combo_b)
        form.addRow(refresh)
        self.games_sb = self._spin(
            2, 1000, 100, 10, "Each engine plays half of the games as #1 and half as #2."
        )
        self.sims_sb = self._spin(
            8, 1600, 200, 25, "MCTS simulations each engine runs before every step (the same for both)."
        )
        self.random_sb = self._spin(
            0,
            30,
            4,
            1,
            "The first steps of every game are drawn at random from the search results,\n"
            "so the games differ (without it, the same engines would repeat the same game).",
        )
        self.parallel_sb = self._spin(
            1,
            64,
            32,
            1,
            "How many games of the match are played at the same time. Their positions go to the graphics\n"
            "card together, so more games at once = a faster match. With 1 the games are played one by one.",
        )
        form.addRow("Games:", self.games_sb)
        form.addRow("Simulations per step:", self.sims_sb)
        form.addRow("Random opening steps:", self.random_sb)
        form.addRow("Games at once:", self.parallel_sb)
        self.start_btn = QPushButton("▶ Start new match")
        self.start_btn.clicked.connect(self.start_new)
        form.addRow(self.start_btn)
        note = QLabel(
            f"Up to {MAX_RUNNING} matches can run at once. They share the graphics card "
            "(with each other and with training), so each one is slower."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #888;")
        form.addRow(note)
        side.addWidget(g)

        # ---------- right: matches ----------
        mg = QGroupBox("Matches (newest first)")
        ml = QVBoxLayout(mg)
        self.match_list = QListWidget()
        self.match_list.currentItemChanged.connect(self._match_selected)
        ml.addWidget(self.match_list)
        row = QHBoxLayout()
        self.pause_btn = QPushButton("⏸ Pause")
        self.pause_btn.clicked.connect(self.pause_or_resume)
        self.stop_btn = QPushButton("⏹ Stop")
        self.stop_btn.setToolTip("Stops the match; it stays on the list and can be resumed later.")
        self.stop_btn.clicked.connect(self.stop_selected)
        self.delete_btn = QPushButton("🗑 Delete")
        self.delete_btn.clicked.connect(self.delete_selected)
        for b in (self.pause_btn, self.stop_btn, self.delete_btn):
            row.addWidget(b)
        ml.addLayout(row)
        side.addWidget(mg, 2)

        # ---------- right: result of the selected match ----------
        rg = QGroupBox("Result of the selected match")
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

        # ---------- right: finished games of the selected match ----------
        gg = QGroupBox("Finished games (click one to see it on the board)")
        gl = QVBoxLayout(gg)
        self.games_list = QListWidget()
        self.games_list.currentItemChanged.connect(self._show_game)
        gl.addWidget(self.games_list)
        self.live_btn = QPushButton("▶ Back to live view")
        self.live_btn.setToolTip("Follow the games in progress again")
        self.live_btn.clicked.connect(self.go_live)
        open_btn = QPushButton("Open in Analysis")
        open_btn.setToolTip("Open the selected game in the Analysis tab")
        open_btn.clicked.connect(self._open_in_analysis)
        row = QHBoxLayout()
        row.addWidget(self.live_btn, 1)
        row.addWidget(open_btn, 1)
        gl.addLayout(row)
        side.addWidget(gg, 2)

        lay = QHBoxLayout(self)
        lay.addLayout(left, 3)
        sw = QWidget()
        sw.setLayout(side)
        sw.setMaximumWidth(500)
        lay.addWidget(sw, 2)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(200)
        self.refresh_engines()
        for rec in load_matches():
            self.runs[rec["id"]] = MatchRun(rec)
        self._rebuild_match_list()
        self._show_selected()

    @staticmethod
    def _spin(lo, hi, value, step, tip):
        sb = QSpinBox()
        sb.setRange(lo, hi)
        sb.setSingleStep(step)
        sb.setValue(value)
        sb.setToolTip(tip)
        return sb

    # ---------- engines ----------
    def refresh_engines(self):
        fill_engine_combo(self.combo_a, self.combo_a.currentData())
        keep_b = self.combo_b.currentData()
        fill_engine_combo(self.combo_b, keep_b)
        if keep_b is None and self.combo_b.count() > 1:
            self.combo_b.setCurrentIndex(1)

    # ---------- the list of matches ----------
    def run(self):
        """The selected match (or None)."""
        return self.runs.get(self.selected)

    def running_count(self):
        return sum(1 for r in self.runs.values() if r.running())

    def _match_text(self, run):
        s = run.spec
        n, wins = match_score(run.rec)
        when = time.strftime("%d.%m %H:%M", time.localtime(run.rec.get("created", 0)))
        return f"{s['a']} – {s['b']}   {wins}:{n - wins}   ({n} of {s['games']} games)   · {run.status_text()}   · {when}"

    def _match_color(self, run):
        if run.running():
            return ORANGE if run.paused() else GREEN
        return None if run.finished() else ORANGE

    def _rebuild_match_list(self):
        self.match_list.blockSignals(True)
        self.match_list.clear()
        ordered = sorted(self.runs.values(), key=lambda r: (r.rec.get("created", 0), r.id), reverse=True)
        for run in ordered:
            item = QListWidgetItem(self._match_text(run))
            item.setData(Qt.UserRole, run.id)
            color = self._match_color(run)
            if color is not None:
                item.setForeground(color)
            self.match_list.addItem(item)
        if self.selected not in self.runs:
            self.selected = ordered[0].id if ordered else None
        for i in range(self.match_list.count()):
            if self.match_list.item(i).data(Qt.UserRole) == self.selected:
                self.match_list.setCurrentRow(i)
        self.match_list.blockSignals(False)

    def _refresh_match_texts(self):
        for i in range(self.match_list.count()):
            item = self.match_list.item(i)
            run = self.runs.get(item.data(Qt.UserRole))
            if run is None:
                continue
            text = self._match_text(run)
            if item.text() != text:
                item.setText(text)
            color = self._match_color(run)
            item.setForeground(color if color is not None else self.palette().text().color())

    def _match_selected(self, item, _prev=None):
        self.selected = item.data(Qt.UserRole) if item is not None else None
        self._show_selected()

    def _show_selected(self):
        """Shows the selected match: its result, finished games, buttons and the live board."""
        run = self.run()
        self.live_mode, self.hold_until = True, 0.0
        self.games_list.blockSignals(True)
        self.games_list.clear()
        if run is not None:
            for r in run.results:
                self._add_game_item(run, *r)
        self.games_list.blockSignals(False)
        self.board.set_position([])
        self.board.set_overlay()
        self.board.set_caption("")
        self.sides_lbl.setVisible(False)
        if run is not None and run.running():
            run.set_watch(None)
            run.detail_new = True
        self._rebuild_watch_combo()
        self._update_result()
        self._update_buttons()

    def _update_buttons(self):
        run = self.run()
        self.start_btn.setEnabled(self.running_count() < MAX_RUNNING)
        if run is None:
            for b in (self.pause_btn, self.stop_btn, self.delete_btn, self.live_btn):
                b.setEnabled(False)
            return
        if run.running():
            self.pause_btn.setText("▶ Resume" if run.paused() else "⏸ Pause")
            self.pause_btn.setEnabled(not run.stopping)
        else:
            self.pause_btn.setText("▶ Resume")
            can_resume = not run.finished() and run.spec.get("key_a") is not None
            self.pause_btn.setEnabled(can_resume and self.running_count() < MAX_RUNNING)
        self.stop_btn.setEnabled(run.running() and not run.stopping)
        self.delete_btn.setEnabled(not run.stopping)
        self.live_btn.setEnabled(run.running() and not self.live_mode)

    # ---------- starting, pausing, stopping, deleting ----------
    def start_new(self):
        key_a, key_b = self.combo_a.currentData(), self.combo_b.currentData()
        if key_a is None or key_b is None:
            return
        if self.running_count() >= MAX_RUNNING:
            QMessageBox.information(self, "Match", f"At most {MAX_RUNNING} matches can run at once.")
            return
        spec = {
            "key_a": key_a,
            "key_b": key_b,
            "a": engine_label(key_a),
            "b": engine_label(key_b),
            "games": self.games_sb.value(),
            "sims": self.sims_sb.value(),
            "random_steps": self.random_sb.value(),
            "parallel": self.parallel_sb.value(),
        }
        if spec["a"] == spec["b"]:
            spec["b"] += " (B)"
        run = MatchRun(new_record(spec))
        run.save()
        self.runs[run.id] = run
        run.start()
        self.selected = run.id
        self._rebuild_match_list()
        self._show_selected()
        self.lbl_progress.setText("Loading the engines…")

    def pause_or_resume(self):
        run = self.run()
        if run is None:
            return
        if run.running():
            run.set_paused(not run.paused())
        else:
            if self.running_count() >= MAX_RUNNING:
                QMessageBox.information(self, "Match", f"At most {MAX_RUNNING} matches can run at once.")
                return
            run.start()
            self.live_mode, self.hold_until = True, 0.0
        self._refresh_match_texts()
        self._update_result()
        self._update_buttons()

    def stop_selected(self):
        run = self.run()
        if run is not None:
            run.stop()
            self._refresh_match_texts()
            self._update_buttons()

    def delete_selected(self):
        run = self.run()
        if run is None:
            return
        n, wins = match_score(run.rec)
        answer = QMessageBox.question(
            self,
            "Delete match",
            f"Delete the match {run.spec['a']} – {run.spec['b']} ({wins}:{n - wins}, {n} games)?\n"
            "It is removed from the list and from the disk; this cannot be undone.",
        )
        if answer != QMessageBox.Yes:
            return
        if run.running():
            run.stop()
            end = time.time() + 10
            while run.running() and time.time() < end:
                run.poll()
                time.sleep(0.05)
            if run.running():
                run.close_process()
        delete_match(run.id)
        del self.runs[run.id]
        self.selected = None
        self._rebuild_match_list()
        self._show_selected()

    # ---------- receiving results ----------
    def poll(self):
        sel = self.run()
        changed = False
        for run in list(self.runs.values()):
            if not run.running():
                continue
            new, ended = run.poll()
            changed = changed or bool(new) or ended
            if run is sel:
                for r in new:
                    self._add_game_item(run, *r)
                    self._game_ended_on_board(run, *r)
            if ended and run.error is not None and not self.closing:
                QMessageBox.warning(
                    self, "Match error", f"{run.spec['a']} – {run.spec['b']}:\n{run.error[-3000:]}"
                )
        self._refresh_match_texts()
        if sel is not None:
            if sel.running():
                self._update_watch_combo()
                self._show_live(sel)
            self._update_progress()
            if changed:
                self._update_result()
        self._update_buttons()

    def _add_game_item(self, run, index, a_won, side_a, dirs, reason):
        a, b = run.spec["a"], run.spec["b"]
        item = QListWidgetItem(
            f"{index + 1}. {a if a_won else b} won ({REASONS[reason]}), {len(dirs)} steps — "
            f"{a} played {side_name(side_a)}"
        )
        item.setData(Qt.UserRole, dirs)
        item.setData(Qt.UserRole + 1, side_a)
        item.setForeground(GREEN if a_won else RED)
        self.games_list.addItem(item)

    def _update_result(self):
        run = self.run()
        if run is None:
            for w in (self.lbl_score, self.lbl_elo, self.lbl_verdict, self.lbl_sides, self.lbl_progress):
                w.setText("")
            self.lbl_score.setText("—")
            return
        a, b = run.spec["a"], run.spec["b"]
        n, wins = match_score(run.rec)
        self.lbl_score.setText(f"{a}  {wins} : {n - wins}  {b}")
        if n == 0:
            self.lbl_elo.setText("")
            self.lbl_verdict.setText("")
            self.lbl_sides.setText("")
        else:
            _, lo, hi = elo_estimate(wins, n)
            self.lbl_elo.setText(f"{a} vs {b}: {elo_text(wins, n)}")
            if lo > 0:
                verdict, color = f"{a} is stronger.", "#2e7d32"
            elif hi < 0:
                verdict, color = f"{b} is stronger.", "#c62828"
            else:
                verdict, color = "Too few games to say which one is stronger.", "#888888"
            self.lbl_verdict.setText(verdict)
            self.lbl_verdict.setStyleSheet(f"color: {color}; font-weight: bold;")
            as1 = [r for r in run.results if r[2] == P1]
            as2 = [r for r in run.results if r[2] != P1]
            self.lbl_sides.setText(
                f"{a} as #1 (starts): {sum(1 for r in as1 if r[1])}/{len(as1)} won,   "
                f"as #2: {sum(1 for r in as2 if r[1])}/{len(as2)} won"
                if run.results
                else ""
            )
        self._update_progress()

    def _update_progress(self):
        run = self.run()
        if run is None:
            return
        n, total = len(run.results), run.spec["games"]
        if run.running():
            text = f"{n} of {total} games played"
            if n > 0 and run.active_time() > 0:
                left = run.active_time() / n * (total - n)  # average time per game so far
                text += f", about {left / 60:.0f} min left"
            text = ("⏸ Paused — " if run.paused() else "") + text + "."
        elif run.finished():
            text = f"Finished after {run.active_time() / 60:.1f} min of play."
        else:
            text = (
                f"Unfinished: {n} of {total} games played. “▶ Resume” continues it "
                "(games that were in progress start again)."
            )
        self.lbl_progress.setText(text)

    # ---------- live board ----------
    def _show_sides(self, run, side_a):
        """Above the board: which engine plays which side, in the colours of its lines."""
        a, b = run.spec["a"], run.spec["b"]
        first, second = (a, b) if side_a == P1 else (b, a)
        c1, c2 = PLAYER_COLORS[P1].name(), PLAYER_COLORS[P2].name()
        self.sides_lbl.setText(
            f"<span style='color:{c1}'>━━ #1 {first}</span>"
            f"<span style='color:#e0e0e0; font-weight:normal'> (starts, defends the bottom goal)</span>"
            f"&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:{c2}'>━━ #2 {second}</span>"
            f"<span style='color:#e0e0e0; font-weight:normal'> (defends the top goal)</span>"
        )
        self.sides_lbl.setVisible(True)

    def _show_live(self, run):
        if not self.live_mode or time.time() < self.hold_until or run.detail is None or not run.detail_new:
            return
        run.detail_new = False
        index, dirs, side_a, pol, q, to_play = run.detail
        self.live_updates += 1
        a, b = run.spec["a"], run.spec["b"]
        self._show_sides(run, side_a)
        self.board.set_position(dirs)
        self.board.set_overlay({d: w for d, w in enumerate(pol) if w > 0})
        self.board.set_caption(
            f"Live · game {index + 1} · step {len(dirs)} · {a if to_play == side_a else b} to move: "
            f"{win_percent(q):.0f}%   ({len(run.summary)} games in progress)"
        )

    def _game_ended_on_board(self, run, index, a_won, side_a, dirs, reason):
        """The watched game has just ended: its final position stays on the board for a moment."""
        if not self.live_mode or run.detail is None or run.detail[0] != index:
            return
        a, b = run.spec["a"], run.spec["b"]
        self.board.set_position(dirs)
        self.board.set_overlay()
        self.board.set_caption(
            f"Game {index + 1}: {a if a_won else b} won ({REASONS[reason]}) — {a} played {side_name(side_a)}"
        )
        self._show_sides(run, side_a)
        self.hold_until = time.time() + 2.0
        run.detail = None
        if self.watch_combo.currentData() == index:  # the chosen game is over: follow automatically
            self.watch_combo.setCurrentIndex(0)

    def _rebuild_watch_combo(self):
        run = self.run()
        self.watch_combo.blockSignals(True)
        self.watch_combo.clear()
        if run is not None and run.running():
            self.watch_combo.addItem("Follow automatically", None)
            for index, steps in run.summary:
                self.watch_combo.addItem(f"Game {index + 1} · step {steps}", index)
        else:
            self.watch_combo.addItem("— (the selected match is not running)", None)
        self.watch_combo.setEnabled(run is not None and run.running())
        self.watch_combo.blockSignals(False)

    def _update_watch_combo(self):
        """Keeps the list of games in progress current without losing the chosen game."""
        run = self.run()
        have = [self.watch_combo.itemData(i) for i in range(1, self.watch_combo.count())]
        want = [index for index, _ in run.summary]
        if not self.watch_combo.isEnabled() or have != want:
            keep = self.watch_combo.currentData()
            self._rebuild_watch_combo()
            i = self.watch_combo.findData(keep) if keep is not None else 0
            self.watch_combo.blockSignals(True)
            self.watch_combo.setCurrentIndex(max(0, i))
            self.watch_combo.blockSignals(False)
            if keep is not None and i < 0:
                run.set_watch(None)
        else:
            for i, (index, steps) in enumerate(run.summary, 1):
                text = f"Game {index + 1} · step {steps}"
                if self.watch_combo.itemText(i) != text:
                    self.watch_combo.setItemText(i, text)

    def _watch_changed(self, _i):
        run = self.run()
        if run is None or not run.running():
            return
        run.set_watch(self.watch_combo.currentData())
        self.go_live()

    def go_live(self):
        self.live_mode, self.hold_until = True, 0.0
        if self.run() is not None:
            self.run().detail_new = True  # redraw the live game at once (also while paused)
        self.games_list.blockSignals(True)
        self.games_list.setCurrentItem(None)
        self.games_list.blockSignals(False)
        self._update_buttons()

    def _selected_dirs(self):
        item = self.games_list.currentItem()
        return item.data(Qt.UserRole) if item is not None else None

    def _show_game(self, *_):
        item = self.games_list.currentItem()
        run = self.run()
        if item is None or run is None:
            return
        self.live_mode = False  # a game picked from the list stays on the board
        self.board.set_position(item.data(Qt.UserRole))
        self.board.set_overlay()
        back = "   ·   “▶ Back to live view” follows the games again" if run.running() else ""
        self.board.set_caption(item.text() + back)
        self._show_sides(run, item.data(Qt.UserRole + 1))
        self._update_buttons()

    def _open_in_analysis(self):
        dirs = self._selected_dirs()
        if dirs is not None:
            self.openInAnalysis.emit(list(dirs))

    # ---------- closing the window ----------
    def shutdown(self):
        """Stops all running matches; they are saved and can be resumed after the next start."""
        self.closing = True
        running = [r for r in self.runs.values() if r.running()]
        for run in running:
            run.stop()
        end = time.time() + 10
        while any(r.running() for r in running) and time.time() < end:
            for run in running:
                run.poll()
            time.sleep(0.05)
        for run in running:
            if run.running():
                run.close_process()
        self.timer.stop()
