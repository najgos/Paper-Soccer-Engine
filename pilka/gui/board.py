"""Widżet planszy: rysuje boisko w stylu Kurnika, ruchy graczy, piłkę i podpowiedzi silnika."""

from PySide6.QtCore import Qt, QPointF, Signal, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QFont, QBrush, QPainterPath
from PySide6.QtWidgets import QWidget, QSizePolicy

from ..game import (W, H, NEIGHBOR, BORDER_EDGES, xy, replay, P1, P2, State)

GREEN = QColor(47, 127, 71)
DOT = QColor(255, 255, 255, 80)
LINE = QColor(255, 255, 255)
PLAYER_COLORS = {P1: QColor(255, 214, 64), P2: QColor(120, 205, 255)}
ARROW = QColor(255, 80, 60)
PV_COLOR = QColor(255, 255, 255, 200)

REASONS = {"goal": "gol", "own_goal": "gol samobójczy", "blocked": "zablokowany"}


def player_name(p):
    return "#1" if p == P1 else "#2"


class BoardWidget(QWidget):
    moveClicked = Signal(int)      # kliknięty dozwolony kierunek
    clicked = Signal()             # kliknięcie w planszę (np. wybór do podglądu)

    def __init__(self, interactive=False, compact=False, parent=None):
        super().__init__(parent)
        self.interactive = interactive
        self.compact = compact
        self.accept_input = interactive
        self.dirs = []
        self.state = State()
        self.segments = []
        self.arrows = {}          # kierunek -> waga 0..1
        self.pv = []              # kroki najlepszego ruchu do narysowania
        self.caption = ""
        self.banner = ""
        self.hover = None
        self.setMouseTracking(True)
        self.setMinimumSize(120, 160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    # ---------- dane ----------
    def set_position(self, dirs):
        dirs = list(dirs)
        if dirs != self.dirs:
            self.dirs = dirs
            self.state, self.segments = replay(dirs)
        self.update()

    def set_overlay(self, arrows=None, pv=None):
        self.arrows = arrows or {}
        self.pv = pv or []
        self.update()

    def set_caption(self, text):
        self.caption = text
        self.update()

    def set_banner(self, text):
        self.banner = text
        self.update()

    # ---------- geometria ----------
    def _geom(self):
        w, h = self.width(), self.height()
        top = 18 if self.caption else 0
        cell = min(w / (W - 1 + 2), (h - top) / (H - 1 + 2))
        x0 = (w - (W - 1) * cell) / 2
        y0 = top + (h - top - (H - 1) * cell) / 2
        return cell, x0, y0

    def _pt(self, p, g):
        cell, x0, y0 = g
        x, y = xy(p)
        return QPointF(x0 + x * cell, y0 + y * cell)

    # ---------- rysowanie ----------
    def paintEvent(self, _):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        qp.fillRect(self.rect(), GREEN)
        g = self._geom()
        cell, x0, y0 = g

        # kropki kratki
        qp.setPen(Qt.NoPen)
        qp.setBrush(DOT)
        r = max(1.0, cell * 0.035)
        for gx in range(-1, W + 1):
            for gy in range(-1, H + 1):
                qp.drawEllipse(QPointF(x0 + gx * cell, y0 + gy * cell), r, r)

        # banda
        qp.setPen(QPen(LINE, max(2.0, cell * 0.07), Qt.SolidLine, Qt.SquareCap))
        for p, q in BORDER_EDGES:
            qp.drawLine(self._pt(p, g), self._pt(q, g))

        # ruchy graczy
        width = max(1.5, cell * 0.07)
        for p, q, who in self.segments:
            qp.setPen(QPen(PLAYER_COLORS[who], width, Qt.SolidLine, Qt.RoundCap))
            qp.drawLine(self._pt(p, g), self._pt(q, g))

        # podpisy bramek
        if not self.compact or cell > 18:
            f = QFont()
            f.setBold(True)
            f.setPixelSize(max(9, int(cell * 0.4)))
            qp.setFont(f)
            qp.setPen(PLAYER_COLORS[P1])
            qp.drawText(QPointF(x0 + 6.4 * cell, y0 + 12.2 * cell), "#1")
            qp.setPen(PLAYER_COLORS[P2])
            qp.drawText(QPointF(x0 + 6.4 * cell, y0 + 0.2 * cell), "#2")

        ball = self._pt(self.state.ball, g)

        # najlepszy ruch silnika (przerywana linia)
        if self.pv:
            path = QPainterPath(ball)
            p = self.state.ball
            for d in self.pv:
                p = NEIGHBOR[p][d]
                if p < 0:
                    break
                path.lineTo(self._pt(p, g))
            qp.setBrush(Qt.NoBrush)
            qp.setPen(QPen(PV_COLOR, max(2.0, cell * 0.08), Qt.DashLine, Qt.RoundCap))
            qp.drawPath(path)

        # strzałki: rozkład odwiedzin MCTS
        if self.arrows:
            f = QFont()
            f.setPixelSize(max(8, int(cell * 0.28)))
            qp.setFont(f)
            for d, wgt in self.arrows.items():
                q = NEIGHBOR[self.state.ball][d]
                if q < 0 or wgt < 0.01:
                    continue
                end = self._pt(q, g)
                c = QColor(ARROW)
                c.setAlpha(int(70 + 185 * min(1.0, wgt)))
                qp.setPen(QPen(c, max(1.5, cell * (0.05 + 0.22 * wgt)), Qt.SolidLine, Qt.RoundCap))
                mid = QPointF(ball.x() + (end.x() - ball.x()) * 0.85, ball.y() + (end.y() - ball.y()) * 0.85)
                qp.drawLine(ball, mid)
                if not self.compact and wgt >= 0.03:
                    qp.setPen(QColor(255, 255, 255))
                    qp.drawText(QPointF(end.x() + 3, end.y() - 3), f"{wgt * 100:.0f}%")

        # dozwolone ruchy (gdy czekamy na kliknięcie)
        if self.accept_input and not self.state.over:
            for d in self.state.legal_moves():
                q = self._pt(NEIGHBOR[self.state.ball][d], g)
                hl = (self.hover == d)
                qp.setPen(QPen(QColor(255, 255, 255, 230 if hl else 150), 2))
                qp.setBrush(QColor(255, 255, 255, 120) if hl else Qt.NoBrush)
                qp.drawEllipse(q, cell * 0.16, cell * 0.16)

        # piłka
        qp.setPen(QPen(QColor(20, 20, 20), max(1.0, cell * 0.04)))
        qp.setBrush(QColor(255, 255, 255))
        br = max(3.0, cell * 0.17)
        qp.drawEllipse(ball, br, br)
        mover_color = PLAYER_COLORS[self.state.to_play]
        if not self.state.over:
            qp.setBrush(Qt.NoBrush)
            qp.setPen(QPen(mover_color, max(1.5, cell * 0.06)))
            qp.drawEllipse(ball, br * 1.6, br * 1.6)

        # podpis u góry
        if self.caption:
            f = QFont()
            f.setPixelSize(12)
            qp.setFont(f)
            qp.setPen(QColor(255, 255, 255))
            qp.drawText(QRectF(4, 0, self.width() - 8, 18), Qt.AlignLeft | Qt.AlignVCenter, self.caption)

        # wynik / komunikat
        text = self.banner
        if not text and self.state.over:
            text = f"Wygrywa {player_name(self.state.winner)} ({REASONS.get(self.state.reason, '')})"
        if text:
            f = QFont()
            f.setBold(True)
            f.setPixelSize(max(10, int(cell * (0.45 if not self.compact else 0.6))))
            qp.setFont(f)
            rect = QRectF(0, y0 + 5 * cell, self.width(), 2 * cell)
            qp.fillRect(rect, QColor(0, 0, 0, 140))
            qp.setPen(QColor(255, 255, 255))
            qp.drawText(rect, Qt.AlignCenter, text)
        qp.end()

    # ---------- mysz ----------
    def _dir_at(self, pos):
        if self.state.over:
            return None
        cell, x0, y0 = self._geom()
        fx, fy = (pos.x() - x0) / cell, (pos.y() - y0) / cell
        gx, gy = round(fx), round(fy)
        if (fx - gx) ** 2 + (fy - gy) ** 2 > 0.4 ** 2:
            return None
        bx, by = xy(self.state.ball)
        dx, dy = gx - bx, gy - by
        for d in self.state.legal_moves():
            q = NEIGHBOR[self.state.ball][d]
            if xy(q) == (gx, gy):
                return d
        return None

    def mouseMoveEvent(self, e):
        if self.accept_input:
            d = self._dir_at(e.position())
            if d != self.hover:
                self.hover = d
                self.setCursor(Qt.PointingHandCursor if d is not None else Qt.ArrowCursor)
                self.update()

    def mousePressEvent(self, e):
        self.clicked.emit()
        if self.accept_input and e.button() == Qt.LeftButton:
            d = self._dir_at(e.position())
            if d is not None:
                self.hover = None
                self.moveClicked.emit(d)

    def leaveEvent(self, _):
        if self.hover is not None:
            self.hover = None
            self.update()
