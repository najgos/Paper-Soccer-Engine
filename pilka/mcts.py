"""Przeszukiwanie drzewa Monte Carlo (MCTS) w wersji AlphaZero (PUCT).

Ważna cecha piłkarzyków: po odbiciu TEN SAM gracz gra dalej. Dlatego nie
odwracamy znaku oceny "co poziom drzewa", tylko pamiętamy w każdym węźle,
czyj jest ruch, i przy cofaniu wyniku (backup) liczymy ocenę z punktu
widzenia gracza, który w danym węźle wybiera krok.

Ocena pozycji przychodzi z "ewaluatora" — funkcji, która dostaje listę stanów
i zwraca (priory dla 8 rzeczywistych kierunków, ocenę dla gracza na ruchu).
Może to być sieć (lokalnie albo przez serwer GPU) albo prosta heurystyka.

Wiele drzew (np. 48 partii naraz) jest przeszukiwanych równolegle: w każdej
rundzie z każdego drzewa wybieramy liść, wszystkie liście oceniamy jednym
wywołaniem sieci (duża paczka = szybciej na GPU), potem cofamy wyniki.
"""

import math
import random

from .game import P1

VIRTUAL_LOSS = 1.0


class Node:
    __slots__ = (
        "N",
        "P",
        "W",
        "children",
        "expanded",
        "legal",
        "n",
        "state",
        "terminal",
        "to_play",
        "v",
    )

    def __init__(self, state):
        self.state = state
        self.to_play = state.to_play
        self.terminal = state.winner is not None
        self.legal = state.legal_moves()
        k = len(self.legal)
        self.P = None
        self.N = [0] * k
        self.W = [0.0] * k
        self.children = [None] * k
        self.n = 0  # suma odwiedzin dzieci
        self.v = 0.0  # ocena sieci dla gracza na ruchu w tym węźle
        self.expanded = False

    def terminal_z(self):
        """Wynik końcowy z punktu widzenia gracza #1 (+1 wygrana P1, -1 wygrana P2)."""
        return 1.0 if self.state.winner == P1 else -1.0

    def q_value(self):
        """Średnia ocena węzła z punktu widzenia gracza na ruchu."""
        if self.terminal:
            z = self.terminal_z()
            return z if self.to_play == P1 else -z
        return sum(self.W) / self.n if self.n else self.v


def expand(node, priors, value):
    p = [float(priors[d]) for d in node.legal]
    s = sum(p)
    k = len(p)
    node.P = [x / s for x in p] if s > 1e-9 else [1.0 / k] * k
    node.v = float(value)
    node.expanded = True


def add_dirichlet_noise(node, alpha, eps, rng=random):
    if not node.expanded or len(node.legal) < 2:
        return
    g = [rng.gammavariate(alpha, 1.0) for _ in node.legal]
    s = sum(g)
    node.P = [(1 - eps) * p + eps * x / s for p, x in zip(node.P, g, strict=True)]


def select(root, c_puct, fpu_reduction):
    """Schodzi od korzenia do liścia, dodając 'wirtualną przegraną' na ścieżce."""
    node = root
    path = []
    while node.expanded and not node.terminal:
        sq = math.sqrt(node.n) if node.n > 0 else 1.0
        fpu = node.v - fpu_reduction
        best_i, best = 0, -1e9
        P, N, W = node.P, node.N, node.W
        for i in range(len(P)):
            n = N[i]
            q = W[i] / n if n else fpu
            u = q + c_puct * P[i] * sq / (1 + n)
            if u > best:
                best, best_i = u, i
        N[best_i] += 1
        W[best_i] -= VIRTUAL_LOSS
        node.n += 1
        path.append((node, best_i))
        child = node.children[best_i]
        if child is None:
            s = node.state.copy()
            s.play(node.legal[best_i])
            child = Node(s)
            node.children[best_i] = child
        node = child
    return path, node


def backup(path, z_p1):
    """Cofa wynik z_p1 (punkt widzenia gracza #1) po ścieżce i zdejmuje wirtualną przegraną."""
    for node, i in path:
        node.W[i] += (z_p1 if node.to_play == P1 else -z_p1) + VIRTUAL_LOSS


def cancel(path):
    for node, i in path:
        node.N[i] -= 1
        node.W[i] += VIRTUAL_LOSS
        node.n -= 1


class Tree:
    """Drzewo przeszukiwania dla jednej partii. Korzeń można przesuwać po wykonanym kroku."""

    def __init__(self, state, key="cur"):
        self.root = Node(state.copy())
        self.key = key  # który ewaluator ocenia to drzewo
        self.target = 0  # do ilu odwiedzin korzenia szukamy

    def advance(self, d):
        r = self.root
        i = r.legal.index(d)
        child = r.children[i]
        if child is None:
            s = r.state.copy()
            s.play(d)
            child = Node(s)
        self.root = child

    def visit_policy(self):
        """Rozkład odwiedzin korzenia jako lista 8 liczb (kierunki rzeczywiste)."""
        pol = [0.0] * 8
        r = self.root
        tot = sum(r.N)
        if tot:
            for d, n in zip(r.legal, r.N, strict=True):
                pol[d] = n / tot
        return pol

    def choose(self, temperature, rng=random):
        r = self.root
        if not r.legal:
            return None
        if len(r.legal) == 1 or sum(r.N) == 0:
            if sum(r.N) == 0 and r.expanded:
                return r.legal[max(range(len(r.P)), key=lambda i: r.P[i])]
            return r.legal[0]
        if temperature <= 1e-3:
            best = max(range(len(r.N)), key=lambda i: (r.N[i], r.W[i] / r.N[i] if r.N[i] else -9))
            return r.legal[best]
        w = [n ** (1.0 / temperature) for n in r.N]
        return rng.choices(r.legal, weights=w)[0]

    def stats(self):
        """Statystyki kierunków w korzeniu: [(kierunek, udział odwiedzin, Q dla gracza na ruchu, prior)]."""
        r = self.root
        tot = sum(r.N) or 1
        out = []
        for i, d in enumerate(r.legal):
            q = r.W[i] / r.N[i] if r.N[i] else None
            out.append((d, r.N[i] / tot, q, r.P[i] if r.P else 0.0))
        out.sort(key=lambda t: -t[1])
        return out

    def pv(self, max_len=40):
        """Główny wariant: kolejne najczęściej odwiedzane kroki."""
        dirs = []
        node = self.root
        while node is not None and node.expanded and not node.terminal and node.n > 0 and len(dirs) < max_len:
            i = max(range(len(node.N)), key=lambda j: node.N[j])
            if node.N[i] == 0:
                break
            dirs.append(node.legal[i])
            node = node.children[i]
        return dirs

    def best_full_move(self):
        """Najlepszy pełny ruch gracza na ruchu: kroki z PV, dopóki trwa jego tura."""
        me = self.root.to_play
        s = self.root.state.copy()
        out = []
        for d in self.pv():
            if s.to_play != me or s.over:
                break
            s.play(d)
            out.append(d)
        return out


def run_search(
    trees, evaluators, c_puct=1.5, fpu_reduction=0.2, leaves_per_tree=1, should_stop=None, on_round=None
):
    """Prowadzi symulacje we wszystkich drzewach, aż każde osiągnie tree.target odwiedzin korzenia.

    evaluators: słownik klucz -> funkcja(states) -> (priory, oceny).
    """
    while True:
        active = [t for t in trees if not t.root.terminal and (t.root.n < t.target or not t.root.expanded)]
        if not active:
            return
        pending = {}
        for t in active:
            seen = set()
            for _ in range(leaves_per_tree):
                path, leaf = select(t.root, c_puct, fpu_reduction)
                if leaf.terminal:
                    backup(path, leaf.terminal_z())
                    continue
                if id(leaf) in seen:
                    cancel(path)
                    break
                seen.add(id(leaf))
                pending.setdefault(t.key, []).append((path, leaf))
                if not path:  # korzeń jeszcze nie oceniony — najpierw on
                    break
        for key, items in pending.items():
            priors, values = evaluators[key]([leaf.state for _, leaf in items])
            for (path, leaf), pr, v in zip(items, priors, values, strict=True):
                if not leaf.expanded:
                    expand(leaf, pr, v)
                else:
                    v = leaf.v  # ten sam liść oceniony dwa razy w jednej rundzie
                backup(path, v if leaf.to_play == P1 else -v)
        if on_round is not None:
            on_round()
        if should_stop is not None and should_stop():
            return
