"""Monte Carlo tree search (MCTS), AlphaZero version (PUCT).

An important feature of paper soccer: after a bounce THE SAME player moves again.
So we do not flip the sign of the value "every tree level"; instead every node
remembers whose move it is, and during backup the value is taken from the point
of view of the player who chooses the step in that node.

Position evaluations come from an "evaluator" — a function that takes a list of
states and returns (priors for the 8 actual directions, value for the player to move).
It can be the network (in-process or via the GPU server) or a simple heuristic.

Many trees (e.g. 48 games at once) are searched in parallel: in every round
we pick a leaf from every tree, evaluate all leaves with one network call
(a big batch = faster on the GPU), then back the results up.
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
        self.n = 0  # sum of the children's visits
        self.v = 0.0  # network value for the player to move in this node
        self.expanded = False

    def terminal_z(self):
        """Final result from player #1's point of view (+1 P1 wins, -1 P2 wins)."""
        return 1.0 if self.state.winner == P1 else -1.0

    def q_value(self):
        """Mean value of the node from the point of view of the player to move."""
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
    """Descends from the root to a leaf, adding a 'virtual loss' along the path."""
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
    """Backs the result z_p1 (player #1's point of view) up the path and removes the virtual loss."""
    for node, i in path:
        node.W[i] += (z_p1 if node.to_play == P1 else -z_p1) + VIRTUAL_LOSS


def cancel(path):
    for node, i in path:
        node.N[i] -= 1
        node.W[i] += VIRTUAL_LOSS
        node.n -= 1


class Tree:
    """Search tree for one game. The root can be moved forward after a step is played."""

    def __init__(self, state, key="cur"):
        self.root = Node(state.copy())
        self.key = key  # which evaluator evaluates this tree
        self.target = 0  # search until the root has this many visits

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
        """Root visit distribution as a list of 8 numbers (actual directions)."""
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
        """Root direction statistics: [(direction, visit share, Q for the player to move, prior)]."""
        r = self.root
        tot = sum(r.N) or 1
        out = []
        for i, d in enumerate(r.legal):
            q = r.W[i] / r.N[i] if r.N[i] else None
            out.append((d, r.N[i] / tot, q, r.P[i] if r.P else 0.0))
        out.sort(key=lambda t: -t[1])
        return out

    def pv(self, max_len=40):
        """Principal variation: the most visited steps in turn."""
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
        """Best full move of the player to move: PV steps while their turn lasts."""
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
    """Runs simulations in all trees until each reaches tree.target root visits.

    evaluators: dict key -> function(states) -> (priors, values).
    leaves_per_tree: how many leaves each tree sends for evaluation per round (virtual loss keeps them
    apart): one number for all trees, or a dict tree key -> number (1 for keys not in it).
    More leaves = fewer, bigger requests (much faster when every request waits for a server), at the
    cost of a slightly less precise search.
    """
    while True:
        active = [t for t in trees if not t.root.terminal and (t.root.n < t.target or not t.root.expanded)]
        if not active:
            return
        pending = {}
        for t in active:
            seen = set()
            n_leaves = leaves_per_tree.get(t.key, 1) if isinstance(leaves_per_tree, dict) else leaves_per_tree
            for _ in range(n_leaves):
                path, leaf = select(t.root, c_puct, fpu_reduction)
                if leaf.terminal:
                    backup(path, leaf.terminal_z())
                    continue
                if id(leaf) in seen:
                    cancel(path)
                    break
                seen.add(id(leaf))
                pending.setdefault(t.key, []).append((path, leaf))
                if not path:  # root not evaluated yet — evaluate it first
                    break
        for key, items in pending.items():
            priors, values = evaluators[key]([leaf.state for _, leaf in items])
            for (path, leaf), pr, v in zip(items, priors, values, strict=True):
                if not leaf.expanded:
                    expand(leaf, pr, v)
                else:
                    v = leaf.v  # the same leaf evaluated twice in one round
                backup(path, v if leaf.to_play == P1 else -v)
        if on_round is not None:
            on_round()
        if should_stop is not None and should_stop():
            return
