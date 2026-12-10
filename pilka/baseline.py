"""Simple engine without a network: MCTS with uniform priors and a "how close to the goal" evaluation.

It serves as a reference point: if the network clearly beats it,
it has really learned something.
"""

from .game import P1, W

UNIFORM = [1.0] * 8


def heuristic_value(state):
    """Evaluation for the player to move: the closer to the opponent's goal, the better (-0.8..0.8)."""
    x, y = state.ball % W, state.ball // W
    # Player #1 attacks upwards (smaller y), player #2 downwards.
    dist_to_target = y if state.to_play == P1 else 12 - y
    v = (6 - dist_to_target) / 6.0
    v -= 0.05 * abs(x - 4) / 4.0 * (1 if v > 0 else -1)  # the centre of the field is slightly more dangerous
    return max(-0.8, min(0.8, 0.8 * v))


def heuristic_evaluator(states):
    return [UNIFORM] * len(states), [heuristic_value(s) for s in states]
