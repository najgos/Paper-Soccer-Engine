"""Prosty silnik bez sieci: MCTS z jednakowymi priorytetami i oceną "jak blisko bramki".

Służy jako punkt odniesienia: jeśli sieć go wyraźnie bije, to znaczy,
że naprawdę czegoś się nauczyła.
"""

from .game import P1, W

UNIFORM = [1.0] * 8


def heuristic_value(state):
    """Ocena dla gracza na ruchu: im bliżej bramki przeciwnika, tym lepiej (-0.8..0.8)."""
    x, y = state.ball % W, state.ball // W
    # Gracz #1 atakuje w górę (mniejsze y), gracz #2 w dół.
    dist_to_target = y if state.to_play == P1 else 12 - y
    v = (6 - dist_to_target) / 6.0
    v -= 0.05 * abs(x - 4) / 4.0 * (1 if v > 0 else -1)  # środek boiska nieco groźniejszy
    return max(-0.8, min(0.8, 0.8 * v))


def heuristic_evaluator(states):
    return [UNIFORM] * len(states), [heuristic_value(s) for s in states]
