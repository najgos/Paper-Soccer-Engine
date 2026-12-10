"""Zamiana pozycji na wejście sieci (tylko numpy, bez torch).

Pozycja jest zawsze pokazywana sieci z punktu widzenia gracza na ruchu,
tak jakby atakował W GÓRĘ. Dla gracza #2 plansza jest odwracana góra-dół
(kierunki też: N<->S itd.). Dzięki temu sieć uczy się jednej strategii
zamiast dwóch.

Warstwy (11 x 13 x 9):
    0..7  narysowane odcinki wychodzące z punktu w kierunku d
    8     pozycja piłki
    9     punkty boiska (stała maska)
    10    punkty "odbijające" (banda albo już odwiedzone)
"""

import numpy as np

from .game import H, W, NPOINTS, VALID_POINTS, FLIP_V, FLIP_H, P2

N_PLANES = 11
_VALID = np.frombuffer(VALID_POINTS, np.uint8).reshape(H, W)
_FLIP_V_PLANES = list(FLIP_V) + [8, 9, 10]
_FLIP_H_PLANES = list(FLIP_H) + [8, 9, 10]
FLIP_V_ARR = np.array(FLIP_V)
FLIP_H_ARR = np.array(FLIP_H)
MIRROR_PLANES = np.array(_FLIP_H_PLANES)


def encode(state):
    """Zwraca tablicę uint8 (11, 13, 9) w orientacji kanonicznej gracza na ruchu."""
    used = np.frombuffer(bytes(state.used), np.uint8)
    bits = np.unpackbits(used[:, None], axis=1, bitorder="little")  # (117, 8), kolumna d = bit d
    out = np.empty((N_PLANES, H, W), np.uint8)
    out[0:8] = bits.T.reshape(8, H, W)
    out[8] = 0
    out[8].flat[state.ball] = 1
    out[9] = _VALID
    out[10] = np.frombuffer(bytes(state.touched), np.uint8).reshape(H, W)
    if state.to_play == P2:
        out = out[_FLIP_V_PLANES, ::-1, :]
    return np.ascontiguousarray(out)


def encode_batch(states):
    if not states:
        return np.zeros((0, N_PLANES, H, W), np.uint8)
    return np.stack([encode(s) for s in states])


def canonical_to_actual(policy, to_play):
    """Polityka w kierunkach kanonicznych -> kierunki rzeczywiste na planszy."""
    return policy[FLIP_V_ARR] if to_play == P2 else policy


def actual_to_canonical(policy, to_play):
    return policy[FLIP_V_ARR] if to_play == P2 else policy
