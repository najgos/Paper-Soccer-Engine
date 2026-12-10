"""Turns a position into the network input (numpy only, no torch).

The network always sees the position from the point of view of the player to move,
as if they were attacking UPWARDS. For player #2 the board is flipped top-bottom
(directions too: N<->S etc.). This way the network learns one strategy
instead of two.

Planes (11 x 13 x 9):
    0..7  drawn segments leaving the point in direction d
    8     ball position
    9     field points (constant mask)
    10    "bouncing" points (border or already visited)
"""

import numpy as np

from .game import FLIP_H, FLIP_V, P2, VALID_POINTS, H, W

N_PLANES = 11
_VALID = np.frombuffer(VALID_POINTS, np.uint8).reshape(H, W)
_FLIP_V_PLANES = list(FLIP_V) + [8, 9, 10]
_FLIP_H_PLANES = list(FLIP_H) + [8, 9, 10]
FLIP_V_ARR = np.array(FLIP_V)
FLIP_H_ARR = np.array(FLIP_H)
MIRROR_PLANES = np.array(_FLIP_H_PLANES)


def encode(state):
    """Returns a uint8 array (11, 13, 9) in the canonical orientation of the player to move."""
    used = np.frombuffer(bytes(state.used), np.uint8)
    bits = np.unpackbits(used[:, None], axis=1, bitorder="little")  # (117, 8), column d = bit d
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
    """Policy over canonical directions -> actual directions on the board."""
    return policy[FLIP_V_ARR] if to_play == P2 else policy


def actual_to_canonical(policy, to_play):
    return policy[FLIP_V_ARR] if to_play == P2 else policy
