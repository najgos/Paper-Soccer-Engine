"""Saves training games to disk and rebuilds the buffer after a resume.

Every finished game is one JSON line in data/games/games_YYYYMMDD.jsonl:
    {"t": time, "v": network version, "d": "steps as digits", "w": winner, "r": reason,
     "pi": [[step_no, "16 hex chars = 8 bytes of the canonical policy", q], ...]}

q is the MCTS root evaluation for the player to move (-1..1). Older games have no q
(two-element entries); for them the value target is the game result alone.

The file is appended to and immediately forced to disk (fsync), so a game finished
before the computer is switched off is not lost.
"""

import glob
import json
import os
import time

import numpy as np

from . import config
from .encoding import encode
from .game import State


def pack_pi(pi):
    q = np.clip(np.rint(np.asarray(pi) * 255.0), 0, 255).astype(np.uint8)
    return q.tobytes().hex()


def unpack_pi(text):
    a = np.frombuffer(bytes.fromhex(text), np.uint8).astype(np.float32)
    s = a.sum()
    return a / s if s > 0 else a


class GameLog:
    def __init__(self):
        config.ensure_dirs()
        self._file = None
        self._day = None

    def _open(self):
        day = time.strftime("%Y%m%d")
        if day != self._day:
            if self._file:
                self._file.close()
            self._file = open(os.path.join(config.GAMES_DIR, f"games_{day}.jsonl"), "a", encoding="utf-8")
            self._day = day
        return self._file

    def append(self, version, dirs, winner, reason, pi_steps, pis, qs):
        rec = {
            "t": round(time.time(), 1),
            "v": version,
            "d": "".join(map(str, dirs)),
            "w": winner,
            "r": reason,
            "pi": [
                [int(i), pack_pi(p), round(float(q), 3)] for i, p, q in zip(pi_steps, pis, qs, strict=True)
            ],
        }
        f = self._open()
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())

    def close(self):
        if self._file:
            self._file.close()
            self._file = None


def iter_games_newest_first():
    for path in sorted(glob.glob(os.path.join(config.GAMES_DIR, "games_*.jsonl")), reverse=True):
        try:
            with open(path, encoding="utf-8") as f:
                lines = f.readlines()
        except OSError:
            continue
        for line in reversed(lines):
            try:
                yield json.loads(line)
            except ValueError:
                continue  # e.g. a truncated last line after a power cut


def count_games():
    n = 0
    for path in glob.glob(os.path.join(config.GAMES_DIR, "games_*.jsonl")):
        with open(path, "rb") as f:
            n += sum(1 for _ in f)
    return n


def value_targets(zs, qs, q_mix):
    """Value target: a mix of the game result z and the MCTS evaluation q (NaN q = result only).

    The result of a long game is a very noisy label for an early position; the search
    evaluation of that position is much less noisy. Averaging both is the "Q+Z" target.
    """
    zs = np.asarray(zs, np.float32)
    qs = np.asarray(qs, np.float32)
    mixed = (1.0 - q_mix) * zs + q_mix * qs
    return np.where(np.isnan(qs), zs, mixed).astype(np.float32)


def samples_from_record(rec):
    """Replays a game and returns (planes uint8, pis float32, zs float32, qs float32) for the recorded steps.

    qs is NaN where the record has no MCTS evaluation (games saved before it was recorded).
    """
    entries = {e[0]: e for e in rec["pi"]}
    s = State()
    planes, pis, movers, qs = [], [], [], []
    for i, c in enumerate(rec["d"]):
        e = entries.get(i)
        if e is not None:
            planes.append(encode(s))
            pis.append(unpack_pi(e[1]))
            movers.append(s.to_play)
            qs.append(e[2] if len(e) > 2 else np.nan)
        s.play(int(c))
    winner = rec["w"]
    zs = [1.0 if m == winner else -1.0 for m in movers]
    if not planes:
        return None
    return (
        np.stack(planes),
        np.stack(pis).astype(np.float32),
        np.array(zs, np.float32),
        np.array(qs, np.float32),
    )
