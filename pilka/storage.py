"""Zapis partii treningowych na dysk i odbudowa bufora po wznowieniu.

Każda skończona partia to jedna linia JSON w pliku data/games/games_RRRRMMDD.jsonl:
    {"t": czas, "v": wersja sieci, "d": "kroki jako cyfry", "w": zwycięzca, "r": powód,
     "pi": [[nr_kroku, "16 znaków hex = 8 bajtów polityki kanonicznej"], ...]}

Plik jest dopisywany i od razu wymuszany na dysk (fsync), więc partia skończona
przed wyłączeniem komputera nie przepada.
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

    def append(self, version, dirs, winner, reason, pi_steps, pis):
        rec = {
            "t": round(time.time(), 1),
            "v": version,
            "d": "".join(map(str, dirs)),
            "w": winner,
            "r": reason,
            "pi": [[int(i), pack_pi(p)] for i, p in zip(pi_steps, pis, strict=True)],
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
                continue  # np. ucięta ostatnia linia po zaniku prądu


def count_games():
    n = 0
    for path in glob.glob(os.path.join(config.GAMES_DIR, "games_*.jsonl")):
        with open(path, "rb") as f:
            n += sum(1 for _ in f)
    return n


def samples_from_record(rec):
    """Odtwarza partię i zwraca (planes uint8, pis float32, zs float32) dla zapisanych kroków."""
    pi_map = {i: p for i, p in rec["pi"]}
    s = State()
    planes, pis, movers = [], [], []
    for i, c in enumerate(rec["d"]):
        if i in pi_map:
            planes.append(encode(s))
            pis.append(unpack_pi(pi_map[i]))
            movers.append(s.to_play)
        s.play(int(c))
    winner = rec["w"]
    zs = [1.0 if m == winner else -1.0 for m in movers]
    if not planes:
        return None
    return np.stack(planes), np.stack(pis).astype(np.float32), np.array(zs, np.float32)
