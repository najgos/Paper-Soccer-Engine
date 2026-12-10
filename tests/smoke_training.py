"""Test dymny treningu: cały trening w miniaturze, w folderze tymczasowym.

Uruchamia `python -m pilka.training` dwa razy na tych samych danych:
1. od zera: procesy, partie, nauka, zapis, nowa wersja sieci i mecz kontrolny,
2. wznowienie: bufor odbudowany z dysku, liczniki rosną dalej.

Nie dotyka data/ — dane idą do folderu tymczasowego (zmienna PILKA_DATA).
Uruchomienie: .venv\\Scripts\\python tests\\smoke_training.py   (około 3 minut)
"""

import glob
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TINY = [
    "workers=1",
    "games_per_worker=4",
    "sims=8",
    "channels=16",
    "blocks=1",
    "batch_size=32",
    "buffer_size=5000",
    "min_buffer=200",
    "save_minutes=0.5",
    "version_minutes=0.4",
    "eval_games=2",
    "eval_sims=8",
    "baseline_sims=16",
]


def run(data_dir, minutes):
    env = dict(os.environ, PILKA_DATA=data_dir, PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-m", "pilka.training", "--minutes", str(minutes), "--set", *TINY]
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=600)
    out = p.stdout + p.stderr
    print(out[-3000:])
    check(p.returncode == 0, f"kod wyjścia {p.returncode}")
    check("Traceback" not in out, "brak wyjątków w wyjściu")
    check(not os.path.exists(os.path.join(data_dir, "error.log")), "brak error.log")
    return out


def stats(data_dir):
    import torch

    d = torch.load(os.path.join(data_dir, "checkpoint.pt"), map_location="cpu", weights_only=False)
    return d["stats"]


def count_games(data_dir):
    n = 0
    for path in glob.glob(os.path.join(data_dir, "games", "games_*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                json.loads(line)  # każda linia musi być poprawnym JSON-em
                n += 1
    return n


def check(cond, msg):
    if not cond:
        print(f"BŁĄD: {msg}")
        sys.exit(1)
    print(f"ok: {msg}")


def main():
    sys.path.insert(0, ROOT)
    with tempfile.TemporaryDirectory() as data_dir:
        print("=== 1. trening od zera ===")
        run(data_dir, 1.5)
        s1 = stats(data_dir)
        g1 = count_games(data_dir)
        print({k: s1[k] for k in ("games", "positions", "steps", "version")})
        check(g1 > 0 and s1["games"] == g1, f"partie zapisane na dysku ({g1})")
        check(s1["steps"] > 0, f"sieć się uczyła ({s1['steps']} kroków)")
        check(s1["version"] >= 1, f"powstała nowa wersja (v{s1['version']})")
        check(os.path.exists(os.path.join(data_dir, "versions", "net_v0001.pt")), "plik wersji v1")
        elo = [e for e in s1["hist"]["elo"] if e["v"] >= 1 and e.get("prev") is not None]
        check(bool(elo), f"mecz kontrolny rozegrany ({elo[:1]})")

        print("=== 2. wznowienie ===")
        run(data_dir, 0.6)
        s2 = stats(data_dir)
        g2 = count_games(data_dir)
        check(g2 > g1 and s2["games"] == g2, f"partie dalej przybywają ({g1} -> {g2})")
        check(s2["steps"] > s1["steps"], f"nauka dalej trwa ({s1['steps']} -> {s2['steps']})")
        check(s2["version"] >= s1["version"], "wersja nie cofnęła się")
    print("TEST DYMNY TRENINGU: OK")


if __name__ == "__main__":
    main()
