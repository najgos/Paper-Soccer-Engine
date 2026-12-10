"""Ścieżki i domyślne ustawienia. Ustawienia użytkownika są w data/settings.json."""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("PILKA_DATA") or os.path.join(ROOT, "data")   # PILKA_DATA: np. do testów
GAMES_DIR = os.path.join(DATA, "games")          # każda skończona partia treningowa (jsonl)
VERSIONS_DIR = os.path.join(DATA, "versions")    # zapisane wersje sieci: net_v0001.pt ...
CHECKPOINT = os.path.join(DATA, "checkpoint.pt")  # bieżący stan treningu (sieć + optymalizator + statystyki)
SETTINGS_FILE = os.path.join(DATA, "settings.json")
SAVED_GAMES_DIR = os.path.join(DATA, "saved")    # partie zapisane z zakładki Analiza

DEFAULTS = {
    # --- sieć ---
    "channels": 64,             # szerokość sieci (kanały w blokach rezydualnych)
    "blocks": 6,                # liczba bloków rezydualnych
    # --- partie treningowe ---
    "workers": 5,               # procesy grające partie (każdy na jednym rdzeniu)
    "games_per_worker": 128,    # partie prowadzone równolegle w jednym procesie (więcej = większe paczki na GPU)
    "sims": 200,                # symulacje MCTS na jeden krok
    "temp_steps": 30,           # przez tyle pierwszych kroków ruch losowany wg odwiedzin
    "dirichlet_alpha": 0.6,
    "dirichlet_eps": 0.25,
    "c_puct": 1.5,
    # --- uczenie ---
    "batch_size": 256,
    "lr": 1e-3,
    "weight_decay": 0.05,       # kara za duże wagi (AdamW): chroni przed przeuczeniem
    "value_weight": 0.5,        # waga błędu oceny w nauce (mniej = mniejsze wkuwanie wyników partii)
    "value_fraction": 0.25,     # na jakiej części pozycji z partii uczyć ocenę (sposób z AlphaGo)
    "buffer_size": 200_000,     # ile ostatnich pozycji pamiętamy do nauki
    "min_buffer": 5_000,        # od ilu pozycji zaczynamy uczyć
    "train_ratio": 6.0,         # ile razy (średnio) każda pozycja trafia do nauki
    # --- zapisy i ocena ---
    "save_minutes": 5,          # co ile minut zapis checkpointu
    "version_minutes": 60,      # co ile minut treningu nowa wersja sieci i mecz kontrolny
    "eval_games": 20,           # partie w meczu kontrolnym (każdy przeciwnik)
    "eval_sims": 100,
    "baseline_sims": 400,       # symulacje prostego silnika w meczu kontrolnym
}


def ensure_dirs():
    for d in (DATA, GAMES_DIR, VERSIONS_DIR, SAVED_GAMES_DIR):
        os.makedirs(d, exist_ok=True)


def load_settings():
    s = dict(DEFAULTS)
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            s.update(json.load(f))
    except (OSError, ValueError):
        pass
    return s


def save_settings(settings):
    ensure_dirs()
    tmp = SETTINGS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)
    os.replace(tmp, SETTINGS_FILE)
