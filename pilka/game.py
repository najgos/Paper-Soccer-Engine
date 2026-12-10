"""Reguły piłkarzyków (paper soccer) w wariancie z Kurnika.

Układ współrzędnych (punkty kratki):
    x = 0..8   (boisko ma 8 kratek szerokości, więc 9 punktów)
    y = 0..12  gdzie:
        y = 0       tylna linia GÓRNEJ bramki (punkty x = 3, 4, 5)
        y = 1..11   boisko (10 kratek długości, więc 11 punktów)
        y = 12      tylna linia DOLNEJ bramki (punkty x = 3, 4, 5)

Gracz #1 (P1) broni dolnej bramki i atakuje w górę, gracz #2 (P2) odwrotnie.
Gracz #1 zaczyna. Piłka startuje na środku (4, 6).

Zasady:
  * ruch o jeden punkt w jednym z 8 kierunków,
  * nie wolno iść po bandzie (linie boiska i ściany bramki) ani po odcinku,
    który już jest narysowany,
  * jeśli piłka trafi w punkt, w którym już coś było (koniec narysowanego
    odcinka albo banda), ten sam gracz rusza się jeszcze raz (odbicie),
  * piłka na tylnej linii bramki = gol; gol w bramce przeciwnika wygrywa,
    gol samobójczy przegrywa,
  * gracz, który musi się ruszyć, a nie ma żadnego dozwolonego ruchu, przegrywa.

Kod nie używa numpy ani torch, żeby był szybki do kopiowania w MCTS
i żeby procesy grające nie musiały ładować ciężkich bibliotek.
"""

W = 9                       # liczba punktów w poziomie
H = 13                      # liczba punktów w pionie (z liniami bramek)
NPOINTS = W * H
FIELD_TOP, FIELD_BOTTOM = 1, 11
GOAL_X = (3, 4, 5)
TOP_GOAL_Y, BOTTOM_GOAL_Y = 0, 12

P1, P2 = 0, 1               # P1 = gracz #1 (dół, zaczyna), P2 = gracz #2 (góra)

# Kierunki: 0=N (w górę), potem zgodnie z ruchem wskazówek zegara.
DIRS = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
DIR_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
DIR_ARROWS = ("↑", "↗", "→", "↘", "↓", "↙", "←", "↖")
OPPOSITE = tuple((d + 4) % 8 for d in range(8))
FLIP_V = (4, 3, 2, 1, 0, 7, 6, 5)   # odbicie góra-dół (zamiana stron graczy)
FLIP_H = (0, 7, 6, 5, 4, 3, 2, 1)   # odbicie lustrzane lewo-prawo


def idx(x, y):
    return y * W + x


def xy(p):
    return p % W, p // W


CENTER = idx(4, 6)


def is_point(x, y):
    """Czy (x, y) jest punktem, na którym może stanąć piłka."""
    if 0 <= x <= 8 and FIELD_TOP <= y <= FIELD_BOTTOM:
        return True
    return x in GOAL_X and y in (TOP_GOAL_Y, BOTTOM_GOAL_Y)


def _square_in_area(sx, sy):
    """Czy kratka o lewym górnym rogu (sx, sy) należy do pola gry (boisko lub bramka)."""
    if 0 <= sx <= 7 and FIELD_TOP <= sy <= FIELD_BOTTOM - 1:
        return True
    return sx in (3, 4) and sy in (TOP_GOAL_Y, BOTTOM_GOAL_Y - 1)


def _edge_kind(x, y, d):
    """Rodzaj odcinka z (x, y) w kierunku d: 'play' (można grać), 'border' (banda) albo None."""
    dx, dy = DIRS[d]
    nx, ny = x + dx, y + dy
    if not (is_point(x, y) and is_point(nx, ny)):
        return None
    if dx != 0 and dy != 0:
        # Skos: przecina dokładnie jedną kratkę, musi ona należeć do pola gry.
        return "play" if _square_in_area(min(x, nx), min(y, ny)) else None
    if dy == 0:
        # Odcinek poziomy: kratki nad nim i pod nim.
        sx = min(x, nx)
        sides = _square_in_area(sx, y - 1) + _square_in_area(sx, y)
    else:
        # Odcinek pionowy: kratki po lewej i po prawej.
        sy = min(y, ny)
        sides = _square_in_area(x - 1, sy) + _square_in_area(x, sy)
    if sides == 2:
        return "play"
    if sides == 1:
        return "border"
    return None


def _build_tables():
    neighbor = []          # neighbor[p][d] = punkt docelowy albo -1
    static_mask = []       # bity kierunków, w które w ogóle wolno grać z punktu p
    border_point = []      # 1 jeśli punkt leży na bandzie
    border_edges = []      # lista odcinków bandy (do rysowania)
    for p in range(NPOINTS):
        x, y = xy(p)
        row, mask, on_border = [], 0, 0
        for d in range(8):
            kind = _edge_kind(x, y, d)
            if kind == "play":
                dx, dy = DIRS[d]
                row.append(idx(x + dx, y + dy))
                mask |= 1 << d
            else:
                row.append(-1)
                if kind == "border":
                    on_border = 1
                    q = idx(x + DIRS[d][0], y + DIRS[d][1])
                    if p < q:
                        border_edges.append((p, q))
        neighbor.append(tuple(row))
        static_mask.append(mask)
        border_point.append(on_border)
    return tuple(neighbor), tuple(static_mask), bytes(border_point), tuple(border_edges)


NEIGHBOR, STATIC_MASK, BORDER_POINTS, BORDER_EDGES = _build_tables()
VALID_POINTS = bytes(1 if is_point(*xy(p)) else 0 for p in range(NPOINTS))
# Dla każdej 8-bitowej maski: lista kierunków z ustawionym bitem.
BITS_TO_DIRS = tuple(tuple(d for d in range(8) if m >> d & 1) for m in range(256))


class State:
    """Pozycja w grze. Kopiowanie jest tanie (dwa bytearray po 117 bajtów)."""

    __slots__ = ("used", "touched", "ball", "to_play", "winner", "reason", "steps")

    def __init__(self):
        self.used = bytearray(NPOINTS)          # bity kierunków już narysowanych odcinków
        self.touched = bytearray(BORDER_POINTS)  # punkty, od których piłka się odbija
        self.ball = CENTER
        self.to_play = P1
        self.winner = None                      # None, P1 albo P2
        self.reason = None                      # 'goal', 'own_goal', 'blocked'
        self.steps = 0

    def copy(self):
        s = State.__new__(State)
        s.used = self.used[:]
        s.touched = self.touched[:]
        s.ball = self.ball
        s.to_play = self.to_play
        s.winner = self.winner
        s.reason = self.reason
        s.steps = self.steps
        return s

    @property
    def over(self):
        return self.winner is not None

    def legal_mask(self):
        return STATIC_MASK[self.ball] & ~self.used[self.ball] & 0xFF

    def legal_moves(self):
        if self.winner is not None:
            return ()
        return BITS_TO_DIRS[self.legal_mask()]

    def is_legal(self, d):
        return self.winner is None and bool(self.legal_mask() >> d & 1)

    def play(self, d):
        """Wykonuje krok w kierunku d. Zwraca True, jeśli było odbicie (ten sam gracz gra dalej)."""
        if not self.is_legal(d):
            raise ValueError(f"Niedozwolony ruch {DIR_NAMES[d]} z punktu {xy(self.ball)}")
        p = self.ball
        q = NEIGHBOR[p][d]
        self.used[p] |= 1 << d
        self.used[q] |= 1 << OPPOSITE[d]
        bounce = bool(self.touched[q])
        self.touched[p] = 1
        self.touched[q] = 1
        self.ball = q
        self.steps += 1
        y = q // W
        mover = self.to_play
        if y == TOP_GOAL_Y or y == BOTTOM_GOAL_Y:
            self.winner = P1 if y == TOP_GOAL_Y else P2
            self.reason = "goal" if self.winner == mover else "own_goal"
            return False
        if not bounce:
            self.to_play = 1 - mover
        if not self.legal_mask():
            # Gracz, który ma się ruszyć, jest zablokowany i przegrywa.
            self.winner = 1 - self.to_play
            self.reason = "blocked"
        return bounce

    def ball_xy(self):
        return xy(self.ball)


def target_dir(p, q):
    """Kierunek z punktu p do sąsiedniego punktu q albo None."""
    for d in range(8):
        if NEIGHBOR[p][d] == q:
            return d
    return None


def replay(dirs):
    """Odtwarza partię z listy kierunków. Zwraca (stan, odcinki[(p, q, gracz)])."""
    s = State()
    segments = []
    for d in dirs:
        p, mover = s.ball, s.to_play
        s.play(d)
        segments.append((p, s.ball, mover))
    return s, segments


def dirs_to_text(dirs):
    """Zapis partii jako ciąg cyfr kierunków 0-7 (0=↑, 1=↗, ... zgodnie z zegarem)."""
    return "".join(str(d) for d in dirs)


def text_to_dirs(text):
    dirs = [int(c) for c in text if c in "01234567"]
    replay(dirs)  # sprawdza poprawność, rzuca ValueError przy złym ruchu
    return dirs


def split_into_turns(dirs):
    """Dzieli listę kroków na pełne ruchy (tury) graczy: [(gracz, [kroki]), ...]."""
    s = State()
    turns = []
    for d in dirs:
        if not turns or turns[-1][0] != s.to_play or turns[-1][2]:
            turns.append([s.to_play, [], False])
        turns[-1][1].append(d)
        bounce = s.play(d)
        if not bounce:
            turns[-1][2] = True  # tura zakończona
    return [(t[0], t[1]) for t in turns]
