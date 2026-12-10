"""Paper soccer rules (8 x 10 field, goals 2 wide).

Coordinate system (grid points):
    x = 0..8   (the field is 8 squares wide, so 9 points)
    y = 0..12  where:
        y = 0       back line of the TOP goal (points x = 3, 4, 5)
        y = 1..11   the field (10 squares long, so 11 points)
        y = 12      back line of the BOTTOM goal (points x = 3, 4, 5)

Player #1 (P1) defends the bottom goal and attacks upwards, player #2 (P2) the other way.
Player #1 starts. The ball starts in the centre (4, 6).

Rules:
  * a step moves the ball one point in one of 8 directions,
  * you may not move along the border (field lines and goal walls) or along
    a segment that has already been drawn,
  * if the ball lands on a point that was already touched (the end of a drawn
    segment or the border), the same player moves again (a bounce),
  * the ball on a goal's back line is a goal; a goal in the opponent's goal wins,
    an own goal loses,
  * a player who has to move but has no legal move loses.

The code does not use numpy or torch, so states are cheap to copy in MCTS
and the self-play processes do not have to load heavy libraries.
"""

W = 9  # number of points horizontally
H = 13  # number of points vertically (including goal lines)
NPOINTS = W * H
FIELD_TOP, FIELD_BOTTOM = 1, 11
GOAL_X = (3, 4, 5)
TOP_GOAL_Y, BOTTOM_GOAL_Y = 0, 12

P1, P2 = 0, 1  # P1 = player #1 (bottom, starts), P2 = player #2 (top)

# Directions: 0=N (up), then clockwise.
DIRS = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
DIR_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
DIR_ARROWS = ("↑", "↗", "→", "↘", "↓", "↙", "←", "↖")
OPPOSITE = tuple((d + 4) % 8 for d in range(8))
FLIP_V = (4, 3, 2, 1, 0, 7, 6, 5)  # top-bottom flip (swaps the players' sides)
FLIP_H = (0, 7, 6, 5, 4, 3, 2, 1)  # left-right mirror


def idx(x, y):
    return y * W + x


def xy(p):
    return p % W, p // W


CENTER = idx(4, 6)


def is_point(x, y):
    """Whether (x, y) is a point the ball can stand on."""
    if 0 <= x <= 8 and FIELD_TOP <= y <= FIELD_BOTTOM:
        return True
    return x in GOAL_X and y in (TOP_GOAL_Y, BOTTOM_GOAL_Y)


def _square_in_area(sx, sy):
    """Whether the square with top-left corner (sx, sy) belongs to the playing area (field or goal)."""
    if 0 <= sx <= 7 and FIELD_TOP <= sy <= FIELD_BOTTOM - 1:
        return True
    return sx in (3, 4) and sy in (TOP_GOAL_Y, BOTTOM_GOAL_Y - 1)


def _edge_kind(x, y, d):
    """Kind of the segment from (x, y) in direction d: 'play' (playable), 'border' or None."""
    dx, dy = DIRS[d]
    nx, ny = x + dx, y + dy
    if not (is_point(x, y) and is_point(nx, ny)):
        return None
    if dx != 0 and dy != 0:
        # Diagonal: crosses exactly one square, which must belong to the playing area.
        return "play" if _square_in_area(min(x, nx), min(y, ny)) else None
    if dy == 0:
        # Horizontal segment: the squares above and below it.
        sx = min(x, nx)
        sides = _square_in_area(sx, y - 1) + _square_in_area(sx, y)
    else:
        # Vertical segment: the squares to the left and right of it.
        sy = min(y, ny)
        sides = _square_in_area(x - 1, sy) + _square_in_area(x, sy)
    if sides == 2:
        return "play"
    if sides == 1:
        return "border"
    return None


def _build_tables():
    neighbor = []  # neighbor[p][d] = target point or -1
    static_mask = []  # bits of directions that are playable from point p at all
    border_point = []  # 1 if the point lies on the border
    border_edges = []  # list of border segments (for drawing)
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
# For every 8-bit mask: the list of directions whose bit is set.
BITS_TO_DIRS = tuple(tuple(d for d in range(8) if m >> d & 1) for m in range(256))


class State:
    """A game position. Copying is cheap (two bytearrays of 117 bytes)."""

    __slots__ = ("ball", "reason", "steps", "to_play", "touched", "used", "winner")

    def __init__(self):
        self.used = bytearray(NPOINTS)  # direction bits of already drawn segments
        self.touched = bytearray(BORDER_POINTS)  # points the ball bounces off
        self.ball = CENTER
        self.to_play = P1
        self.winner = None  # None, P1 or P2
        self.reason = None  # 'goal', 'own_goal', 'blocked'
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
        """Makes a step in direction d. Returns True on a bounce (the same player moves again)."""
        if not self.is_legal(d):
            raise ValueError(f"Illegal move {DIR_NAMES[d]} from point {xy(self.ball)}")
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
            # The player who has to move is blocked and loses.
            self.winner = 1 - self.to_play
            self.reason = "blocked"
        return bounce

    def ball_xy(self):
        return xy(self.ball)


def target_dir(p, q):
    """Direction from point p to the neighbouring point q, or None."""
    for d in range(8):
        if NEIGHBOR[p][d] == q:
            return d
    return None


def replay(dirs):
    """Replays a game from a list of directions. Returns (state, segments[(p, q, player)])."""
    s = State()
    segments = []
    for d in dirs:
        p, mover = s.ball, s.to_play
        s.play(d)
        segments.append((p, s.ball, mover))
    return s, segments


def dirs_to_text(dirs):
    """A game record as a string of direction digits 0-7 (0=↑, 1=↗, ... clockwise)."""
    return "".join(str(d) for d in dirs)


def text_to_dirs(text):
    dirs = [int(c) for c in text if c in "01234567"]
    replay(dirs)  # validates the record, raises ValueError on an illegal move
    return dirs


def split_into_turns(dirs):
    """Splits a list of steps into the players' full moves (turns): [(player, [steps]), ...]."""
    s = State()
    turns = []
    for d in dirs:
        if not turns or turns[-1][0] != s.to_play or turns[-1][2]:
            turns.append([s.to_play, [], False])
        turns[-1][1].append(d)
        bounce = s.play(d)
        if not bounce:
            turns[-1][2] = True  # turn finished
    return [(t[0], t[1]) for t in turns]
