import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pilka.game import (
    BORDER_POINTS,
    CENTER,
    NEIGHBOR,
    P1,
    P2,
    STATIC_MASK,
    State,
    dirs_to_text,
    idx,
    replay,
    split_into_turns,
    text_to_dirs,
    xy,
)

N, NE, E, SE, S, SW, W_, NW = range(8)


class TestBoard(unittest.TestCase):
    def test_start(self):
        s = State()
        self.assertEqual(xy(s.ball), (4, 6))
        self.assertEqual(s.to_play, P1)
        self.assertEqual(sorted(s.legal_moves()), list(range(8)))
        self.assertFalse(BORDER_POINTS[CENTER])

    def test_side_line_is_border(self):
        # You may not move along the side line, but you may move into the field.
        p = idx(0, 5)
        self.assertEqual(NEIGHBOR[p][N], -1)
        self.assertEqual(NEIGHBOR[p][S], -1)
        self.assertEqual(NEIGHBOR[p][W_], -1)
        self.assertEqual(NEIGHBOR[p][E], idx(1, 5))
        self.assertEqual(NEIGHBOR[p][NE], idx(1, 4))
        self.assertTrue(BORDER_POINTS[p])

    def test_corner(self):
        p = idx(0, 1)
        self.assertEqual(STATIC_MASK[p], 1 << SE)

    def test_goal_mouth(self):
        # Post (3,1): no moving up along the goal wall, diagonally into the goal is allowed.
        post = idx(3, 1)
        self.assertEqual(NEIGHBOR[post][N], -1)
        self.assertEqual(NEIGHBOR[post][NE], idx(4, 0))
        self.assertEqual(NEIGHBOR[post][NW], -1)
        self.assertEqual(NEIGHBOR[post][E], idx(4, 1))  # along the goal line is allowed
        self.assertEqual(NEIGHBOR[post][W_], -1)  # the end line is the border
        self.assertTrue(BORDER_POINTS[post])
        mid = idx(4, 1)
        self.assertFalse(BORDER_POINTS[mid])
        self.assertEqual(NEIGHBOR[mid][N], idx(4, 0))
        self.assertEqual(NEIGHBOR[mid][NW], idx(3, 0))
        self.assertEqual(NEIGHBOR[idx(2, 1)][NE], -1)  # diagonal outside the field

    def test_no_bounce_in_open_field(self):
        s = State()
        bounce = s.play(N)
        self.assertFalse(bounce)
        self.assertEqual(s.to_play, P2)

    def test_bounce_on_visited_point(self):
        s = State()
        s.play(N)  # P1: (4,6)->(4,5)
        s.play(E)  # P2: (4,5)->(5,5)
        self.assertEqual(s.to_play, P1)
        bounce = s.play(SW)  # P1: (5,5)->(4,6) — the start point was already visited
        self.assertTrue(bounce)
        self.assertEqual(s.to_play, P1)

    def test_cannot_reuse_edge(self):
        s = State()
        s.play(N)
        self.assertFalse(s.is_legal(S))
        with self.assertRaises(ValueError):
            s.play(S)

    def test_bounce_on_border(self):
        s = State()
        for d in (W_, W_, W_):  # (4,6)->(1,6), players alternate
            s.play(d)
        mover = s.to_play
        bounce = s.play(W_)  # onto the side line
        self.assertTrue(bounce)
        self.assertEqual(s.to_play, mover)

    def test_goal_top_wins_p1(self):
        # P1 goes straight up: (4,6)->(4,5), then the players alternate upwards.
        s = State()
        for _ in range(6):
            s.play(N)
        self.assertEqual(xy(s.ball), (4, 0))
        self.assertEqual(s.winner, P1)
        # Steps: P1,P2,P1,P2,P1,P2 -> P2's last move into the top goal = P2's own goal.

    def test_own_goal(self):
        s = State()
        movers = []
        for _ in range(6):
            movers.append(s.to_play)
            s.play(N)
        self.assertEqual(movers[-1], P2)
        self.assertEqual(s.winner, P1)
        # "goal" vs "own_goal" depends on who scored.
        self.assertEqual(s.reason, "own_goal")

    def test_goal_bottom_wins_p2(self):
        s = State()
        for _ in range(6):
            s.play(S)
        self.assertEqual(xy(s.ball), (4, 12))
        self.assertEqual(s.winner, P2)

    def test_blocked_player_loses(self):
        # Lead the ball into the corner (0,1): from there the only segment leads back.
        s = State()
        path = [NW, NW, NW, NW]  # (4,6)->(3,5)->(2,4)->(1,3)->(0,2)
        for d in path:
            s.play(d)
        self.assertEqual(xy(s.ball), (0, 2))
        # (0,2) is on the border -> bounce, same player. Go NE to (1,1) (border, bounce),
        # then W to (0,1)? The end line is the border, so not allowed. Check the corner diagonally:
        mover = s.to_play
        s.play(E)  # (0,2)->(1,2), (1,2) not visited -> the player changes
        self.assertNotEqual(s.to_play, mover)
        s.play(NW)  # (1,2)->(0,1) corner: border -> bounce
        # From the corner the only move is SE, and that segment is already drawn -> blocked, loses.
        self.assertTrue(s.over)
        self.assertEqual(s.reason, "blocked")
        self.assertEqual(s.winner, 1 - s.to_play)

    def test_random_games_terminate(self):
        rng = random.Random(1)
        for _ in range(300):
            s = State()
            steps = 0
            while not s.over:
                s.play(rng.choice(s.legal_moves()))
                steps += 1
                self.assertLess(steps, 1000)
            self.assertIn(s.winner, (P1, P2))

    def test_copy_independent(self):
        s = State()
        c = s.copy()
        c.play(N)
        self.assertEqual(s.ball, CENTER)
        self.assertEqual(s.used[CENTER], 0)

    def test_text_roundtrip_and_turns(self):
        dirs = [N, E, SW, W_]
        text = dirs_to_text(dirs)
        self.assertEqual(text_to_dirs(text), dirs)
        turns = split_into_turns(dirs)
        # P1: N | P2: E | P1: SW (bounce), W
        self.assertEqual(turns, [(P1, [N]), (P2, [E]), (P1, [SW, W_])])
        _, segs = replay(dirs)
        self.assertEqual(len(segs), 4)


if __name__ == "__main__":
    unittest.main()
