import os
import sys
import random
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pilka.game import (State, idx, xy, P1, P2, NEIGHBOR, STATIC_MASK, BORDER_POINTS,
                        CENTER, replay, split_into_turns, text_to_dirs, dirs_to_text)

N, NE, E, SE, S, SW, W_, NW = range(8)


class TestBoard(unittest.TestCase):
    def test_start(self):
        s = State()
        self.assertEqual(xy(s.ball), (4, 6))
        self.assertEqual(s.to_play, P1)
        self.assertEqual(sorted(s.legal_moves()), list(range(8)))
        self.assertFalse(BORDER_POINTS[CENTER])

    def test_side_line_is_border(self):
        # Po linii bocznej nie wolno iść, ale w głąb boiska tak.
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
        # Słupek (3,1): nie wolno w górę po ścianie bramki, wolno skosem do bramki.
        post = idx(3, 1)
        self.assertEqual(NEIGHBOR[post][N], -1)
        self.assertEqual(NEIGHBOR[post][NE], idx(4, 0))
        self.assertEqual(NEIGHBOR[post][NW], -1)
        self.assertEqual(NEIGHBOR[post][E], idx(4, 1))     # wzdłuż linii bramkowej wolno
        self.assertEqual(NEIGHBOR[post][W_], -1)           # linia końcowa to banda
        self.assertTrue(BORDER_POINTS[post])
        mid = idx(4, 1)
        self.assertFalse(BORDER_POINTS[mid])
        self.assertEqual(NEIGHBOR[mid][N], idx(4, 0))
        self.assertEqual(NEIGHBOR[mid][NW], idx(3, 0))
        self.assertEqual(NEIGHBOR[idx(2, 1)][NE], -1)      # skos poza boiskiem

    def test_no_bounce_in_open_field(self):
        s = State()
        bounce = s.play(N)
        self.assertFalse(bounce)
        self.assertEqual(s.to_play, P2)

    def test_bounce_on_visited_point(self):
        s = State()
        s.play(N)      # P1: (4,6)->(4,5)
        s.play(E)      # P2: (4,5)->(5,5)
        self.assertEqual(s.to_play, P1)
        bounce = s.play(SW)  # P1: (5,5)->(4,6) — punkt startowy już odwiedzony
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
        for d in (W_, W_, W_):   # (4,6)->(1,6), zmiany graczy
            s.play(d)
        mover = s.to_play
        bounce = s.play(W_)      # na linię boczną
        self.assertTrue(bounce)
        self.assertEqual(s.to_play, mover)

    def test_goal_top_wins_p1(self):
        # P1 idzie prosto w górę: (4,6)->(4,5) potem gracze na zmianę w górę.
        s = State()
        for _ in range(6):
            s.play(N)
        self.assertEqual(xy(s.ball), (4, 0))
        self.assertEqual(s.winner, P1)
        # Kroki: P1,P2,P1,P2,P1,P2 -> ostatni ruch P2 do górnej bramki = samobój P2.

    def test_own_goal(self):
        s = State()
        movers = []
        for _ in range(6):
            movers.append(s.to_play)
            s.play(N)
        self.assertEqual(movers[-1], P2)
        self.assertEqual(s.winner, P1)
        # Kierunek "goal" vs "own_goal" zależy od tego, kto strzelił.
        self.assertEqual(s.reason, "own_goal")

    def test_goal_bottom_wins_p2(self):
        s = State()
        for _ in range(6):
            s.play(S)
        self.assertEqual(xy(s.ball), (4, 12))
        self.assertEqual(s.winner, P2)

    def test_blocked_player_loses(self):
        # Wprowadzamy piłkę w róg (0,1): stamtąd jedyny odcinek prowadzi z powrotem.
        s = State()
        path = [NW, NW, NW, NW]  # (4,6)->(3,5)->(2,4)->(1,3)->(0,2)
        for d in path:
            s.play(d)
        self.assertEqual(xy(s.ball), (0, 2))
        # (0,2) to banda -> odbicie, ten sam gracz. Idziemy NE do (1,1) (banda, odbicie),
        # potem W do (0,1)? Linia końcowa to banda, więc nie wolno. Sprawdzamy róg skosem:
        mover = s.to_play
        s.play(E)                # (0,2)->(1,2), (1,2) nieodwiedzony -> zmiana gracza
        self.assertNotEqual(s.to_play, mover)
        s.play(NW)               # (1,2)->(0,1) róg: banda -> odbicie
        # Z rogu jedyny ruch to SE, a ten odcinek jest już narysowany -> zablokowany, przegrywa.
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
        # P1: N | P2: E | P1: SW (odbicie), W
        self.assertEqual(turns, [(P1, [N]), (P2, [E]), (P1, [SW, W_])])
        _, segs = replay(dirs)
        self.assertEqual(len(segs), 4)


if __name__ == "__main__":
    unittest.main()
