"""Tests for "silent bugs": the kind that keep training running but make the network learn worse.

They check board flips (player #2 and the left-right mirror), the sign of the result in MCTS
on a bounce (the same player moves again), saving and loading games, the buffer and saving the network.
"""

import os
import random
import tempfile
import unittest
from unittest import mock

import numpy as np

from pilka import config
from pilka.baseline import heuristic_evaluator
from pilka.encoding import (
    FLIP_H_ARR,
    MIRROR_PLANES,
    actual_to_canonical,
    canonical_to_actual,
    encode,
)
from pilka.game import FLIP_H, FLIP_V, NEIGHBOR, P1, P2, H, State, W, xy
from pilka.mcts import Node, Tree, backup, expand, run_search, select


def random_states(n, seed=1, max_steps=200):
    """Random mid-game positions (with the list of steps leading to them)."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        s = State()
        dirs = []
        stop = rng.randint(1, max_steps)
        while s.winner is None and len(dirs) < stop:
            d = rng.choice(s.legal_moves())
            s.play(d)
            dirs.append(d)
        if s.winner is None:
            out.append((s, dirs))
    return out


def play(dirs):
    s = State()
    for d in dirs:
        s.play(d)
    return s


def edges(state):
    """Set of drawn segments (point, direction) in the actual orientation."""
    return {(p, d) for p in range(W * H) for d in range(8) if state.used[p] >> d & 1}


class TestEncodingSymmetry(unittest.TestCase):
    def test_p2_planes_are_flipped_top_bottom(self):
        """For player #2 a segment from (x, y) in direction d appears at (x, H-1-y) in direction FLIP_V[d]."""
        checked = 0
        for s, _ in random_states(60, seed=2):
            if s.to_play != P2:
                continue
            planes = encode(s)
            for p, d in edges(s):
                x, y = xy(p)
                self.assertEqual(planes[FLIP_V[d], H - 1 - y, x], 1)
            self.assertEqual(int(planes[0:8].sum()), len(edges(s)))
            bx, by = xy(s.ball)
            self.assertEqual(planes[8, H - 1 - by, bx], 1)
            checked += 1
        self.assertGreater(checked, 10)

    def test_p1_planes_are_not_flipped(self):
        for s, _ in random_states(40, seed=3):
            if s.to_play != P1:
                continue
            planes = encode(s)
            for p, d in edges(s):
                x, y = xy(p)
                self.assertEqual(planes[d, y, x], 1)

    def test_policy_flip_for_p2(self):
        north, south = 0, 4
        onehot = np.eye(8, dtype=np.float32)
        np.testing.assert_array_equal(canonical_to_actual(onehot[north], P2), onehot[south])
        np.testing.assert_array_equal(canonical_to_actual(onehot[north], P1), onehot[north])
        pol = np.random.default_rng(0).random(8).astype(np.float32)
        for tp in (P1, P2):
            np.testing.assert_array_equal(canonical_to_actual(actual_to_canonical(pol, tp), tp), pol)

    def test_mirror_matches_mirrored_game(self):
        """The training mirror (MIRROR_PLANES + reversed columns) = the same game played mirrored."""
        for s, dirs in random_states(40, seed=4):
            mirrored_state = play([FLIP_H[d] for d in dirs])
            got = encode(s)[MIRROR_PLANES][:, :, ::-1]
            np.testing.assert_array_equal(got, encode(mirrored_state))

    def test_mirror_of_policy_targets(self):
        """A mirrored move distribution points to the mirrored legal directions."""
        for s, dirs in random_states(40, seed=5):
            m = play([FLIP_H[d] for d in dirs])
            pol = np.zeros(8, np.float32)
            pol[list(s.legal_moves())] = 1.0
            mirrored_pol = pol[FLIP_H_ARR]
            legal_m = np.zeros(8, np.float32)
            legal_m[list(m.legal_moves())] = 1.0
            np.testing.assert_array_equal(mirrored_pol, legal_m)


def find_bounce(seed=6):
    """A position where step d ends in a bounce (the same player moves again)."""
    for s, _ in random_states(200, seed=seed):
        for d in s.legal_moves():
            t = s.copy()
            t.play(d)
            if t.winner is None and t.to_play == s.to_play:
                return s, d
    raise AssertionError("no bounce found")


class TestMctsSigns(unittest.TestCase):
    def test_backup_keeps_sign_on_bounce(self):
        s, d = find_bounce()
        a = Node(s)
        t = s.copy()
        t.play(d)
        b = Node(t)  # the same player to move as in a
        self.assertEqual(a.to_play, b.to_play)
        a.N[0] = b.N[0] = 1  # as after select (with the virtual loss)
        a.W[0] = b.W[0] = -1.0
        z_p1 = 1.0 if a.to_play == P1 else -1.0  # the player to move wins
        backup([(a, 0), (b, 0)], z_p1)
        self.assertAlmostEqual(a.W[0], 1.0)
        self.assertAlmostEqual(b.W[0], 1.0)

    def test_backup_flips_sign_between_players(self):
        s = State()
        a = Node(s)
        t = s.copy()
        t.play(s.legal_moves()[0])
        b = Node(t)
        self.assertNotEqual(a.to_play, b.to_play)
        a.N[0] = b.N[0] = 1
        a.W[0] = b.W[0] = -1.0
        backup([(a, 0), (b, 0)], 1.0)  # #1 wins
        self.assertAlmostEqual(a.W[0], 1.0 if a.to_play == P1 else -1.0)
        self.assertAlmostEqual(b.W[0], 1.0 if b.to_play == P1 else -1.0)

    def test_select_removes_virtual_loss_after_backup(self):
        tree = Tree(State())
        expand(tree.root, np.full(8, 1 / 8), 0.0)
        path, _leaf = select(tree.root, 1.5, 0.2)
        backup(path, 0.0)
        self.assertAlmostEqual(sum(tree.root.W), 0.0)
        self.assertEqual(tree.root.n, 1)

    def test_finds_win_through_bounce(self):
        """MCTS finds a goal that can only be reached through a bounce (two steps by the same player)."""
        rng = random.Random(7)
        found = 0
        for s, _ in random_states(3000, seed=8, max_steps=400):
            mover = s.to_play
            direct = False
            winning_first = set()
            for d in s.legal_moves():
                t = s.copy()
                t.play(d)
                if t.winner == mover:
                    direct = True
                    break
                if t.winner is None and t.to_play == mover:
                    for d2 in t.legal_moves():
                        u = t.copy()
                        u.play(d2)
                        if u.winner == mover:
                            winning_first.add(d)
            if direct or not winning_first:
                continue
            tree = Tree(s)
            tree.target = 800
            run_search([tree], {"cur": heuristic_evaluator})
            best = tree.choose(0.0, rng)
            self.assertIn(best, winning_first, f"position after {s.steps} steps, chose {best}")
            # The root Q (part of the value target) is from the mover's point of view: a won position -> high.
            self.assertGreater(tree.root.q_value(), 0.5)
            found += 1
            if found >= 5:
                break
        self.assertGreater(found, 0, "no test positions")


class TestStorage(unittest.TestCase):
    def test_roundtrip_positions_targets_and_results(self):
        from pilka import storage

        with tempfile.TemporaryDirectory() as tmp:
            games_dir = os.path.join(tmp, "games")
            os.makedirs(games_dir)
            with (
                mock.patch.object(config, "GAMES_DIR", games_dir),
                mock.patch.object(config, "ensure_dirs", lambda: None),
            ):
                rng = random.Random(9)
                s = State()
                dirs, steps, pis, movers, planes, qs = [], [], [], [], [], []
                while s.winner is None:
                    legal = s.legal_moves()
                    if len(legal) > 1:
                        pi = np.zeros(8, np.float32)
                        w = np.array([rng.random() for _ in legal], np.float32)
                        pi[list(legal)] = w / w.sum()
                        steps.append(len(dirs))
                        pis.append(pi)
                        movers.append(s.to_play)
                        planes.append(encode(s))
                        qs.append(rng.uniform(-1, 1))
                    d = rng.choice(legal)
                    s.play(d)
                    dirs.append(d)
                log = storage.GameLog()
                log.append(3, dirs, s.winner, s.reason, steps, pis, qs)
                log.close()
                recs = list(storage.iter_games_newest_first())
                self.assertEqual(len(recs), 1)
                self.assertEqual(recs[0]["v"], 3)
                got_planes, got_pis, got_zs, got_qs = storage.samples_from_record(recs[0])
                old = dict(recs[0], pi=[e[:2] for e in recs[0]["pi"]])  # format without q
                old_planes, _, old_zs, old_qs = storage.samples_from_record(old)
        np.testing.assert_array_equal(got_planes, np.stack(planes))
        np.testing.assert_allclose(got_pis, np.stack(pis), atol=2 / 255)
        expected_z = [1.0 if m == s.winner else -1.0 for m in movers]
        np.testing.assert_array_equal(got_zs, expected_z)
        np.testing.assert_allclose(got_qs, qs, atol=1e-3)
        # Old games (no q): the same positions and results, q unknown -> target = result.
        np.testing.assert_array_equal(old_planes, got_planes)
        np.testing.assert_array_equal(old_zs, expected_z)
        self.assertTrue(np.isnan(old_qs).all())
        np.testing.assert_array_equal(storage.value_targets(old_zs, old_qs, 0.5), expected_z)

    def test_value_targets_mix(self):
        from pilka.storage import value_targets

        t = value_targets([1.0, -1.0, 1.0], [0.0, -0.5, np.nan], 0.5)
        np.testing.assert_allclose(t, [0.5, -0.75, 1.0])
        np.testing.assert_allclose(value_targets([1.0, -1.0], [0.2, 0.3], 0.0), [1.0, -1.0])


class TestReplayBuffer(unittest.TestCase):
    def setUp(self):
        from pilka.server import ReplayBuffer

        self.ReplayBuffer = ReplayBuffer

    def _fake(self, n, start=0):
        planes = np.zeros((n, 11, H, W), np.uint8)
        pis = np.full((n, 8), 1 / 8, np.float32)
        zs = np.arange(start, start + n, dtype=np.float32)  # position number instead of the result
        return planes, pis, zs

    def test_value_fraction(self):
        np.random.seed(0)
        buf = self.ReplayBuffer(20000, 0.25)
        buf.add(*self._fake(20000))
        self.assertAlmostEqual(float(buf.vmask[: buf.size].mean()), 0.25, delta=0.02)

    def test_keeps_newest_when_full(self):
        buf = self.ReplayBuffer(100, 1.0)
        buf.add(*self._fake(250))
        self.assertEqual(buf.size, 100)
        self.assertEqual(sorted(buf.zs.tolist()), list(range(150, 250)))
        p, pi, z, t, vm = buf.sample(32)
        np.testing.assert_array_equal(z, t)  # without separate targets: target = result
        self.assertEqual(p.shape, (32, 11, H, W))
        self.assertEqual(pi.shape, (32, 8))
        self.assertTrue(np.all(vm == 1.0))

    def test_targets_stored_next_to_results(self):
        buf = self.ReplayBuffer(100, 1.0)
        planes, pis, zs = self._fake(50)
        buf.add(planes, pis, zs, zs + 1000)
        _, _, z, t, _ = buf.sample(64)
        np.testing.assert_array_equal(t, z + 1000)


class TestMatch(unittest.TestCase):
    def test_play_games_all_games_sides_and_records(self):
        """Every game is played to the end, A alternates sides, the step record replays to the final state."""
        import threading

        from pilka.evalproc import play_games
        from pilka.game import replay

        ev = threading.Event()
        evs = {"a": heuristic_evaluator, "b": heuristic_evaluator}
        done = list(play_games("a", "b", 6, 8, 8, evs, ev, random.Random(1), random_steps=2, parallel=4))
        self.assertEqual(sorted(m["index"] for m in done), list(range(6)))
        for m in done:
            self.assertEqual(m["side_a"], P1 if m["index"] % 2 == 0 else P2)
            self.assertTrue(m["state"].over)
            final, _ = replay(m["dirs"])
            self.assertEqual((final.winner, final.reason), (m["state"].winner, m["state"].reason))

    def _live_messages(self, watch=None, games=4, parallel=2):
        import threading

        from pilka.evalproc import play_games
        from pilka.matchproc import LiveView

        class ListQueue(list):
            put = list.append

        q = ListQueue()
        evs = {"a": heuristic_evaluator, "b": heuristic_evaluator}
        done = list(
            play_games(
                "a",
                "b",
                games,
                8,
                8,
                evs,
                threading.Event(),
                random.Random(2),
                parallel=parallel,
                on_progress=LiveView(q, watch, every=0),
            )
        )
        return q, {m["index"]: len(m["dirs"]) for m in done}

    def test_live_view_follows_one_game(self):
        """Automatic view: one game in progress until it ends, then another; plus the list of games in progress."""
        q, length = self._live_messages()
        self.assertTrue(q)
        order = []
        for kind, summary, detail in q:
            self.assertEqual(kind, "live")
            index, dirs, _side_a, pol, q_val, _to_play = detail
            if not order or order[-1] != index:
                self.assertNotIn(index, order, "the view went back to a game it had left")
                order.append(index)
            self.assertLess(len(dirs), length[index])
            # Right after a step the new search has not started yet: no visits, no arrows.
            self.assertTrue(abs(sum(pol) - 1.0) < 1e-4 or sum(pol) == 0.0)
            self.assertTrue(-1.0 <= q_val <= 1.0)
            self.assertTrue(1 <= len(summary) <= 2)  # parallel=2
            self.assertIn((index, len(dirs)), summary)
        self.assertGreater(len(order), 1)

    def test_live_view_shows_the_chosen_game(self):
        class Watch:
            value = 1

        q, _ = self._live_messages(watch=Watch())
        shown = [detail[0] for _, summary, detail in q if any(i == 1 for i, _ in summary)]
        self.assertTrue(shown)
        self.assertTrue(all(i == 1 for i in shown), "while game 2 is in progress, the view shows it")

    def test_saved_matches(self):
        """Matches are saved per file, loaded back, deleted; the old score-only history is converted."""
        import json

        from pilka import matchproc

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(config, "DATA", tmp):
            with open(os.path.join(tmp, "matches.jsonl"), "w", encoding="utf-8") as f:
                old = {
                    "a": "v4",
                    "b": "v3",
                    "games": 20,
                    "wins_a": 13,
                    "sims": 100,
                    "random_steps": 4,
                    "t": 5,
                }
                f.write(json.dumps(old) + "\n")
            spec = {"key_a": 2, "key_b": "baseline", "a": "v2", "b": "simple engine", "games": 6}
            spec.update(sims=8, random_steps=2, parallel=2)
            rec = matchproc.new_record(spec)
            rec["results"] = [[0, True, P1, [0, 1], "goal"], [3, False, P2, [4], "blocked"]]
            matchproc.save_match(rec)
            loaded = {r["id"]: r for r in matchproc.load_matches()}
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[rec["id"]]["results"], rec["results"])
            self.assertEqual(matchproc.match_score(loaded[rec["id"]]), (2, 1))
            converted = next(r for r in loaded.values() if r["id"] != rec["id"])
            self.assertEqual(converted["status"], "finished")
            self.assertEqual(matchproc.match_score(converted), (20, 13))
            self.assertFalse(os.path.exists(os.path.join(tmp, "matches.jsonl")))
            self.assertEqual(len(matchproc.load_matches()), 2)  # converted only once
            matchproc.delete_match(rec["id"])
            self.assertEqual([r["id"] for r in matchproc.load_matches()], [converted["id"]])

    def test_match_time_is_counted_once(self):
        """Saving after every game must not add the time played so far again (it once did)."""
        from pilka import matchproc
        from pilka.gui import tab_match

        rec = matchproc.new_record({"games": 10})
        rec["active_time"] = 100.0  # an earlier run
        run = tab_match.MatchRun(rec)
        now = [1000.0]
        with (
            mock.patch.object(tab_match.time, "time", lambda: now[0]),
            mock.patch.object(tab_match, "save_match"),
        ):
            run.proc = object()  # as if start() had launched the process
            run.run_started, run.time_before_run = now[0], rec["active_time"]
            for _ in range(5):  # a game finishes every 10 s
                now[0] += 10.0
                run.save()
            self.assertAlmostEqual(run.active_time(), 150.0)
            run.paused_at = now[0]  # 20 s of pause do not count
            now[0] += 20.0
            run.save()
            self.assertAlmostEqual(run.active_time(), 150.0)
            run.proc = None
            self.assertAlmostEqual(run.active_time(), 150.0)

    def test_resume_plays_only_the_remaining_games(self):
        import threading

        from pilka.evalproc import play_games

        evs = {"a": heuristic_evaluator, "b": heuristic_evaluator}
        done = list(
            play_games("a", "b", 6, 8, 8, evs, threading.Event(), random.Random(5), indices=[1, 4, 5])
        )
        self.assertEqual(sorted(m["index"] for m in done), [1, 4, 5])
        self.assertEqual({m["index"]: m["side_a"] for m in done}, {1: P2, 4: P1, 5: P2})

    def test_pause_waits_and_resume_continues(self):
        import threading
        import time

        from pilka.evalproc import play_games

        pause = threading.Event()
        pause.set()
        threading.Timer(0.4, pause.clear).start()
        evs = {"a": heuristic_evaluator, "b": heuristic_evaluator}
        t0 = time.time()
        first = next(play_games("a", "b", 2, 8, 8, evs, threading.Event(), random.Random(3), pause_ev=pause))
        self.assertGreaterEqual(time.time() - t0, 0.35)  # nothing was played during the pause
        self.assertTrue(first["state"].over)

    def test_one_game_at_once_plays_in_order(self):
        import threading

        from pilka.evalproc import play_games

        evs = {"a": heuristic_evaluator, "b": heuristic_evaluator}
        done = play_games("a", "b", 3, 8, 8, evs, threading.Event(), random.Random(4), parallel=1)
        self.assertEqual([m["index"] for m in done], [0, 1, 2])

    def test_play_games_stops(self):
        import threading

        from pilka.evalproc import play_games

        ev = threading.Event()
        ev.set()
        evs = {"a": heuristic_evaluator, "b": heuristic_evaluator}
        self.assertEqual(list(play_games("a", "b", 4, 8, 8, evs, ev, random.Random(1))), [])

    def test_eval_sends_many_leaves_per_request(self):
        """Training evaluation: a network sends up to 16 positions per request, the simple engine 1."""
        import threading

        from pilka.evalproc import play_games

        def counting(calls):
            def ev(states):
                calls.append(len(states))
                return heuristic_evaluator(states)

            return ev

        def play(leaves):
            calls = {"net": [], "base": []}
            evs = {k: counting(c) for k, c in calls.items()}
            done = list(
                play_games("net", "base", 2, 64, 64, evs, threading.Event(), random.Random(3), leaves=leaves)
            )
            self.assertEqual(len(done), 2)
            return calls

        one = play(None)
        many = play({"net": 16})
        self.assertEqual(max(one["net"]), 2)  # 1 per game, 2 games at once
        self.assertGreater(max(many["net"]), 2)
        self.assertLessEqual(max(many["net"]), 32)
        self.assertEqual(max(many["base"]), 2)  # the simple engine is unchanged
        self.assertLess(len(many["net"]) * 3, len(one["net"]))  # far fewer requests

    def test_eval_opponents(self):
        from pilka.evalproc import eval_opponents

        self.assertEqual(eval_opponents(10, [1, 3, 6]), [9, 7, 4])
        self.assertEqual(eval_opponents(4, [1, 3, 6]), [3, 1])
        self.assertEqual(eval_opponents(1, [1, 3, 6]), [0])

    def test_fit_elo_chain(self):
        """With only matches against the previous version the fit is the old chain (plus a virtual draw)."""
        from pilka.evalproc import fit_elo
        from pilka.matchproc import score_to_elo

        entries = [{"v": 0, "elo": 0.0, "prev": None}, {"v": 1, "prev": 0.75}, {"v": 2, "prev": 0.5}]
        elo = fit_elo(entries, default_games=20)
        step = score_to_elo((0.75 * 20 + 0.5) / 21)
        self.assertAlmostEqual(elo[0], 0.0)
        self.assertAlmostEqual(elo[1], step, delta=0.1)
        self.assertAlmostEqual(elo[2], step, delta=0.1)

    def test_fit_elo_uses_longer_matches(self):
        """Chain steps of +190 each, but v3 only scores 50% against v0: the fit shrinks the gaps."""
        from pilka.evalproc import fit_elo

        chain = [{"v": v, "vs": [[v - 1, 0.75, 20]]} for v in (1, 2, 3)]
        alone = fit_elo([{"v": 0}, *chain])
        both = fit_elo([{"v": 0}, *chain[:2], {"v": 3, "vs": [[2, 0.75, 20], [0, 0.5, 20]]}])
        self.assertGreater(alone[3], 500)
        self.assertLess(both[3], alone[3] / 2)
        self.assertTrue(0 < both[1] < both[2] < both[3])
        self.assertAlmostEqual(both[0], 0.0)

    def test_elo_interval(self):
        from pilka.matchproc import elo_estimate, score_interval

        elo, lo, hi = elo_estimate(50, 100)
        self.assertAlmostEqual(elo, 0.0)
        self.assertAlmostEqual(lo, -hi, places=6)
        self.assertTrue(60 < hi < 80)  # 100 games at 50%: about +-70 Elo
        elo, lo, hi = elo_estimate(17, 20)
        self.assertTrue(lo > 0 and lo < elo < hi)  # 17:3 - clearly stronger, but a wide interval
        lo, hi = score_interval(20, 20)
        self.assertEqual(hi, 1.0)
        self.assertLess(lo, 1.0)


class TestModelFile(unittest.TestCase):
    def test_save_load_gives_same_outputs(self):
        import torch

        from pilka.model import PilkaNet, load_model_file, predict_planes, save_model_file

        torch.manual_seed(0)
        dev = torch.device("cpu")
        model = PilkaNet(16, 1).eval()
        planes = np.stack([encode(s) for s, _ in random_states(8, seed=10)])
        p1, v1 = predict_planes(model, planes, dev)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "net.pt")
            save_model_file(model, path, {"version": 5})
            loaded, data = load_model_file(path, dev)
        p2, v2 = predict_planes(loaded, planes, dev)
        np.testing.assert_allclose(p1, p2, atol=1e-6)
        np.testing.assert_allclose(v1, v2, atol=1e-6)
        self.assertEqual(data["version"], 5)
        np.testing.assert_allclose(p1.sum(1), 1.0, atol=1e-5)
        self.assertTrue(np.all(np.abs(v1) <= 1.0))


class TestGeometry(unittest.TestCase):
    def test_board_is_left_right_symmetric(self):
        for p in range(W * H):
            x, y = xy(p)
            q = (W - 1 - x) + y * W
            for d in range(8):
                a, b = NEIGHBOR[p][d], NEIGHBOR[q][FLIP_H[d]]
                self.assertEqual(a is None or a < 0, b is None or b < 0)


if __name__ == "__main__":
    unittest.main()
