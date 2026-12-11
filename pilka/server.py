"""GPU server: evaluates positions for the self-play processes and trains the network.

The main loop alternates between:
  1. receiving evaluation requests, merging them into one batch, running it on the GPU, replying,
  2. receiving finished games: saving them to disk + adding them to the buffer,
  3. training steps (enough for every position to be used about train_ratio times),
  4. saving a checkpoint every few minutes and a new network version every hour of training.

Stopping (Pause button / closing the window / Ctrl+C): the server waits until the self-play
processes hand over their last finished games, saves everything and exits.
"""

import collections
import os
import queue
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .encoding import FLIP_H_ARR, MIRROR_PLANES, N_PLANES
from .game import H, W
from .model import PilkaNet, load_model_file, pick_device, save_model_file
from .storage import GameLog, iter_games_newest_first, samples_from_record, value_targets

GATHER_WAIT = 0.010  # s: how long to wait for requests from the other processes
MAX_BATCH = 2048  # maximum batch of positions evaluated at once on the GPU
FRESH_BATCH = 512  # measure the loss on fresh games every this many new positions


class ReplayBuffer:
    """Buffer of the latest positions for learning.

    vmask: whether the position also trains the VALUE head. Only a random fraction of each
    game's positions (value_fraction, e.g. 1/10) — the AlphaGo trick: positions of one game are
    very similar and share the same result, so training the value on all of them makes the
    network memorise results. All positions train the policy.

    zs: game results (used only to measure the loss, so the charts stay comparable over time);
    ts: value targets the network is trained on (results mixed with the MCTS evaluation, see q_mix).
    """

    def __init__(self, capacity, value_fraction=1.0):
        self.cap = capacity
        self.value_fraction = value_fraction
        self.planes = np.zeros((capacity, N_PLANES, H, W), np.uint8)
        self.pis = np.zeros((capacity, 8), np.float32)
        self.zs = np.zeros(capacity, np.float32)
        self.ts = np.zeros(capacity, np.float32)
        self.vmask = np.zeros(capacity, np.float32)
        self.size = 0
        self.pos = 0

    def add(self, planes, pis, zs, ts=None):
        if ts is None:
            ts = zs
        vmask = (np.random.random(len(zs)) < self.value_fraction).astype(np.float32)
        for i in range(len(zs)):
            self.planes[self.pos] = planes[i]
            self.pis[self.pos] = pis[i]
            self.zs[self.pos] = zs[i]
            self.ts[self.pos] = ts[i]
            self.vmask[self.pos] = vmask[i]
            self.pos = (self.pos + 1) % self.cap
            self.size = min(self.size + 1, self.cap)

    def sample(self, n):
        idx = np.random.randint(0, self.size, n)
        return self.planes[idx], self.pis[idx], self.zs[idx], self.ts[idx], self.vmask[idx]


class Trainer:
    def __init__(self, settings, req_q, resp_qs, game_q, stat_q, eval_q, stop_ev, n_clients):
        self.s = settings
        self.req_q, self.resp_qs, self.game_q = req_q, resp_qs, game_q
        self.stat_q, self.eval_q, self.stop_ev = stat_q, eval_q, stop_ev
        self.n_clients = n_clients
        self.n_workers = max(1, n_clients - 1)  # without the evaluation match process
        self.evals = 0
        self.evals_mark = (time.time(), 0)
        self.device = pick_device()
        self.log = GameLog()
        self.version_models = {}
        config.ensure_dirs()
        self.status("Loading the network…")
        self._load_or_create()
        self.status("Loading the buffer from saved games…")
        self.buffer = ReplayBuffer(settings["buffer_size"], settings.get("value_fraction", 1.0))
        self._rebuild_buffer()
        self.game_times = collections.deque()
        self.loss_acc = [0.0, 0.0, 0]
        self.last_loss = (None, None)
        self.fresh_pending, self.fresh_pending_n = [], 0
        self.fresh_acc = [0.0, 0.0, 0]
        self.last_fresh = (None, None)
        self.st["hist"].setdefault("fresh", [])  # older checkpoints do not have this history
        self.session_start = time.time()
        self.last_tick = time.time()
        self.last_save = time.time()
        self.last_stats = 0.0
        self.last_hist = 0.0
        self.last_gph_point = time.time()

    # ---------- messages to the GUI ----------
    def status(self, text):
        self._put_stat({"type": "status", "text": text})

    def _put_stat(self, msg):
        try:
            self.stat_q.put_nowait(msg)
        except queue.Full:
            pass

    # ---------- network and checkpoint ----------
    def _load_or_create(self):
        s = self.s
        if os.path.exists(config.CHECKPOINT):
            data = torch.load(config.CHECKPOINT, map_location=self.device, weights_only=False)
            self.model = PilkaNet(data["channels"], data["blocks"]).to(self.device)
            self.model.load_state_dict(data["model"])
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
            if "optimizer" in data:
                self.opt.load_state_dict(data["optimizer"])
            self.st = data["stats"]
        else:
            self.model = PilkaNet(s["channels"], s["blocks"]).to(self.device)
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
            self.st = {
                "games": 0,
                "positions": 0,
                "steps": 0,
                "credit": 0.0,
                "version": 0,
                "train_time": 0.0,
                "version_time": 0.0,
                "hist": {"loss": [], "gph": [], "elo": [{"v": 0, "elo": 0.0, "prev": None, "base": None}]},
            }
            save_model_file(self.model, self._vpath(0))
            self._save_checkpoint()
        for g in self.opt.param_groups:
            # Values from the settings take precedence over those saved in the optimizer checkpoint.
            g["lr"] = s["lr"]
            g["weight_decay"] = s["weight_decay"]
        self.model.eval()
        # Versions without an evaluation match (e.g. training stopped during a match) — finish them.
        done = {e["v"] for e in self.st["hist"]["elo"]}
        for v in range(1, self.st["version"] + 1):
            if v not in done and os.path.exists(self._vpath(v)) and os.path.exists(self._vpath(v - 1)):
                self.eval_q.put(v)

    def _vpath(self, v):
        return os.path.join(config.VERSIONS_DIR, f"net_v{v:04d}.pt")

    def _save_checkpoint(self):
        save_model_file(
            self.model, config.CHECKPOINT, extra={"optimizer": self.opt.state_dict(), "stats": self.st}
        )
        self.last_save = time.time()

    def _rebuild_buffer(self):
        need = self.s["buffer_size"]
        chunks = []
        got = 0
        for rec in iter_games_newest_first():
            smp = samples_from_record(rec)
            if smp is None:
                continue
            chunks.append(smp)
            got += len(smp[2])
            if got >= need:
                break
        q_mix = self.s.get("q_mix", 0.0)
        for planes, pis, zs, qs in reversed(chunks):
            self.buffer.add(planes, pis, zs, value_targets(zs, qs, q_mix))

    def model_for(self, tag):
        if tag == "cur":
            return self.model
        m = self.version_models.get(tag)
        if m is None:
            m, _ = load_model_file(self._vpath(tag), self.device)
            if len(self.version_models) >= 4:
                self.version_models.pop(next(iter(self.version_models)))
            self.version_models[tag] = m
        return m

    # ---------- serving evaluation requests ----------
    @torch.no_grad()
    def serve(self, timeout):
        """Gathers requests into one big batch: the GPU evaluates 600 positions barely slower than 100.

        Every self-play process waits for the answer before sending its next request, so after the
        first request we wait a moment (at most GATHER_WAIT) for requests from the other processes.
        """
        reqs = []
        try:
            reqs.append(self.req_q.get(timeout=timeout))
        except queue.Empty:
            return 0
        cids = {reqs[0][0]}
        total = len(reqs[0][2])
        deadline = time.perf_counter() + GATHER_WAIT
        while total < MAX_BATCH:
            try:
                if len(cids) >= self.n_workers:
                    r = self.req_q.get_nowait()  # everyone has sent — take only what is already waiting
                else:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    r = self.req_q.get(timeout=rem)
            except queue.Empty:
                break
            reqs.append(r)
            cids.add(r[0])
            total += len(r[2])
        by_tag = collections.defaultdict(list)
        for r in reqs:
            by_tag[r[1]].append(r)
        n = 0
        for tag, group in by_tag.items():
            arr = np.concatenate([g[2] for g in group])
            x = torch.from_numpy(arr).to(self.device).float()
            logits, v = self.model_for(tag)(x)
            probs = torch.softmax(logits, 1).cpu().numpy()
            vals = v.cpu().numpy()
            off = 0
            for cid, _, planes in group:
                k = len(planes)
                self.resp_qs[cid].put((probs[off : off + k], vals[off : off + k]))
                off += k
            n += len(arr)
        self.evals += n
        return n

    # ---------- games and match results ----------
    def drain_games(self, byes=None):
        while True:
            try:
                msg = self.game_q.get_nowait()
            except queue.Empty:
                return
            kind = msg[0]
            if kind == "game":
                _, _wid, dirs, winner, reason, pi_steps, planes, pis, zs, qs = msg
                self.log.append(self.st["version"], dirs, winner, reason, pi_steps, pis, qs)
                if len(zs):
                    # Into the buffer only after measuring the loss on these (not yet learned) positions.
                    ts = value_targets(zs, qs, self.s.get("q_mix", 0.0))
                    self.fresh_pending.append((planes, pis, zs, ts))
                    self.fresh_pending_n += len(zs)
                    if self.fresh_pending_n >= FRESH_BATCH:
                        self._eval_fresh()
                self.st["games"] += 1
                self.st["positions"] += len(zs)
                self.st["credit"] = min(
                    self.st["credit"] + len(zs) * self.s["train_ratio"] / self.s["batch_size"], 200.0
                )
                self.game_times.append(time.time())
            elif kind == "eval":
                _, v, results, s_base = msg
                self._record_eval(v, results, s_base)
            elif kind == "bye" and byes is not None:
                byes.add(msg[1])

    @torch.no_grad()
    def _eval_fresh(self):
        """Network loss on fresh games — positions the network has not been trained on yet.

        Comparing it with the training loss reveals overfitting: if the training loss falls
        while the fresh-game loss rises, the network memorises the data instead of learning the game.
        """
        if not self.fresh_pending:
            return
        planes = np.concatenate([p[0] for p in self.fresh_pending])
        pis = np.concatenate([p[1] for p in self.fresh_pending])
        zs = np.concatenate([p[2] for p in self.fresh_pending])
        ts = np.concatenate([p[3] for p in self.fresh_pending])
        self.fresh_pending, self.fresh_pending_n = [], 0
        logits, v = self.model(torch.from_numpy(planes).to(self.device).float())
        pi = torch.from_numpy(pis).to(self.device)
        z = torch.from_numpy(zs).to(self.device)
        a = self.fresh_acc
        a[0] += float(-(pi * F.log_softmax(logits, 1)).sum())
        a[1] += float(((v - z) ** 2).sum())
        a[2] += len(zs)
        self.buffer.add(planes, pis, zs, ts)

    def _record_eval(self, v, results, s_base):
        """Stores the evaluation of version v and fits the Elo of all versions again.

        results: [[opponent version, score, games], ...]. Every new result can move the Elo of older
        versions too (e.g. v13 against v7 shows how much v8..v12 really gained together).
        """
        from .evalproc import fit_elo

        elo = self.st["hist"]["elo"]
        s_prev = next((s for o, s, _ in results if o == v - 1), None)
        entry = {"v": v, "elo": 0.0, "prev": s_prev, "vs": results, "base": s_base}
        elo[:] = [e for e in elo if e["v"] != v] + [entry]
        elo.sort(key=lambda e: e["v"])
        fitted = fit_elo(elo, self.s["eval_games"])
        for e in elo:
            e["elo"] = round(fitted.get(e["v"], e["elo"]), 1)
        self._send_history()

    # ---------- learning ----------
    def train_step(self):
        B = self.s["batch_size"]
        planes, pis, zs, ts, vmask = self.buffer.sample(B)
        x = torch.from_numpy(planes).to(self.device).float()
        pi = torch.from_numpy(pis).to(self.device)
        z = torch.from_numpy(zs).to(self.device)
        t = torch.from_numpy(ts).to(self.device)
        vm = torch.from_numpy(vmask).to(self.device)
        # Random left-right mirroring: the same position, just flipped — free extra data.
        m = torch.rand(B, device=self.device) < 0.5
        if m.any():
            x[m] = x[m][:, torch.as_tensor(MIRROR_PLANES, device=self.device)].flip(-1)
            pi[m] = pi[m][:, torch.as_tensor(FLIP_H_ARR, device=self.device)]
        self.model.train()
        logits, v = self.model(x)
        loss_p = -(pi * F.log_softmax(logits, 1)).sum(1).mean()
        # Value trained only on marked positions (vmask), policy on all of them.
        # The network learns the mixed target t; the chart shows the error against the game result z,
        # like the fresh-game loss, so both lines measure the same thing.
        n_v = vm.sum().clamp(min=1.0)
        loss_v = (vm * (v - t) ** 2).sum() / n_v
        loss_v_z = (vm * (v.detach() - z) ** 2).sum() / n_v
        # Lower value weight: game results are easy to "memorise" (see the loss on fresh games).
        loss = loss_p + self.s.get("value_weight", 1.0) * loss_v
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.model.eval()
        self.st["steps"] += 1
        self.st["credit"] -= 1.0
        a = self.loss_acc
        a[0] += loss_p.item()
        a[1] += loss_v_z.item()
        a[2] += 1
        if a[2] >= 50:
            lp, lv = a[0] / a[2], a[1] / a[2]
            self.last_loss = (lp, lv)
            self.st["hist"]["loss"].append([self.st["steps"], round(lp, 4), round(lv, 4)])
            self.st["hist"]["loss"] = self.st["hist"]["loss"][-4000:]
            self.loss_acc = [0.0, 0.0, 0]
            f = self.fresh_acc
            if f[2] > 0:
                self.last_fresh = (f[0] / f[2], f[1] / f[2])
                self.st["hist"]["fresh"].append(
                    [self.st["steps"], round(f[0] / f[2], 4), round(f[1] / f[2], 4)]
                )
                self.st["hist"]["fresh"] = self.st["hist"]["fresh"][-4000:]
                self.fresh_acc = [0.0, 0.0, 0]

    def new_version(self):
        self.st["version"] += 1
        v = self.st["version"]
        save_model_file(self.model, self._vpath(v))
        self.st["version_time"] = 0.0
        self._save_checkpoint()
        self.eval_q.put(v)

    # ---------- statistics ----------
    def games_per_hour(self):
        now = time.time()
        while self.game_times and now - self.game_times[0] > 600:
            self.game_times.popleft()
        span = min(600.0, now - self.session_start)
        return len(self.game_times) * 3600.0 / span if span > 5 else 0.0

    def _send_stats(self):
        st = self.st
        now = time.time()
        t0, e0 = self.evals_mark
        nps = (self.evals - e0) / (now - t0) if now > t0 else 0.0
        self.evals_mark = (now, self.evals)
        self._put_stat(
            {
                "type": "stats",
                "games": st["games"],
                "positions": st["positions"],
                "steps": st["steps"],
                "version": st["version"],
                "buffer": self.buffer.size,
                "train_time": st["train_time"],
                "gph": self.games_per_hour(),
                "loss_p": self.last_loss[0],
                "loss_v": self.last_loss[1],
                "nps": nps,
                "fresh_p": self.last_fresh[0],
                "fresh_v": self.last_fresh[1],
                "next_version_in": max(0.0, self.s["version_minutes"] * 60 - st["version_time"]),
            }
        )

    def _send_history(self):
        self._put_stat({"type": "history", "hist": self.st["hist"]})

    # ---------- main loop ----------
    def run(self):
        s = self.s
        from .selfplay import ParentWatch

        watch = ParentWatch(self.stop_ev)
        self.status("Training running")
        self._send_history()
        while not self.stop_ev.is_set():
            watch.check()
            self.serve(timeout=0.002)
            self.drain_games()
            if self.buffer.size >= s["min_buffer"] and self.st["credit"] >= 1.0:
                self.train_step()
            now = time.time()
            dt = now - self.last_tick
            self.last_tick = now
            self.st["train_time"] += dt
            self.st["version_time"] += dt
            if now - self.last_gph_point > 300:
                self.last_gph_point = now
                self.st["hist"]["gph"].append(
                    [round(self.st["train_time"] / 3600, 3), round(self.games_per_hour())]
                )
                self.st["hist"]["gph"] = self.st["hist"]["gph"][-2000:]
            if self.st["version_time"] >= max(0.1, s["version_minutes"]) * 60:
                self.new_version()
                self._send_history()
            if now - self.last_save > s["save_minutes"] * 60:
                self._save_checkpoint()
            if now - self.last_stats > 1.0:
                self.last_stats = now
                self._send_stats()
            if now - self.last_hist > 15.0:
                self.last_hist = now
                self._send_history()
        self.shutdown()

    def shutdown(self):
        self.status("Saving… (waiting for the last games)")
        byes = set()
        deadline = time.time() + 20
        while len(byes) < self.n_clients and time.time() < deadline:
            self.serve(timeout=0.01)  # keep replying so no process hangs
            self.drain_games(byes)
        self.drain_games(byes)
        self._eval_fresh()
        self._save_checkpoint()
        self.log.close()
        self._send_stats()
        self._send_history()
        self.status("Stopped — progress saved")
        self._put_stat({"type": "stopped"})


def server_main(settings, req_q, resp_qs, game_q, stat_q, eval_q, stop_ev, n_clients):
    trainer = None
    try:
        trainer = Trainer(settings, req_q, resp_qs, game_q, stat_q, eval_q, stop_ev, n_clients)
        trainer.run()
    except KeyboardInterrupt:
        stop_ev.set()
        if trainer is not None:
            trainer.shutdown()
    except Exception:  # error: show it in the GUI, but try to save progress
        import traceback

        stat_q.put({"type": "error", "text": traceback.format_exc()})
        stop_ev.set()
        if trainer is not None:
            try:
                trainer._save_checkpoint()
            except Exception:
                pass
        stat_q.put({"type": "stopped"})
