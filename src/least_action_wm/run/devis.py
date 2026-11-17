"""The quote of J1 (and the estimate of J2): planner seconds from timed model primitives (closing J0).

Rule written before any timing: JOURNAL.md, 2026-11-17, « devis ». A planner decision is, to within the optimiser's
own bookkeeping, a fixed number of model rollouts (planning/frozen.py):

    GD     iters x one rollout of h frames, forward and backward, on E * starts rows
    CEM    iters x one rollout of h frames, forward only, on E * samples rows
    GRASP  iters x (interval x one block step, forward and backward, on E * starts * N rows
                    + sync_steps x one rollout of h frames, forward and backward, on E * starts rows)

with E = 20 episodes planned in one batch and N = h / 3 blocks. An episode is 25 decisions (150 frames, one every
6) whose horizon shrinks under the frozen "deadline" shape. Primitive times are measured on the GPU on a small grid
of rows and horizons, then interpolated: linear in h, log-log in rows.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from least_action_wm.planning.cost import effort_cost, expand_blocks, goal_cost
from least_action_wm.run.closed_loop import EPISODE, HOLD, REPLAN, horizon_at

E = 20  # episodes planned in one batch (the 20 fixed starts)


def episode_horizons(H, shape="deadline"):
    """Horizon of each of the 25 decisions of an episode."""
    return [horizon_at(shape, H, t) for t in range(0, EPISODE, REPLAN)]


def decision_seconds(setting, h, first, roll, block):
    """Seconds of one decision. roll(rows, h, grad) and block(rows) are the timed primitives."""
    it = setting["iters"][0 if first else 1]
    p = setting["planner"]
    if p == "gd":
        return it * roll(E * setting["n_starts"], h, True)
    if p == "cem":
        return it * roll(E * setting["samples"], h, False)
    g, rows = setting["grasp"], E * setting["n_starts"]
    return it * (g["interval"] * block(rows * (h // HOLD)) + g["sync_steps"] * roll(rows, h, True))


def episode_seconds(setting, H, roll, block, shape="deadline"):
    """Seconds of one condition: 20 episodes planned together, over the 25 decisions."""
    return sum(decision_seconds(setting, h, k == 0, roll, block) for k, h in enumerate(episode_horizons(H, shape)))


class Interp:
    """Times on a grid {(rows, h): s}: linear in h at each measured rows, then log-log in rows."""

    def __init__(self, table):
        self.rows = sorted({r for r, _ in table})
        self.fit = {}
        for r in self.rows:
            hs = sorted(h for rr, h in table if rr == r)
            a, b = np.polyfit(hs, [table[(r, h)] for h in hs], 1) if len(hs) > 1 else (0.0, table[(r, hs[0])])
            self.fit[r] = (a, b)

    def at_rows(self, r, h):
        a, b = self.fit[r]
        return max(a * h + b, 1e-6)

    def __call__(self, rows, h):
        rs = self.rows
        if rows <= rs[0]:
            return self.at_rows(rs[0], h)  # small batches cost the latency floor of the smallest measured one
        if rows >= rs[-1]:
            return self.at_rows(rs[-1], h) * rows / rs[-1]  # past the grid: linear in rows (throughput-bound)
        j = int(np.searchsorted(rs, rows))
        r0, r1 = rs[j - 1], rs[j]
        w = (math.log(rows) - math.log(r0)) / (math.log(r1) - math.log(r0))
        return math.exp((1 - w) * math.log(self.at_rows(r0, h)) + w * math.log(self.at_rows(r1, h)))


# ---- timing on the device ----
def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def time_roll(m, ctx, goal, rows, h, grad, reps=3):
    """Median seconds of one rollout of h frames + cost on `rows` rows (with its backward if grad)."""
    dev = m.device
    past = None if m.n_past == 0 else [0.0] * m.n_past
    out = []
    for i in range(reps + 1):  # the first call warms up kernels and allocator, not counted
        u = (torch.rand(rows, h // HOLD, device=dev) * 8 - 4).requires_grad_(grad)
        _sync(dev)
        t0 = time.perf_counter()
        with torch.set_grad_enabled(grad):
            traj = m.rollout(ctx, expand_blocks(u, h), past)
            c = goal_cost(m.features(ctx, traj), goal, m.sigma, m.sigma_min) + effort_cost(u, 0.1)
            if grad:
                c.sum().backward()
        _sync(dev)
        if i:
            out.append(time.perf_counter() - t0)
    return float(np.median(out))


def time_block(m, ctx, rows, reps=3):
    """Median seconds of one GRASP block step (3 frames) on `rows` rows, forward and backward."""
    dev = m.device
    s = m.flat(m.expand(ctx, rows)).detach()
    out = []
    for i in range(reps + 1):
        u = (torch.rand(rows, device=dev) * 8 - 4).requires_grad_(True)
        _sync(dev)
        t0 = time.perf_counter()
        m.block_step(s, u, torch.zeros(rows, device=dev), torch.zeros(rows, dtype=torch.bool, device=dev)).sum().backward()
        _sync(dev)
        if i:
            out.append(time.perf_counter() - t0)
    return float(np.median(out))


# ---- the grid timed on the device, and the quote from it ----
GRAD_ROWS = (40, 160, 800)            # GD (100 / 160 / 800 rows) and GRASP's sync (20 / 40 / 80 rows)
NOGRAD_ROWS = (160, 600, 2400, 9600)  # CEM (600 / 2400 / 9600 rows), LeHami's CEM (6000 rows)
BLOCK_ROWS = (40, 270, 1080, 2160)    # GRASP's block step: rows x N blocks
HS = (6, 42, 81)


def time_model(m, reps=3):
    """Primitive times of one model on its device: {"grad": {(rows, h): s}, "nograd": ..., "block": {rows: s}}."""
    ctx = m.context([math.pi - 0.3] * m.n_frames)
    goal = m.features(m.context([math.pi] * m.n_frames))
    m.sigma = torch.ones(goal.shape[-1], device=m.device)  # timing only: the cost's values do not change its time
    m.sigma_min = 0.1
    t = {"grad": {}, "nograd": {}, "block": {}, "oom": []}

    def safe(key, where, fn):
        """A cell that does not fit in memory is recorded as such, and the grid goes on (17/11: one did not)."""
        try:
            where[key] = fn()
        except torch.OutOfMemoryError:
            t["oom"].append(str(key))
            if str(m.device).startswith("cuda"):
                torch.cuda.empty_cache()
    for h in HS:
        for r in GRAD_ROWS:
            safe((r, h), t["grad"], lambda: time_roll(m, ctx, goal, r, h, True, reps))
        for r in NOGRAD_ROWS:
            safe((r, h), t["nograd"], lambda: time_roll(m, ctx, goal, r, h, False, reps))
    for r in BLOCK_ROWS:
        safe(r, t["block"], lambda: time_block(m, ctx, r, reps))
    return t


def primitives(t):
    """roll(rows, h, grad) and block(rows) from a timed grid (block: log-log in rows, as roll)."""
    g, ng = Interp(t["grad"]), Interp(t["nograd"])
    b = Interp({(r, 3): s for r, s in t["block"].items()})
    return (lambda rows, h, grad: (g if grad else ng)(rows, h)), (lambda rows: b(rows, 3))
