"""Data loop for K (JOURNAL 26/11, rules: reports/diagnostic_cause/regles.md, step 9): play K's own planner in the true
pendulum from new starts, keep what really happened, add it to the training set.

    .venv/bin/python scripts/boucle_donnees.py gen 0      # K seed 0 -> runs/boucle_donnees/traj_K0_H{42,81}.npz

Planner exactly as the evaluation (gradient budget 1, lambda 0.1, score "sigma du but", deadline shape); starts drawn
like the protocol's (theta0 in +-0.3, omega0 in +-0.5) with their own seed per member, none at the 20 test starts.
Saved per episode: the 156 true states from the first free frame (5 free frames, then 150 played) and the 155 torques
between them (zeros on the free frames).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

from ensemble_pessimisme import cond, member
from least_action_wm.envs.pendulum import simulate
from least_action_wm.run import closed_loop as cl
from least_action_wm.run import eval_j1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "boucle_donnees"
N_STARTS, HORIZONS = 20, (42, 81)


def new_starts(k, n=N_STARTS):
    rng = np.random.default_rng(9000 + k)
    st = np.stack([rng.uniform(-0.3, 0.3, n), rng.uniform(-0.5, 0.5, n)], 1)
    assert np.abs(st[:, None] - cl.start_states()[None]).sum(-1).min() > 1e-6, "a test start was drawn"
    return st


def gen(k):
    arm, world, _ = member("K", k)
    OUT.mkdir(parents=True, exist_ok=True)
    starts = new_starts(k)
    for H in HORIZONS:
        f = OUT / f"traj_K{k}_H{H}.npz"
        if f.exists():
            continue
        c, t0 = cond(arm, H), time.time()
        S, U, _ = eval_j1.run(world, H, c.lam, c.setting(), starts=starts)
        free = np.stack([simulate(th, om, 1.0, 1.0, 0.1, cl.FREE + 1, np.zeros(cl.FREE + 1)) for th, om in starts])
        states = np.concatenate([free[:, :cl.FREE], S], 1)
        u = np.concatenate([np.zeros((len(S), cl.FREE)), U], 1)
        np.savez(f, states=states, u=u, starts=starts, summary=eval_j1.summary(S))
        print(f"[boucle] K{k} H{H} {eval_j1.summary(S)} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    gen(int(sys.argv[2]))
