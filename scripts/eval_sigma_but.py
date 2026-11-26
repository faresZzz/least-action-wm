"""Closed loop with the "sigma du but" score (reports/diagnostic_cause/regles.md, step 5): the evaluation's own loop
(eval_j1.run_chunked, save), only sigma changes, fitted on 200 frame windows drawn in the goal box (the windows of tau).

    .venv/bin/python scripts/eval_sigma_but.py K:0,VK:0,B:0 gd_b1_H81_lam0.1,gd_b1_H42_lam0.1
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

from diagnostic_echec import MODELS, W, window_at
from least_action_wm.run import eval_j1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "diagnostic_cause" / "eval_sigma_but"


def goal_box_features(m, n=200, seed=0):
    rng = np.random.default_rng(seed)  # same draw as diagnostic_echec.tau
    st = np.stack([np.pi + rng.uniform(-0.1, 0.1, n), rng.uniform(-0.5, 0.5, n)], 1)
    return torch.cat([m.features(m.context(list(window_at(a, b, m.n_frames, m.lag)))) for a, b in st])


def main(models, names, score="sigma_but"):
    """score: "sigma_but" (sigma and floor from the goal box, step 5) or "actuel" (the frozen score, unchanged; KL 26/11)."""
    for item in models.split(","):
        name, seed = item.split(":")
        ck, arm, data, L_max, _ = MODELS[name]
        m = eval_j1.load_model(ROOT / ck, arm, int(seed), "cpu", eval_j1.train_features(*W[data]), L_max=L_max)
        if score == "sigma_but":
            with torch.no_grad():
                info = m.fit_sigma(goal_box_features(m))  # the only change: sigma and its floor from the goal box
            print(f"[sigma_but] {name}:{seed} {info}", flush=True)
        world = eval_j1.ModelWorld(m)
        out = (OUT if score == "sigma_but" else OUT.parent / "eval_actuel") / name
        out.mkdir(parents=True, exist_ok=True)
        for c in eval_j1.conditions(arm, int(seed), (0.1,)):
            if c.name not in names.split(",") or eval_j1.done(out, c):
                continue
            t0 = time.time()
            S, U, logs, chunk = eval_j1.run_chunked(world, c)
            rec = eval_j1.save(out, c, S, U, logs, chunk, time.time() - t0)
            print(f"[sigma_but] {name}:{seed} {c.name} lifted {rec['lifted']}/20 held {rec['held']}/20 "
                  f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(sys.argv[1], sys.argv[2], *sys.argv[3:4])
