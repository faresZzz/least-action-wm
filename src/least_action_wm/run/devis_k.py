"""Planner timings on a rented card, k timing processes side by side (18/11, Captain's go-ahead for a <= 0.30 $ trial).

J0's quote timed the planners' primitives on a Modal L40S, one process alone (run/devis.py, `modal_train.py --devis`).
Two things stayed unmeasured for J1 on a cheap card: the primitives' speed on that card, and whether the evaluation,
like the trainings, does more work per hour with several processes on one card. This module answers both with the
same grid as J0 (devis.time_model, on the J0 points of a0q and b0s and b3f's one-epoch point):

    python -m least_action_wm.run.devis_k one --ckpts <dir> --out t.json --reps 2     # one process, three models
    python -m least_action_wm.run.devis_k k --ckpts <dir> --out devis_k.json --ks 1,4 --reps 2

`k` starts k `one` processes at the same time and keeps each one's grid; the Mac then compares a cell's time alone
with its time among k others (`factor`). Nothing here changes a planner: only where and how many at once.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

from least_action_wm.run.bench import gpu_sample

ARMS = ("a0q", "b0s", "b3f")
# Local points (Mac), sent inside the Vast bundle as devis_ckpts/<arm>/{best.ckpt,config.yaml}.
LOCAL = {
    "a0q": "runs/modal/checkpoints/lehami_sg_sep_sreg_q_ms_conv_pendulum_swingup_J0_a0q_s0",
    "b0s": "runs/modal/checkpoints/lewm_ms_conv_pendulum_swingup_J0_b0s_s0",
    "b3f": "runs/j0_devis/checkpoints/lewm_ms_conv_weak_pendulum_J1_b3f_s0",
}


def bundle_files(root: Path) -> dict[str, Path]:
    """arcname -> local file, for the bundle (missing files raise before any rental)."""
    out = {}
    for arm, d in LOCAL.items():
        for name in ("best.ckpt", "config.yaml"):
            p = root / d / name
            if not p.is_file():
                raise FileNotFoundError(f"point manquant pour le devis : {p}")
            out[f"devis_ckpts/{arm}/{name}"] = p
    return out


def fingerprint(m, rows=64, h=42, seed=0):
    """What a planner would read from this model on this card: the cost of `rows` fixed action sequences (same seed on
    every machine, drawn on the CPU), its gradient, and which sequence is best. Compared between cards by `compare`."""
    import math

    import torch

    from least_action_wm.run.devis import HOLD, effort_cost, expand_blocks, goal_cost

    ctx = m.context([math.pi - 0.3] * m.n_frames)
    goal = m.features(m.context([math.pi] * m.n_frames))
    m.sigma = torch.ones(goal.shape[-1], device=m.device)
    m.sigma_min = 0.1
    g = torch.Generator().manual_seed(seed)
    u = (torch.rand(rows, h // HOLD, generator=g) * 8 - 4).to(m.device).requires_grad_(True)
    past = None if m.n_past == 0 else [0.0] * m.n_past
    traj = m.rollout(ctx, expand_blocks(u, h), past)
    c = goal_cost(m.features(ctx, traj), goal, m.sigma, m.sigma_min) + effort_cost(u, 0.1)
    c.sum().backward()
    cost = c.detach().cpu().double()
    return {"cost": cost.tolist(), "grad_norm": u.grad.detach().cpu().double().norm(dim=1).tolist(),
            "order": cost.argsort().tolist()}


def compare(a: dict, b: dict, top=8) -> dict:
    """Two cards' fingerprints of the same model: largest relative gap of cost and gradient, and whether a planner
    would keep the same best sequence and the same `top` elites (CEM keeps its elites by this order)."""
    def rel(x, y):
        return max(abs(p - q) / max(abs(p), abs(q), 1e-12) for p, q in zip(x, y))
    return {"cost_rel": rel(a["cost"], b["cost"]), "grad_rel": rel(a["grad_norm"], b["grad_norm"]),
            "same_best": a["order"][0] == b["order"][0], "same_elites": set(a["order"][:top]) == set(b["order"][:top])}


def one(ckpts: Path, out: Path, reps: int, device: str = "cuda"):
    """J0's grid for the three models, one after the other; written after each model (a crash keeps the others)."""
    import torch

    from least_action_wm.models.dynamics import LatentModel
    from least_action_wm.run import devis

    t0, res = time.time(), {"times": {}, "errors": {}, "print": {}}
    for arm in ARMS:
        try:
            m = LatentModel.from_checkpoint(ckpts / arm / "best.ckpt", device)
            res["print"][arm] = fingerprint(m)
            t = devis.time_model(m, reps=reps)
            res["times"][arm] = {k: ({str(kk): v for kk, v in d.items()} if isinstance(d, dict) else d)
                                 for k, d in t.items()}
        except Exception:  # noqa: BLE001 - keep the other models' timings
            res["errors"][arm] = traceback.format_exc()[-2000:]
        res["seconds"] = round(time.time() - t0, 1)
        out.write_text(json.dumps(res))
        if device == "cuda":
            torch.cuda.empty_cache()


def run_k(ckpts: Path, out_dir: Path, ks: list[int], reps: int, device: str = "cuda") -> list[dict]:
    """For each k: k `one` processes started together; their grids, wall time and GPU samples."""
    res = []
    for k in ks:
        files = [out_dir / f"devis_k{k}_{i}.json" for i in range(k)]
        logs = [open(out_dir / f"devis_k{k}_{i}.log", "w") for i in range(k)]  # noqa: SIM115 - closed below
        t0 = time.time()
        procs = [subprocess.Popen([sys.executable, "-m", "least_action_wm.run.devis_k", "one", "--ckpts", str(ckpts),
                                   "--out", str(f), "--reps", str(reps), "--device", device], stdout=lg, stderr=subprocess.STDOUT)
                 for f, lg in zip(files, logs)]
        gpu = []
        while any(p.poll() is None for p in procs):
            s = gpu_sample()
            if s:
                gpu.append(s)
            time.sleep(1)
        for lg in logs:
            lg.close()
        grids = [json.loads(f.read_text()) if f.exists() else {"errors": {"_proc": "no output"}} for f in files]
        res.append({"k": k, "wall_s": round(time.time() - t0, 1), "returncodes": [p.returncode for p in procs],
                    "grids": grids, "gpu": gpu})
    return res


def cells(grid: dict) -> dict[tuple, float]:
    """Every timed cell of one process's grid, keyed (arm, kind, cell)."""
    return {(arm, kind, cell): s for arm, t in grid.get("times", {}).items()
            for kind in ("grad", "nograd", "block") for cell, s in t.get(kind, {}).items()}


def factor(alone: dict, among: list[dict]) -> float | None:
    """Work per hour with k processes, relative to one process alone: k x (time alone) / (time among k), on the cells
    that every process timed (sums over those cells, so the heavy cells weigh as they will in the evaluation)."""
    k = len(among)
    base = cells(alone)
    common = set(base)
    for g in among:
        common &= set(cells(g))
    if not common or k == 0:
        return None
    t1 = sum(base[c] for c in common)
    tk = sum(sum(cells(g)[c] for c in common) for g in among) / k  # mean time of a cell among k
    return k * t1 / tk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["one", "k"])
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", default="1,4")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--device", default="cuda", help="cuda on the rented card; mps or cpu for a check on the Mac")
    a = ap.parse_args()
    if a.cmd == "one":
        one(Path(a.ckpts), Path(a.out), a.reps, a.device)
    else:
        out = Path(a.out)
        out.write_text(json.dumps(run_k(Path(a.ckpts), out.parent, [int(k) for k in a.ks.split(",")], a.reps, a.device),
                                  indent=1))


if __name__ == "__main__":
    main()
