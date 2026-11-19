"""J1 analysis, the two long computations on the Mac (rules: JOURNAL.md, 2026-11-18, « analyse de J1 », R3 and R6).

    caffeinate -i nohup .venv/bin/python scripts/j1_long.py oracle > runs/j1_analyse/oracle.log 2>&1 &
    caffeinate -i nohup .venv/bin/python scripts/j1_long.py probes > runs/j1_analyse/probes.log 2>&1 &

oracle : the 40 conditions of every model, run by the same loop on the true pendulum (eval_j1.run_chunked with
         OracleWorld, same chunks), in a pool -> runs/j1_analyse/oracle/<condition>.npz
probes : for each of the 15 J1 points, the probe of procedure A refitted on the J1 set (250 training episodes, seed 0;
         error on the validation episodes), then along the optimal plan (H = 42) from each of the 20 starts: fidelity
         of the sensitivities per action age, angle read at every frame against the true one (final climb); and the
         gramian at H = 81 on the zero and random plans of task 7 -> runs/j1_analyse/probes/<arm>_s<seed>.json
A result already on disk is skipped: a stopped run goes on where it stopped.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import torch

from least_action_wm.envs.pendulum import rollout_torch, simulate
from least_action_wm.metrics.sensitivity import W0, fidelity, fit_probe_held_out, gramian, sensitivities
from least_action_wm.optimum.casadi_pendulum import optimum
from least_action_wm.planning.cost import expand_blocks
from least_action_wm.run import closed_loop as cl
from least_action_wm.run import eval_j1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "j1_analyse"
POINTS = ROOT / "runs" / "vast" / "j1_points"
DATA = ROOT / "data" / "weak_pendulum.h5"
SPLIT = ROOT / "configs" / "split_weak_pendulum_episode_srnn_K80_val.15_seed42.json"
ARMS, SEEDS = ("a0q", "b0s", "b3f"), range(5)
N_TRAIN_EP, HOLD = 250, 3


# ---- R3: the oracle ----
def oracle_job(c):
    torch.set_num_threads(1)
    f = OUT / "oracle" / f"{c.name}.npz"
    if not f.exists():
        t0 = time.time()
        S, U, _, chunk = eval_j1.run_chunked(eval_j1.OracleWorld(), c)
        np.savez(f, S=S, U=U, chunk=chunk, seconds=time.time() - t0)
        print(c.name, "done", round(time.time() - t0), "s", flush=True)
    return c.name


def oracle():
    (OUT / "oracle").mkdir(parents=True, exist_ok=True)
    conds = eval_j1.conditions("oracle", 0, (0.1,))
    # longest first (LeHami's CEM and the budget 4 at H = 81), so the pool ends together
    conds.sort(key=lambda c: -(c.H * (4 if c.level == "4" else 1) * (3 if c.planner == "cem_lehami" else 1)))
    with Pool(4) as p:  # the probes run beside it on 4 threads
        for name in p.imap_unordered(oracle_job, conds):
            pass
    print("oracle: all", len(conds), "conditions", flush=True)


# ---- R6: probes, fidelity, final climb, gramian ----
def dataset():
    with h5py.File(DATA) as f:
        D = {k: f[k][:] for k in ("ep_offset", "ep_len", "state")}
    split = json.loads(SPLIT.read_text())
    return D, np.array(split["train_episode_indices"]), np.array(split["val_episode_indices"])


def all_instants(m, D, eps):
    """Every usable instant of the episodes (J1 set, L = m = 1): full state, true (theta, omega) at the latent's instant."""
    X, TH, OM = [], [], []
    for e in eps:
        o, n = int(D["ep_offset"][e]), int(D["ep_len"][e])
        s = D["state"][o:o + n].astype(np.float64)
        lat = m.encode(s[:, 0])
        j = np.arange(m.n_frames - m.window, len(lat))
        ctx = m.states_at(lat, j)
        X.append(torch.cat(ctx, -1) if m.kind == "lehami" else ctx.flatten(1))
        t = j + m.window - 1 - m.lag
        TH.append(s[t, 0])
        OM.append(s[t, 1])
    return torch.cat(X), np.concatenate(TH), np.concatenate(OM)


def optimal_plans(H=42):
    """For each of the 20 starts: observed angles of the free frames, true state now, and the optimal block torques
    of the true physics (best of both signs; a mirrored optimum is played with its sign flipped)."""
    out = []
    for th0, om0 in cl.start_states():
        free = simulate(th0, om0, 1.0, 1.0, 0.1, cl.FREE + 1, np.zeros(cl.FREE + 1))
        x = free[-1]
        opts = [(sg, o) for sg in (1, -1) if (o := optimum(H, theta0=sg * float(x[0]), omega0=sg * float(x[1])))]
        sg, o = min(opts, key=lambda p: p[1].effort)
        out.append(dict(thetas=free[:, 0], x=x, u=sg * torch.as_tensor(o.torques[::HOLD].copy()), sign=sg,
                        effort=o.effort))
    return out


def model_final(m, probe, ctx, past, H):
    def f(u):
        traj = m.rollout(ctx, expand_blocks(u, H, HOLD), past)
        return probe.read(m.final_state(ctx, traj))
    return f


def true_final(x, H):
    def f(u):
        x0 = torch.as_tensor(x, dtype=torch.float64)
        tr = rollout_torch(x0[0].expand(len(u)), x0[1].expand(len(u)), expand_blocks(u, H, HOLD))[:, -1]
        return torch.stack([tr[:, 0], tr[:, 1] / W0], -1)
    return f


def predicted_angles(m, probe, ctx, past, u_frames):
    """Angle read by the probe at every frame of the model's rollout (instants 1 .. H), as scripts/j0_finish.py."""
    with torch.no_grad():
        traj = m.rollout(ctx, u_frames[None].float(), past)
        if m.kind == "lehami":
            X = torch.cat([torch.cat(s, -1) for s in traj])
        else:
            seq = torch.cat([ctx, torch.stack(traj, 1)], 1)
            X = torch.cat([seq[:, t - m.h + 1:t + 1].flatten(1) for t in range(m.h, seq.shape[1])])
        return probe.read(X)[:, 0].numpy()[-len(u_frames):]


def wrapped(a):
    return np.abs(np.remainder(a + math.pi, 2 * math.pi) - math.pi)


def probe_model(arm, seed, D, tr_eps, val, starts):
    from least_action_wm.models.dynamics import LatentModel

    f = OUT / "probes" / f"{arm}_s{seed}.json"
    if f.exists():
        return
    t0 = time.time()
    torch.manual_seed(0)
    m = LatentModel.from_checkpoint(POINTS / f"{arm}_s{seed}" / "best.ckpt", "cpu")
    (X, TH, OM), (Xv, THv, OMv) = all_instants(m, D, tr_eps), all_instants(m, D, val)
    probe, rep = fit_probe_held_out(X, TH, OM, Xv, THv, OMv, hidden=(128, 128))
    torch.save(probe.state_dict(), OUT / "probes" / f"probe_{arm}_s{seed}.pt")
    out = {"probe_val": rep["val"], "readable": rep["val"]["angle_rad"] < 0.1 and rep["val"]["omega_rad_s"] < 0.5,
           "fit_seconds": round(time.time() - t0, 1), "starts": []}
    for st in starts:
        ctx = m.context(list(st["thetas"]))
        past = None if m.n_past == 0 else [0.0] * m.n_past
        r = {}
        # (a) fidelity along the optimal plan at H = 42
        Jm = sensitivities(model_final(m, probe, ctx, past, 42), st["u"])
        Jt = sensitivities(true_final(st["x"], 42), st["u"])
        fd = fidelity(Jm, Jt)
        r["fid_age"], r["fid_cos"], r["fid_ratio"] = fd["age"], fd["cos"], fd["ratio"]
        # (c) final climb: angle read at every frame along the same plan
        u_frames = expand_blocks(st["u"][None], 42, HOLD)[0]
        x0 = torch.as_tensor(st["x"], dtype=torch.float64)
        true = rollout_torch(x0[:1, ], x0[1:], u_frames[None].double())[0, 1:, 0].numpy()
        pred = predicted_angles(m, probe, ctx, past, u_frames)
        gap = wrapped(pred - true[-len(pred):])
        r["gap"] = gap.tolist()
        r["max_gap"] = float(gap.max())
        r["first_over_half_pi"] = int(np.argmax(gap > math.pi / 2)) + 1 if (gap > math.pi / 2).any() else None
        # (b) gramian at H = 81 on the zero and random plans of task 7
        N = 81 // HOLD
        plans = {"zero": torch.zeros(N),
                 "random": (torch.rand(N, generator=torch.Generator().manual_seed(0)) * 2 - 1) * cl.U_MAX}
        for name, u in plans.items():
            gm = gramian(sensitivities(model_final(m, probe, ctx, past, 81), u))[1]
            gt = gramian(sensitivities(true_final(st["x"], 81), u))[1]
            r[f"gram81_{name}"] = {"model": gm, "oracle": gt, "ratio_trace": gm["trace"] / gt["trace"]}
        out["starts"].append(r)
    out["seconds"] = round(time.time() - t0, 1)
    f.write_text(json.dumps(out, default=float))
    print(arm, seed, "probe", json.dumps(rep["val"]), "seconds", out["seconds"], flush=True)


def probes():
    (OUT / "probes").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)  # 3 processes share the Mac (part, n_parts in argv)
    D, train, val = dataset()
    tr_eps = np.random.default_rng(0).choice(train, N_TRAIN_EP, replace=False)
    st_file = OUT / "probes" / "optimal_plans_H42.npz"
    if st_file.exists():  # computed once (CasADi), shared by the processes
        d = np.load(st_file)
        starts = []
        for i, (th0, om0) in enumerate(cl.start_states()):
            free = simulate(th0, om0, 1.0, 1.0, 0.1, cl.FREE + 1, np.zeros(cl.FREE + 1))
            starts.append(dict(thetas=free[:, 0], x=free[-1], u=torch.as_tensor(d["u"][i]), sign=int(d["sign"][i]),
                               effort=float(d["effort"][i])))
    else:
        starts = optimal_plans(42)
        np.savez(st_file, u=np.stack([s["u"].numpy() for s in starts]), sign=[s["sign"] for s in starts],
                 effort=[s["effort"] for s in starts])
    part, n_parts = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    models = [(arm, seed) for seed in SEEDS for arm in ARMS][part::n_parts]
    for arm, seed in models:
        probe_model(arm, seed, D, tr_eps, val, starts)
    print("probes: part", part, "of", n_parts, "done", flush=True)


if __name__ == "__main__":
    {"oracle": oracle, "probes": probes}[sys.argv[1]]()
