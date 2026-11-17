"""Closing J0 on the Mac: cost (clamped share, weight of velocity), geometry (one-step error), gramian and fidelity.

    uv run python scripts/j0_close.py            # both J0 checkpoints, all three measures -> runs/j0_close/

Rules written and committed before this ran: JOURNAL.md, 2026-11-17, « fermer J0 » (commit 0b35475).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from least_action_wm.metrics.j0_close import (N_SECTORS, OMEGA_EDGES, arriving_clip, cost_split, fidelity_by_age,
                                              geometry_verdict, paired_bootstrap, readable, sector, speed_bin,
                                              table_by, velocity_rule, velocity_weight)
from least_action_wm.metrics.sensitivity import W0, fidelity, fit_probe, gramian, sensitivities
from least_action_wm.models.dynamics import LatentModel
from task7_smoke import HORIZONS, finals, plans, start

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "runs" / "modal" / "checkpoints"
CKPT = {"a0q": CK / "lehami_sg_sep_sreg_q_ms_conv_pendulum_swingup_J0_a0q_s0" / "best.ckpt",
        "b0s": CK / "lewm_ms_conv_pendulum_swingup_J0_b0s_s0" / "best.ckpt"}
DATA = ROOT / "data" / "pendulum_swingup.h5"
SPLIT = ROOT / "third_party" / "LeHami" / "lehami" / "data" / "split_pendulum_swingup_episode_srnn_K80_val.15_seed42.json"
OUT = ROOT / "runs" / "j0_close"
L_MAX = 1.4                      # LeHami's set draws the rod at L / 1.4 m
DELTAS = (0.05, 0.1, 0.2, 0.4)   # pure angle errors, rad
OMEGAS = (0.25, 0.5, 1.0, 2.0)   # pure velocity errors, rad/s
T0 = 3                           # first instant with a context for both models (a0q needs 4 frames)


def dataset():
    with h5py.File(DATA) as f:
        D = {k: f[k][:] for k in ("ep_offset", "ep_len", "state", "action", "length", "mass")}
    split = json.loads(SPLIT.read_text())
    return D, np.array(split["train_episode_indices"]), np.array(split["test_episode_indices"])


def episode(D, e):
    o, n = int(D["ep_offset"][e]), int(D["ep_len"][e])
    return D["state"][o:o + n].astype(np.float64), D["action"][o:o + n, 0], float(D["length"][e]), float(D["mass"][e])


def train_instants(m, D, train, n_ep=100, per_ep=20, seed=0):
    """The 2 000 instants of the task 7 rule, drawn from the training episodes, each drawn at its own L and m."""
    rng = np.random.default_rng(seed)
    X, F, TH, OM = [], [], [], []
    for e in rng.choice(train, n_ep, replace=False):
        s, _, L, mass = episode(D, e)
        lat = m.encode(s[:, 0], L, mass)
        j = rng.choice(np.arange(m.n_frames - m.window, len(lat)), per_ep, replace=False)
        ctx = m.states_at(lat, j)
        X.append(torch.cat(ctx, -1) if m.kind == "lehami" else ctx.flatten(1))
        F.append(m.features(ctx))
        t = j + m.window - 1 - m.lag
        TH.append(s[t, 0])
        OM.append(s[t, 1])
    return torch.cat(X), torch.cat(F), np.concatenate(TH), np.concatenate(OM)


# ---- measure 1: clamped share and weight of velocity ----
def cost_measure(m):
    goal, n = m.goal(), m.n_frames

    def split(clips):
        f = torch.cat([m.features(m.context(c)) for c in clips])
        tot, share = cost_split(f, goal, m.sigma, m.sigma_min)
        return float(tot.mean()), float(share.mean())
    c_ang = {d: split([[math.pi + d] * n, [math.pi - d] * n])[0] for d in DELTAS}
    vel = {w: split([arriving_clip(w, n), arriving_clip(-w, n)]) for w in OMEGAS}
    c_vel, share = {w: v[0] for w, v in vel.items()}, {w: v[1] for w, v in vel.items()}
    return {"c_angle": c_ang, "c_vel": c_vel, "share_vel_by_size": share, **velocity_weight(c_ang, c_vel, share)}


# ---- measure 2: one-step error ----
@torch.no_grad()
def one_step_errors(m, probe, D, test):
    assert m.window == 1 and m.lag == 0, "latent j stands for instant j only for a0q and b0s"
    sig = torch.clamp(m.sigma if m.kind == "lehami" else m.sigma[: m.d], min=m.sigma_min)
    cols = {k: [] for k in ("episode", "t", "theta", "omega", "lat", "angle", "omega_err")}
    for e in test:
        s, u, L, mass = episode(D, e)
        lat = m.encode(s[:, 0], L, mass)
        t = np.arange(T0, len(s) - 1)
        cur, nxt = m.states_at(lat, t), m.states_at(lat, t + 1)
        slots = torch.as_tensor(np.stack([u[t - m.h + 1 + k] for k in range(m.h)], 1))
        pred = m.one_step(cur, slots)
        if m.kind == "lehami":
            true = torch.cat(nxt, -1)
            xp, xt = pred, true
        else:
            true = nxt[:, -1]
            xp, xt = torch.cat([cur[:, 1:], pred[:, None]], 1).flatten(1), nxt.flatten(1)
        rp, rt = probe.read(xp), probe.read(xt)
        cols["episode"].append(np.full(len(t), e))
        cols["t"].append(t)
        cols["theta"].append(s[t, 0])
        cols["omega"].append(s[t, 1])
        cols["lat"].append((((pred - true) / sig) ** 2).mean(1).numpy())
        cols["angle"].append((torch.remainder(rp[:, 0] - rt[:, 0] + math.pi, 2 * math.pi) - math.pi).abs().numpy())
        cols["omega_err"].append(((rp[:, 1] - rt[:, 1]) * W0).abs().numpy())
    return {k: np.concatenate(v) for k, v in cols.items()}


# ---- measure 3: gramian and fidelity ----
def gramian_measure(m, probe):
    thetas, x_now = start()
    gram, fid = [], []
    for H in HORIZONS:
        _, _, model_final, true_final = finals(m, probe, thetas, x_now, H)
        for name, u in plans(H).items():
            Jm, Jt = sensitivities(model_final, u), sensitivities(true_final, u)
            gm, gt = gramian(Jm)[1], gramian(Jt)[1]
            gram.append({"H": H, "plan": name, "model": gm, "oracle": gt, "ratio_trace": gm["trace"] / gt["trace"]})
            f = fidelity(Jm, Jt)
            fid.append({"H": H, "plan": name, **f, **{f"cos_{k}": v for k, v in fidelity_by_age(f).items()},
                        "median_cos": float(np.median(f["cos"])), "median_ratio": float(np.median(f["ratio"]))})
    return gram, fid


def main():
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    D, train, test = dataset()
    rep, errs = {}, {}
    for arm in ("a0q", "b0s"):
        t0 = time.time()
        m = LatentModel.from_checkpoint(CKPT[arm], "cpu", L_max=L_MAX)
        X, F, TH, OM = train_instants(m, D, train)
        r = {"sigma": m.fit_sigma(F)}
        probe, r["probe"] = fit_probe(X, TH, OM)
        r["cost"] = cost_measure(m)
        print(arm, "cost", round(time.time() - t0), "s", flush=True)
        errs[arm] = one_step_errors(m, probe, D, test)
        print(arm, "one step", round(time.time() - t0), "s", flush=True)
        r["gramian"], r["fidelity"] = gramian_measure(m, probe)
        r["readable"] = readable(r["probe"], r["gramian"])
        r["seconds"] = round(time.time() - t0, 1)
        print(arm, "gramian", r["seconds"], "s", flush=True)
        rep[arm] = r
        np.savez(OUT / f"one_step_{arm}.npz", **errs[arm])
    a, b = errs["a0q"], errs["b0s"]
    assert np.array_equal(a["episode"], b["episode"]) and np.array_equal(a["t"], b["t"]), "instants must be paired"
    geo = {"n_instants": int(len(a["t"])), "n_episodes": int(len(np.unique(a["episode"])))}
    for kind in ("lat", "angle", "omega_err"):
        geo[kind] = paired_bootstrap(a[kind], b[kind], a["omega"], a["episode"])
    geo["verdict"] = geometry_verdict(geo["lat"]["a_over_b"])
    sb, sc = speed_bin(a["omega"]), sector(a["theta"])
    geo["by_speed"] = {arm: {k: table_by(errs[arm][k], sb, len(OMEGA_EDGES) - 1) for k in ("lat", "angle", "omega_err")}
                       for arm in errs}
    geo["by_sector"] = {arm: {k: table_by(errs[arm][k], sc, N_SECTORS) for k in ("lat", "angle", "omega_err")}
                        for arm in errs}
    rep["velocity_rule"] = velocity_rule({arm: rep[arm]["cost"]["rho"] for arm in ("a0q", "b0s")})
    rep["clamp_rule_returns"] = any(max(rep[arm]["sigma"]["clamped_pos"], rep[arm]["sigma"]["clamped_vel"]) > 0.25
                                    for arm in ("a0q", "b0s"))
    rep["geometry"] = geo
    (OUT / "j0_close.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({k: rep[k] for k in ("velocity_rule", "clamp_rule_returns")}, indent=1))
    print("geometry", geo["verdict"], json.dumps(geo["lat"], indent=1))


if __name__ == "__main__":
    main()
