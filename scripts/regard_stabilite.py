"""Independent review of J1 (2026-11-19): are LeHami's long rollouts unstable, and is that where its wrong
sensitivities come from? Mac only, no probe anywhere: everything is read in the planner's own cost unit.

    caffeinate -i nohup .venv/bin/python scripts/regard_stabilite.py <part> <n_parts> > runs/regard_j1/log_<part>.txt 2>&1 &

For each model (J1: a0q and its twin b0s, 5 seeds; J0: a0q and b0s, seed 0) and each rollout (optimal plan H = 42,
zero and random plans H = 81, from 5 starts; 5 validation episodes under their own torques, 72 frames):

  lyap      finite-time Lyapunov spectrum of the model along its own rollout (metrics.stability.lyapunov_spectrum)
  eig       largest |eigenvalue| of each step Jacobian
  err       cost-unit distance between the predicted state and the encoding of the true state, at every frame
  off       cost-unit distance of the predicted state to the nearest training state (has it left the data?)
  sens      norm of the response of the final state to each block's torque (secant, delta = 0.02 N.m)
  fid       cosine and norm ratio of that response against the truth pushed through the encoder (delta = 1 N.m)
  modes     LeHami only: frozen-step leapfrog modes from the Hessians of K and V on true states

-> runs/regard_j1/<jalon>_<arm>_s<seed>.json. A result already on disk is skipped.

    .venv/bin/python scripts/regard_stabilite.py manifold      # second question, J1 models, a few minutes

    .venv/bin/python scripts/regard_stabilite.py onestep       # third question, J1 models

onestep  : one-step error of the position half on 30 held-out episodes (J1 and J0), by speed, beside "nothing moves"
           -> runs/regard_j1/onestep_<arm>_s<seed>.json
sweep    : how far the latent moves when the pendulum turns by 0.01 to 1.6 rad, for the J0 and J1 encoders
           (.venv/bin/python scripts/regard_stabilite.py sweep) -> runs/regard_j1/sweep.json
porte    : the free gate (three controls) read from the measures on disk -> runs/regard_j1/porte.json
           (.venv/bin/python scripts/regard_stabilite.py porte ; rules: JOURNAL.md, 2026-11-23)
J1-bis (JOURNAL 23/11), jalon "JB", arms V, K, VK x seeds 0-2, measured on the weak pendulum like J1:
    .venv/bin/python scripts/regard_stabilite.py only JB:V:0,JB:K:0     # main measure
    .venv/bin/python scripts/regard_stabilite.py onestep JB             # -> onestep_JB_<arm>_s<seed>.json
    .venv/bin/python scripts/regard_stabilite.py sweep JB               # -> sweep_JB.json
manifold : rank of the latent positions, K against the 1/2 p^2 its own stencil implies, and LeHami rollouts put back
           on the data surface at every frame (local PCA on the nearest training states), along the optimal plans
           -> runs/regard_j1/manifold_<arm>_s<seed>.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from least_action_wm.envs.pendulum import rollout_torch, simulate
from least_action_wm.metrics.sensitivity import companion
from least_action_wm.metrics.stability import (gate, growth_rate, leapfrog_modes, lyapunov_spectrum, nearest,
                                                project, secant_fidelity)
from least_action_wm.models.dynamics import LatentModel
from least_action_wm.planning.cost import expand_blocks
from least_action_wm.run import closed_loop as cl
from least_action_wm.run import eval_j1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "regard_j1"
POINTS = ROOT / "runs" / "vast" / "j1_points"
DATA = ROOT / "data" / "weak_pendulum.h5"
SPLIT = ROOT / "configs" / "split_weak_pendulum_episode_srnn_K80_val.15_seed42.json"
PLANS = ROOT / "runs" / "j1_analyse" / "probes" / "optimal_plans_H42.npz"
# J1-bis: arm -> (training stage, LeHami arm, L_max of the drawing); checkpoints as `vast_fleet.py collect` lays them,
# one folder per stage: runs/vast/j1bis/<stage>/<LeHami arm>_s<seed>/best.ckpt
JB = {"V": ("J1b", "a0q", 1.4), "K": ("J1", "a0qK", 1.0), "VK": ("J1b", "a0qK", 1.4),
      "B": ("J1b", "b0s", 1.4)}  # B: LeWM twin of V and VK on the varied set (24/11)
JB_POINTS = ROOT / "runs" / "vast" / "j1bis"
DATA_V = ROOT / "data" / "weak_pendulum_varie.h5"
SPLIT_V = ROOT / "configs" / "split_weak_pendulum_varie_episode_srnn_K80_val.15_seed42.json"
HOLD, N_STARTS, N_VAL, H_VAL = 3, 5, 5, 72
D_SMALL, D_BIG = 0.02, 1.0


def j0_close():
    import j0_close as mod  # sibling script (scripts/ is the path of a script run from here)
    return mod


def load_jb(arm, seed, with_bank=True):
    """J1-bis model at its own drawing scale; sigma and bank from its own training set (K: J1's, like a0q of J1;
    V and VK: the varied set, each instant at its own L and m, like J0)."""
    stage, lehami_arm, L_max = JB[arm]
    m = LatentModel.from_checkpoint(JB_POINTS / stage / f"{lehami_arm}_s{seed}" / "best.ckpt", "cpu", L_max=L_max)
    if stage == "J1":
        m.fit_sigma(eval_j1.train_features(DATA, SPLIT)(m))
        return m, eval_j1.train_features(DATA, SPLIT, n_ep=150, per_ep=60, seed=1)(m) if with_bank else None
    J = j0_close()
    with h5py.File(DATA_V) as f:
        D = {k: f[k][:] for k in ("ep_offset", "ep_len", "state", "action", "length", "mass")}
    train = np.array(json.loads(SPLIT_V.read_text())["train_episode_indices"])
    m.fit_sigma(J.train_instants(m, D, train)[1])
    return m, J.train_instants(m, D, train, n_ep=150, per_ep=60, seed=1)[1] if with_bank else None


def load(jalon, arm, seed):
    """Model with the evaluation's own sigma, and a bank of normalised training states."""
    if jalon == "JB":
        m, bank = load_jb(arm, seed)
    elif jalon == "J1":
        m = eval_j1.load_model(POINTS, arm, seed, "cpu", eval_j1.train_features(DATA, SPLIT))
        bank = eval_j1.train_features(DATA, SPLIT, n_ep=150, per_ep=60, seed=1)(m)
    else:
        J = j0_close()
        m = LatentModel.from_checkpoint(J.CKPT[arm], "cpu", L_max=J.L_MAX)
        D, train, _ = J.dataset()
        m.fit_sigma(J.train_instants(m, D, train)[1])
        bank = J.train_instants(m, D, train, n_ep=150, per_ep=60, seed=1)[1]
    scale = torch.clamp(m.sigma, min=m.sigma_min)
    return m, scale, bank / scale


def model_states(m, ctx, u_frames, past):
    """Per-step inputs of the predictor along the model's own rollout, and the cost features after each step."""
    with torch.no_grad():
        traj = m.rollout(ctx, u_frames[None].float(), past)[:len(u_frames)]
    if m.kind == "lehami":
        xs = [ctx] + [tuple(t) for t in traj[:-1]]
        feats = torch.cat([torch.cat(t, -1) for t in traj])
        return xs, [[float(u)] for u in u_frames], feats
    seq = torch.cat([ctx, torch.stack(traj, 1)], 1)
    u_all = torch.cat([torch.zeros(m.n_past) if past is None else torch.as_tensor(past, dtype=torch.float32),
                       u_frames.float()])
    xs = [seq[:, t:t + m.h] for t in range(len(u_frames))]
    ws = [u_all[t:t + m.h].tolist() for t in range(len(u_frames))]
    z = seq[0, m.h:]
    return xs, ws, torch.cat([z, z - seq[0, m.h - 1:-1]], -1)


def true_feats(m, thetas_all, now, H):
    """Cost features of the encoded true frames at instants now + 1 .. now + H (lag 0 models only)."""
    lat = m.encode(thetas_all)
    return m.features(m.states_at(lat, np.arange(now + 1, now + H + 1)))


def true_exponents(x_now, u_frames):
    """Finite-time exponents of the true pendulum along the same torques (2 of them, summing to 0)."""
    th, om, Js = float(x_now[0]), float(x_now[1]), []
    for u in u_frames.double():
        f = lambda v: rollout_torch(v[:1], v[1:], u.view(1, 1))[0, -1]  # noqa: E731
        x = torch.tensor([th, om], dtype=torch.float64)
        Js.append(torch.autograd.functional.jacobian(f, x))
        th, om = (float(c) for c in f(x))
    return lyapunov_spectrum(Js).tolist()


def step_jacobians(m, xs, ws):
    out = []
    for x, w in zip(xs, ws):
        J = m.step_jacobian(x, w)
        out.append(J if m.kind == "lehami" else companion(J, m.h, m.d))
    return out


def stability(m, xs, ws):
    Js = step_jacobians(m, xs, ws)
    lam = lyapunov_spectrum(Js)
    eig = [float(torch.linalg.eigvals(J.double()).abs().max()) for J in Js]
    return dict(lam=lam.tolist(), lam_max=float(lam[0]), lam_sum=float(lam.sum()), n_pos=int((lam > 0.01).sum()),
                eig_max=eig)


def final_feats(m, ctx, U, H, past):
    with torch.no_grad():
        traj = m.rollout(ctx, expand_blocks(U, H, HOLD).float(), past)
        return m.features(ctx, traj)


def responses(m, scale, ctx, u, H, past, x_now, free):
    """Per block: norm of the model's response (small secant), and its fidelity to the truth (large secant)."""
    N = len(u)
    eye = torch.eye(N, dtype=u.dtype)
    out = {"age": [H - HOLD * k for k in range(N)]}

    def model_secant(d):
        F = final_feats(m, ctx, torch.cat([u + d * eye, u - d * eye]), H, past) / scale
        return ((F[:N] - F[N:]) / (2 * d)).numpy()
    small = model_secant(D_SMALL)
    out["sens_norm"] = np.linalg.norm(small, axis=1).tolist()
    out["sens_rate"] = growth_rate(out["sens_norm"], out["age"])

    def truth(ub):
        s = simulate(float(x_now[0]), float(x_now[1]), 1.0, 1.0, 0.1, H + 1, np.append(expand_blocks(ub[None], H, HOLD)[0].numpy(), 0.0))
        th = np.concatenate([free[:-1], s[:, 0]])
        return m.features(m.context(list(th)))[0] / scale
    Tp = torch.stack([truth(u + D_BIG * eye[k]) for k in range(N)])
    Tm = torch.stack([truth(u - D_BIG * eye[k]) for k in range(N)])
    d_true = ((Tp - Tm) / (2 * D_BIG)).numpy()
    cos, ratio = secant_fidelity(model_secant(D_BIG), d_true)
    out["true_norm"] = np.linalg.norm(d_true, axis=1).tolist()
    out["true_rate"] = growth_rate(out["true_norm"], out["age"])
    out["fid_cos"], out["fid_ratio"] = cos.tolist(), ratio.tolist()
    return out


def one_rollout(m, scale, bank, free, x_now, u_frames, past, true_thetas, u_blocks=None):
    """free: observed angles up to now (last = now); true_thetas: true angles at now + 1 .. now + H."""
    H, now = len(u_frames), len(free) - 1
    ctx = m.context(list(free))
    xs, ws, F = model_states(m, ctx, u_frames, past)
    Ft = true_feats(m, np.concatenate([free, true_thetas]), now, H)
    r = stability(m, xs, ws)
    e2 = ((F - Ft) / scale) ** 2
    half = e2.shape[1] // 2  # both kinds: first half position (q / z), second half velocity (p / dz)
    r["err"], r["err_pos"], r["err_vel"] = e2.mean(1).tolist(), e2[:, :half].mean(1).tolist(), e2[:, half:].mean(1).tolist()
    r["lam_true"] = true_exponents(x_now, u_frames)
    r["off_model"] = nearest(F / scale, bank).tolist()
    r["off_true"] = nearest(Ft / scale, bank).tolist()
    if u_blocks is not None:
        r["resp"] = responses(m, scale, ctx, u_blocks, H, past, x_now, free)
    return r


def hessian_modes(m, states, embs):
    """Frozen-step leapfrog modes at true (q, p) states, each under its action embedding."""
    flow = m.model.predictor.flow
    s = flow._get_p_scale().detach()
    rows = []
    for (q, p), e in zip(states, embs):
        Kpp = torch.autograd.functional.hessian(lambda v: flow.H_net.K((v / s)[None]).squeeze(), p)
        Vqq = torch.autograd.functional.hessian(lambda v: flow.H_net.V(v[None], e[None]).squeeze(), q)
        r = leapfrog_modes(Kpp.numpy(), Vqq.numpy(), float(flow.dt))
        r["K_neg"] = int((torch.linalg.eigvalsh(Kpp) < 0).sum())
        r["V_neg"] = int((torch.linalg.eigvalsh(Vqq) < 0).sum())
        rows.append(r)
    keys = rows[0].keys()
    return {k: float(np.median([r[k] for r in rows])) for k in keys} | {"n_states": len(rows)}


# ---- second question: is the damage only off the data surface? (LeHami, J1) ----
def manifold(arm, seed):
    """Geometry of the latent (rank, speed), K against the 1/2 p^2 the stencil implies, and rollouts put back on
    the data at every frame: if those follow the truth, only the directions off the data are at fault."""
    f = OUT / f"manifold_{arm}_s{seed}.json"
    if f.exists():
        return
    m, scale, bank = load("J1", arm, seed)
    half = bank.shape[1] // 2
    ev = torch.linalg.eigvalsh(torch.cov(bank[:, :half].T)).clamp_min(0)
    out = {"rank_pos": float(ev.sum() ** 2 / (ev ** 2).sum()), "dim_pos": half}
    if m.kind == "lehami":
        flow = m.model.predictor.flow
        s = flow._get_p_scale().detach()
        raw = (bank * scale)[:2000]
        p = raw[:, half:].clone().requires_grad_(True)
        K = flow.H_net.K(p / s)
        (v,) = torch.autograd.grad(K, p, torch.ones_like(K))  # dq/dt the model uses, against p = dq/dt by the stencil
        out["K_cos"] = float(torch.nn.functional.cosine_similarity(v, p, dim=1).median())
        out["K_ratio"] = float((v.norm(dim=1) / p.norm(dim=1)).median())
        plans = np.load(PLANS)
        out["proj"] = []
        for i, (th0, om0) in enumerate(cl.start_states()[:N_STARTS]):
            free_s = simulate(th0, om0, 1.0, 1.0, 0.1, cl.FREE + 1, np.zeros(cl.FREE + 1))
            free, x_now = free_s[:, 0].astype(np.float64), free_s[-1]
            ub = torch.as_tensor(plans["u"][i], dtype=torch.float32)
            H = HOLD * len(ub)
            uf = expand_blocks(ub[None], H, HOLD)[0]
            tr = simulate(float(x_now[0]), float(x_now[1]), 1.0, 1.0, 0.1, H + 1, np.append(uf.numpy(), 0.0))
            Ft = true_feats(m, np.concatenate([free, tr[1:, 0].astype(np.float64)]), cl.FREE, H)
            x = torch.cat(m.context(list(free)), -1)[0]
            err, kicked = [], []
            with torch.no_grad():
                for t in range(H):
                    y = m.one_step((x[None, :half], x[None, half:]), uf[t].view(1, 1))[0]
                    x = project(y / scale, bank) * scale
                    err.append(float((((x - Ft[t]) / scale) ** 2).mean()))
                    kicked.append(float((((y - x) / scale) ** 2).mean()))  # what one step throws off the data
            out["proj"].append({"err": err, "kicked": kicked})
    f.write_text(json.dumps(out, default=float))
    print("manifold", arm, seed, "done", flush=True)


# ---- third question: how good is one step, against "nothing moves"? (J1, validation episodes) ----
SPEED_BINS = ((0, 1), (1, 3), (3, 5), (5, 8))


def onestep(arm, seed, jalon="J1", n_ep=30):
    """One-step error of the position half (q / z) in the cost unit, by speed, beside two models that know nothing:
    `keep` (the next latent is the present one) and, for LeHami, `drift` (q + p, its own momentum as a velocity).
    J1 and JB: validation episodes of the weak pendulum. J0: test episodes of LeHami's set, each at its own L and m."""
    f = OUT / (f"onestep_{arm}_s{seed}.json" if jalon == "J1" else f"onestep_{jalon}_{arm}_s{seed}.json")
    if f.exists():
        return
    if jalon in ("J1", "JB"):
        m = (load_jb(arm, seed, with_bank=False)[0] if jalon == "JB"
             else eval_j1.load_model(POINTS, arm, seed, "cpu", eval_j1.train_features(DATA, SPLIT)))
        with h5py.File(DATA) as h:
            off, ln, st, act = h["ep_offset"][:], h["ep_len"][:], h["state"][:], h["action"][:]
        val = np.array(json.loads(SPLIT.read_text())["val_episode_indices"])[:n_ep]
        episodes = [(st[off[e]:off[e] + ln[e]].astype(np.float64), act[off[e]:off[e] + ln[e]].reshape(-1), 1.0, 1.0)
                    for e in val]
    else:
        J = j0_close()
        m = LatentModel.from_checkpoint(J.CKPT[arm], "cpu", L_max=J.L_MAX)
        D, train, test = J.dataset()
        m.fit_sigma(J.train_instants(m, D, train)[1])
        episodes = [J.episode(D, e) for e in test[:n_ep]]
    d = m.d  # position half of the cost features: q (LeHami), z (LeWM)
    sq = torch.clamp(m.sigma, min=m.sigma_min)[:d]
    W, E = [], {"model": [], "keep": [], "drift": []}
    for s, a, L, mass in episodes:
        a = torch.as_tensor(np.asarray(a), dtype=torch.float32)
        lat = m.encode(s[:, 0], L, mass)
        idx = np.arange(3, len(lat) - 1)
        x = m.states_at(lat, idx)
        with torch.no_grad():
            if m.kind == "lehami":
                y = m.one_step(x, a[idx].view(-1, 1))[:, :d]
                now, drift = x[0], x[0] + x[1]
            else:
                slots = torch.stack([a[idx - m.h + 1 + k] for k in range(m.h)], 1)
                y, now, drift = m.one_step(x, slots), x[:, -1], None
        nxt = lat[idx + 1]
        err = lambda v: (((v - nxt) / sq) ** 2).mean(1).numpy()  # noqa: E731
        E["model"].append(err(y))
        E["keep"].append(err(now))
        if drift is not None:
            E["drift"].append(err(drift))
        W.append(np.abs(s[idx + m.window - 1 - m.lag, 1]))
    W = np.concatenate(W)
    E = {k: np.concatenate(v) for k, v in E.items() if v}
    out = {"n": int(len(W)), "all": {k: float(np.median(v)) for k, v in E.items()}, "by_speed": []}
    for lo, hi in SPEED_BINS:
        sel = (W >= lo) & (W < hi)
        out["by_speed"].append({"lo": lo, "hi": hi, "n": int(sel.sum())} | {k: float(np.median(v[sel])) for k, v in E.items()})
    f.write_text(json.dumps(out))
    print("onestep", jalon, arm, seed, json.dumps(out["all"]), flush=True)


# ---- fourth question: how far does the latent move when the pendulum turns a little? (J0 and J1 encoders) ----
def sweep(jalon=""):
    """Turn the pendulum by steps of 0.01 rad over a full turn and encode every image: mean squared distance
    between the latents of two angles `lag` apart, per coordinate, in units of each coordinate's variance over the
    turn (0 = same latent, 2 = unrelated). Rank = participation ratio of the latent's covariance over the turn."""
    f = OUT / ("sweep_JB.json" if jalon == "JB" else "sweep.json")
    if f.exists():
        return
    J = j0_close()
    th = np.arange(-np.pi, np.pi, 0.01)
    lags = [1, 2, 5, 10, 20, 30, 40, 60, 80, 120, 160]
    out = {"lags_rad": [0.01 * k for k in lags], "models": {}}
    jobs = [("J0", arm, 0) for arm in ("a0q", "b0s")] + [("J1", arm, s) for arm in ("a0q", "b0s") for s in range(5)]
    if jalon == "JB":
        jobs = [("JB", arm, s) for arm in JB for s in range(3)]
    for jalon, arm, seed in jobs:
        if jalon == "JB":
            stage, lehami_arm, L_max = JB[arm]
            m = LatentModel.from_checkpoint(JB_POINTS / stage / f"{lehami_arm}_s{seed}" / "best.ckpt", "cpu", L_max=L_max)
        else:
            m = (LatentModel.from_checkpoint(J.CKPT[arm], "cpu", L_max=J.L_MAX) if jalon == "J0"
                 else LatentModel.from_checkpoint(POINTS / f"{arm}_s{seed}" / "best.ckpt", "cpu"))
        z = m.encode(th)  # single-image encoders (window 1): one latent per angle
        z = (z - z.mean(0)) / z.std(0)
        ev = torch.linalg.eigvalsh(torch.cov(z.T)).clamp_min(0)
        dist = [float(((z - z.roll(-k, 0)) ** 2).mean()) for k in lags]
        out["models"][f"{jalon}_{arm}_s{seed}"] = {"dist": dist, "rank": float(ev.sum() ** 2 / (ev ** 2).sum()),
                                                   "dim": int(z.shape[1])}
        print("sweep", jalon, arm, seed, [round(d, 2) for d in dist], flush=True)
    f.write_text(json.dumps(out))


# ---- the free gate, read from the measures already on disk (rules: JOURNAL.md, 2026-11-23) ----
def porte():
    """One line per model that has both its main measure and its one-step measure -> runs/regard_j1/porte.json."""
    out = {}
    for f in sorted(OUT.glob("J?_*_s*.json")):
        jalon, arm, seed = f.stem.split("_")
        g = OUT / (f"onestep_{arm}_{seed}.json" if jalon == "J1" else f"onestep_{jalon}_{arm}_{seed}.json")
        R = json.loads(f.read_text())["rollouts"]
        med = lambda fam, fn: float(np.median([fn(R[k]) for k in R if k.startswith(fam)]))  # noqa: E731
        ratio = None
        if g.exists():
            b = json.loads(g.read_text())["by_speed"][-1]  # 5 to 8 rad/s
            ratio = b["model"] / b["keep"]
        nums = dict(one_step_ratio=ratio, lam_zero=med("zero81", lambda r: r["lam_max"]),
                    lam_true_zero=med("zero81", lambda r: r["lam_true"][0]),
                    lam_opt=med("opt42", lambda r: r["lam_max"]), lam_true_opt=med("opt42", lambda r: r["lam_true"][0]),
                    oldest_ratio=med("zero81", lambda r: r["resp"]["sens_norm"][0])
                    / med("zero81", lambda r: r["resp"]["true_norm"][0]))
        out[f.stem] = nums | gate(**nums)
        v = out[f.stem]
        print(f"{f.stem:<12} un pas {v['one_step_ratio'] if ratio is None else round(ratio, 2)!s:>5} {'ok' if v['one_step'] else 'NON':<4}"
              f"étirement nul {v['lam_zero']:+.3f} optimal {v['lam_opt']:+.3f} {'ok' if v['stretch'] else 'NON':<4}"
              f"réponse {v['oldest_ratio']:8.2f} {'ok' if v['response'] else 'NON':<4}-> {'PASSE' if v['passes'] else 'ARRÊTÉ'}")
    (OUT / "porte.json").write_text(json.dumps(out, indent=1))


def run_model(jalon, arm, seed):
    f = OUT / f"{jalon}_{arm}_s{seed}.json"
    if f.exists():
        return
    t0 = time.time()
    torch.manual_seed(0)
    m, scale, bank = load(jalon, arm, seed)
    plans = np.load(PLANS)
    out = {"kind": m.kind, "rollouts": {}}
    past0 = None if m.n_past == 0 else [0.0] * m.n_past
    N81 = 81 // HOLD
    rand = (torch.rand(N81, generator=torch.Generator().manual_seed(0)) * 2 - 1) * cl.U_MAX
    hess_states, hess_embs = [], []
    # LeWM: a step Jacobian costs 10 x LeHami's (192 x 192 through a transformer), so fewer rollouts for the twin
    n_starts, n_val = (N_STARTS, N_VAL) if m.kind == "lehami" else (2, 2)
    out["n_starts"], out["n_val"] = n_starts, n_val
    for i, (th0, om0) in enumerate(cl.start_states()[:n_starts]):
        free_s = simulate(th0, om0, 1.0, 1.0, 0.1, cl.FREE + 1, np.zeros(cl.FREE + 1))
        free, x_now = free_s[:, 0].astype(np.float64), free_s[-1]
        for name, ub in (("opt42", torch.as_tensor(plans["u"][i], dtype=torch.float32)),
                         ("zero81", torch.zeros(N81)), ("rand81", rand))[:3 if m.kind == "lehami" else 2]:
            H = HOLD * len(ub)
            uf = expand_blocks(ub[None], H, HOLD)[0]
            s = simulate(float(x_now[0]), float(x_now[1]), 1.0, 1.0, 0.1, H + 1, np.append(uf.numpy(), 0.0))
            out["rollouts"][f"{name}_start{i}"] = one_rollout(m, scale, bank, free, x_now, uf, past0,
                                                              s[1:, 0].astype(np.float64), ub)
            if m.kind == "lehami" and name == "opt42":
                lat = m.encode(np.concatenate([free, s[1:, 0]]))
                idx = np.arange(cl.FREE, cl.FREE + H, 6)
                q, p = m.states_at(lat, idx)
                e = m.model.action_encoder(uf[idx - cl.FREE].view(-1, 1, 1)).reshape(len(idx), -1).detach()
                hess_states += list(zip(q, p))
                hess_embs += list(e)
        print(jalon, arm, seed, "start", i, round(time.time() - t0), "s", flush=True)
    if jalon in ("J1", "JB"):  # validation episodes under their own torques: the training distribution, past its 8 steps
        with h5py.File(DATA) as h:
            off, ln, st, act = h["ep_offset"][:], h["ep_len"][:], h["state"][:], h["action"][:]
        val = np.array(json.loads(SPLIT.read_text())["val_episode_indices"])[:n_val]
        for e in val:
            s = st[off[e]:off[e] + ln[e]].astype(np.float64)
            a = torch.as_tensor(act[off[e]:off[e] + ln[e]].reshape(-1), dtype=torch.float32)
            now = cl.FREE
            past = None if m.n_past == 0 else a[now - m.n_past:now].tolist()
            out["rollouts"][f"val_ep{int(e)}"] = one_rollout(m, scale, bank, s[:now + 1, 0], s[now],
                                                             a[now:now + H_VAL], past, s[now + 1:now + 1 + H_VAL, 0])
    if m.kind == "lehami":
        out["modes"] = hessian_modes(m, hess_states, hess_embs)
    out["seconds"] = round(time.time() - t0, 1)
    f.write_text(json.dumps(out, default=float))
    print(jalon, arm, seed, "done", out["seconds"], "s", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if sys.argv[1] == "porte":
        return porte()
    if sys.argv[1] == "sweep":
        return sweep(sys.argv[2] if len(sys.argv) > 2 else "")
    if sys.argv[1] == "onestep" and sys.argv[2:] == ["JB"]:
        for seed in range(3):
            for arm, (stage, lehami_arm, _) in JB.items():  # an arm not yet trained is left for a later call
                if (JB_POINTS / stage / f"{lehami_arm}_s{seed}" / "best.ckpt").exists():
                    onestep(arm, seed, "JB")
        return
    if sys.argv[1] == "onestep":
        for arm in ("a0q", "b0s"):
            onestep(arm, 0, "J0")
        for seed in range(5):
            for arm in ("a0q", "b0s"):
                onestep(arm, seed)
        return
    if sys.argv[1] == "manifold":
        for seed in range(5):
            for arm in ("a0q", "b0s"):
                manifold(arm, seed)
        return
    if sys.argv[1] == "only":  # e.g. only J0:a0q:0,J1:b0s:3
        for spec in sys.argv[2].split(","):
            jalon, arm, seed = spec.split(":")
            run_model(jalon, arm, int(seed))
        return
    part, n_parts = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    models = [("J1", arm, s) for s in range(5) for arm in ("a0q", "b0s")] + [("J0", "a0q", 0), ("J0", "b0s", 0)]
    for jalon, arm, seed in models[part::n_parts]:
        run_model(jalon, arm, seed)
    print("part", part, "of", n_parts, "done", flush=True)


if __name__ == "__main__":
    main()
