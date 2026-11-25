"""Where does LeHami's failure come from? Step 1: does the score see the truth, without the predictor?

Rules written first: reports/diagnostic_cause/regles.md.

    .venv/bin/python scripts/diagnostic_cause.py step1 V:0,VK:0,K:0,B:0,a0qJ1:0,b0sJ1:0,b3f:0
    .venv/bin/python scripts/diagnostic_cause.py step1 B:0:goal_down,B:0:goal_moved      # mutants

R_true: the same 20 starts and plans as R (diagnostic test 2), played in the TRUE physics; the model's goal cost is read
on the true rendered frames at the end (encoder + score only, no predictor, no true angle in the score).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from diagnostic_echec import HOLD, OPT_PLANS, Probe, candidates, oracle_cost, spearman, tau
from least_action_wm.envs.pendulum import rollout_torch, simulate
from least_action_wm.planning.cost import expand_blocks
from least_action_wm.run import closed_loop as cl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "diagnostic_cause"
DT = 0.1


def make_probe(name, seed, mutant=None):
    p = Probe(name, seed, None if mutant == "goal_down" else mutant)
    if mutant == "goal_down":  # goal clip drawn hanging down at rest (theta = 0): the angle convention flipped
        p.world.goal = p.m.features(p.m.context([0.0] * p.m.n_frames))
    return p


def end_windows(p, free, M, H):
    """True frames at the end of each plan (rows of M, blocks), as the predictor's last window sees them:
    free run, then the plan's H frames, then `lag` frames without torque; the last n_frames angles."""
    x0 = torch.as_tensor(free[-1], dtype=torch.float64)
    u = expand_blocks(torch.as_tensor(M), H, HOLD).to(torch.float64)
    if p.lag:
        u = torch.cat([u, torch.zeros(len(M), p.lag, dtype=torch.float64)], 1)
    tr = rollout_torch(x0[0].expand(len(M)), x0[1].expand(len(M)), u).numpy()  # (B, H + lag + 1, 2)
    seq = np.concatenate([np.repeat(free[None, :, 0], len(M), 0), tr[:, 1:, 0]], 1)
    return seq[:, -p.nf:], tr[:, H]  # windows, true state at the plan's end (for the oracle)


def step1(name, seed, mutant=None, H=42):
    p = make_probe(name, seed, mutant)
    tag = f"{name}_s{seed}" + (f"_{mutant}" if mutant else "")
    t_goal, _ = tau(p)
    U_star = np.load(OPT_PLANS)["u"].astype(np.float64)
    f = p.ev / f"gd_b1_H{H}_lam0.1.npz"
    gd = np.load(f)["plans"][0][:, :H // HOLD] if f.exists() else None
    rng = np.random.default_rng(0)  # same candidates as diagnostic test 2
    per = []
    for e, (th0, om0) in enumerate(cl.start_states()):
        free = simulate(th0, om0, 1.0, 1.0, DT, cl.FREE + 1, np.zeros(cl.FREE + 1))
        c = candidates(U_star[e], None if gd is None else gd[e], rng)
        names, M = list(c), np.stack(list(c.values()))
        win, s_end = end_windows(p, free, M, H)
        jt = p.j_true(win)
        jo = oracle_cost(s_end)
        i = {n: names.index(n) for n in names}
        per.append(dict(e=e, r_true=float(jt[i["u*"]] / max(jt[i["0.0u*"]], 1e-12)), rho_true=spearman(jt, jo),
                        at_goal=bool(jt[i["u*"]] < t_goal),
                        j_true={n: float(jt[i[n]]) for n in names if not n.startswith("rand")},
                        j_oracle={n: float(jo[i[n]]) for n in names if not n.startswith("rand")}))
    r_true = float(np.median([q["r_true"] for q in per]))
    prev = ROOT / "runs/diagnostic_echec" / f"{tag}.json"  # R (predicted) read from diagnostic test 2, not recomputed
    R = None
    if prev.exists() and not mutant:
        R = json.loads(prev.read_text()).get("t2", {}).get("recog_ratio")
        if R is None:  # seed 0 ran before recog_ratio was stored: the same median from its raw test-2 rows
            raw = json.loads(prev.with_name(f"{tag}_raw.json").read_text())["t2"]
            R = float(np.median([q["j_pred"]["u*"] / max(q["j_pred"]["0.0u*"], 1e-9) for q in raw]))
    out = dict(model=tag, tau=t_goal, R_true=r_true, f_goal=float(np.mean([q["at_goal"] for q in per])),
               rho_true=float(np.median([q["rho_true"] for q in per])),
               R_oracle=float(np.median([q["j_oracle"]["u*"] / max(q["j_oracle"]["0.0u*"], 1e-12) for q in per])),
               R=R, P=None if R is None else R / max(r_true, 1e-12))
    out["score"] = "voit" if r_true <= 0.2 else "aveugle" if r_true >= 0.5 else "flou"
    if R is not None:
        out["cause_predicteur"] = bool((out["score"] == "voit" and R >= 0.5) or out["P"] >= 3)
        out["cause_score"] = out["score"] != "voit"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"step1_{tag}.json").write_text(json.dumps(dict(summary=out, per=per), indent=1))
    print(json.dumps(out), flush=True)
    return out


# ---------------------------------------------------------------- step 2: where does the imagined rollout leave the truth?
def _rows(ctx, idx):
    return tuple(c[idx] for c in ctx) if isinstance(ctx, tuple) else ctx[idx]


def _ctx_last(ctx):
    return ctx if isinstance(ctx, tuple) else ctx[:, -1]


@torch.no_grad()
def _predict(p, ctx, past, u_frames, steps, frozen=False):
    """Features after each number of rollout steps in `steps`, from contexts ctx (B rows) under per-frame torques."""
    u = torch.as_tensor(u_frames, dtype=torch.float32)
    if frozen:  # the predictor returns its input
        last = _ctx_last(ctx)
        return [p.m.features(ctx, [last] * s) for s in steps]
    traj = p.world.rollout(ctx, u, past)
    return [p.m.features(ctx, traj[:s]) for s in steps]


def step2(name, seed, mutant=None, H=42):
    p = make_probe(name, seed, None if mutant == "frozen" else mutant)
    frozen = mutant == "frozen"
    tag = f"{name}_s{seed}" + (f"_{mutant}" if mutant else "")
    lag, nf, npast = p.lag, p.nf, p.m.n_past
    U_star = np.load(OPT_PLANS)["u"].astype(np.float64)
    j_down = float(p.j_true([np.zeros(nf)])[0])
    dist = lambda a, b: (((a - b) / torch.clamp(torch.as_tensor(p.m.sigma, dtype=a.dtype), min=p.m.sigma_min)) ** 2
                         ).flatten(1).mean(1).numpy() / j_down
    res = {}
    for plan in ("u*", "zero"):
        n_free, n_one, th_k = [], [], []
        for e, (th0, om0) in enumerate(cl.start_states()):
            free = simulate(th0, om0, 1.0, 1.0, DT, cl.FREE + 1, np.zeros(cl.FREE + 1))
            blocks = U_star[e] if plan == "u*" else np.zeros_like(U_star[e])
            u = np.concatenate([expand_blocks(torch.as_tensor(blocks[None]), H, HOLD)[0].numpy(), np.zeros(2 * lag + 1)])
            x0 = torch.as_tensor(free[-1], dtype=torch.float64)
            tr = rollout_torch(x0[0:1], x0[1:2], torch.as_tensor(u[None, :H + lag], dtype=torch.float64))[0, 1:, 0].numpy()
            seq = np.concatenate([free[:, 0], tr])  # instant 0 = index FREE
            o = cl.FREE + lag  # index of the frame ending the window of instant 0
            wins = [seq[o + k - nf + 1:o + k + 1] for k in range(H + 1)]
            ctx = p.world.contexts(wins)  # context k: latest latent at instant k
            f_true = p.m.features(ctx)
            # free rollout from instant 0
            ut = np.concatenate([np.zeros(npast), u])  # torques with the zero past before instant 0
            # context 0 holds the latent of instant 0 (frames up to instant lag): the torques of instants < lag are its
            # past, the rollout starts at u[lag], and k steps reach the latent of instant k (fixed 25/11: was k + lag)
            past0 = ut[None, lag:lag + npast] if npast else None
            fs = _predict(p, _rows(ctx, slice(0, 1)), past0, u[None, lag:H + 2 * lag], list(range(1, H + 1)), frozen)
            n_free.append(np.array([dist(fs[k - 1], f_true[k:k + 1])[0] for k in range(1, H + 1)]))
            if plan == "u*":  # one step from the true context at instant k - 1
                idx = slice(0, H)
                pasts = np.stack([ut[k - 1 + lag:k - 1 + lag + npast] for k in range(1, H + 1)]) if npast else None
                uf = np.stack([u[k - 1 + lag:k + 2 * lag] for k in range(1, H + 1)])
                f1 = _predict(p, _rows(ctx, idx), pasts, uf, [1], frozen)[0]
                n_one.append(dist(f1, f_true[1:H + 1]))
                th_k.append(seq[cl.FREE + 1:cl.FREE + H + 1])  # true angle at instant k = 1..H
        n_free = np.stack(n_free)
        t_div = [next((k + 1 for k in range(H) if r[k] >= 0.5), H + 1) for r in n_free]
        res[plan] = dict(n_free_median=np.median(n_free, 0).tolist(), n_free_42=float(np.median(n_free[:, -1])),
                         t_div=float(np.median(t_div)))
        if n_one:
            n_one = np.stack(n_one)
            res[plan].update(n_one_median=float(np.median(n_one)), n_one_k=np.median(n_one, 0).tolist(),
                             n_one_rows=n_one.tolist(), theta_rows=np.stack(th_k).tolist())
    out = dict(model=tag, j_down=j_down, n_one=res["u*"]["n_one_median"], n_free_42_ustar=res["u*"]["n_free_42"],
               n_free_42_zero=res["zero"]["n_free_42"], t_div=res["u*"]["t_div"],
               dep_action=res["u*"]["n_free_42"] / max(res["zero"]["n_free_42"], 1e-12))
    out["lecture"] = [x for x, ok in (("erreur d'un pas", out["n_one"] >= 0.1),
                                      ("dérive accumulée", out["n_one"] < 0.1 and out["n_free_42_ustar"] >= 0.5),
                                      ("liée à l'action", out["dep_action"] >= 3)) if ok]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"step2_{tag}.json").write_text(json.dumps(dict(summary=out, curves=res), indent=1))
    print(json.dumps(out), flush=True)
    return out


# ---------------------------------------------------------------- step 3: is a blind score repairable without retraining?
@torch.no_grad()
def step3(name, seed, mutant=None, H=42):
    from diagnostic_echec import window_at
    p = make_probe(name, seed, mutant)
    tag = f"{name}_s{seed}" + (f"_{mutant}" if mutant else "")
    U_star = np.load(OPT_PLANS)["u"].astype(np.float64)
    rng = np.random.default_rng(0)  # the goal box of tau
    st = np.stack([np.pi + rng.uniform(-0.1, 0.1, 200), rng.uniform(-0.5, 0.5, 200)], 1)
    box = p.m.features(p.world.contexts([window_at(a, b, p.nf, p.lag) for a, b in st]))
    f_true, f_pred = {"u*": [], "0": []}, {"u*": [], "0": []}
    for e, (th0, om0) in enumerate(cl.start_states()):
        free = simulate(th0, om0, 1.0, 1.0, DT, cl.FREE + 1, np.zeros(cl.FREE + 1))
        M = np.stack([U_star[e], np.zeros_like(U_star[e])])
        win, _ = end_windows(p, free, M, H)
        ft = p.m.features(p.world.contexts(list(win)))
        ctx = p.world.contexts([free[-p.nf:, 0]] * 2)
        past = np.zeros((2, p.m.n_past)) if p.m.n_past else None
        u = expand_blocks(torch.as_tensor(M), H, HOLD)
        fp = p.m.features(ctx, p.world.rollout(ctx, u, past))
        for i, k in enumerate(("u*", "0")):
            f_true[k].append(ft[i])
            f_pred[k].append(fp[i])
    f_true = {k: torch.stack(v) for k, v in f_true.items()}
    f_pred = {k: torch.stack(v) for k, v in f_pred.items()}
    D, g, sig, smin = box.shape[1], p.world.goal, torch.as_tensor(p.m.sigma, dtype=torch.float32), p.m.sigma_min
    sig_box = box.std(0)
    half = torch.zeros(D, dtype=torch.bool)
    half[: D // 2] = True
    scores = {  # (goal, sigma, sigma floor, mask of the features used)
        "actuel": (g, sig, smin, torch.ones(D, dtype=torch.bool)),
        "q seul": (g, sig, smin, half),
        "p seul": (g, sig, smin, ~half),
        "sigma du but": (g, sig_box, 0.1 * float(sig_box.median()), torch.ones(D, dtype=torch.bool)),
        "but moyen": (box.mean(0, keepdim=True), sig, smin, torch.ones(D, dtype=torch.bool)),
    }
    out = dict(model=tag, scores={})
    for sname, (gg, ss, fl, mk) in scores.items():
        def J(f):
            sc = torch.clamp(ss, min=fl)
            return ((((f - gg) / sc) ** 2)[:, mk]).mean(1)
        r_true = float(np.median((J(f_true["u*"]) / J(f_true["0"]).clamp(min=1e-12)).numpy()))  # np: mean of the 2 middle
        r_pred = float(np.median((J(f_pred["u*"]) / J(f_pred["0"]).clamp(min=1e-12)).numpy()))
        out["scores"][sname] = dict(R_true=r_true, R=r_pred)
    alt = [v for k, v in out["scores"].items() if k != "actuel"]
    out["lecture"] = ("cause score" if any(v["R_true"] <= 0.2 and v["R"] <= 0.5 for v in alt) else
                      "cause encodeur ou données" if all(v["R_true"] >= 0.5 for v in out["scores"].values()) else "mixte")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"step3_{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return out


# ---------------------------------------------------------------- step 4: is the error where the data is thin?
def zone(theta):
    a = np.abs((np.asarray(theta) + np.pi) % (2 * np.pi) - np.pi)  # |theta| wrapped into [0, pi]
    return np.where(a < np.pi / 2, 0, np.where(a < np.pi - 0.5, 1, 2))  # bas, montee, sommet


def coverage(data):
    import h5py
    from diagnostic_echec import W
    h5, split = W[data]
    f, sp = h5py.File(h5, "r"), json.loads(Path(split).read_text())
    off, ln, st = f["ep_offset"][:], f["ep_len"][:], f["state"][:, 0]
    th = np.concatenate([st[off[i]:off[i] + ln[i]] for i in sp["train_episode_indices"]])
    z = zone(th)
    return [float(np.mean(z == i)) for i in range(3)]


def step4(name, seed, mutant=None):
    from diagnostic_echec import MODELS
    tag = f"{name}_s{seed}" + (f"_{mutant}" if mutant else "")
    c = json.loads((OUT / f"step2_{tag}.json").read_text())["curves"]["u*"]
    n, z = np.array(c["n_one_rows"]).ravel(), zone(np.array(c["theta_rows"]).ravel())
    med = [float(np.median(n[z == i])) if (z == i).any() else None for i in range(3)]
    cov = coverage(MODELS[name][2])
    ratio = med[2] / max(med[1], 1e-12)
    out = dict(model=tag, n_one_zone=med, n_rows_zone=[int((z == i).sum()) for i in range(3)], coverage=cov,
               ratio_top=ratio)
    out["lecture"] = ("données" if ratio >= 3 and cov[2] <= 0.01 else "pas les données" if ratio < 1.5 else "mixte")
    (OUT / f"step4_{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return out

# ---------------------------------------------------------------- step 6a: does the one-period error persist? (rules: Étape 6)
def _mutate_predict(p, mutant):
    """LeWM predictor mutants (step 6a controls): `biais` adds a fixed vector, `bruit` fresh Gaussian noise, to every
    predictor output; size 0.5 x std of z per dimension. The encoder is untouched."""
    d = p.m.d
    amp = 0.5 * torch.as_tensor(p.m.sigma[:d], dtype=torch.float32)
    inner = p.m.model.predict
    if mutant == "biais":
        b = amp * torch.as_tensor(np.random.default_rng(0).choice([-1.0, 1.0], d), dtype=torch.float32)
        p.m.model.predict = lambda z, a: inner(z, a) + b
    else:
        g = torch.Generator().manual_seed(0)
        p.m.model.predict = lambda z, a: (lambda o: o + amp * torch.randn(o.shape, generator=g, dtype=o.dtype))(inner(z, a))


def step6(name, seed, mutant=None, H=42, P=6):
    p = make_probe(name, seed)
    if mutant in ("biais", "bruit"):
        _mutate_predict(p, mutant)
    b_out = None
    if mutant == "biais_sortie":  # a fixed offset on the predicted features (an output error that stays), 0.5 sigma
        D = len(p.m.sigma)
        b_out = 0.5 * torch.as_tensor(p.m.sigma, dtype=torch.float32) * torch.as_tensor(
            np.random.default_rng(0).choice([-1.0, 1.0], D), dtype=torch.float32)
    tag = f"{name}_s{seed}" + (f"_{mutant}" if mutant else "")
    lag, nf, npast = p.lag, p.nf, p.m.n_past
    U_star = np.load(OPT_PLANS)["u"].astype(np.float64)
    sig = lambda a: torch.clamp(torch.as_tensor(p.m.sigma, dtype=a.dtype), min=p.m.sigma_min)
    ks = list(range(P, H - P + 1, P))  # 6, 12, ..., 36
    num, den, per, sq, first = [], [], [], [], []
    for e, (th0, om0) in enumerate(cl.start_states()):
        free = simulate(th0, om0, 1.0, 1.0, DT, cl.FREE + 1, np.zeros(cl.FREE + 1))
        u = np.concatenate([expand_blocks(torch.as_tensor(U_star[e][None]), H, HOLD)[0].numpy(), np.zeros(2 * lag + 1)])
        x0 = torch.as_tensor(free[-1], dtype=torch.float64)
        tr = rollout_torch(x0[0:1], x0[1:2], torch.as_tensor(u[None, :H + lag], dtype=torch.float64))[0, 1:, 0].numpy()
        seq = np.concatenate([free[:, 0], tr])
        o = cl.FREE + lag
        ctx = p.world.contexts([seq[o + k - nf + 1:o + k + 1] for k in range(H + 1)])
        f_true = p.m.features(ctx)
        ut = np.concatenate([np.zeros(npast), u])
        r = {}
        for k in ks:  # P steps from the true context at instant k - P, as step 2's n_one block (shifted)
            j = k - P
            pasts = ut[None, j + lag:j + lag + npast] if npast else None
            uf = u[None, j + lag:j + P + 2 * lag]
            fp = _predict(p, _rows(ctx, slice(j, j + 1)), pasts, uf, [P])[0]
            if b_out is not None:
                fp = fp + b_out
            r[k] = ((f_true[k:k + 1] - fp) / sig(fp))[0]
        dif = sum(float(((r[k + P] - r[k]) ** 2).sum()) for k in ks[:-1])
        nrm = sum(float((r[k + P] ** 2).sum()) for k in ks[:-1])
        num.append(dif), den.append(nrm)
        per.append(dif / max(nrm, 1e-30))
        sq.append(float(np.mean([(r[k] ** 2).mean() for k in ks])))  # mean over coordinates, same units as `dist`
        first.append(float((r[P] ** 2).mean()))
    rho = float(sum(num) / sum(den))
    j_down = float(p.j_true([np.zeros(nf)])[0])  # only to compare with step 2's n_free (which divides by it)
    out = dict(model=tag, rho_res=rho, mean_r2=float(np.mean(sq)), mean_r2_k6=float(np.mean(first)),
               median_r2_k6=float(np.median(first)), median_r2_k6_over_jdown=float(np.median(first)) / j_down, reading="persistant" if rho <= 0.5 else
               "non persistant" if rho >= 1 else "entre les deux")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"step6_{tag}.json").write_text(json.dumps(dict(summary=out, rho_per_start=per, mean_r2_per_start=sq,
                                                          r2_k6_per_start=first), indent=1))
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "step1":
        for item in sys.argv[2].split(","):
            n, s, *m = item.split(":")
            step1(n, int(s), m[0] if m else None)
    if sys.argv[1] == "step3":
        for item in sys.argv[2].split(","):
            n, s, *m = item.split(":")
            step3(n, int(s), m[0] if m else None)
    if sys.argv[1] == "step4":
        for item in sys.argv[2].split(","):
            n, s, *m = item.split(":")
            step4(n, int(s), m[0] if m else None)
    if sys.argv[1] == "step2":
        for item in sys.argv[2].split(","):
            n, s, *m = item.split(":")
            step2(n, int(s), m[0] if m else None)
    if sys.argv[1] == "step6":
        for item in sys.argv[2].split(","):
            n, s, *m = item.split(":")
            step6(n, int(s), m[0] if m else None)
