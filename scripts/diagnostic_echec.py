"""Why does LeHami still fail in closed loop? Four free tests on the Mac (rules first: reports/diagnostic_echec/regles.md).

    .venv/bin/python scripts/diagnostic_echec.py all V:0,VK:0,B:0,b3f:0,b0sJ1:0,a0qJ1:0   # -> runs/diagnostic_echec/
    .venv/bin/python scripts/diagnostic_echec.py mutants                               # two-sided proof of each test

Every cost is the evaluation's own (eval_j1.ModelWorld, goal_cost, sigma fitted on the model's training set),
the effort term left out. "Seen by the encoder" (J_true): a true state drawn through its own past frames.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from least_action_wm.envs.pendulum import SUBSTEP, _rk4_step, rollout_torch, simulate
from least_action_wm.planning.cost import expand_blocks, goal_cost
from least_action_wm.run import closed_loop as cl
from least_action_wm.run import eval_j1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "diagnostic_echec"
W = dict(weak=(ROOT / "data/weak_pendulum.h5", ROOT / "configs/split_weak_pendulum_episode_srnn_K80_val.15_seed42.json"),
         varie=(ROOT / "data/weak_pendulum_varie.h5",
                ROOT / "configs/split_weak_pendulum_varie_episode_srnn_K80_val.15_seed42.json"))
# name -> (checkpoint folder, LeHami arm, data, L_max, evaluation folder)
MODELS = {
    "V": ("runs/vast/j1bis/J1b", "a0q", "varie", 1.4, "runs/j1bis_eval/J1b/eval_j1"),
    "VK": ("runs/vast/j1bis/J1b", "a0qK", "varie", 1.4, "runs/j1bis_eval/J1b/eval_j1"),
    "B": ("runs/vast/j1bis/J1b", "b0s", "varie", 1.4, "runs/j1bis_eval/J1b/eval_j1"),
    "K": ("runs/vast/j1bis/J1", "a0qK", "weak", 1.0, "runs/j1bis_eval/J1/eval_j1"),
    "KD": ("runs/vast/kd", "a0qK", "weak", 1.0, "runs/kd_eval/J1/eval_j1"),  # boucle de données, étape 9
    "KL": ("runs/vast/kl", "a0qKL", "weak", 1.0, "runs/kl_eval/J1/eval_j1"),  # essai déroulés longs, 26/11
    "b3f": ("runs/vast/j1_points", "b3f", "weak", 1.0, "runs/j1_eval/eval_j1"),
    "b0sJ1": ("runs/vast/j1_points", "b0s", "weak", 1.0, "runs/j1_eval/eval_j1"),
    "a0qJ1": ("runs/vast/j1_points", "a0q", "weak", 1.0, "runs/j1_eval/eval_j1"),
}
DT, HOLD = 0.1, 3
OPT_PLANS = ROOT / "runs/j1_analyse/probes/optimal_plans_H42.npz"


# ---------------------------------------------------------------- models and the common unit
class Probe:
    """A model behind the evaluation's world, with the costs the four tests read."""

    def __init__(self, name, seed, mutant=None):
        ck, arm, data, L_max, ev = MODELS[name]
        self.name, self.seed, self.ev = name, seed, ROOT / ev / f"{arm}_s{seed}"
        self.m = eval_j1.load_model(ROOT / ck, arm, seed, "cpu", eval_j1.train_features(*W[data]), L_max=L_max)
        self.mutant = mutant
        if mutant == "no_action":  # torque ignored: the action encoder always sees u = 0
            class ZeroAction(torch.nn.Module):
                def __init__(self, enc):
                    super().__init__()
                    self.enc = enc

                def forward(self, u):
                    return self.enc(torch.zeros_like(u))
            self.m.model.action_encoder = ZeroAction(self.m.model.action_encoder)
        self.world = eval_j1.ModelWorld(self.m)
        if mutant == "goal_moved":  # the goal clip drawn at theta = pi - 0.8 instead of pi
            self.world.goal = self.m.features(self.m.context([np.pi - 0.8] * self.m.n_frames))
        self.nf, self.lag = self.m.n_frames, self.m.lag

    def cost(self, feats):
        return goal_cost(feats, self.world.goal, self.m.sigma, self.m.sigma_min)

    @torch.no_grad()
    def j_true(self, windows):
        """J of true frame windows (each the last n_frames angles, oldest first): the truth seen by the encoder."""
        return torch.cat([self.cost(self.m.features(self.m.context(list(w)))) for w in windows]).numpy()

    @torch.no_grad()
    def j_pred(self, th_hist, past, u_blocks, h):
        """Predicted J at the end of each plan (rows: one per window), exactly as the planner sees it (lambda = 0)."""
        if self.mutant == "frozen":  # the predictor returns its input: the cost of the context, whatever the plan
            return self.j_true(th_hist)
        obj = self.world.objective(th_hist, None, past, h, 0.0, 1)
        return obj(torch.as_tensor(u_blocks, dtype=torch.float32)).numpy()

    @torch.no_grad()
    def j_pred_path(self, window, n):
        """Predicted J at every frame of an n-frame rollout without torque, from one true window."""
        if self.mutant == "frozen":
            return np.repeat(self.j_true([window]), n)
        ctx = self.m.context(list(window))
        past = None if not self.m.n_past else [0.0] * self.m.n_past
        traj = self.world.rollout(ctx, torch.zeros(1, n), None if past is None else np.array([past]))
        return np.array([float(self.cost(self.m.features(ctx, traj[:t + 1 + self.lag]))) for t in range(n)])


def window_at(theta, omega, nf, lag):
    """n_frames true angles, without torque, whose instant at position nf-1-lag is (theta, omega)."""
    back = [(theta, omega)]
    th, om = float(theta), float(omega)
    for _ in range(nf - 1 - lag):  # backward in time: RK4 with a negative step (no friction, as the bench)
        for _ in range(int(round(DT / SUBSTEP))):
            th, om = _rk4_step(th, om, 1.0, 1.0, 0.0, -SUBSTEP)
        back.append((th, om))
    fwd = simulate(theta, omega, 1.0, 1.0, DT, lag + 1, np.zeros(lag + 1))[1:, 0] if lag else np.zeros(0)
    return np.concatenate([np.array([b[0] for b in back[::-1]]), fwd])


def tau(p, n=200, seed=0):
    """90th percentile of J_true over true states drawn in the goal box: the model's own "at the goal"."""
    rng = np.random.default_rng(seed)
    st = np.stack([np.pi + rng.uniform(-0.1, 0.1, n), rng.uniform(-0.5, 0.5, n)], 1)
    j = p.j_true([window_at(a, b, p.nf, p.lag) for a, b in st])
    return float(np.quantile(j, 0.9)), j


def oracle_cost(states):
    s = torch.as_tensor(np.asarray(states, float))
    return goal_cost(cl.feats(s), cl.UPRIGHT, 1.0).numpy()


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- test 1: does the model believe its plan?
def test1(p, t_goal, cond="gd_b1_H81_lam0.1", H=81):
    f = p.ev / f"{cond}.npz"
    if not f.exists():
        return {"missing": str(f)}
    d = np.load(f)
    S, U, plans = d["S"], d["U"], d["plans"]
    E = len(S)
    free = np.array([simulate(th, om, 1.0, 1.0, DT, cl.FREE + 1, np.zeros(cl.FREE + 1))[:, 0]
                     for th, om in cl.start_states()])
    TH = np.concatenate([free[:, :cl.FREE], S[:, :, 0]], 1)  # TH[:, FREE + j] = S[:, j, 0]
    Uall = np.concatenate([np.zeros((E, cl.FREE)), U], 1)
    rows = []
    for k, t in enumerate(range(0, U.shape[1], cl.REPLAN)):
        h = cl.horizon_at("deadline", H, t)
        N = h // HOLD
        now = cl.FREE + t
        th_hist = TH[:, now + 1 - p.nf:now + 1]
        past = Uall[:, now - p.m.n_past:now] if p.m.n_past else None
        u = plans[k][:, :N]
        jp = p.j_pred(th_hist, past, u, h)
        wins, ends = [], []
        for e in range(E):
            uf = np.concatenate([np.repeat(u[e], HOLD)[:h], np.zeros(p.lag + 1)])
            tr = simulate(*S[e, t], 1.0, 1.0, DT, h + p.lag + 1, uf)
            seq = np.concatenate([TH[e, :now + 1], tr[1:, 0]])
            wins.append(seq[-p.nf:])
            ends.append(tr[h])
        jt = p.j_true(wins)
        for e in range(E):
            rows.append(dict(k=k, t=t, e=e, h=h, j_pred=float(jp[e]), j_true=float(jt[e]),
                             theta_end=float(ends[e][0]), omega_end=float(ends[e][1])))
    jp = np.array([r["j_pred"] for r in rows])
    jt = np.array([r["j_true"] for r in rows])
    believe = jp < t_goal
    out = dict(cond=cond, n=len(rows), belief=float(believe.mean()),
               disappointment=float((jt[believe] >= t_goal).mean()) if believe.any() else None,
               med_log_true_over_pred=float(np.median(np.log(np.maximum(jt, 1e-9) / np.maximum(jp, 1e-9)))),
               first_decision=dict(belief=float(believe[:E].mean()), med_j_pred=float(np.median(jp[:E])),
                                   med_j_true=float(np.median(jt[:E]))))
    b, dis = out["belief"], out["disappointment"]
    out["reading"] = ("C1" if b >= 0.3 and dis is not None and dis >= 0.7 else "pas C1" if b < 0.1 else "mixte")
    return out, rows


# ---------------------------------------------------------------- test 2: does the model rank plans like the truth?
def candidates(u_star, gd_plan, rng, n_rand=40):
    N = len(u_star)
    c = {"u*": u_star}
    for a in (0.0, 0.5, 0.8, 1.2):
        c[f"{a}u*"] = np.clip(a * u_star, -cl.U_MAX, cl.U_MAX)
    c["-u*"] = -u_star
    for s in (1, 2):
        c[f"shift{s}"] = np.concatenate([np.zeros(s), u_star[:N - s]])
    if gd_plan is not None:
        c["gd"] = gd_plan
    for i in range(n_rand):
        c[f"rand{i}"] = rng.uniform(-cl.U_MAX, cl.U_MAX, N)
    return c


def test2(p, H=42):
    opt = np.load(OPT_PLANS)
    U_star = opt["u"].astype(np.float64)
    f = p.ev / f"gd_b1_H{H}_lam0.1.npz"
    gd = np.load(f)["plans"][0][:, :H // HOLD] if f.exists() else None
    rng = np.random.default_rng(0)
    per = []
    for e, (th0, om0) in enumerate(cl.start_states()):
        free = simulate(th0, om0, 1.0, 1.0, DT, cl.FREE + 1, np.zeros(cl.FREE + 1))
        c = candidates(U_star[e], None if gd is None else gd[e], rng)
        names, M = list(c), np.stack(list(c.values()))
        th_hist = np.repeat(free[None, -p.nf:, 0], len(M), 0)
        past = np.zeros((len(M), p.m.n_past)) if p.m.n_past else None
        jp = p.j_pred(th_hist, past, M, H)
        x0 = torch.as_tensor(free[-1], dtype=torch.float64)
        tr = rollout_torch(x0[0].expand(len(M)), x0[1].expand(len(M)),
                           expand_blocks(torch.as_tensor(M), H, HOLD))[:, -1]
        jo = oracle_cost(tr.numpy())
        i = {n: names.index(n) for n in names}
        per.append(dict(e=e, rho=spearman(jp, jo),
                        opt_preferred=None if gd is None else bool(jp[i["u*"]] < jp[i["gd"]]),
                        margin_half=float(jp[i["0.5u*"]] / max(jp[i["u*"]], 1e-9)),
                        j_pred={n: float(jp[i[n]]) for n in names if not n.startswith("rand")},
                        j_oracle={n: float(jo[i[n]]) for n in names if not n.startswith("rand")}))
    rho = float(np.median([q["rho"] for q in per]))
    pref = [q["opt_preferred"] for q in per if q["opt_preferred"] is not None]
    pref = float(np.mean(pref)) if pref else None
    out = dict(H=H, rho_median=rho, opt_preferred=pref, margin_half_median=float(np.median([q["margin_half"] for q in per])),
               # added 24/11 after seed 0 (regles.md, second addendum): does the model see the true solution beat doing nothing?
               recog_ratio=float(np.median([q["j_pred"]["u*"] / max(q["j_pred"]["0.0u*"], 1e-9) for q in per])))
    out["reading"] = (None if pref is None else "C3" if pref >= 0.7 and rho >= 0.5
                      else "C1/C2" if pref < 0.3 else "mixte")
    return out, per


# ---------------------------------------------------------------- test 3: is the goal at the top, and does it see speed?
def test3(p):
    th = np.pi + np.linspace(-1.5, 1.5, 31)
    om = np.linspace(-4, 4, 33)
    grid = [(a, b) for a in th for b in om]
    J = p.j_true([window_at(a, b, p.nf, p.lag) for a, b in grid]).reshape(len(th), len(om))
    i, j = np.unravel_index(np.argmin(J), J.shape)
    def at(a, b):
        return float(p.j_true([window_at(a, b, p.nf, p.lag)])[0])
    speed = np.mean([at(np.pi, 2.0), at(np.pi, -2.0)]) / np.mean([at(np.pi + 0.5, 0.0), at(np.pi - 0.5, 0.0)])
    o = lambda a, b: float(oracle_cost([[a, b]])[0])
    speed_or = np.mean([o(np.pi, 2.0), o(np.pi, -2.0)]) / np.mean([o(np.pi + 0.5, 0.0), o(np.pi - 0.5, 0.0)])
    d_th, d_om = float(th[i] - np.pi), float(om[j])
    out = dict(argmin_dtheta=d_th, argmin_omega=d_om, speed_ratio=float(speed), speed_ratio_oracle=float(speed_or),
               j_top=at(np.pi, 0.0), j_down=at(0.0, 0.0))
    out["reading"] = "C2" if abs(d_th) > 0.3 or abs(d_om) > 1.0 or speed < speed_or / 4 else "pas C2"
    return out, dict(theta=th.tolist(), omega=om.tolist(), J=J.tolist())


# ---------------------------------------------------------------- test 4: does the model see the pendulum fall?
def test4(p, t_goal, n=30):
    per = []
    for d0 in (0.05, -0.05, 0.1, -0.1, 0.2, -0.2):
        w = window_at(np.pi + d0, 0.0, p.nf, p.lag)
        jp = p.j_pred_path(w, n)
        tr = simulate(np.pi + d0, 0.0, 1.0, 1.0, DT, n + p.lag + 1, np.zeros(n + p.lag + 1))
        seq = np.concatenate([w, tr[p.lag + 1:, 0]])  # w ends lag frames after the start state
        jt = p.j_true([seq[t + 1:t + 1 + p.nf] for t in range(n)])
        exit_p = next((t + 1 for t in range(n) if jp[t] >= t_goal), None)
        exit_t = next((t + 1 for t in range(n) if jt[t] >= t_goal), None)
        per.append(dict(d0=d0, exit_pred=exit_p, exit_true=exit_t, j_pred=jp.tolist(), j_true=jt.tolist()))
    ep = [q["exit_pred"] if q["exit_pred"] else n + 1 for q in per]
    et = [q["exit_true"] if q["exit_true"] else n + 1 for q in per]
    mp, mt = float(np.median(ep)), float(np.median(et))
    out = dict(exit_pred_median=mp, exit_true_median=mt)
    out["reading"] = ("trop stable" if mp >= 2 * mt or (mp > n and mt <= n) else
                      "trop instable" if 2 * mp <= mt else "comme le vrai")
    return out, per


# ---------------------------------------------------------------- driver
def run(name, seed, tests=("1", "2", "3", "4"), mutant=None):
    p = Probe(name, seed, mutant)
    tag = f"{name}_s{seed}" + (f"_{mutant}" if mutant else "")
    t_goal, jbox = tau(p)
    res = dict(model=tag, lag=p.lag, n_frames=p.nf, tau=t_goal, j_box_median=float(np.median(jbox)))
    raw = {}
    if "1" in tests:
        r = test1(p, t_goal)
        res["t1"], raw["t1"] = (r, None) if isinstance(r, dict) else r
        if isinstance(r, tuple):
            r2 = test1(p, t_goal, cond="cem_b1_H81_lam0.1")
            res["t1_cem"] = r2 if isinstance(r2, dict) else r2[0]
    if "2" in tests:
        res["t2"], raw["t2"] = test2(p)
    if "3" in tests:
        res["t3"], raw["t3"] = test3(p)
    if "4" in tests:
        res["t4"], raw["t4"] = test4(p, t_goal)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1))
    (OUT / f"{tag}_raw.json").write_text(json.dumps(raw))
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == "__main__":
    torch.set_num_threads(4)
    mode = sys.argv[1]
    if mode == "all":
        for item in sys.argv[2].split(","):
            n, s = item.split(":")
            run(n, int(s))
    elif mode == "only":  # only <tests> name:seed,...   e.g. only 34 V:0
        for item in sys.argv[3].split(","):
            n, s = item.split(":")
            run(n, int(s), tuple(sys.argv[2]))
    elif mode == "mutants":
        run("B", 0, ("2",), "no_action")
        run("B", 0, ("3",), "goal_moved")
        run("B", 0, ("1", "4"), "frozen")
