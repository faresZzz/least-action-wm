"""Why does the gradient not find the plan? Step 7 of reports/diagnostic_cause/regles.md (rules written first).

    .venv/bin/python scripts/diagnostic_pente.py K:0,VK:0,B:0,b0sJ1:0,b3f:0     # -> runs/diagnostic_cause/step7_*
    .venv/bin/python scripts/diagnostic_pente.py b0sJ1:0 signe                  # mutant: the action encoder sees -u
    .venv/bin/python scripts/diagnostic_pente.py b0sJ1:0 decale                 # mutant: u* of the next start
    .venv/bin/python scripts/diagnostic_pente.py b0sJ1:0 nul                    # mutant: u* read as the zero plan
    .venv/bin/python scripts/diagnostic_pente.py B:0 7a                         # preference only, no probe

7a: does the planner's own objective (score "sigma du but" + effort) prefer u* to the first plan the gradient chose?
7b: fidelity of the state sensitivities d(theta_H, omega_H)/du along u* (R6(a) of J1, probe refitted); beside, the
slope of the predicted score against the slope of the true goal. The slope of the score on true frames was dropped:
the renderer is not anti-aliased, so it is a staircase (regles.md, step 7b, 16 h 45).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

import j1_long
from diagnostic_echec import DT, HOLD, MODELS, OPT_PLANS, Probe
from eval_sigma_but import goal_box_features
from least_action_wm.envs.pendulum import rollout_torch, simulate
from least_action_wm.metrics.sensitivity import central_diff, fidelity, fit_probe_held_out, sensitivities
from least_action_wm.planning.cost import expand_blocks, goal_cost
from least_action_wm.run import closed_loop as cl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "diagnostic_cause"
SIGMA_RUNS = OUT / "eval_sigma_but"
H, LAM, EPS = 42, 0.1, 0.05
ALPHAS = (0.0, 0.25, 0.5, 0.75)


def cos(a, b):
    a, b = np.ravel(a), np.ravel(b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def make(name, seed, mutant):
    p = Probe(name, seed)
    with torch.no_grad():
        p.m.fit_sigma(goal_box_features(p.m))  # the step-5 score, for every model
    if mutant == "signe":  # sign convention flipped: the action encoder receives -u
        enc = p.m.model.action_encoder

        class Flip(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = enc

            def forward(self, u):
                return self.enc(-u)
        p.m.model.action_encoder = Flip()
    return p


def pred_objective(p, free, B, lam):
    """The planner's objective at the first decision, for B rows of block torques (differentiable)."""
    th_hist = np.repeat(free[None, -p.nf:, 0], B, 0)
    past = np.zeros((B, p.m.n_past)) if p.m.n_past else None
    return p.world.objective(th_hist, None, past, H, lam, 1)


def j_pred(p, free, U, lam=0.0):
    with torch.no_grad():
        return pred_objective(p, free, len(U), lam)(torch.as_tensor(U, dtype=torch.float32)).numpy()


def g_pred(p, free, U):
    u = torch.as_tensor(U, dtype=torch.float32).requires_grad_(True)
    pred_objective(p, free, len(U), 0.0)(u).sum().backward()
    return u.grad.numpy().astype(np.float64)


def oracle(free, U):
    """Oracle goal cost at the plan's end (torch, differentiable in U)."""
    x0 = torch.as_tensor(free[-1], dtype=torch.float64)
    end = rollout_torch(x0[0].expand(len(U)), x0[1].expand(len(U)), expand_blocks(U, H, HOLD))[:, -1]
    return goal_cost(cl.feats(end), cl.UPRIGHT, 1.0)


def g_oracle(free, U):
    u = torch.as_tensor(U, dtype=torch.float64).requires_grad_(True)
    oracle(free, u).sum().backward()
    return u.grad.numpy()


def fit_probe(m, name, seed):
    """R6(a) probe of J1 (scripts/j1_long.py), refitted for this model on the J1 set, same draw and rule.
    Cached (25 min on 2 shared cores): runs/diagnostic_cause/step7_probe_<name>_s<seed>.pt with its held-out error.
    The action-sign mutant keeps its model's probe (the encoder is unchanged)."""
    from least_action_wm.metrics.sensitivity import Probe
    f = OUT / f"step7_probe_{name}_s{seed}.pt"
    if f.exists():
        d = torch.load(f)
        probe = Probe(d["n_in"], (128, 128))
        probe.load_state_dict(d["state"])
        return probe.eval(), d["val"]
    D, train, val = j1_long.dataset()
    tr_eps = np.random.default_rng(0).choice(train, j1_long.N_TRAIN_EP, replace=False)
    torch.manual_seed(0)
    (X, TH, OM), (Xv, THv, OMv) = j1_long.all_instants(m, D, tr_eps), j1_long.all_instants(m, D, val)
    probe, rep = fit_probe_held_out(X, TH, OM, Xv, THv, OMv, hidden=(128, 128))
    torch.save({"n_in": X.shape[1], "state": probe.state_dict(), "val": rep["val"]}, f)
    return probe, rep["val"]


def run(name, seed, mutant=None):
    ck, arm, *_ = MODELS[name]
    p = make(name, seed, None if mutant in ("decale", "nul", "7a") else mutant)
    U_star = np.load(OPT_PLANS)["u"].astype(np.float64)
    if mutant == "decale":
        U_star = np.roll(U_star, -1, 0)  # start e gets the plan of start e + 1
    if mutant == "nul":
        U_star = np.zeros_like(U_star)  # the plan cache read empty
    f = SIGMA_RUNS / name / f"{arm}_s{seed}" / f"gd_b1_H{H}_lam{LAM}.npz"
    gd = np.load(f)["plans"][0][:, :H // HOLD] if f.exists() and mutant != "signe" else None
    do_7b = mutant not in ("decale", "nul", "7a")  # "7a": the preference only (no probe)
    probe, probe_val = fit_probe(p.m, name, seed) if do_7b else (None, None)
    if probe is not None:
        print(f"[step7] {name} probe {probe_val}", flush=True)
    per = []
    for e, (th0, om0) in enumerate(cl.start_states()):
        free = simulate(th0, om0, 1.0, 1.0, DT, cl.FREE + 1, np.zeros(cl.FREE + 1))
        us = U_star[e]
        r = dict(e=e)
        if gd is not None:  # 7a
            M = np.stack([us, gd[e]])
            jl, j0 = j_pred(p, free, M, LAM), j_pred(p, free, M, 0.0)
            with torch.no_grad():
                jo = oracle(free, torch.as_tensor(M)).numpy()
            r.update(pref=bool(jl[0] < jl[1]), pref_lam0=bool(j0[0] < j0[1]), pref_oracle=bool(jo[0] < jo[1]),
                     obj_ustar=float(jl[0]), obj_gd=float(jl[1]))
        if do_7b:
            # 7b (replacement): fidelity of the state sensitivities along u*, R6(a) of J1
            ctx = p.m.context(list(free[:, 0]))
            past = None if p.m.n_past == 0 else [0.0] * p.m.n_past
            u_t = torch.as_tensor(us)
            Jm = sensitivities(j1_long.model_final(p.m, probe, ctx, past, H), u_t)
            Jt = sensitivities(j1_long.true_final(free[-1], H), u_t)
            fd = fidelity(Jm, Jt)
            # beside, no reading: slope of the predicted score against the slope of the true goal, on alpha u*
            P = np.stack([a * us for a in ALPHAS])
            gp, go = g_pred(p, free, P), g_oracle(free, P)
            gp_fd = central_diff(lambda X: j_pred(p, free, X), P, EPS)
            with torch.no_grad():
                go_fd = central_diff(lambda X: oracle(free, torch.as_tensor(X)).numpy(), P, EPS)
            r.update(fid_cos=fd["cos"], fid_ratio=fd["ratio"], c_s=float(np.nanmedian(fd["cos"])),
                     c_pred_or=[cos(gp[i], go[i]) for i in range(len(P))],
                     toward_pred=[cos(-gp[i], us - P[i]) for i in range(len(P))],
                     chk_pred_fd=[cos(gp[i], gp_fd[i]) for i in range(len(P))],
                     chk_oracle_fd=[cos(go[i], go_fd[i]) for i in range(len(P))])
        per.append(r)
        print(f"[step7] {name}{'_' + mutant if mutant else ''} e={e} "
              + (f"pref={r.get('pref')} " if gd is not None else "")
              + (f"c_s={r['c_s']:.2f} c_pred_or={np.round(r['c_pred_or'], 2).tolist()}" if 'c_s' in r else ""),
              flush=True)

    def med(k):
        v = [x for q in per if k in q for x in (q[k] if isinstance(q[k], list) else [q[k]])]
        return float(np.nanmedian(v)) if v else None

    def share(k):
        v = [q[k] for q in per if k in q]
        return float(np.mean(v)) if v else None
    out = dict(model=name, seed=seed, mutant=mutant, H=H, lam=LAM, eps=EPS, alphas=ALPHAS, probe_val=probe_val,
               pref=share("pref"), pref_lam0=share("pref_lam0"), pref_oracle=share("pref_oracle"),
               c_s=med("c_s"), c_pred_or=med("c_pred_or"),
               c_pred_or_by_alpha=[float(np.nanmedian([q["c_pred_or"][i] for q in per])) for i in range(len(ALPHAS))]
               if do_7b else None,
               toward_pred=med("toward_pred"), chk_pred_fd=med("chk_pred_fd"), chk_oracle_fd=med("chk_oracle_fd"))
    if probe_val is not None:
        out["readable"] = probe_val["angle_rad"] < 0.1 and probe_val["omega_rad_s"] < 0.5
    if out["pref"] is not None:
        out["reading_7a"] = ("veut u*" if out["pref"] >= 0.7 else "ne veut pas u*" if out["pref"] < 0.3 else "mixte")
    if out["c_s"] is not None and out.get("readable"):
        out["reading_7b"] = ("suit" if out["c_s"] >= 0.7 else "ne suit pas" if out["c_s"] <= 0.3 else "mixte")
    tag = f"step7_{name}_s{seed}" + (f"_{mutant}" if mutant else "")
    (OUT / f"{tag}.json").write_text(json.dumps(dict(summary=out, per=per), indent=1))
    print(f"[step7] {tag} {json.dumps(out)}", flush=True)
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)  # the Mac also runs the CTE pilot
    mut = sys.argv[2] if len(sys.argv) > 2 else None
    for item in sys.argv[1].split(","):
        n, s = item.split(":")
        run(n, int(s), mut)
