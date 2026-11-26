"""Step 8 of reports/diagnostic_cause/regles.md (rules written first): does the planner exploit the model's errors?
Three seeds of one arm as a pessimistic ensemble, score "sigma du but" for every member.

    .venv/bin/python scripts/ensemble_pessimisme.py ab K          # 8a + 8b -> runs/diagnostic_cause/step8_K.json
    .venv/bin/python scripts/ensemble_pessimisme.py ab b0sJ1 nul  # 8b mutant: u* read as the zero plan
    .venv/bin/python scripts/ensemble_pessimisme.py loop K 0,3 gd_b1_H42_lam0.1,gd_b1_H81_lam0.1   # 8c
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from diagnostic_echec import DT, HOLD, MODELS, OPT_PLANS, W
from diagnostic_pente import oracle
from eval_sigma_but import goal_box_features
from least_action_wm.envs.pendulum import simulate
from least_action_wm.planning.cost import goal_cost
from least_action_wm.planning.ensemble import EnsembleWorld
from least_action_wm.run import closed_loop as cl
from least_action_wm.run import eval_j1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "diagnostic_cause"
SEEDS, BETAS, H, LAM = (0, 1, 2), (0.0, 1.0, 3.0), 42, 0.1


def member(name, seed):
    ck, arm, data, L_max, _ = MODELS[name]
    m = eval_j1.load_model(ROOT / ck, arm, seed, "cpu", eval_j1.train_features(*W[data]), L_max=L_max)
    with torch.no_grad():
        m.fit_sigma(goal_box_features(m))  # the step-5 score
        w = eval_j1.ModelWorld(m)
        j_down = float(goal_cost(m.features(m.context([0.0] * m.n_frames)), w.goal, m.sigma, m.sigma_min)[0])
    return arm, w, j_down


def members(name):
    got = [member(name, s) for s in SEEDS]
    return got[0][0], [g[1] for g in got], [g[2] for g in got]


def cond(arm, H_=H):
    return eval_j1.Condition(arm, 0, "gd", "1", H_, LAM)


def first_plans(world, arm):
    """The loop's first decision on the 20 starts (same planner seed and batch as the loop), truncated to H/3 blocks."""
    c = cond(arm)
    _, _, log = eval_j1.run(world, c.H, c.lam, c.setting(), n_frames=1)
    return log["plans"][0][:, :H // HOLD].astype(np.float64)


def step_ab(name, mutant=None):
    arm, worlds, j_down = members(name)
    U_star = np.load(OPT_PLANS)["u"].astype(np.float64)
    if mutant == "nul":
        U_star = np.zeros_like(U_star)
    t0 = time.time()
    g = {k: first_plans(w, arm) for k, w in enumerate(worlds)}  # each member alone
    ens = {b: EnsembleWorld(worlds, j_down, b) for b in BETAS}
    pl = {b: first_plans(ens[b], arm) for b in BETAS}
    print(f"[step8] {name} first plans {time.time() - t0:.0f} s", flush=True)
    np.savez(OUT / f"step8_{name}_plans.npz", **{f"g{k}": v for k, v in g.items()}, **{f"b{b:g}": v for b, v in pl.items()})
    per = []
    for e, (th0, om0) in enumerate(cl.start_states()):
        free = simulate(th0, om0, 1.0, 1.0, DT, cl.FREE + 1, np.zeros(cl.FREE + 1))
        names = ["u*"] + [f"g{k}" for k in g] + [f"b{b:g}" for b in BETAS]
        M = np.stack([U_star[e]] + [g[k][e] for k in g] + [pl[b][e] for b in BETAS])
        th_hist = np.repeat(free[None, -worlds[0].n_frames:, 0], len(M), 0)
        past = np.zeros((len(M), worlds[0].n_past)) if worlds[0].n_past else None
        u = torch.as_tensor(M, dtype=torch.float32)
        with torch.no_grad():
            C = ens[0.0].costs(th_hist, past, H, 1)(u)  # (3, rows), rescaled, effort out
            D = ens[0.0].spread(C).numpy()
            J = {b: ens[b].objective(th_hist, None, past, H, LAM, 1)(u).numpy() for b in BETAS}
            jo = oracle(free, torch.as_tensor(M)).numpy()
            alone = [worlds[k].objective(th_hist, None, past, H, LAM, 1)(u).numpy() for k in g]
        i = {n: names.index(n) for n in names}
        per.append(dict(
            e=e, D={n: float(D[i[n]]) for n in names},
            ratio=[float(D[i[f"g{k}"]] / max(D[i["u*"]], 1e-12)) for k in g],
            pref={f"{b:g}": bool(J[b][i["u*"]] < J[b][i[f"b{b:g}"]]) for b in BETAS},
            pref_oracle={f"{b:g}": bool(jo[i["u*"]] < jo[i[f"b{b:g}"]]) for b in BETAS},
            pref_alone=[bool(alone[k][i["u*"]] < alone[k][i[f"g{k}"]]) for k in g],
            j_oracle={n: float(jo[i[n]]) for n in names},
            j_mean={n: float(C[:, i[n]].mean()) for n in names},
            j_alone=[{"u*": float(alone[k][i["u*"]]), "g": float(alone[k][i[f"g{k}"]])} for k in g]))
    share = lambda key, b: float(np.mean([q[key][b] for q in per]))
    p = {f"{b:g}": share("pref", f"{b:g}") for b in BETAS}
    beta_star = max((1.0, 3.0), key=lambda b: (p[f"{b:g}"], -b))
    out = dict(model=name, mutant=mutant, H=H, lam=LAM, j_down=j_down,
               R=float(np.median([r for q in per for r in q["ratio"]])),
               D_ustar=float(np.median([q["D"]["u*"] for q in per])),
               D_g=float(np.median([q["D"][f"g{k}"] for q in per for k in g])),
               p=p, p_oracle={f"{b:g}": share("pref_oracle", f"{b:g}") for b in BETAS},
               p_alone=[float(np.mean([q["pref_alone"][k] for q in per])) for k in g],
               beta_star=beta_star,
               bias_alone=[float(np.median([q["j_alone"][k]["u*"] / max(q["j_alone"][k]["g"], 1e-12) for q in per]))
                           for k in g],
               )
    out["reading_8a"] = "désaccord localisé" if out["R"] >= 2 else "pas localisé"
    out["reading_8b"] = "ramène vers u*" if p[f"{beta_star:g}"] >= 0.3 else "ne ramène pas"
    tag = f"step8_{name}" + (f"_{mutant}" if mutant else "")
    (OUT / f"{tag}.json").write_text(json.dumps(dict(summary=out, per=per), indent=1))
    print(f"[step8] {tag} {json.dumps(out)}", flush=True)
    return out


def step_c(name, betas, names):
    arm, worlds, j_down = members(name)
    out = OUT / "eval_ensemble" / name
    out.mkdir(parents=True, exist_ok=True)
    for b in betas:
        ens = EnsembleWorld(worlds, j_down, b)
        for n in names:
            H_ = int(n.split("_H")[1].split("_")[0])
            c = eval_j1.Condition(f"ens_beta{b:g}", 0, "gd", "1", H_, LAM)
            if eval_j1.done(out, c):
                continue
            t0 = time.time()
            S, U, logs, chunk = eval_j1.run_chunked(ens, c)
            rec = eval_j1.save(out, c, S, U, logs, chunk, time.time() - t0)
            print(f"[step8c] {name} beta {b:g} {c.name} lifted {rec['lifted']}/20 held {rec['held']}/20 "
                  f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(int(__import__("os").environ.get("THREADS", "2")))
    if sys.argv[1] == "ab":
        step_ab(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        step_c(sys.argv[2], [float(b) for b in sys.argv[3].split(",")], sys.argv[4].split(","))
