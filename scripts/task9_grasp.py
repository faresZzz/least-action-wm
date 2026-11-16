"""Task 9: GRASP on the oracle. Rule 7 (budget 1: split and action step), rule 8 (budgets 1/4 and 4), the official
settings for information, compute counted per episode. Rules written before any run: JOURNAL.md, 2026-11-16, task 9.

Run: .venv/bin/python scripts/task9_grasp.py [niveaux]   (raw episodes in runs/task9/, summary in reports/task9_grasp.md)
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from least_action_wm.metrics.episode import measure
from least_action_wm.planning.budget import Budget
from least_action_wm.run import closed_loop as cl

OUT, REPORT = Path("runs/task9"), Path("reports/task9_grasp.md")
HORIZONS, SEEDS = (9, 21, 42, 81), (0, 1)
FROZEN = dict(shape="deadline", lam=0.1)
STEPS = {"officiels": (0.005, 0.05), "× u_max": (0.02, 0.2)}  # (lr_a, lr_sync)


def grasp(S, m, first, step):
    """S starts, cycles (10m, 3m), `first` steps (relaxed or sync) per start budget at the first decision, I:G = 4:1."""
    C = first // (S * 10 * m)
    assert C * S * 10 * m == first and C % 5 == 0, (S, m, first)
    lr_a, lr_sync = STEPS[step]
    return dict(planner="grasp", n_starts=S, iters=(10 * m, 3 * m),
                grasp=dict(interval=4 * C // 5, sync_steps=C // 5, lr_a=lr_a, sync_lr=lr_sync))


RULE7 = [grasp(S, m, 400, st) for st in STEPS for S, m in ((1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4), (4, 1),
                                                           (4, 2), (8, 1))]
OFFICIAL = dict(planner="grasp", n_starts=1, iters=(15, 15),
                grasp=dict(interval=50, sync_steps=10, lr_a=0.005, sync_lr=0.05))
LEVELS = {"¼": (100, ((1, 1), (1, 2), (2, 1))),
          "4": (1600, ((1, 1), (1, 4), (4, 1), (4, 4), (16, 1), (16, 2), (32, 1)))}
for _g in RULE7:  # every split costs exactly the budget: 400 then 120 steps per decision over all starts
    _per = _g["grasp"]["interval"] + _g["grasp"]["sync_steps"]
    assert tuple(_g["n_starts"] * i * _per for i in _g["iters"]) == (400, 120), _g


def name(c):
    flat = {**{k: v for k, v in c.items() if k != "grasp"}, **c.get("grasp", {})}
    return "_".join(f"{k}-{v[0]}-{v[1]}" if isinstance(v, tuple) else f"{k}-{v}" for k, v in sorted(flat.items()))


def job(c):
    torch.set_num_threads(1)
    f = OUT / f"{name(c)}.npz"
    if not f.exists():
        b, t = Budget(), time.time()
        S, U = cl.run(**c, budget=b)
        np.savez(f, S=S, U=U, steps=b.steps, seconds=time.time() - t)
    d = np.load(f)
    return dict(ms=[measure(s, u) for s, u in zip(d["S"], d["U"])], steps=int(d["steps"]) / len(d["S"]),
                seconds=float(d["seconds"]))


def sweep(conds):
    with Pool(max(1, os.cpu_count() - 2)) as p:
        return dict(zip(map(name, conds), p.map(job, conds)))


def conds_of(g, seed):
    return [dict(H=H, plan_seed=seed, **FROZEN, **g) for H in HORIZONS]


def count(res, cs, k="held"):
    return sum(m[k] for c in cs for m in res[name(c)]["ms"])


def label(g):
    gr = g["grasp"]
    step = next((k for k, v in STEPS.items() if v == (gr["lr_a"], gr["sync_lr"])), "?")
    return (f"GRASP {g['n_starts']} départ(s), cycles {g['iters']} de {gr['interval']} + {gr['sync_steps']} pas, "
            f"pas {step}")


def table(res, gs, title):
    rows = [title, "", "| Réglage | Graine | " + " | ".join(f"Tenu H = {H}" for H in HORIZONS) +
            " | Tenu /80 | Levé /80 | Pas par épisode (H = 42) | Secondes (H = 42) |", "| --- " * 10 + "|"]
    for g in gs:
        for seed in SEEDS:
            cs = conds_of(g, seed)
            r42 = res[name(cs[2])]
            rows.append(f"| {label(g)} | {seed} | " + " | ".join(f"{count(res, [c])}/20" for c in cs) +
                        f" | {count(res, cs)} | {count(res, cs, 'lifted')} | {r42['steps']:.3g} | {r42['seconds']:.0f} |")
    return rows


def total(res, g):
    return sum(count(res, conds_of(g, s)) for s in SEEDS)


def pick(res, gs):  # most held over 160; tie: most starts, then the official steps
    return max(gs, key=lambda g: (total(res, g), g["n_starts"], g["grasp"]["lr_a"] == 0.005))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gs = RULE7 + [OFFICIAL]
    res = sweep([c for g in gs for s in SEEDS for c in conds_of(g, s)])
    best = pick(res, RULE7)
    rep = ["# Tâche 9 : GRASP sur l'oracle", "",
           "Règles : JOURNAL.md, 16/11, tâche 9. Forme « échéance », λ = 0,1, sans bruit, 20 départs par horizon, "
           "graines du planificateur 0 et 1. Pas : pas de prédicteur par épisode (rétropropagation comptée deux fois), "
           "compteur `planning/budget.py`. Secondes : 20 épisodes d'un horizon sur un cœur du Mac (indicatif).", ""]
    rep += table(res, RULE7, "## Règle 7 : budget 1") + [""]
    rep += [f"**Règle 7, retenu : {label(best)}** (tenu {total(res, best)}/160).", ""]
    rep += table(res, [OFFICIAL], "## Pour information : réglage du code officiel (2,25 et 7,5 fois le budget)") + [""]
    rep += effort(res, [best, OFFICIAL])
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(rep) + "\n")
    json.dump(dict(grasp=best), open(OUT / "frozen.json", "w"), indent=1)
    print("\n".join(rep))


def effort(res, gs):
    rows = ["## Effort médian des levés, graine 0 (N²·m²·s)", "", "| Réglage | " +
            " | ".join(f"H = {H}" for H in HORIZONS) + " |", "| --- " * 5 + "|"]
    for g in gs:
        cells = []
        for c in conds_of(g, 0):
            eff = [m["effort"] for m in res[name(c)]["ms"] if m["lifted"]]
            cells.append(f"{np.median(eff):.1f} ({len(eff)})" if eff else "—")
        rows.append(f"| {label(g)} | " + " | ".join(cells) + " |")
    return rows + [""]


def levels():
    """Rule 8: the split at budgets 1/4 and 4, with the action step chosen by rule 7."""
    gr = json.load(open(OUT / "frozen.json"))["grasp"]["grasp"]
    step = next(k for k, v in STEPS.items() if v == (gr["lr_a"], gr["sync_lr"]))
    lv = {k: [grasp(S, m, first, step) for S, m in sm] for k, (first, sm) in LEVELS.items()}
    res = sweep([c for gs in lv.values() for g in gs for s in SEEDS for c in conds_of(g, s)])
    rep, chosen = ["", "## Règle 8 : budgets ¼ et 4", ""], {}
    for k, gs in lv.items():
        rep += table(res, gs, f"### Budget {k}") + [""]
        chosen[k] = pick(res, gs)
        rep += [f"**Règle 8, retenu au budget {k} : {label(chosen[k])}** (tenu {total(res, chosen[k])}/160).", ""]
    with open(REPORT, "a") as f:
        f.write("\n".join(rep) + "\n")
    json.dump(chosen, open(OUT / "frozen_levels.json", "w"), indent=1)
    print("\n".join(rep))


if __name__ == "__main__":
    {"niveaux": levels}.get(sys.argv[1] if sys.argv[1:] else "", main)()
