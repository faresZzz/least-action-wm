"""Task 8: CEM on the oracle. Rule 4 (split of the fair CEM between candidates and iterations), LeHami's reference
CEM for information, compute counted per episode. Rules written before any run: JOURNAL.md, 2026-11-16, task 8.

Run: .venv/bin/python scripts/task8_cem.py   (raw episodes cached in runs/task8/, summary in reports/task8_cem.md)
"""
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from least_action_wm.metrics.episode import measure
from least_action_wm.planning.budget import Budget
from least_action_wm.run import closed_loop as cl

OUT, REPORT = Path("runs/task8"), Path("reports/task8_cem.md")
HORIZONS = (9, 21, 42, 81)
FROZEN = dict(shape="deadline", lam=0.1)
GD = dict(planner="gd", lr=0.2, iters=(50, 15), optimizer="adam")  # frozen at task 6
GRID = [dict(planner="cem", samples=p, elites=max(2, round(p / 10)), iters=(1200 // p, 360 // p))
        for p in (12, 24, 40, 60, 120)]
REFERENCE = dict(planner="cem", samples=300, elites=30, iters=(30, 30))


def gd(s, base=100):  # s starts, iterations (base / s, 0.3 base / s): s x iterations x 3 rollouts per decision
    return dict(planner="gd", lr=0.2, optimizer="adam", n_starts=s, iters=(base // s, 3 * base // (10 * s)))


def cem(p, first):  # p candidates, `first` rollouts at the first decision, 0.3 x that at the next ones
    return dict(planner="cem", samples=p, elites=max(2, round(p / 10)), iters=(first // p, 3 * first // (10 * p)))


LEVELS = {  # rule 5 (JOURNAL.md, 2026-11-16, task 8 continued): budget 1/4 and 4
    "¼": [gd(s) for s in (1, 2, 5, 10)] + [cem(p, 300) for p in (6, 10, 15, 30)],
    "4": [gd(s, 1600) for s in (16, 32, 40, 80, 160)] + [cem(p, 4800) for p in (48, 96, 160, 240, 480)],
}
for _lvl, _gs in LEVELS.items():  # every split must cost exactly the level's rollouts per decision
    for _g in _gs:
        _r = 3 * _g["n_starts"] if _g["planner"] == "gd" else _g["samples"]
        assert tuple(_r * i for i in _g["iters"]) == {"¼": (300, 90), "4": (4800, 1440)}[_lvl], _g


def name(c):
    return "_".join(f"{k}-{v[0]}-{v[1]}" if isinstance(v, tuple) else f"{k}-{v}" for k, v in sorted(c.items()))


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


def count(res, conds, k="held"):
    return sum(m[k] for c in conds for m in res[name(c)]["ms"])


def label(g):
    if g["planner"] == "gd":
        return f"gradient {g.get('n_starts', 8)} départs, itérations {g['iters']}"
    return f"CEM {g['samples']} candidats, {g['elites']} élites, itérations {g['iters']}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    conds = {name(g): [dict(H=H, **FROZEN, **g) for H in HORIZONS] for g in GRID + [REFERENCE, GD]}
    res = sweep([c for cs in conds.values() for c in cs])
    grid = {name(g): conds[name(g)] for g in GRID}
    score = {k: (count(res, cs), -cs[0]["iters"][0]) for k, cs in grid.items()}
    best_key = max(score, key=score.get)
    best = next(g for g in GRID if name(g) == best_key)

    rep = ["# Tâche 8 : CEM sur l'oracle", "",
           "Règles : JOURNAL.md, 16/11, tâche 8. Forme « échéance », λ = 0,1, sans bruit, 20 départs par horizon. "
           "Pas : pas de prédicteur par épisode (rétropropagation comptée deux fois), compteur `planning/budget.py`. "
           "Secondes : temps de calcul des 20 épisodes d'un horizon sur un cœur du Mac (indicatif).", "",
           "| Planificateur | " + " | ".join(f"Tenu H = {H}" for H in HORIZONS) + " | Tenu /80 | Levé /80 | "
           "Pas par épisode (H = 42) | Secondes (H = 42) |", "| --- " * 9 + "|"]
    for g in GRID + [REFERENCE, GD]:
        cs = conds[name(g)]
        r42 = res[name(cs[2])]
        rep.append(f"| {label(g)} | " + " | ".join(f"{count(res, [c])}/20" for c in cs) +
                   f" | {count(res, cs)} | {count(res, cs, 'lifted')} | {r42['steps']:.3g} | {r42['seconds']:.0f} |")
    rep += ["", f"**Règle 4, retenu : {label(best)}.**", ""]

    # effort of the lifted episodes, chosen CEM against the frozen gradient
    rep += ["## Effort médian des levés (N²·m²·s)", "", "| Planificateur | " + " | ".join(f"H = {H}" for H in HORIZONS)
            + " |", "| --- " * 5 + "|"]
    for g in (best, REFERENCE, GD):
        cells = []
        for c in conds[name(g)]:
            eff = [m["effort"] for m in res[name(c)]["ms"] if m["lifted"]]
            cells.append(f"{np.median(eff):.1f} ({len(eff)})" if eff else "—")
        rep.append(f"| {label(g)} | " + " | ".join(cells) + " |")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(rep) + "\n")
    json.dump(dict(cem=best), open(OUT / "frozen.json", "w"), indent=1)
    print("\n".join(rep))


def levels():
    """Rule 5: the split of the budget at levels 1/4 and 4, for each planner, by the procedure of rules 1 and 4."""
    OUT.mkdir(parents=True, exist_ok=True)
    conds = {name(g): [dict(H=H, **FROZEN, **g) for H in HORIZONS] for gs in LEVELS.values() for g in gs}
    res = sweep([c for cs in conds.values() for c in cs])
    rep = ["", "## Règle 5 : répartition aux budgets ¼ et 4", "",
           "| Budget | Planificateur | " + " | ".join(f"Tenu H = {H}" for H in HORIZONS) + " | Tenu /80 | Levé /80 | "
           "Pas par épisode (H = 42) |", "| --- " * 9 + "|"]
    chosen = {}
    for lvl, gs in LEVELS.items():
        for kind in ("gd", "cem"):
            cand = [g for g in gs if g["planner"] == kind]
            for g in cand:
                cs = conds[name(g)]
                rep.append(f"| {lvl} | {label(g)} | " + " | ".join(f"{count(res, [c])}/20" for c in cs) +
                           f" | {count(res, cs)} | {count(res, cs, 'lifted')} | {res[name(cs[2])]['steps']:.3g} |")
            best = max(cand, key=lambda g: (count(res, conds[name(g)]), -g["iters"][0]))
            chosen[f"{kind} {lvl}"] = best
    rep += [""] + [f"**Règle 5, retenu au budget {k.split()[1]} : {label(g)}.**" for k, g in chosen.items()]
    with open(REPORT, "a") as f:
        f.write("\n".join(rep) + "\n")
    json.dump(chosen, open(OUT / "frozen_levels.json", "w"), indent=1)
    print("\n".join(rep))


GD_BUDGET1 = [dict(gd(s, 400), plan_seed=seed) for seed in (0, 1) for s in (4, 5, 8, 10, 20, 40)]  # rule 6


def gd_check():
    """Rule 6: the gradient's split between starts and iterations at budget 1, two planner seeds."""
    OUT.mkdir(parents=True, exist_ok=True)
    conds = {name(g): [dict(H=H, **FROZEN, **g) for H in HORIZONS] for g in GD_BUDGET1}
    res = sweep([c for cs in conds.values() for c in cs])
    rep = ["", "## Règle 6 : gradient au budget 1, départs contre itérations, graines 0 et 1", "",
           "| Planificateur | Graine | " + " | ".join(f"Tenu H = {H}" for H in HORIZONS) + " | Tenu /80 | Levé /80 |",
           "| --- " * 8 + "|"]
    for g in GD_BUDGET1:
        cs = conds[name(g)]
        rep.append(f"| {label(g)} | {g['plan_seed']} | " + " | ".join(f"{count(res, [c])}/20" for c in cs) +
                   f" | {count(res, cs)} | {count(res, cs, 'lifted')} |")
    with open(REPORT, "a") as f:
        f.write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    import sys
    {"niveaux": levels, "gradient": gd_check}.get(sys.argv[1] if sys.argv[1:] else "", main)()
