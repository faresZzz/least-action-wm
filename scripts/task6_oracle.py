"""Task 6: closed loop on the oracle. Cost shape (rule 2), planner tuning (rule 1), noisy oracle (rule 3), lambda = 0,
floors, gap to the optimum. Rules written before any run: JOURNAL.md, 2026-11-16 (with the amendment on their order).

Run: .venv/bin/python scripts/task6_oracle.py   (raw episodes cached in runs/task6/, summary in reports/task6_oracle.md)
"""
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from least_action_wm.envs.pendulum import simulate
from least_action_wm.metrics.episode import measure
from least_action_wm.optimum.casadi_pendulum import optimum
from least_action_wm.run import closed_loop as cl

OUT, REPORT = Path("runs/task6"), Path("reports/task6_oracle.md")
HORIZONS = (9, 21, 42, 81)
PROVISIONAL = dict(lr=0.4, iters=(100, 30), optimizer="adam")
GRID = [dict(lr=lr, iters=it, optimizer="adam") for lr in (0.1, 0.2, 0.4, 0.8)
        for it in ((50, 15), (100, 30), (200, 60))] + [dict(lr=1.0, iters=(100, 30), optimizer="lbfgs")]


def name(c):
    return "_".join(f"{k}-{v[0]}-{v[1]}" if isinstance(v, tuple) else f"{k}-{v}" for k, v in sorted(c.items()))


def job(c):
    torch.set_num_threads(1)
    f = OUT / f"{name(c)}.npz"
    if not f.exists():
        S, U = cl.run(**c)
        np.savez(f, S=S, U=U)
    d = np.load(f)
    return [measure(s, u) for s, u in zip(d["S"], d["U"])]


def sweep(conds):
    with Pool(max(1, os.cpu_count() - 2)) as p:
        return dict(zip(map(name, conds), p.map(job, conds)))


def count(res, conds, k="held"):
    return sum(m[k] for c in conds for m in res[name(c)])


def floors():
    """Zero torque and uniform random block torques (seed 2), same starts and free frames as the closed loop."""
    rng, out = np.random.default_rng(2), {}
    x0 = [simulate(th, om, 1.0, 1.0, 0.1, cl.FREE + 1, np.zeros(cl.FREE + 1))[-1] for th, om in cl.start_states()]
    for kind in ("zero", "random"):
        ms = []
        for th, om in x0:
            u = np.zeros(cl.EPISODE) if kind == "zero" else \
                np.repeat(rng.uniform(-cl.U_MAX, cl.U_MAX, cl.EPISODE // 3), 3)
            ms.append(measure(simulate(th, om, 1.0, 1.0, 0.1, cl.EPISODE + 1, np.append(u, 0.0)), u))
        out[kind] = ms
    return out


def gap_to_optimum(c):
    """Effort / optimum and detour for each lifted episode: same start, same arrival frame, both sides of upright."""
    d, rows = np.load(OUT / f"{name(c)}.npz"), []
    for s, u in zip(d["S"], d["U"]):
        m = measure(s, u)
        if not m["lifted"]:
            continue
        n = int(round(m["t_lift"] / 0.1))
        # the optimum's box is pi +- 0.1: the mirrored start covers an arrival at -pi
        opts = [o for sg in (1, -1) if (o := optimum(n, theta0=sg * float(s[0, 0]), omega0=sg * float(s[0, 1])))]
        if not opts:
            rows.append(dict(ratio=None, detour=None))
            continue
        o = min(opts, key=lambda o: o.effort)
        rows.append(dict(ratio=m["effort"] / o.effort, detour=m["half_waves"] - measure(o.states.T, o.torques)["half_waves"]))
    return rows


def line(label, ms):
    eff = [m["effort"] for m in ms if m["lifted"]]
    modes = {k: sum(m["mode"] == k for m in ms) for k in ("still", "approached", "other")}
    return (f"| {label} | {sum(m['lifted'] for m in ms)}/{len(ms)} | {sum(m['held'] for m in ms)}/{len(ms)} | "
            f"{np.median(eff) if eff else float('nan'):.1f} | {np.mean([m['energy_share'] for m in ms]):.2f} | "
            f"{modes['still']}/{modes['approached']}/{modes['other']} |")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = ["# Tâche 6 : boucle fermée sur l'oracle", "",
           "Règles : JOURNAL.md, 16/11. Colonnes : levé, tenu, effort médian des levés (N²·m²·s), part moyenne de "
           "l'énergie du sommet, échecs immobile/approché/autre.", ""]
    head = ["| Condition | Levé | Tenu | Effort | Énergie | Échecs |", "| --- | --- | --- | --- | --- | --- |"]

    # rule 2 first (amendment): the cost shape, provisional settings
    shapes = {s: [dict(H=H, shape=s, **PROVISIONAL) for H in HORIZONS] for s in cl.SHAPES}
    res = sweep([c for cs in shapes.values() for c in cs])
    score = {s: (count(res, cs), count(res, cs, "lifted"), s == "fixed") for s, cs in shapes.items()}
    shape = max(score, key=score.get)
    rep += ["## Règle 2 : forme du coût (pas 0,4, itérations (100, 30), λ = 0,1, sans bruit)", ""] + head
    rep += [line(f"{s}, H = {c['H']}", res[name(c)]) for s, cs in shapes.items() for c in cs]
    rep += ["", f"Tenu sur 80 épisodes : {', '.join(f'{s} {v[0]}' for s, v in score.items())}. **Retenue : {shape}.**", ""]

    # rule 1 on the chosen shape
    grid = {name(g): [dict(H=H, shape=shape, **g) for H in HORIZONS] for g in GRID}
    res.update(sweep([c for cs in grid.values() for c in cs]))
    gscore = {k: (count(res, cs), -cs[0]["iters"][0], -cs[0]["lr"]) for k, cs in grid.items()}
    best_key = max(gscore, key=gscore.get)
    best = {k: v for k, v in grid[best_key][0].items() if k in ("lr", "iters", "optimizer")}
    rep += [f"## Règle 1 : réglage du planificateur (forme {shape}, λ = 0,1, sans bruit)", "",
            "| Réglage | Tenu /80 | Levé /80 |", "| --- | --- | --- |"]
    rep += [f"| {g['optimizer']} pas {g['lr']}, itérations {g['iters']} | {count(res, grid[name(g)])} | "
            f"{count(res, grid[name(g)], 'lifted')} |" for g in GRID]
    rep += ["", f"**Retenu : {best['optimizer']}, pas {best['lr']}, itérations {best['iters']}.**", ""]

    # rule 3, lambda = 0, floors
    # noise 0 keeps no noise key, so it reuses the cached grid run of the chosen setting
    final = {f"bruit {s} rad": [dict(H=H, shape=shape, **({"noise": s} if s else {}), **best) for H in HORIZONS]
             for s in (0.0, 0.011, 0.068)}
    final["λ = 0"] = [dict(H=H, shape=shape, lam=0.0, **best) for H in HORIZONS]
    res.update(sweep([c for cs in final.values() for c in cs]))
    held068 = [sum(m["held"] for m in res[name(c)]) for c in final["bruit 0.068 rad"]]
    level = "tenu" if max(held068) >= 5 else "à reposer à Captain"
    rep += ["## Règle 3 : oracle bruité et λ = 0 (réglage et forme retenus)", ""] + head
    rep += [line(f"{k}, H = {c['H']}", res[name(c)]) for k, cs in final.items() for c in cs]
    fl = floors()
    rep += [line(f"plancher : couple {k}", fl[k0]) for k0, k in (("zero", "nul"), ("random", "au hasard"))]
    rep += ["", f"Tenu à 0,068 rad par horizon : {held068}. **Niveau du chiffre de tête : {level}.**", ""]

    # gap to the optimum and detour on the chosen noise-free condition
    rep += ["## Écart à l'optimum (sans bruit)", "", "| Condition | Levés comparés | Effort / optimum (médiane) | "
            "Détour (médiane, demi-oscillations) |", "| --- | --- | --- | --- |"]
    gaps = {}
    for k in ("bruit 0.0 rad", "λ = 0"):
        for c in final[k]:
            rows = [r for r in gap_to_optimum(c) if r["ratio"] is not None]
            gaps[f"{k}, H = {c['H']}"] = rows
            if rows:
                rep.append(f"| {k}, H = {c['H']} | {len(rows)} | {np.median([r['ratio'] for r in rows]):.2f} | "
                           f"{np.median([r['detour'] for r in rows]):.0f} |")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(rep) + "\n")
    json.dump(dict(shape=shape, planner=best, headline_level=level, held_068=held068),
              open(OUT / "frozen.json", "w"), indent=1)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
