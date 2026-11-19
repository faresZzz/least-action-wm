"""J1 analysis on the Mac (rules: JOURNAL.md, 2026-11-18, « analyse de J1 », R0 to R7, commit 592d6bd).

    .venv/bin/python scripts/j1_analyse.py     # -> runs/j1_analyse/summary.json, reports/j1_analyse/tables.md

Reads the 600 conditions gathered in runs/j1_eval/eval_j1/, the oracle and the probes of scripts/j1_long.py when
they are on disk (missing ones are reported as missing), and caches the CasADi optima in runs/j1_analyse/optima.json.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from least_action_wm.envs.pendulum import simulate
from least_action_wm.metrics import j1
from least_action_wm.metrics.episode import measure
from least_action_wm.optimum.casadi_pendulum import optimum
from least_action_wm.run import closed_loop as cl
from least_action_wm.run import eval_j1

ROOT = Path(__file__).resolve().parents[1]
EVAL, OUT, REP = ROOT / "runs" / "j1_eval" / "eval_j1", ROOT / "runs" / "j1_analyse", ROOT / "reports" / "j1_analyse"
ARMS, SEEDS, PLANNERS = ("a0q", "b0s", "b3f"), tuple(range(5)), ("gd", "cem", "cem_lehami", "grasp")
HS, LAMS = eval_j1.HORIZONS, (0.0, 0.1)
NAMES = {"a0q": "LeHami", "b0s": "LeWM b0s", "b3f": "LeWM b3f", "oracle": "oracle"}
PNAMES = {"gd": "gradient", "cem": "CEM même budget", "cem_lehami": "CEM de LeHami", "grasp": "GRASP"}


def key(planner, level, H, lam):
    return f"{planner}|{level}|{H}|{lam:g}"


# ---- R0 ----
def episodes():
    recs = {(r["arm"], r["seed"], r["name"]): r for r in map(json.loads, (EVAL / "conditions.jsonl").open())}
    E = {}
    for arm in ARMS:
        for seed in SEEDS:
            for c in eval_j1.conditions(arm, seed, (0.1,)):
                d = np.load(EVAL / f"{arm}_s{seed}" / f"{c.name}.npz")
                ms = [measure(s, u) for s, u in zip(d["S"], d["U"])]
                r = recs[(arm, seed, c.name)]
                assert sum(m["held"] for m in ms) == r["held"] and sum(m["lifted"] for m in ms) == r["lifted"], c
                E[(arm, seed, key(c.planner, c.level, c.H, c.lam))] = dict(ms=ms, gpu_s=r["gpu_s"], steps=r["steps"])
    return E


# ---- R2 ----
def floors():
    x0 = [simulate(th, om, 1.0, 1.0, 0.1, cl.FREE + 1, np.zeros(cl.FREE + 1))[-1] for th, om in cl.start_states()]
    out = {}
    for kind, seeds in (("zero", [None]), ("random", range(2, 12))):
        held, lifted = [], []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            ms = []
            for th, om in x0:
                u = np.zeros(cl.EPISODE) if sd is None else np.repeat(rng.uniform(-cl.U_MAX, cl.U_MAX, cl.EPISODE // 3), 3)
                ms.append(measure(simulate(th, om, 1.0, 1.0, 0.1, cl.EPISODE + 1, np.append(u, 0.0)), u))
            held.append(sum(m["held"] for m in ms))
            lifted.append(sum(m["lifted"] for m in ms))
        out[kind] = dict(held_mean=float(np.mean(held)), lifted_mean=float(np.mean(lifted)), held=held, lifted=lifted)
    return out


# ---- R3 ----
def oracle():
    out, missing = {}, []
    for c in eval_j1.conditions("oracle", 0, (0.1,)):
        f = OUT / "oracle" / f"{c.name}.npz"
        if not f.exists():
            missing.append(c.name)
            continue
        d = np.load(f)
        ms = [measure(s, u) for s, u in zip(d["S"], d["U"])]
        out[key(c.planner, c.level, c.H, c.lam)] = dict(held=sum(m["held"] for m in ms),
                                                         lifted=sum(m["lifted"] for m in ms), ms=ms)
    return out, missing


def count(E, arm, k, what="held"):
    return [sum(m[what] for m in E[(arm, s, k)]["ms"]) for s in SEEDS]


# ---- R1 ----
def gate(E):
    main = {(arm, p, H, lam): count(E, arm, key(p, "1", H, lam)) for arm in ARMS for p in PLANNERS for H in HS
            for lam in LAMS}
    levels = {(arm, f"{p} b{lv}", H, 0.1): count(E, arm, key(p, lv, H, 0.1)) for arm in ARMS for p in ("gd", "cem")
              for lv in ("¼", "4") for H in (42, 81)}
    def strk(g):
        return dict(open=g["open"], best={"|".join(k): v for k, v in g["best"].items()},
                    passing={"|".join(k): v for k, v in g["passing"].items()})
    g, gl = strk(j1.gate(main)), strk(j1.gate(levels))
    return dict(main=g, levels=gl, table={f"{a}|{p}|{H}|{lam:g}": v for (a, p, H, lam), v in main.items()},
                table_levels={f"{a}|{p}|{H}|{lam:g}": v for (a, p, H, lam), v in levels.items()})


# ---- R4 ----
def aff1(E, twin="b0s", lam=0.1, what="held"):
    out = {}
    for H in HS:
        a_gd, b_gd = count(E, "a0q", key("gd", "1", H, lam), what), count(E, twin, key("gd", "1", H, lam), what)
        a_c, b_c = count(E, "a0q", key("cem", "1", H, lam), what), count(E, twin, key("cem", "1", H, lam), what)
        r = j1.aff1(a_gd, b_gd, a_c, b_c)
        r["cells"] = dict(a_gd=a_gd, b_gd=b_gd, a_cem=a_c, b_cem=b_c)
        for p in ("grasp", "cem_lehami"):
            ga = np.subtract(count(E, "a0q", key(p, "1", H, lam), what), count(E, twin, key(p, "1", H, lam), what))
            r[f"gap_{p}"], r[f"ci_{p}"] = ga.tolist(), j1.student(ga)
        out[H] = r
    head = out[81]
    readable = j1.readable_aff1(sum(head["cells"].values(), []))
    words = j1.aff1_reading(head["ci_D"], head["ci_cem"], [out[9]["ci_gd"], out[21]["ci_gd"]]) if readable else []
    return dict(by_H=out, readable=readable, words=words)


# ---- R5 ----
class Optima:
    """CasADi optimum per (start, arrival frame), best of both signs (task 6 gap_to_optimum), cached on disk."""

    def __init__(self, path=OUT / "optima.json"):
        self.path = path
        self.c = json.loads(path.read_text()) if path.exists() else {}
        self.x0 = [simulate(th, om, 1.0, 1.0, 0.1, cl.FREE + 1, np.zeros(cl.FREE + 1))[-1] for th, om in cl.start_states()]

    def get(self, e, n):
        k = f"{e}_{n}"
        if k not in self.c:
            x = self.x0[e]
            opts = [o for sg in (1, -1) if (o := optimum(n, theta0=sg * float(x[0]), omega0=sg * float(x[1])))]
            if opts:
                o = min(opts, key=lambda o: o.effort)
                self.c[k] = dict(effort=o.effort, half_waves=measure(o.states.T, o.torques)["half_waves"],
                                 pump_share=measure(o.states.T, o.torques)["pump_share"])
            else:
                self.c[k] = None
            self.path.write_text(json.dumps(self.c))
        return self.c[k]


def ratio(m, e, opt):
    if not m["lifted"]:
        return None
    o = opt.get(e, int(round(m["t_lift"] / 0.1)))
    return None if o is None else m["effort"] / o["effort"]


def aff2(E, opt, planner="gd", twin="b0s", H=42, lam=0.1):
    k, per_seed, detail = key(planner, "1", H, lam), [], []
    for s in SEEDS:
        ma, mb = E[("a0q", s, k)]["ms"], E[(twin, s, k)]["ms"]
        common = [e for e in range(20) if ma[e]["lifted"] and mb[e]["lifted"]]
        ra, rb = [ratio(ma[e], e, opt) for e in common], [ratio(mb[e], e, opt) for e in common]
        per_seed.append(j1.aff2_seed(ra, rb))
        detail.append(dict(seed=s, common=common, ratio_a=ra, ratio_b=rb, no_optimum=sum(r is None for r in ra + rb),
                           pump_a=[ma[e]["pump_share"] for e in common], pump_b=[mb[e]["pump_share"] for e in common],
                           waves_a=[ma[e]["half_waves"] for e in common], waves_b=[mb[e]["half_waves"] for e in common]))
    return dict(**j1.aff2(per_seed), per_seed=per_seed, detail=detail)


def lifted_ratios(E, opt, arm, k):
    """Effort / optimum of every lifted episode of a condition, all seeds (descriptive)."""
    return [r for s in SEEDS for e, m in enumerate(E[(arm, s, k)]["ms"]) if (r := ratio(m, e, opt)) is not None]


# ---- R6 ----
def probes():
    out, missing = {}, []
    for arm in ARMS:
        for s in SEEDS:
            f = OUT / "probes" / f"{arm}_s{s}.json"
            if not f.exists():
                missing.append(f"{arm}_s{s}")
                continue
            r = json.loads(f.read_text())
            st = r["starts"]
            cos_by_age = np.array([x["fid_cos"] for x in st])  # (20 starts, 14 ages, oldest first)
            out[f"{arm}_s{s}"] = dict(
                probe_val=r["probe_val"], readable=r["readable"],
                fid_median=float(np.median(cos_by_age)), fid_per_start=np.median(cos_by_age, 1).tolist(),
                fid_by_age=np.median(cos_by_age, 0).tolist(), ages=st[0]["fid_age"],
                gram81_zero=float(np.median([x["gram81_zero"]["ratio_trace"] for x in st])),
                gram81_random=float(np.median([x["gram81_random"]["ratio_trace"] for x in st])),
                climb=j1.final_climb([x["max_gap"] for x in st], [x["first_over_half_pi"] for x in st]),
                gap_by_frame=np.median(np.array([x["gap"] for x in st]), 0).tolist())
    return out, missing


# ---- tables ----
def fmt(v):
    return "—" if v is None or (isinstance(v, float) and v != v) else f"{v:.2f}" if isinstance(v, float) else str(v)


def ci_txt(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f} ; {ci['hi']:+.1f}]" if ci["lo"] == ci["lo"] else f"{ci['mean']:+.1f}"


def tables(S):
    L = ["# J1 : tableaux de l'analyse (générés par scripts/j1_analyse.py)", ""]
    L += ["## Tenus sur 20, par graine (0 à 4) et en moyenne, budget de base", "",
          "| Bras | Planificateur | λ | H = 9 | H = 21 | H = 42 | H = 81 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    T = S["gate"]["table"]
    for arm in ARMS:
        for p in PLANNERS:
            for lam in LAMS:
                cells = [T[f"{arm}|{p}|{H}|{lam:g}"] for H in HS]
                L.append(f"| {NAMES[arm]} | {PNAMES[p]} | {lam:g} | "
                         + " | ".join(f"{np.mean(c):.1f} ({','.join(map(str, c))})" for c in cells) + " |")
    if S["oracle"]:
        L += ["", "## Oracle (plafond, jamais un résultat) : tenus / levés sur 20", "",
              "| Planificateur | λ | H = 9 | H = 21 | H = 42 | H = 81 |", "| --- | --- | --- | --- | --- | --- |"]
        for p in PLANNERS:
            for lam in LAMS:
                L.append(f"| {PNAMES[p]} | {lam:g} | " + " | ".join(
                    f"{S['oracle'][key(p, '1', H, lam)]['held']}/{S['oracle'][key(p, '1', H, lam)]['lifted']}"
                    if key(p, "1", H, lam) in S["oracle"] else "—" for H in HS) + " |")
    f = S["floors"]
    L += ["", f"Planchers (R2) : couple nul, tenus {f['zero']['held_mean']:.0f}/20, levés {f['zero']['lifted_mean']:.0f}/20 ; "
          f"couples au hasard (10 tirages), tenus {f['random']['held_mean']:.2f}/20, levés {f['random']['lifted_mean']:.2f}/20.", ""]
    L += ["## Levés sur 20 (moyenne des graines), budget de base", "",
          "| Bras | Planificateur | λ | H = 9 | H = 21 | H = 42 | H = 81 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        for p in PLANNERS:
            for lam in LAMS:
                L.append(f"| {NAMES[arm]} | {PNAMES[p]} | {lam:g} | " + " | ".join(
                    f"{np.mean(S['lifted'][f'{arm}|{p}|{H}|{lam:g}']):.1f}" for H in HS) + " |")
    L += ["", "## Niveaux de budget (λ = 0,1) : tenus moyens, secondes de GPU par condition (médiane des graines)", "",
          "| Bras | Planificateur | Niveau | H = 42 | H = 81 |", "| --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        for p in ("gd", "cem"):
            for lv in ("¼", "1", "4"):
                L.append(f"| {NAMES[arm]} | {PNAMES[p]} | {lv} | " + " | ".join(
                    f"{np.mean(S['budget'][f'{arm}|{p}|{lv}|{H}']['held']):.1f} ({np.median(S['budget'][f'{arm}|{p}|{lv}|{H}']['gpu_s']):.0f} s)"
                    for H in (42, 81)) + " |")
    L += ["", "## Modes d'échec (tous les épisodes non levés, budget de base, λ = 0,1, toutes graines)", "",
          "| Bras | Planificateur | Immobile | Approché | Autre | Énergie max (médiane, part du sommet) |",
          "| --- | --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        for p in PLANNERS:
            mo = S["modes"][f"{arm}|{p}"]
            L.append(f"| {NAMES[arm]} | {PNAMES[p]} | {mo['still']} | {mo['approached']} | {mo['other']} | {mo['energy']:.2f} |")
    return "\n".join(L) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    E = episodes()
    S = {"floors": floors()}
    S["oracle"], S["oracle_missing"] = oracle()
    S["gate"] = gate(E)
    S["lifted"] = {f"{a}|{p}|{H}|{lam:g}": count(E, a, key(p, "1", H, lam), "lifted") for a in ARMS for p in PLANNERS
                   for H in HS for lam in LAMS}
    S["budget"] = {f"{a}|{p}|{lv}|{H}": dict(held=count(E, a, key(p, lv, H, 0.1)),
                                              gpu_s=[E[(a, s, key(p, lv, H, 0.1))]["gpu_s"] for s in SEEDS])
                   for a in ARMS for p in ("gd", "cem") for lv in ("¼", "1", "4") for H in (42, 81)}
    S["modes"] = {}
    for a in ARMS:
        for p in PLANNERS:
            ms = [m for H in HS for s in SEEDS for m in E[(a, s, key(p, "1", H, 0.1))]["ms"]]
            fail = [m for m in ms if not m["lifted"]]
            S["modes"][f"{a}|{p}"] = dict({k: sum(m["mode"] == k for m in fail) for k in ("still", "approached", "other")},
                                          energy=float(np.median([m["energy_share"] for m in ms])))
    S["aff1"] = {tw: {lam: aff1(E, tw, lam) for lam in LAMS} for tw in ("b0s", "b3f")}
    S["aff1_lifted"] = aff1(E, "b0s", 0.1, "lifted")
    opt = Optima()
    S["aff2"] = {f"{p}|{tw}": aff2(E, opt, p, tw) for p in ("gd", "cem") for tw in ("b0s", "b3f")}
    S["ratios_42"] = {f"{a}|{p}": lifted_ratios(E, opt, a, key(p, "1", 42, 0.1)) for a in ARMS for p in ("gd", "cem")}
    S["probes"], S["probes_missing"] = probes()
    S["held_gd42"] = {f"{a}_s{s}": sum(m["held"] for m in E[(a, s, key("gd", "1", 42, 0.1))]["ms"])
                      for a in ARMS for s in SEEDS}
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (REP / "tables.md").write_text(tables(S))
    g = S["gate"]["main"]
    print("gate open:", g["open"], g["passing"], "levels:", S["gate"]["levels"]["passing"])
    print("oracle missing", len(S["oracle_missing"]), "probes missing", len(S["probes_missing"]))


if __name__ == "__main__":
    main()
