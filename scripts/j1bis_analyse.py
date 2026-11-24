"""J1-bis closed-loop analysis on the Mac (rules written first: JOURNAL.md, 2026-11-24, E1 to E4, P1 and P2).

    .venv/bin/python scripts/j1bis_analyse.py   # -> runs/j1bis_analyse/summary.json, reports/j1bis_analyse/tables.md

Arms and where their 40 conditions live:
  V  = a0q  on the varied set        runs/j1bis_eval/J1b/eval_j1/a0q_s*
  VK = a0qK on the varied set        runs/j1bis_eval/J1b/eval_j1/a0qK_s*
  B  = b0s  on the varied set        runs/j1bis_eval/J1b/eval_j1/b0s_s*   (twin of V and VK)
  K  = a0qK on J1's set              runs/j1bis_eval/J1/eval_j1/a0qK_s*
  BJ1 = b0s of J1, seeds 0-2         runs/j1_eval/eval_j1/b0s_s*          (twin of K, evaluated in J1)
The readings are J1's pure functions (least_action_wm.metrics.j1), with 3 seeds instead of 5.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from least_action_wm.metrics import j1
from least_action_wm.metrics.episode import measure
from least_action_wm.run import eval_j1

ROOT = Path(__file__).resolve().parents[1]


def _j1_analyse():
    """scripts/j1_analyse.py (Optima, ratio, key, ci_txt, PNAMES), loaded by path: scripts/ is not a package."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("j1_analyse", ROOT / "scripts" / "j1_analyse.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


J = _j1_analyse()
OUT, REP = ROOT / "runs" / "j1bis_analyse", ROOT / "reports" / "j1bis_analyse"
SRC = {"V": ("runs/j1bis_eval/J1b/eval_j1", "a0q"), "VK": ("runs/j1bis_eval/J1b/eval_j1", "a0qK"),
       "B": ("runs/j1bis_eval/J1b/eval_j1", "b0s"), "K": ("runs/j1bis_eval/J1/eval_j1", "a0qK"),
       "BJ1": ("runs/j1_eval/eval_j1", "b0s")}
TWIN = {"V": "B", "VK": "B", "K": "BJ1"}
SEEDS, PLANNERS, HS, LAMS = (0, 1, 2), ("gd", "cem", "cem_lehami", "grasp"), eval_j1.HORIZONS, (0.0, 0.1)
NAMES = {"V": "V (a0q, jeu varié)", "VK": "VK (a0qK, jeu varié)", "B": "B (b0s, jeu varié)",
         "K": "K (a0qK, jeu J1)", "BJ1": "b0s de J1 (graines 0-2)"}


STAGE = {"runs/j1bis_eval/J1b/eval_j1": "J1b", "runs/j1bis_eval/J1/eval_j1": "J1", "runs/j1_eval/eval_j1": "J1"}


def pairs_ok(src, twin, lot):
    """lot = train.J1BIS. Each LeHami arm is read from the evaluation of the stage it was trained on, against a b0s
    twin trained on the same images (protocol of 24/11; K's twin is J1's b0s, outside the lot)."""
    def stage(b):
        return STAGE.get(src[b][0])
    trained = {a: {(r.stage, r.arm) for r in runs} for a, runs in lot.items()}
    return set(twin) == {"V", "VK", "K"} and all(
        trained[a] == {(stage(a), src[a][1])} and src[t][1] == "b0s" and stage(t) == stage(a)
        and (t == "BJ1" or trained.get(t) == {(stage(t), "b0s")}) for a, t in twin.items())


def episodes(arms=tuple(SRC)):
    E, missing = {}, []
    for bras in arms:
        folder, arm = ROOT / SRC[bras][0], SRC[bras][1]
        if not (folder / "conditions.jsonl").exists():
            missing.append(f"{bras} (pas encore évalué)")
            continue
        recs = {(r["arm"], r["seed"], r["name"]): r for r in map(json.loads, (folder / "conditions.jsonl").open())}
        for seed in SEEDS:
            for c in eval_j1.conditions(arm, seed, (0.1,)):
                f = folder / f"{arm}_s{seed}" / f"{c.name}.npz"
                if not f.exists():
                    missing.append(f"{bras}_s{seed}/{c.name}")
                    continue
                d = np.load(f)
                ms = [measure(s, u) for s, u in zip(d["S"], d["U"])]
                r = recs[(arm, seed, c.name)]
                assert sum(m["held"] for m in ms) == r["held"] and sum(m["lifted"] for m in ms) == r["lifted"], f
                E[(bras, seed, J.key(c.planner, c.level, c.H, c.lam))] = dict(ms=ms, gpu_s=r["gpu_s"])
    return E, missing


def count(E, bras, k, what="held"):
    return [sum(m[what] for m in E[(bras, s, k)]["ms"]) for s in SEEDS]


def e1(E, arms):
    main = {(a, p, H, lam): count(E, a, J.key(p, "1", H, lam)) for a in arms for p in PLANNERS for H in HS for lam in LAMS}
    g = j1.gate(main)
    return dict(table={f"{a}|{p}|{H}|{lam:g}": v for (a, p, H, lam), v in main.items()},
                best={"|".join(k): v for k, v in g["best"].items()},
                plans={a: any(b["mean"] >= j1.GATE for (x, _), b in g["best"].items() if x == a) for a in arms})


def e2(E, bras, what="held"):
    tw, out = TWIN[bras], {}
    for p in PLANNERS:
        for H in HS:
            k = J.key(p, "1", H, 0.1)
            d = np.subtract(count(E, bras, k, what), count(E, tw, k, what))
            ci = j1.student(d)
            out[f"{p}|{H}"] = dict(d=d.tolist(), ci=ci, side=j1.side(ci))
    head = out["gd|81"]["side"]
    return dict(by=out, reading={"+": "mieux que le jumeau", "-": "moins bien que le jumeau"}.get(head, "pas d'écart lisible"))


def e3(E, bras, what="held"):
    tw, out = TWIN[bras], {}
    for H in HS:
        k_gd, k_c = J.key("gd", "1", H, 0.1), J.key("cem", "1", H, 0.1)
        r = j1.aff1(count(E, bras, k_gd, what), count(E, tw, k_gd, what), count(E, bras, k_c, what), count(E, tw, k_c, what))
        r["cells"] = dict(a_gd=count(E, bras, k_gd, what), b_gd=count(E, tw, k_gd, what),
                          a_cem=count(E, bras, k_c, what), b_cem=count(E, tw, k_c, what))
        out[H] = r
    head = out[81]
    readable = j1.readable_aff1(sum(head["cells"].values(), []))
    words = j1.aff1_reading(head["ci_D"], head["ci_cem"], [out[9]["ci_gd"], out[21]["ci_gd"]]) if readable else []
    return dict(by_H=out, readable=readable, words=words)


def e4(E, opt, bras, planner="gd", H=42):
    tw, k, per_seed, detail = TWIN[bras], J.key(planner, "1", H, 0.1), [], []
    for s in SEEDS:
        ma, mb = E[(bras, s, k)]["ms"], E[(tw, s, k)]["ms"]
        common = [e for e in range(20) if ma[e]["lifted"] and mb[e]["lifted"]]
        ra, rb = [J.ratio(ma[e], e, opt) for e in common], [J.ratio(mb[e], e, opt) for e in common]
        per_seed.append(j1.aff2_seed(ra, rb))
        detail.append(dict(seed=s, common=common, ratio_a=ra, ratio_b=rb))
    return dict(**j1.aff2(per_seed), per_seed=per_seed, detail=detail)


def tables(S):
    L = ["# J1-bis : tableaux de l'analyse en boucle fermée (générés par scripts/j1bis_analyse.py)", "",
         "Règles écrites avant : JOURNAL.md, 24/11, E1 à E4, P1 et P2. Tenus sur 20 départs, graines 0, 1, 2.", ""]
    if S["missing"]:
        L += [f"**Conditions manquantes : {len(S['missing'])}** (premières : {', '.join(S['missing'][:5])})", ""]
    L += ["## Tenus sur 20, budget de base (moyenne, puis par graine)", "",
          "| Bras | Planificateur | λ | H = 9 | H = 21 | H = 42 | H = 81 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    T = S["e1"]["table"]
    for a in S["arms"]:
        for p in PLANNERS:
            for lam in LAMS:
                L.append(f"| {NAMES[a]} | {J.PNAMES[p]} | {lam:g} | " + " | ".join(
                    f"{np.mean(c):.1f} ({','.join(map(str, c))})" for c in (T[f"{a}|{p}|{H}|{lam:g}"] for H in HS)) + " |")
    L += ["", "## E1 : meilleure condition par bras et planificateur (choix optimiste sur 8 conditions)", "",
          "| Bras | Planificateur | Moyenne | H | λ | Graines à 5 ou plus |", "| --- | --- | --- | --- | --- | --- |"]
    for kk, b in S["e1"]["best"].items():
        a, p = kk.split("|")
        L.append(f"| {NAMES[a]} | {J.PNAMES[p]} | {b['mean']:.2f} | {b['H']} | {b['lam']:g} | {b['seeds_at_gate']} |")
    L += ["", "Planifie (au moins une condition à 5) : "
          + " ; ".join(f"{NAMES[a]} {'oui' if v else 'non'}" for a, v in S["e1"]["plans"].items()), ""]
    for bras in TWIN:
        if bras not in S["e2"]:
            continue
        L += [f"## {NAMES[bras]} contre {NAMES[TWIN[bras]]}", "",
              f"E2 (GD, H = 81, λ = 0,1) : **{S['e2'][bras]['reading']}**. Écart tenu (bras − jumeau), moyenne [intervalle à 95 %] :", "",
              "| Planificateur | H = 9 | H = 21 | H = 42 | H = 81 |", "| --- | --- | --- | --- | --- |"]
        for p in PLANNERS:
            L.append(f"| {J.PNAMES[p]} | " + " | ".join(J.ci_txt(S["e2"][bras]["by"][f"{p}|{H}"]["ci"]) for H in HS) + " |")
        r3 = S["e3"][bras]
        L += ["", f"E3 (mémoire, H = 81) : {'lisible' if r3['readable'] else 'non lisible (aucun épisode tenu dans les 12 cases)'}"
              + (f", D = {J.ci_txt(r3['by_H'][81]['ci_D'])}, mots : {', '.join(r3['words']) or 'aucun'}" if r3["readable"] else ""),
              f"E4 (moindre action, GD, H = 42) : " + (f"rapport d'effort {S['e4'][bras]['ratio']:.2f} [{S['e4'][bras]['lo']:.2f} ; {S['e4'][bras]['hi']:.2f}]"
              if S["e4"][bras]["readable"] else f"non lisible ({S['e4'][bras]['n']} graine(s) utilisable(s) sur 3)"), ""]
    p2 = S["p2"]
    L += ["## P2 : GD, H = 81, λ = 0,1, tenus moyens", "", " ; ".join(f"{NAMES[a]} {v:.2f}" for a, v in p2.items()), ""]
    return "\n".join(L).rstrip("\n") + "\n"


def main():
    from least_action_wm.run.train import J1BIS
    assert pairs_ok(SRC, TWIN, J1BIS)
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    cache = OUT / "optima.json"
    if not cache.exists() and (J.OUT / "optima.json").exists():
        shutil.copy(J.OUT / "optima.json", cache)  # same starts, same pendulum (1 kg, 1 m): J1's optima still hold
    E, missing = episodes()
    arms = [a for a in SRC if all((a, s, J.key("gd", "1", 81, 0.1)) in E for s in SEEDS)]
    S = {"missing": missing, "arms": arms, "e1": e1(E, arms)}
    ready = [b for b in TWIN if b in arms and TWIN[b] in arms]
    opt = J.Optima(cache)
    S["e2"] = {b: e2(E, b) for b in ready}
    S["e2_lifted"] = {b: e2(E, b, "lifted") for b in ready}
    S["e3"] = {b: e3(E, b) for b in ready}
    S["e4"] = {b: e4(E, opt, b) for b in ready}
    S["p2"] = {a: float(np.mean(count(E, a, J.key("gd", "1", 81, 0.1)))) for a in arms}
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (REP / "tables.md").write_text(tables(S))
    print("arms read:", arms, "missing conditions:", len(missing))
    print("plans:", S["e1"]["plans"])
    print({b: S["e2"][b]["reading"] for b in ready})


if __name__ == "__main__":
    main()
