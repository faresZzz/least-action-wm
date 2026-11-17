"""The quote of J1 and the estimate of J2, from the L40S timings of `modal_train.py --devis` (closing J0).

    uv run python scripts/j0_devis.py      # reads runs/j0_devis/devis_gpu.json, writes runs/j0_devis/devis.json

Rule written before the timing: JOURNAL.md, 2026-11-17, « devis ».
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from least_action_wm.planning.frozen import CEM, CEM_LEHAMI, GD, GRASP, LAMBDAS
from least_action_wm.run.devis import episode_seconds, primitives

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "j0_devis"
PRICE = 2.27                      # $/h, L40S + 4 cores + 16 GB (JOURNAL, 16/11)
EPOCHS = 35
J0_EPOCH = {"a0q": 120.0, "b0s": 145.0}           # real J0 epochs on L40S (s)
BENCH_TO_REAL = {"b0s": 145 / 137, "a0q": 120 / 88}  # real / one timed epoch, J0
HORIZONS, SEEDS, MARGIN = (9, 21, 42, 81), 5, 1.5
LEVEL1 = {"GD": GD["1"], "CEM": CEM["1"], "GRASP": GRASP["1"], "CEM LeHami": CEM_LEHAMI}


def load():
    d = json.loads((RUN / "devis_gpu.json").read_text())
    times = {arm: {k: {ast.literal_eval(kk) if k != "block" else int(kk): v for kk, v in t.items()}
                   for k, t in tt.items() if k != "oom"} for arm, tt in d["times"].items()}
    log = (RUN / "J1_b3f_s0.log").read_text(errors="replace")  # the epoch timed at 12 h 22 (first launch)
    m = re.search(r"\] done in ([\d.]+)\s*s", log)
    return d, times, float(m.group(1))


def condition_hours(prims, setting, H):
    roll, block = prims
    return episode_seconds(setting, H, roll, block) / 3600


def main():
    d, times, b3f_epoch = load()
    prims = {arm: primitives(t) for arm, t in times.items()}
    out = {"b3f_epoch_timed_s": b3f_epoch, "gpu_seconds": d["seconds"]}

    # ---- training ----
    epoch = dict(J0_EPOCH, b3f=b3f_epoch * BENCH_TO_REAL["b0s"])
    train_h = {arm: EPOCHS * s / 3600 for arm, s in epoch.items()}
    train_h_pess_b3f = EPOCHS * b3f_epoch * BENCH_TO_REAL["a0q"] / 3600
    j1_train_h = SEEDS * sum(train_h.values())
    out["train_h_per_run"] = train_h
    out["j1_train"] = {"h": j1_train_h, "usd": j1_train_h * PRICE,
                       "usd_pessimistic_b3f": SEEDS * (train_h["a0q"] + train_h["b0s"] + train_h_pess_b3f) * PRICE}

    # ---- J1 evaluation: 15 models x 4 planners x 4 horizons x 2 lambdas, one condition = 20 episodes ----
    per_cond = {arm: {p: {H: condition_hours(prims[arm], s, H) for H in HORIZONS} for p, s in LEVEL1.items()}
                for arm in prims}
    out["condition_hours_level1"] = per_cond
    main_h = SEEDS * len(LAMBDAS) * sum(sum(v.values()) for arm in per_cond for v in per_cond[arm].values())
    lv = {lvl: {"GD": GD[lvl], "CEM": CEM[lvl], "GRASP": GRASP[lvl]} for lvl in ("¼", "4")}
    levels = {p: SEEDS * sum(condition_hours(prims[arm], lv[lvl][p], H)
                             for arm in prims for lvl in lv for H in HORIZONS) for p in ("GD", "CEM", "GRASP")}
    lev_min, lev_max = levels["GD"], sum(levels.values())
    out["j1_eval"] = {"main_h": main_h, "levels_min_h": lev_min, "levels_max_h": lev_max,
                      "h_min": MARGIN * (main_h + lev_min), "h_max": MARGIN * (main_h + lev_max)}
    out["j1_eval"].update(usd_min=out["j1_eval"]["h_min"] * PRICE, usd_max=out["j1_eval"]["h_max"] * PRICE)
    out["j1_total_usd"] = {"min": out["j1_train"]["usd"] + out["j1_eval"]["usd_min"],
                           "max": out["j1_train"]["usd_pessimistic_b3f"] + out["j1_eval"]["usd_max"]}

    # ---- J2 estimate: 62 trainings at b0s's price; GD and CEM, budget 1, lambda 0.1, 4 motors x 4 horizons ----
    kinds = {"a0q": 18 + 9 + 6 + 10, "b0s": 9 + 10}  # friction (2 LeHami arms + LeWM) x 9, dose, controls, sizes
    j2_train_h = 62 * train_h["b0s"]
    j2_eval_h = MARGIN * sum(n * 4 * sum(condition_hours(prims[arm], LEVEL1[p], H) for p in ("GD", "CEM")
                                         for H in HORIZONS) for arm, n in kinds.items())
    out["j2"] = {"train_h": j2_train_h, "eval_h": j2_eval_h, "usd": (j2_train_h + j2_eval_h) * PRICE}
    (RUN / "devis.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "condition_hours_level1"}, indent=1, default=float))
    for arm, v in per_cond.items():
        print(arm, {p: {H: round(h * 60, 1) for H, h in hs.items()} for p, hs in v.items()}, "(minutes / condition)")


if __name__ == "__main__":
    main()
