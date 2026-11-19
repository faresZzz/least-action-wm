"""Readings of J1 (rules: JOURNAL.md, 2026-11-18, « analyse de J1 », R1, R4, R5, R6c). Pure functions on counts and
ratios, so each reading is tested on its own (tests/test_j1.py), both ways."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

GATE = 5  # episodes held out of 20, mean over seeds (protocol, J1 gate)


def student(values, level=0.95):
    """Mean and Student interval of paired differences (one value per seed). Fewer than 2 values: no interval."""
    v = np.asarray(values, float)
    n = len(v)
    if n < 2:
        return dict(n=n, mean=float(v.mean()) if n else math.nan, lo=math.nan, hi=math.nan)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return dict(n=n, mean=float(v.mean()), lo=float(v.mean() - half), hi=float(v.mean() + half))


def side(ci):
    """'+' if the interval lies entirely above 0, '-' entirely below, '0' if it contains 0 (or is undefined)."""
    if not (ci["lo"] == ci["lo"]):  # nan
        return "0"
    return "+" if ci["lo"] > 0 else "-" if ci["hi"] < 0 else "0"


def gate(held):
    """held: {(arm, planner, H, lam): [held per seed]} -> passing conditions (mean >= GATE), best per couple."""
    best = {}
    for (arm, planner, H, lam), v in held.items():
        mean = float(np.mean(v))
        k = (arm, planner)
        if k not in best or mean > best[k]["mean"]:
            best[k] = dict(mean=mean, H=H, lam=lam, seeds_at_gate=int(np.sum(np.asarray(v) >= GATE)))
    passing = {k: b for k, b in best.items() if b["mean"] >= GATE}
    return dict(best=best, passing=passing, open=bool(passing))


def aff1(a_gd, b_gd, a_cem, b_cem):
    """Per seed D_s = (a - b | GD) - (a - b | CEM), with the two gaps alone; each a list over the same seeds."""
    g = np.asarray(a_gd, float) - np.asarray(b_gd, float)
    c = np.asarray(a_cem, float) - np.asarray(b_cem, float)
    return dict(D=(g - c).tolist(), gap_gd=g.tolist(), gap_cem=c.tolist(),
                ci_D=student(g - c), ci_gd=student(g), ci_cem=student(c))


def readable_aff1(cells):
    """R4: not readable if no episode is held in any of the cells (2 arms x 2 planners x 5 seeds)."""
    return bool(np.sum(cells) > 0)


def aff1_reading(ci_D, ci_cem, ci_gd_short):
    """Words written ahead (R4), none a verdict. ci_gd_short: intervals of the GD gap at H = 9 and 21."""
    words = []
    if side(ci_D) == "+":
        words.append("favorable à la mémoire")
    if side(ci_cem) == "+" and side(ci_D) == "0":
        words.append("précision longue")
    if any(side(c) == "+" for c in ci_gd_short):
        words.append("le court suffit")
    return words


def aff2_seed(ratios_a, ratios_b):
    """R5, one seed: log(median a / median b) of effort / optimum on the starts lifted by both (None if none)."""
    a = [r for r in ratios_a if r is not None]
    b = [r for r in ratios_b if r is not None]
    if not a or not b:
        return None
    return float(math.log(np.median(a) / np.median(b)))


def aff2(per_seed):
    """R5 across seeds: Student interval of the per-seed logs, given back as ratios; < 3 usable seeds: not readable."""
    v = [x for x in per_seed if x is not None]
    if len(v) < 3:
        return dict(readable=False, n=len(v))
    ci = student(v)
    return dict(readable=True, n=len(v), ratio=math.exp(ci["mean"]), lo=math.exp(ci["lo"]), hi=math.exp(ci["hi"]),
                log=v)


def final_climb(max_gaps, first_frames, H=42, last=8):
    """R6c: found if, in median over the starts, the max gap exceeds pi/2 and first crosses it in the last `last`
    frames (a start that never crosses counts as frame H + 1)."""
    first = [H + 1 if f is None else f for f in first_frames]
    med_gap, med_first = float(np.median(max_gaps)), float(np.median(first))
    return dict(median_max_gap=med_gap, median_first=med_first,
                found=bool(med_gap > math.pi / 2 and H - last <= med_first <= H))
