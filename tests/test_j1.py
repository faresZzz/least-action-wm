"""Readings of J1: each runs on the real code (must pass) and on a broken version (must fail), rule 31."""
import math

import numpy as np
import pytest

from least_action_wm.metrics import j1


# ---- Student interval ----
def check_student(fn):
    r = fn([1.0, 2.0, 3.0, 4.0, 5.0])
    # mean 3, sd 1.5811, t(0.975, 4) = 2.7764 -> half-width 1.9632
    assert abs(r["mean"] - 3.0) < 1e-12
    assert abs((r["hi"] - r["lo"]) / 2 - 2.7764451 * 1.5811388 / math.sqrt(5)) < 1e-5, "wrong half-width"


def test_student_interval():
    check_student(j1.student)
    with pytest.raises(AssertionError):  # broken: normal quantile instead of Student's
        check_student(lambda v: dict(mean=np.mean(v), lo=np.mean(v) - 1.96 * np.std(v, ddof=1) / math.sqrt(len(v)),
                                     hi=np.mean(v) + 1.96 * np.std(v, ddof=1) / math.sqrt(len(v))))


# ---- the gate ----
def check_gate(fn):
    held = {("a0q", "gd", 81, 0.1): [5, 5, 5, 5, 4],  # mean 4.8: below
            ("b0s", "gd", 42, 0.1): [10, 0, 0, 0, 15],  # mean 5: passes, 2 seeds at the gate
            ("b0s", "gd", 81, 0.1): [1, 1, 1, 1, 1]}
    g = fn(held)
    assert g["open"] and set(g["passing"]) == {("b0s", "gd")}, "mean over seeds >= 5 opens the gate"
    assert g["passing"][("b0s", "gd")]["H"] == 42 and g["passing"][("b0s", "gd")]["seeds_at_gate"] == 2
    assert not fn({("a0q", "gd", 81, 0.1): [5, 5, 5, 5, 4]})["open"], "4.8 must not open the gate"


def test_gate_is_a_mean_over_seeds():
    check_gate(j1.gate)
    with pytest.raises(AssertionError):  # broken: any single seed at 5 opens it
        check_gate(lambda h: j1.gate({k: [max(v)] for k, v in h.items()}))


# ---- affirmation 1 ----
def check_aff1(fn):
    r = fn([10, 8, 9, 7, 6], [2, 2, 3, 1, 1], [5, 6, 5, 4, 5], [4, 5, 5, 4, 5])
    assert r["D"] == [7.0, 5.0, 6.0, 6.0, 5.0], "D = gap under GD minus gap under CEM, seed by seed"
    assert j1.side(r["ci_D"]) == "+"


def test_aff1_difference_in_differences():
    check_aff1(j1.aff1)
    with pytest.raises(AssertionError):  # broken: seeds unpaired (CEM gap of another seed)
        check_aff1(lambda a, b, c, d: j1.aff1(a, b, c[::-1], d))


def test_aff1_reading_words():
    up, zero = dict(lo=1.0, hi=2.0), dict(lo=-1.0, hi=2.0)
    assert j1.aff1_reading(up, zero, [zero, zero]) == ["favorable à la mémoire"]
    assert j1.aff1_reading(zero, up, [zero, up]) == ["précision longue", "le court suffit"]
    assert not j1.readable_aff1(np.zeros(20)) and j1.readable_aff1(np.eye(1, 20)[0])


# ---- affirmation 2 ----
def check_aff2(seed_fn):
    assert abs(seed_fn([2.0, 4.0, 3.0], [1.0, 1.5, 1.0]) - math.log(3.0 / 1.0)) < 1e-12, "log ratio of medians"
    assert seed_fn([None], [1.0]) is None, "a seed without a common start is dropped"
    r = j1.aff2([math.log(2)] * 2 + [None] * 3)
    assert not r["readable"], "fewer than 3 usable seeds is not readable"


def test_aff2_ratio_of_medians():
    check_aff2(j1.aff2_seed)
    with pytest.raises(AssertionError):  # broken: means instead of medians
        check_aff2(lambda a, b: math.log(np.mean([x for x in a if x]) / np.mean([x for x in b if x]))
                   if [x for x in a if x] and [x for x in b if x] else None)


# ---- final climb ----
def check_climb(fn):
    assert fn([3.0, 3.1, 3.0], [40, 41, 38])["found"], "lost late and far: found"
    assert not fn([3.0, 3.1, 3.0], [10, 12, 9])["found"], "lost early is a slow drift, not the final climb"
    assert not fn([0.3, 0.2, 0.4], [None, None, None])["found"], "never lost: not found"


def test_final_climb():
    check_climb(j1.final_climb)
    with pytest.raises(AssertionError):  # broken: only the size of the gap is read, not when it opens
        check_climb(lambda g, f: dict(found=bool(np.median(g) > math.pi / 2)))
