"""Closing J0: each check runs on the real code (must pass) and on a broken version (must fail), rule 31."""
import math

import numpy as np
import pytest
import torch

from least_action_wm.envs.pendulum import simulate
from least_action_wm.metrics.j0_close import (arriving_clip, cost_split, fidelity_by_age, geometry_verdict,
                                              paired_bootstrap, readable, sector, speed_bin, speed_ratio,
                                              velocity_rule)
from least_action_wm.planning.cost import goal_cost


# ---- the clip that arrives at the top with a given velocity ----
def check_arrival(clip_fn, omega=0.5, n=4):
    th = clip_fn(omega, n)
    assert abs(th[-1] - math.pi) < 1e-6, "the last frame must show the top"
    # played forwards from its first frame, the free motion must reproduce the clip and arrive with +omega
    fwd = simulate(th[0], float(-simulate(math.pi, -omega, 1.0, 1.0, 0.1, n, np.zeros(n))[-1, 1]), 1.0, 1.0, 0.1, n,
                   np.zeros(n))
    assert np.allclose(fwd[:, 0], th, atol=1e-4), "the clip is not a free motion played forwards"
    assert abs(fwd[-1, 1] - omega) < 1e-3, "the clip does not arrive with the asked velocity"


def test_arriving_clip_ends_at_the_top_with_the_velocity():
    check_arrival(arriving_clip)
    with pytest.raises(AssertionError):  # broken: forgot to play it backwards
        check_arrival(lambda w, n: simulate(math.pi, -w, 1.0, 1.0, 0.1, n, np.zeros(n))[:, 0].astype(float))


# ---- the cost split ----
def check_split(split_fn):
    g = torch.Generator().manual_seed(0)
    f, goal, sigma = torch.randn(5, 8, generator=g), torch.randn(8, generator=g), torch.rand(8, generator=g) + 0.05
    total, share = split_fn(f, goal, sigma, 0.3)
    assert torch.allclose(total, goal_cost(f, goal, sigma, 0.3)), "the split must sum to the planner's goal term"
    only_pos = f.clone()
    only_pos[:, 4:] = goal[4:]
    assert torch.allclose(split_fn(only_pos, goal, sigma, 0.3)[1], torch.zeros(5)), "a pure position error has no velocity share"


def test_cost_split_is_the_planner_cost():
    check_split(cost_split)

    def broken(f, goal, sigma, smin):  # forgot the floor of sigma
        r = ((f - goal) / sigma) ** 2
        return r.mean(1), r[:, 4:].sum(1) / r.sum(1)
    with pytest.raises(AssertionError):
        check_split(broken)


def test_velocity_rule_both_ways():
    assert not velocity_rule({"a0q": 1.0, "b0s": 0.5})["returns"]
    r = velocity_rule({"a0q": 2.0, "b0s": 0.15})  # b0s above 0.1 but 13x below its twin
    assert r["returns"] and r["twin_below"] and abs(r["w_dz"] - 2.0 / 0.15) < 1e-12
    assert velocity_rule({"a0q": 0.05, "b0s": 0.04})["low"] == ["a0q", "b0s"]


# ---- speed bins and angle sectors ----
TH = np.array([0.0, -0.1, 4 * math.pi + 0.1, math.pi, -math.pi + 0.01, -6 * math.pi + math.pi / 4])


def test_sector_wraps_and_centres_the_bottom():
    assert list(sector(TH)) == [0, 0, 0, 4, 4, 1]
    with pytest.raises(AssertionError):  # broken: floor, so the bottom straddles two sectors
        assert list(np.remainder(np.floor(TH / (math.pi / 4)), 8).astype(int)) == [0, 0, 0, 4, 4, 1]


def synthetic(n_ep=60, per=70, seed=0, c_a=0.02, c_b=0.0):
    """Errors that grow as omega^2 for a (c_a) and not for b; omega symmetric in sign, one energy per episode."""
    rng = np.random.default_rng(seed)
    ep = np.repeat(np.arange(n_ep), per)
    amp = rng.uniform(0.5, 8.0, n_ep)[ep]
    om = amp * np.sin(rng.uniform(0, 2 * math.pi, len(ep)))
    noise = rng.lognormal(0, 0.3, (2, len(ep)))
    slope = rng.lognormal(0, 0.8, n_ep)[ep]  # each episode its own slope: instants of an episode are not independent
    return (1 + c_a * slope * om ** 2) * noise[0], (1 + c_b * om ** 2) * noise[1], om, ep


def test_speed_ratio_reads_absolute_speed():
    ea, eb, om, ep = synthetic()
    assert speed_ratio(ea, om) > 1.5 and abs(speed_ratio(eb, om) - 1) < 0.3
    b_signed = np.digitize(om, (1.0, 2.0, 3.0, 5.0))  # broken: signed omega, fast backward swings count as slow
    expected = np.median(ea[np.abs(om) >= 5]) / np.median(ea[np.abs(om) < 1])
    assert speed_ratio(ea, om) == pytest.approx(expected, rel=1e-12)
    with pytest.raises(AssertionError):
        assert np.median(ea[b_signed == 4]) / np.median(ea[b_signed == 0]) == pytest.approx(expected, rel=0.05)
    assert speed_bin([-6.0, 0.5, 2.5])[0] == 4


def test_geometry_verdict_both_ways():
    ea, eb, om, ep = synthetic()
    assert geometry_verdict(paired_bootstrap(ea, eb, om, ep, n_boot=200)["a_over_b"]) == "soutenue"
    same_a, _, _, _ = synthetic(c_a=0.0, seed=0)
    assert geometry_verdict(paired_bootstrap(same_a, eb, om, ep, n_boot=200)["a_over_b"]) == "affaiblie"


def test_bootstrap_resamples_episodes_not_instants():
    """Instants of one episode share its energy: an interval from resampled instants is too narrow."""
    ea, eb, om, ep = synthetic(n_ep=12, per=200)
    by_episode = paired_bootstrap(ea, eb, om, ep, n_boot=300)["a_over_b"]
    by_instant = paired_bootstrap(ea, eb, om, np.arange(len(ep)), n_boot=300)["a_over_b"]  # broken unit
    assert by_episode["hi"] - by_episode["lo"] > 1.5 * (by_instant["hi"] - by_instant["lo"])


# ---- the gramian: attendu and readability ----
def test_fidelity_by_age_splits_at_eight_frames():
    fid = {"age": [5, 4, 3, 2, 1, 0], "cos": [0.1, 0.2, 0.3, 0.9, 0.95, 1.0]}
    assert fidelity_by_age(fid) == {"young": 0.95, "old": 0.2}
    with pytest.raises(AssertionError):  # broken: age counted in frames instead of blocks
        assert fidelity_by_age(fid, hold=1) == {"young": 0.95, "old": 0.2}


def test_readable_both_ways():
    g = [{"model": {"trace": 1e-3}}, {"model": {"trace": 2.0}}]
    assert readable({"angle_rad": 0.05, "omega_rad_s": 0.3}, g)["readable"]
    assert not readable({"angle_rad": 0.12, "omega_rad_s": 0.3}, g)["readable"]
    assert not readable({"angle_rad": 0.05, "omega_rad_s": 0.3}, g + [{"model": {"trace": float("nan")}}])["readable"]


# ---- check 4: identical successive frames near the top ----
def test_identical_pairs_both_ways():
    from least_action_wm.metrics.j0_close import identical_pair_share
    assert identical_pair_share(0.0, n_phase=20, half_width=1e-3) == 1.0  # balanced at the top: no motion
    assert identical_pair_share(3.0, n_phase=20) == 0.0      # 0.3 rad per frame: several pixels, never identical
    with pytest.raises(AssertionError):                      # broken expectation: a still pendulum does change
        assert identical_pair_share(0.0, n_phase=20, half_width=1e-3) < 1.0
