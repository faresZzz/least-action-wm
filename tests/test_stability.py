"""Readings of metrics/stability.py, each proved both ways: the right answer on a case with a known answer, and a
realistic wrong version (a mutant) that must give the wrong one."""
import math

import numpy as np
import torch

from least_action_wm.metrics.stability import (gate, growth_rate, leapfrog_modes, lyapunov_spectrum, nearest,
                                                project, secant_fidelity)


def rot(a):
    return torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=torch.float64)


def squeeze_map(s=2.0, a=0.7):
    """Area-preserving and unstable: stretch by s along one axis, shrink by 1/s along the other, in a rotated frame."""
    return rot(a) @ torch.diag(torch.tensor([s, 1 / s], dtype=torch.float64)) @ rot(-a)


def test_lyapunov_rotation_is_neutral_and_squeeze_is_not():
    neutral = lyapunov_spectrum([rot(0.3)] * 200)
    assert np.abs(neutral).max() < 1e-9
    lam = lyapunov_spectrum([squeeze_map()] * 200)
    assert abs(lam[0] - math.log(2)) < 0.01 and abs(lam[1] + math.log(2)) < 0.01  # finite time: converges as 1 / T
    assert abs(lam.sum()) < 1e-9  # the volume is kept while one direction doubles at every step


def test_lyapunov_mutant_without_qr_loses_the_second_exponent():
    """Mutant: exponents read from the column norms of the raw product. Both columns align with the stretched
    direction, so it reports +log 2 twice and misses that the volume is kept."""
    J = squeeze_map()
    P = torch.eye(2, dtype=torch.float64)
    for _ in range(40):
        P = J @ P
    mutant = np.sort(np.log(P.norm(dim=0).numpy()) / 40)[::-1]
    assert abs(mutant[1] - math.log(2)) < 0.05  # wrong: the true second exponent is -log 2
    assert abs(lyapunov_spectrum([J] * 40)[1] + math.log(2)) < 0.03


def test_lyapunov_time_varying_shear_grows_slower_than_any_exponential():
    """A pendulum-like shear (theta' = theta + omega) is unstable only linearly: its exponent tends to 0."""
    shear = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    assert lyapunov_spectrum([shear] * 400)[0] < 0.02
    assert lyapunov_spectrum([squeeze_map(1.05)] * 400)[0] > 0.04  # a slow true exponential is still seen


def test_growth_rate_both_ways():
    ages = np.arange(0, 81, 3)
    assert abs(growth_rate(np.exp(0.08 * ages), ages) - 0.08) < 1e-9
    assert abs(growth_rate(1 + 0.0 * ages, ages)) < 1e-12
    assert growth_rate(1 + ages, ages) < 0.06  # linear growth is not read as a fast exponential
    assert math.isnan(growth_rate([0, 0, 1, 2], [0, 3, 6, 9]))  # fewer than 3 usable points: no reading


def test_secant_fidelity_both_ways():
    t = np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    cos, ratio = secant_fidelity(t * 3, t)
    assert np.allclose(cos[:2], 1) and np.allclose(ratio[:2], 3) and np.isnan(cos[2]) and np.isnan(ratio[2])
    cos, _ = secant_fidelity(-t, t)
    assert np.allclose(cos[:2], -1)
    cos, _ = secant_fidelity(t[:, ::-1], t)  # the response sits on the wrong coordinate
    assert np.allclose(cos[:2], 0)


def test_leapfrog_modes_both_ways():
    I2 = np.eye(2)
    ok = leapfrog_modes(I2, np.diag([0.5, 1.0]))  # two oscillators, well inside the step limit
    assert ok["neutral"] == 2 and abs(ok["max_growth"] - 1) < 1e-9
    saddle = leapfrog_modes(I2, np.diag([0.5, -0.5]))  # one direction of V curves down
    assert saddle["saddle"] == 1 and saddle["max_growth"] > 1.5
    flip = leapfrog_modes(I2, np.diag([0.5, 5.0]))  # curvature above 4 / dt^2
    assert flip["flip"] == 1 and flip["max_growth"] > 1.5
    neg_mass = leapfrog_modes(np.diag([1.0, -1.0]), np.diag([0.5, 0.5]))  # K curves down: same as a saddle of V
    assert neg_mass["saddle"] == 1


def test_leapfrog_modes_agree_with_the_real_step():
    """The growth read from the modes is the spectral radius of the true linear leapfrog step."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        A, B = (rng.normal(size=(3, 3)) for _ in range(2))
        A, B = A + A.T, B + B.T
        # leapfrog of H = p.A.p / 2 + q.B.q / 2 with dt = 1
        kick = np.block([[np.eye(3), np.zeros((3, 3))], [-0.5 * B, np.eye(3)]])
        drift = np.block([[np.eye(3), A], [np.zeros((3, 3)), np.eye(3)]])
        step = kick @ drift @ kick
        radius = np.abs(np.linalg.eigvals(step)).max()
        assert abs(leapfrog_modes(A, B)["max_growth"] - radius) < 1e-6 * radius


def test_nearest_both_ways():
    bank = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    d = nearest(torch.tensor([[0.0, 0.0], [1.0, 3.0]]), bank)
    assert d[0] == 0 and abs(d[1] - 2.0) < 1e-6  # (0^2 + 2^2) / 2 coordinates


def surface(a, b):
    """A curved 2-D surface in 5 dimensions (an angle and a speed, like the pendulum's states in a latent)."""
    return torch.stack([torch.cos(a), torch.sin(a), b, 0.3 * b * torch.cos(a), 0.2 * torch.sin(2 * a)], -1)


def test_project_both_ways():
    g = torch.Generator().manual_seed(0)
    bank = surface(torch.rand(6000, generator=g) * 6.28, torch.rand(6000, generator=g) * 2 - 1)
    a, b = torch.tensor(1.0), torch.tensor(0.2)
    on = surface(a, b)
    # a direction off the surface at `on`: orthogonal to both tangents
    ta = surface(a + 1e-3, b) - on
    tb = surface(a, b + 1e-3) - on
    n = torch.linalg.svd(torch.stack([ta, tb]), full_matrices=True)[2][2]
    back = project(on + 0.05 * n, bank)
    assert (back - on).norm() < 0.01  # the 0.05 put off the surface is removed, the place on it is kept
    # mutant: no local plane (dim = 0) snaps to the neighbours' centre and loses the place on the surface
    moved = on + 0.03 * ta / ta.norm()
    assert (project(moved, bank) - moved).norm() < 0.004
    assert (project(moved, bank, dim=0) - moved).norm() > 0.004


GOOD = dict(one_step_ratio=0.09, lam_zero=0.0, lam_true_zero=0.001, lam_opt=0.05, lam_true_opt=0.045, oldest_ratio=0.8)


def test_gate_both_ways():
    assert gate(**GOOD) == dict(one_step=True, stretch=True, response=True, passes=True)
    # each control fails alone, on the kind of number J1 gave for LeHami
    for change, control in ((dict(one_step_ratio=0.65), "one_step"), (dict(lam_zero=0.10), "stretch"),
                            (dict(lam_opt=0.13), "stretch"), (dict(oldest_ratio=400.0), "response")):
        g = gate(**{**GOOD, **change})
        assert not g[control] and not g["passes"]
        assert sum(g[c] for c in ("one_step", "stretch", "response")) == 2  # the two others still hold
    # the true pendulum itself stretches near the top: a model that follows it is not stopped
    assert gate(**{**GOOD, "lam_opt": 0.09, "lam_true_opt": 0.074})["stretch"]


def test_gate_stops_a_model_that_forgets_and_a_measure_that_did_not_run():
    """Mutant kept in mind: a gate with only an upper bound on the response would wave through a model whose old
    torques no longer move anything (ratio 0.01), the failure the free arm was first suspected of."""
    assert not gate(**{**GOOD, "oldest_ratio": 0.01})["response"]
    upper_only = GOOD["oldest_ratio"] <= 10.0 and 0.01 <= 10.0  # what the mutant would accept
    assert upper_only and not gate(**{**GOOD, "oldest_ratio": 0.01})["passes"]
    for missing in (None, float("nan")):
        assert not gate(**{**GOOD, "one_step_ratio": missing})["passes"]
        assert not gate(**{**GOOD, "lam_zero": missing})["passes"]
        assert not gate(**{**GOOD, "oldest_ratio": missing})["passes"]


# ---- J1-bis: the measuring script loads each arm from its own stage, at its own drawing scale ----
def jb_table_ok(jb):
    """Same (stage, LeHami arm) pairs as the training lot, and L_max = the longest rod of that stage's data."""
    import least_action_wm.run.train as tr
    data = {"J1": 1.0, "J1b": 1.4}  # weak_pendulum: L = 1 only; weak_pendulum_varie: L in {0.7, 1, 1.4}
    trained = {arm: {(r.stage, r.arm) for r in runs} for arm, runs in tr.J1BIS.items()}
    return (set(jb) == set(trained)
            and all(trained[a] == {(st, la)} and L == data[st] for a, (st, la, L) in jb.items()))


def regard_script():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "regard_stabilite.py"
    spec = importlib.util.spec_from_file_location("regard_stabilite", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_jb_models_load_from_their_stage_at_their_scale():
    jb = regard_script().JB
    assert jb_table_ok(jb)
    assert not jb_table_ok(dict(jb, V=("J1b", "a0q", 1.0))), "V drawn at the weak pendulum's scale"
    assert not jb_table_ok(dict(jb, K=("J1b", "a0qK", 1.4))), "K read from VK's checkpoints"
    assert not jb_table_ok(dict(jb, B=("J1b", "b0s", 1.0))), "the twin drawn at the weak pendulum's scale"


def j1bis_analyse_script():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "j1bis_analyse.py"
    spec = importlib.util.spec_from_file_location("j1bis_analyse", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_j1bis_analysis_reads_each_arm_against_its_own_twin():
    from least_action_wm.run.train import J1BIS
    m = j1bis_analyse_script()
    assert m.pairs_ok(m.SRC, m.TWIN, J1BIS)
    # negatives: K against the varied-set twin, VK read from J1's evaluation, V against another LeHami
    assert not m.pairs_ok(m.SRC, {**m.TWIN, "K": "B"}, J1BIS)
    assert not m.pairs_ok({**m.SRC, "VK": ("runs/j1bis_eval/J1/eval_j1", "a0qK")}, m.TWIN, J1BIS)
    assert not m.pairs_ok(m.SRC, {**m.TWIN, "V": "VK"}, J1BIS)
    # the K -> B negative is caught by the stage clause: a mutant without it lets the wrong twin through
    import inspect
    src = inspect.getsource(m.pairs_ok).replace("and stage(t) == stage(a)", "").replace("def pairs_ok", "def mutant")
    ns = dict(vars(m))
    exec(src, ns)
    assert ns["mutant"](m.SRC, {**m.TWIN, "K": "B"}, J1BIS)
