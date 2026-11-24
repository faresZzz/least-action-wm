"""Each check runs twice: on the real code (must pass) and on a deliberately broken version (must fail),
so a check that lets everything through cannot hide here."""
import hashlib
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

import least_action_wm.envs.pendulum as pend
from least_action_wm.data.make_dataset import generate
from least_action_wm.envs.pendulum import energy, rollout_torch, simulate

LEHAMI_SCRIPT = Path(__file__).parents[1] / "third_party/LeHami/lehami/data/pendulum_swingup.py"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def euler_step(theta, dtheta, L, m, u, h, gamma=0.0):
    """Broken integrator for the negative cases: explicit Euler pumps energy into the pendulum."""
    return theta + h * dtheta, dtheta + h * (-(pend.G / L) * np.sin(theta) + u / (m * L * L) - gamma * dtheta)


def energies(gamma=0.0):
    st = simulate(1.0, 0.0, 1.0, 1.0, 0.1, 80, np.zeros(80), gamma)
    return energy(st[:, 0].astype(np.float64), st[:, 1].astype(np.float64))


def relative_drift(e):
    return np.abs(e - e[0]).max() / e[0]


def dissipates(e):
    return bool(np.all(np.diff(e) < 0) and e[-1] < 0.2 * e[0])  # 8 s at gamma = 0.3: exp(-gamma t) on the energy


# --- zero friction: same file as LeHami's own script ----------------------------------------------------------

@pytest.mark.slow
def test_zero_friction_dataset_is_byte_identical_to_lehami(tmp_path):
    ref = tmp_path / "lehami.h5"
    subprocess.run([sys.executable, str(LEHAMI_SCRIPT), "--out", str(ref)], check=True, capture_output=True)
    lehami = dict(lengths=(0.7, 1.0, 1.4), masses=(0.5, 1.0, 2.0), n_per_cell=100, seed=42)
    generate(tmp_path / "ours.h5", u_max=4.0, **lehami)
    assert sha256(tmp_path / "ours.h5") == sha256(ref)
    # negative: a 0.0025 % change of the torque bound must already change the file
    generate(tmp_path / "off.h5", u_max=4.0001, **lehami)
    assert sha256(tmp_path / "off.h5") != sha256(ref)


# --- energy -----------------------------------------------------------------------------------------------------

def test_energy_conserved_without_torque_or_friction(monkeypatch):
    assert relative_drift(energies()) < 1e-4
    monkeypatch.setattr(pend, "_rk4_step", euler_step)
    assert relative_drift(energies()) > 1e-4, "the drift check must catch a non-conservative integrator"


def test_friction_dissipates_energy():
    assert dissipates(energies(gamma=0.3))
    assert not dissipates(energies(gamma=0.0)), "no friction must not count as dissipation"
    assert not dissipates(energies(gamma=-0.3)), "a friction with the wrong sign must be caught"


# --- PyTorch oracle -----------------------------------------------------------------------------------------------

def oracle_gap(gamma, oracle_gamma):
    rng = np.random.default_rng(0)
    th0, om0 = rng.uniform(-np.pi, np.pi, 4), rng.uniform(-2, 2, 4)
    u = rng.uniform(-4, 4, (4, 80))
    ref = np.stack([simulate(th0[b], om0[b], 1.0, 1.0, 0.1, 81, np.append(u[b], 0.0), gamma) for b in range(4)])
    out = rollout_torch(torch.tensor(th0), torch.tensor(om0), torch.tensor(u), gamma=oracle_gamma)
    ref = torch.tensor(ref, dtype=torch.float64)
    # mixed tolerance: the NumPy states are stored in float32, exact to ~1e-7 times their size
    return ((out - ref).abs() / (1 + ref.abs())).max().item()


@pytest.mark.parametrize("gamma", [0.0, 0.3])
def test_torch_oracle_matches_numpy_simulator(gamma):
    assert oracle_gap(gamma, gamma) < 1e-6
    assert oracle_gap(gamma, gamma + 0.01) > 1e-6, "a 0.01 s^-1 friction error must be visible"


def test_torch_oracle_gradients():
    th0, om0 = torch.rand(2, dtype=torch.float64), torch.rand(2, dtype=torch.float64)
    u = torch.randn(2, 3, dtype=torch.float64)
    args = (th0.requires_grad_(), om0.requires_grad_(), u.requires_grad_())
    good = lambda a, b, c: rollout_torch(a, b, c, gamma=0.3)[:, -1]  # noqa: E731
    cut = lambda a, b, c: rollout_torch(a, b, c.detach(), gamma=0.3)[:, -1] + 0 * c.sum()  # noqa: E731
    assert torch.autograd.gradcheck(good, args)
    assert not torch.autograd.gradcheck(cut, args, raise_exception=False), "a cut gradient must be caught"


# --- weak-pendulum generator ---------------------------------------------------------------------------------------

def weak_file_ok(path, friction):
    with h5py.File(path) as f:
        return (f["pixels"].shape == (240, 64, 64, 3) and f["state"].shape == (240, 2)
                and np.abs(f["action"][()]).max() <= 12.0
                and np.abs(f["state"][:, 1]).max() <= 2.5 * np.sqrt(9.81)
                and f.attrs.get("friction", 0.0) == friction and f.attrs["u_max"] == 12.0 and f.attrs["seed"] == 0)


def test_weak_pendulum_generator(tmp_path):
    generate(tmp_path / "weak.h5", n_per_cell=3, friction=0.3)
    assert weak_file_ok(tmp_path / "weak.h5", 0.3)
    # negatives: each broken setting must be rejected by the same check
    generate(tmp_path / "torque.h5", n_per_cell=3, friction=0.3, u_max=13.0)
    generate(tmp_path / "speed.h5", n_per_cell=3, friction=0.3, omega_cap=4.0)
    assert not weak_file_ok(tmp_path / "torque.h5", 0.3)
    assert not weak_file_ok(tmp_path / "speed.h5", 0.3)
    assert not weak_file_ok(tmp_path / "weak.h5", 0.0)


# --- J1-bis: torque bound proportional to the weight (u_max_rel x m g L) -------------------------------------------

J1_REL = 12.0 / 9.81  # J1's +-12 N.m on the 1 kg, 1 m pendulum


def bounds_follow_weight(path, rel):
    """Every episode's torque stays within rel * m g L and uses more than half of it (a 27-block uniform draw
    reaches that with near certainty), so both a too-wide and a too-narrow bound are caught."""
    with h5py.File(path) as f:
        a, off, n = f["action"][:, 0], f["ep_offset"][()], f["ep_len"][()]
        L, m = f["length"][()], f["mass"][()]
    for i in range(len(n)):
        top, bound = np.abs(a[off[i]:off[i] + n[i]]).max(), rel * m[i] * 9.81 * L[i]
        if not (0.5 * bound < top <= bound * (1 + 1e-6)):
            return False
    return True


def test_torque_bound_follows_weight(tmp_path):
    cells = dict(lengths=(0.7, 1.4), masses=(0.5, 2.0), n_per_cell=2)
    generate(tmp_path / "rel.h5", u_max_rel=J1_REL, **cells)
    assert bounds_follow_weight(tmp_path / "rel.h5", J1_REL)
    with h5py.File(tmp_path / "rel.h5") as f:
        assert f.attrs["u_max_rel"] == J1_REL and np.isclose(f.attrs["u_max"], J1_REL * 2.0 * 9.81 * 1.4)
    # negatives: a common bound is too wide for the light short pendulum (12 > 4.2 N.m) or too narrow for the
    # heavy long one (4 < 0.5 x 33.6 N.m); the same check must reject both
    generate(tmp_path / "wide.h5", u_max=12.0, **cells)
    generate(tmp_path / "narrow.h5", u_max=4.0, **cells)
    assert not bounds_follow_weight(tmp_path / "wide.h5", J1_REL)
    assert not bounds_follow_weight(tmp_path / "narrow.h5", J1_REL)


def test_torque_bound_option_off_leaves_file_unchanged(tmp_path):
    generate(tmp_path / "a.h5", n_per_cell=2)
    generate(tmp_path / "b.h5", n_per_cell=2, u_max_rel=None)
    assert sha256(tmp_path / "a.h5") == sha256(tmp_path / "b.h5")
    with h5py.File(tmp_path / "a.h5") as f:
        assert "u_max_rel" not in f.attrs
    # negative: the option switched on at the value that gives 12 N.m on this pendulum still marks the file
    generate(tmp_path / "c.h5", n_per_cell=2, u_max_rel=J1_REL)
    assert sha256(tmp_path / "a.h5") != sha256(tmp_path / "c.h5")
