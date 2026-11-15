import hashlib
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from least_action_wm.data.make_dataset import generate
from least_action_wm.envs.pendulum import energy, rollout_torch, simulate

LEHAMI_SCRIPT = Path(__file__).parents[1] / "third_party/LeHami/lehami/data/pendulum_swingup.py"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.mark.slow
def test_zero_friction_dataset_is_byte_identical_to_lehami(tmp_path):
    ref, ours = tmp_path / "lehami.h5", tmp_path / "ours.h5"
    subprocess.run([sys.executable, str(LEHAMI_SCRIPT), "--out", str(ref)], check=True, capture_output=True)
    generate(ours, lengths=(0.7, 1.0, 1.4), masses=(0.5, 1.0, 2.0), n_per_cell=100, u_max=4.0, seed=42)
    assert sha256(ours) == sha256(ref)


def test_energy_conserved_without_torque_or_friction():
    st = simulate(1.0, 0.0, 1.0, 1.0, 0.1, 80, np.zeros(80))
    e = energy(st[:, 0].astype(np.float64), st[:, 1].astype(np.float64))
    assert np.abs(e - e[0]).max() / e[0] < 1e-4


def test_friction_dissipates_energy():
    st = simulate(1.0, 0.0, 1.0, 1.0, 0.1, 80, np.zeros(80), gamma=0.3)
    e = energy(st[:, 0].astype(np.float64), st[:, 1].astype(np.float64))
    assert np.all(np.diff(e) < 0)
    assert e[-1] < 0.2 * e[0]  # 8 s at gamma = 0.3: amplitude decays like exp(-gamma t / 2)


@pytest.mark.parametrize("gamma", [0.0, 0.3])
def test_torch_oracle_matches_numpy_simulator(gamma):
    rng = np.random.default_rng(0)
    th0, om0 = rng.uniform(-np.pi, np.pi, 4), rng.uniform(-2, 2, 4)
    u = rng.uniform(-4, 4, (4, 80))
    ref = np.stack([simulate(th0[b], om0[b], 1.0, 1.0, 0.1, 81, np.append(u[b], 0.0), gamma) for b in range(4)])
    out = rollout_torch(torch.tensor(th0), torch.tensor(om0), torch.tensor(u), gamma=gamma)
    torch.testing.assert_close(out, torch.tensor(ref, dtype=torch.float64), atol=1e-6, rtol=1e-6)


def test_torch_oracle_gradients():
    th0, om0 = torch.rand(2, dtype=torch.float64), torch.rand(2, dtype=torch.float64)
    u = torch.randn(2, 3, dtype=torch.float64)
    f = lambda a, b, c: rollout_torch(a, b, c, gamma=0.3)[:, -1]  # noqa: E731
    assert torch.autograd.gradcheck(f, (th0.requires_grad_(), om0.requires_grad_(), u.requires_grad_()))


def test_weak_pendulum_generator(tmp_path):
    out = tmp_path / "weak.h5"
    generate(out, n_per_cell=3, friction=0.3)
    with h5py.File(out) as f:
        assert f["pixels"].shape == (240, 64, 64, 3) and f["state"].shape == (240, 2)
        assert np.abs(f["action"][()]).max() <= 12.0
        assert np.abs(f["state"][:, 1]).max() <= 2.5 * np.sqrt(9.81)
        assert f.attrs["friction"] == 0.3 and f.attrs["u_max"] == 12.0 and f.attrs["seed"] == 0
