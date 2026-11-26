"""Data loop (data/boucle.py). Each check passes on the real code and fails on a realistic mutant kept here
(rule: every test proven both ways)."""
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from least_action_wm.data import boucle

J1 = boucle.SRC_H5
pytestmark = pytest.mark.skipif(not J1.exists(), reason="data/weak_pendulum.h5 absent")


def flipped_angle(monkeypatch):
    """Mutant: the angle goes into the renderer with its sign inverted."""
    real = boucle.render_frame
    monkeypatch.setattr(boucle, "render_frame", lambda theta, *rest: real(-theta, *rest))


def check_render(monkeypatch, mutant):
    """Two J1 episodes, rebuilt from their states and their torques (action[:79]), come out bit-identical."""
    if mutant:
        flipped_angle(monkeypatch)
    with h5py.File(J1, "r") as f:
        for ep in (3, 417):
            sl = slice(int(f["ep_offset"][ep]), int(f["ep_offset"][ep]) + int(f["ep_len"][ep]))
            states, action = f["state"][sl], f["action"][sl]
            assert action[-1, 0] == 0.0  # the pad: J1's last action is never applied
            pixels, st, act = boucle.make_episode(states, action[:-1, 0])
            assert np.array_equal(pixels, f["pixels"][sl])
            assert np.array_equal(st, states) and np.array_equal(act, action)
            assert pixels.dtype == np.uint8 and act.dtype == np.float32


def test_render_matches_j1(monkeypatch):
    check_render(monkeypatch, mutant=False)


def test_render_mutant_sign_flip_fails(monkeypatch):
    with pytest.raises(AssertionError):
        check_render(monkeypatch, mutant=True)


def test_cut_windows_and_pad():
    states = np.arange(156 * 2, dtype=np.float64).reshape(156, 2)
    u = np.arange(155, dtype=np.float64) + 1
    (s0, u0), (s1, u1) = boucle.cut(states, u)
    assert np.array_equal(s0, states[:80]) and np.array_equal(s1, states[75:155])
    assert np.array_equal(u0, u[:79]) and np.array_equal(u1, u[75:154])
    for s, uu in ((s0, u0), (s1, u1)):
        assert boucle.make_episode(s, uu)[2][-1, 0] == 0.0


BUILT = boucle.OUT_H5.exists()


def check_manifest(mutant):
    j1 = json.loads(boucle.SRC_MANIFEST.read_text())
    new = json.loads(boucle.OUT_MANIFEST.read_text())
    if mutant:  # new episodes put in validation instead of training
        n = new["n_total_episodes"]
        moved = list(range(900, n))
        new["val_episode_indices"] = new["val_episode_indices"] + moved
        new["train_episode_indices"] = new["train_episode_indices"][:-len(moved)]
    added = set(new["train_episode_indices"]) - set(j1["train_episode_indices"])
    assert added == set(range(900, new["n_total_episodes"])) and len(added) == 240
    assert new["train_episode_indices"][:630] == j1["train_episode_indices"]
    assert new["val_episode_indices"] == j1["val_episode_indices"]
    assert new["test_episode_indices"] == j1["test_episode_indices"]
    parts = [set(new[f"{k}_episode_indices"]) for k in ("train", "val", "test")]
    assert sum(map(len, parts)) == len(set().union(*parts)) == new["n_total_episodes"] == 1140
    assert new["n_train_episodes"] == len(new["train_episode_indices"]) == 870
    assert new["n_train_frames"] == 870 * 80 and new["dataset_stats"]["n_frames"] == 1140 * 80
    assert len(new["dataset_stats"]["ep_cells"]) == len(new["dataset_stats"]["ep_dt_mult"]) == 1140


def test_manifest_new_episodes_train_only():
    check_manifest(mutant=False)


def test_manifest_mutant_new_in_val_fails():
    with pytest.raises(AssertionError):
        check_manifest(mutant=True)


@pytest.mark.skipif(not BUILT, reason="data/weak_pendulum_boucle.h5 not built yet")
def test_built_file_matches_manifest_and_j1_prefix():
    new = json.loads(boucle.OUT_MANIFEST.read_text())
    assert new["dataset_sha256"] == boucle.file_sha256(boucle.OUT_H5)
    with h5py.File(boucle.OUT_H5, "r") as g, h5py.File(J1, "r") as f:
        assert len(g["ep_len"]) == 1140 and g["pixels"].shape[0] == 1140 * 80
        for k in f:  # the 900 first episodes are J1's, unchanged
            assert np.array_equal(g[k][:len(f[k])], f[k][:]), k
        assert dict(g.attrs).keys() == dict(f.attrs).keys()
        assert np.array_equal(g["ep_offset"][:], np.arange(1140) * 80)


def test_build_appends_to_j1_unchanged(tmp_path):
    rng = np.random.default_rng(0)
    trajs = [(rng.normal(size=(156, 2)), rng.normal(size=155)) for _ in range(2)]
    out = tmp_path / "b.h5"
    assert boucle.build(trajs, out=out) == 4
    with h5py.File(out, "r") as g, h5py.File(J1, "r") as f:
        for k in f:
            assert np.array_equal(g[k][:len(f[k])], f[k][:]), k
        assert g["pixels"].shape == (904 * 80, 64, 64, 3) and np.array_equal(g["ep_offset"][:], np.arange(904) * 80)
        assert np.array_equal(g["action"][900 * 80 + 80 + 78, 0], np.float32(trajs[0][1][75 + 78]))
        assert g["action"][904 * 80 - 1, 0] == 0.0 and g["dt_frame"].shape == (904 * 80, 1)
