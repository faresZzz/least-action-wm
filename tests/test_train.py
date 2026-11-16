"""Training launcher of J0/J1 (task 10). Each check runs on the real code (must pass) and on a deliberately broken
version (must fail), so a check that lets everything through cannot hide here (rule 31)."""
import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch

from least_action_wm.run import train as tr
from least_action_wm.run.train import DATA, RUNS, Run

ROOT = Path(__file__).resolve().parents[1]


# ---------- the runs of the protocol ----------
def plan_ok(runs):
    """J0: a0q and b0s, seed 0; J1: a0q, b0s, b3f x seeds 0-4; every run writes its own checkpoint dir."""
    keys = {s: sorted((r.arm, r.seed) for r in rs) for s, rs in runs.items()}
    dirs = [r.ckpt_dir_name for rs in runs.values() for r in rs]
    return (keys["J0"] == [("a0q", 0), ("b0s", 0)]
            and keys["J1"] == sorted((a, s) for a in ("a0q", "b0s", "b3f") for s in range(5))
            and len(set(dirs)) == len(dirs))


def test_runs_follow_the_protocol():
    assert plan_ok(RUNS)
    broken = dict(RUNS, J1=RUNS["J1"][:-1] + [Run("J1", "b3f", 3)])  # seed 4 of b3f replaced by a second seed 3
    assert not plan_ok(broken)


def manifest_fits(stage, data_and_manifest):
    data, manifest = data_and_manifest[stage]
    m = json.loads(Path(manifest).read_text())
    return (Path(manifest).exists() and data in Path(manifest).name and m["n_total_episodes"] == 900
            and (m["n_train_episodes"], m["n_val_episodes"], m["n_test_episodes"]) == (630, 135, 135)
            and m["split_method"] == "episode_srnn")


def test_each_stage_trains_on_its_own_split():
    assert manifest_fits("J0", DATA) and manifest_fits("J1", DATA)
    swapped = dict(DATA, J1=(DATA["J1"][0], DATA["J0"][1]))  # weak pendulum with LeHami's split file
    assert not manifest_fits("J1", swapped)


def resumes_right(fresh, again):
    return (not any(a.startswith("resume_from=") for a in fresh)  # "resume_from=null" would crash train.py's Path
            and [a for a in again if a.startswith("resume_from=")] == ["resume_from=/x/last.ckpt"])


def test_command_resumes_only_when_asked():
    r = Run("J1", "b0s", 2)
    fresh, again = tr.command(r), tr.command(r, resume=Path("/x/last.ckpt"))
    assert "seed=2" in fresh and "data.name=weak_pendulum" in fresh and "run_suffix=_J1_b0s_s2" in fresh
    assert resumes_right(fresh, again)
    assert not resumes_right(fresh + ["resume_from=None"], again), "always passing resume_from must be told apart"


def test_target_epochs_from_config_or_override():
    assert {tr.target_epochs(Run("J0", a, 0)) for a in tr.ARMS} == {35}  # LeHami's actuated configs
    assert tr.target_epochs(Run("J0", "a0q", 0), ["trainer.max_epochs=2"]) == 2
    assert tr.target_epochs(Run("J0", "a0q", 0), ["trainer.max_epochs=2"]) != 35


# ---------- finding the newest checkpoint and the best one ----------
def make_last(spt, stamp, name, mtime):
    p = spt / "runs" / "20261116" / stamp / name / "checkpoints" / "last.ckpt"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    os.utime(p, (mtime, mtime))
    return p


def test_latest_last_is_the_newest_launch(tmp_path):
    old = make_last(tmp_path, "120000", "zzzz", 1000)  # sorts last by name, but older
    new = make_last(tmp_path, "110000", "aaaa", 2000)
    assert tr.latest_last(tmp_path) == new
    by_name = max(tmp_path.glob("runs/*/*/*/checkpoints/last.ckpt"))  # broken on purpose: newest by path
    assert by_name == old != new
    assert tr.latest_last(tmp_path / "nothing") is None


def fake_state(epoch, periodic_first=True):
    periodic = ("ModelCheckpoint{'monitor': None, 'every_n_epochs': 10}",
                dict(monitor=None, best_model_path="/runs/a/epoch030.ckpt"))
    best = ("ModelCheckpoint{'monitor': 'validate/pred_loss', 'mode': 'min'}",
            dict(monitor="validate/pred_loss", best_model_path="/runs/a/best.ckpt"))
    cbs = dict([periodic, best] if periodic_first else [best, periodic])
    return dict(epoch=epoch, global_step=100, callbacks=cbs)


def test_best_is_the_monitored_checkpoint():
    assert tr.best_of(fake_state(34)) == Path("/runs/a/best.ckpt")
    first = next(s["best_model_path"] for k, s in fake_state(34)["callbacks"].items() if k.startswith("ModelCheckpoint"))
    assert Path(first) != Path("/runs/a/best.ckpt"), "taking the first checkpoint callback must be told apart"


def test_publish_refuses_an_unfinished_run(tmp_path):
    run = Run("J1", "a0q", 0)
    out = tmp_path / "home" / "checkpoints" / run.ckpt_dir_name
    out.mkdir(parents=True)
    best = tmp_path / "best.ckpt"
    best.write_bytes(b"b")
    for epoch, done in ((34, True), (33, False)):
        state = fake_state(epoch)
        state["callbacks"]["ModelCheckpoint{'monitor': 'validate/pred_loss', 'mode': 'min'}"]["best_model_path"] = \
            str(best)
        last = tmp_path / f"last{epoch}.ckpt"
        torch.save(state, last)
        if done:
            tr.publish(run, tmp_path / "home", last, 35)
            assert (out / "best.ckpt").read_bytes() == b"b" and json.loads((out / "done.json").read_text())["epochs"] == 35
        else:
            with pytest.raises(RuntimeError):
                tr.publish(run, tmp_path / "home", last, 35)


def test_best_recorded_in_another_container_is_found_in_the_cache(tmp_path):
    """Modal records the best path under the volume's internal mount; a later container must find it in its cache."""
    run = Run("J1", "a0q", 0)
    spt = tmp_path / "spt"
    real = spt / "runs" / "20261116" / "104210" / "a983ba86d45d" / "checkpoints" / "best.ckpt"
    real.parent.mkdir(parents=True)
    real.write_bytes(b"b")
    state = fake_state(34)
    state["callbacks"]["ModelCheckpoint{'monitor': 'validate/pred_loss', 'mode': 'min'}"]["best_model_path"] = \
        "/__modal/volumes/vo-x/smoke/spt/J1_a0q_s0/runs/20261116/104210/a983ba86d45d/checkpoints/best.ckpt"
    last = tmp_path / "last.ckpt"
    torch.save(state, last)
    (tmp_path / "home" / "checkpoints" / run.ckpt_dir_name).mkdir(parents=True)
    out = tr.publish(run, tmp_path / "home", last, 35, spt)
    assert (out / "best.ckpt").read_bytes() == b"b"
    with pytest.raises(FileNotFoundError):  # broken: the recorded path taken as it is
        tr.publish(run, tmp_path / "home", last, 35)


def test_epochs_of_last_launch():
    log = "=== launch, resume_from=None\n[Epoch 0/2] done in 5s\n=== launch, resume_from=/a\n[Epoch 1/2] done in 5s\n"
    assert tr.epochs_of_last_launch(log) == [1]
    assert tr.epochs_of_last_launch(log.replace("/a\n", "/a\n[Epoch 0/2] done in 5s\n")) != [1]


# ---------- the Modal script refuses a card without bf16 ----------
def load_modal_script(gpu, monkeypatch):
    monkeypatch.setenv("SLD_GPU", gpu)
    spec = importlib.util.spec_from_file_location("modal_train", ROOT / "scripts" / "modal_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # builds the image and app objects lazily: nothing is sent to Modal
    return mod


def test_modal_script_is_resumable_and_refuses_t4(monkeypatch):
    pytest.importorskip("modal")
    mod = load_modal_script("L40S", monkeypatch)
    assert mod.GPU == "L40S" and mod.VOL == "/vol"
    with pytest.raises(SystemExit):
        load_modal_script("T4", monkeypatch)


# ---------- a real interrupted training resumes (slow: ~3 min on the Mac CPU) ----------
TINY = ["+trainer.limit_train_batches=3", "+trainer.limit_val_batches=1", "+trainer.enable_progress_bar=false"]


def interrupted_then_relaunched(tmp_path):
    home = tmp_path / "home"
    (home / "datasets").mkdir(parents=True)
    (home / "datasets" / "weak_pendulum.h5").symlink_to(ROOT / "data" / "weak_pendulum.h5")
    run = Run("J1", "a0q", 0)
    tr.train(run, home, device="cpu", extra=TINY + ["trainer.max_epochs=1"])  # "interrupted" after epoch 0
    out = tr.train(run, home, device="cpu", extra=TINY + ["trainer.max_epochs=2"])
    return tr.epochs_of_last_launch((home / "logs" / f"{run.key}.log").read_text()), out


@pytest.mark.slow
def test_relaunch_resumes_at_the_next_epoch(tmp_path, monkeypatch):
    if not (ROOT / "data" / "weak_pendulum.h5").exists():
        pytest.skip("data/weak_pendulum.h5 not generated")
    ran, out = interrupted_then_relaunched(tmp_path / "ok")
    assert ran == [1] and (out / "best.ckpt").exists() and (out / "last.ckpt").exists()
    # broken: a launcher that forgets to pass resume_from retrains from epoch 0
    real = tr.command
    monkeypatch.setattr(tr, "command", lambda run, device="gpu", resume=None, extra=(): real(run, device, None, extra))
    ran, _ = interrupted_then_relaunched(tmp_path / "broken")
    assert ran != [1]
