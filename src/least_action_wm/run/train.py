"""Training runs of J0 and J1 (task 10): LeHami's configurations unchanged, our data and seeds, resumable.

`train(run, home)` takes one run to its end wherever it is called: on the Mac, or in a Modal container over a Volume
(`scripts/modal_train.py`). It resumes from the newest `last.ckpt` of that run when there is one (Modal can stop a
job and restarts it on the same input), does nothing but publish when the run already reached its last epoch, and at
the end copies `best.ckpt` and `last.ckpt` beside the `config.yaml` that LeHami's train.py writes, where LeHami's
loaders (and `models.dynamics.LatentModel.from_checkpoint`) look for them.

Two facts of the pinned stack this rests on (checked on the Mac, task 10, JOURNAL.md):
- stable-pretraining's Manager writes the checkpoints in a fresh `<SPT_CACHE_DIR>/runs/<date>/<time>/<id>/checkpoints/`
  at every launch, not in LeHami's checkpoint dir: the newest `last.ckpt` is searched there, one cache per run.
- LeHami's `resume_from` restores everything (optimizer, scheduler, epoch, callbacks), although the Manager logs
  `weights_only=True`: Lightning prints "Restored all states" and continues at the next epoch. Except one thing:
  since the dir changed, the selection callback forgets its best score, so the run's best is searched over launches.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]
LEHAMI = ROOT / "third_party" / "LeHami" / "lehami"
TRAIN = LEHAMI / "training" / "train.py"
ARMS = {  # arm -> (LeHami experiment config, model name), configurations taken as they are
    "a0q": ("phase2_lehami_sg_sep_conv_w1_swingup_exp079_a0q", "lehami_sg_sep_sreg_q_ms_conv"),
    "b0s": ("phase0_lewm_ms_conv_w1_swingup_exp072_b0s", "lewm_ms_conv"),
    "b3f": ("phase0_lewm_ms_conv_w3_free_swingup_exp099_b3f", "lewm_ms_conv"),
    "a0qK": ("phase2_lehami_sg_sep_conv_w1_swingup_exp079_a0q", "lehami_sg_sep_sreg_q_ms_conv"),  # J1-bis, arms K/VK
    "a0qKL": ("phase2_lehami_sg_sep_conv_w1_swingup_exp079_a0q", "lehami_sg_sep_sreg_q_ms_conv"),  # K, 40 unrolled steps
}
ARM_OVERRIDES = {  # arm -> Hydra overrides that define it (J1-bis, JOURNAL 23/11); every other arm: none
    "a0qK": ["+model.ham_flow.even_kinetic=quadratic"],  # K = 1/2 ||L p||^2, LeHami's own option
    # KL (JOURNAL 26/11): K trained on 46-frame clips = 4 anchor + 40 unrolled + 2 tail frames (K: 8 unrolled)
    "a0qKL": ["+model.ham_flow.even_kinetic=quadratic", "num_preds=45"],
}
DATA = {  # stage -> (dataset name under $STABLEWM_HOME/datasets, episode split manifest)
    "J0": ("pendulum_swingup", LEHAMI / "data" / "split_pendulum_swingup_episode_srnn_K80_val.15_seed42.json"),
    "J1": ("weak_pendulum", ROOT / "configs" / "split_weak_pendulum_episode_srnn_K80_val.15_seed42.json"),
    "J1b": ("weak_pendulum_varie", ROOT / "configs" / "split_weak_pendulum_varie_episode_srnn_K80_val.15_seed42.json"),
    # J1 + the planners' closed-loop episodes (data loop, step 9): 870 train episodes, val and test as J1's
    "J1D": ("weak_pendulum_boucle", ROOT / "configs" / "split_weak_pendulum_boucle_episode_srnn_K80_val.15_seed42.json"),
}
DEVICE = {  # Hydra overrides per machine; "gpu" keeps LeHami's own defaults (bf16-mixed: Ampere or newer)
    "gpu": [],
    "mps": ["trainer.accelerator=mps", "trainer.precision=32", "trainer.devices=1", "loader.num_workers=0",
            "loader.persistent_workers=false", "loader.prefetch_factor=null", "loader.pin_memory=false"],
    "cpu": ["trainer.accelerator=cpu", "trainer.precision=32", "trainer.devices=1", "loader.num_workers=0",
            "loader.persistent_workers=false", "loader.prefetch_factor=null", "loader.pin_memory=false"],
}


@dataclass(frozen=True)
class Run:
    stage: str
    arm: str
    seed: int

    @property
    def key(self):
        return f"{self.stage}_{self.arm}_s{self.seed}"

    @property
    def suffix(self):
        return f"_{self.key}"

    @property
    def ckpt_dir_name(self):  # the directory train.py names: <model>_<data><run_suffix>
        return f"{ARMS[self.arm][1]}_{DATA[self.stage][0]}{self.suffix}"


RUNS = {  # protocol, "Graines, tailles et budget": J0 seed 0 for LeHami and LeWM, J1 5 seeds for the 3 models
    "J0": [Run("J0", a, 0) for a in ("a0q", "b0s")],
    "J1": [Run("J1", a, s) for a in ("a0q", "b0s", "b3f") for s in range(5)],
    "J1b": [Run("J1b", a, s) for a in ("a0q", "a0qK") for s in range(3)],  # J1-bis arms V and VK (varied data)
    "J1D": [Run("J1D", "a0qK", s) for s in range(3)],  # arm KD (data loop, step 9): K retrained on J1 + played episodes
}
J1BIS = {  # J1-bis (JOURNAL 23/11): arm -> its 3 runs; K keeps J1's data
    "V": [Run("J1b", "a0q", s) for s in range(3)],
    "K": [Run("J1", "a0qK", s) for s in range(3)],
    "VK": [Run("J1b", "a0qK", s) for s in range(3)],
    "B": [Run("J1b", "b0s", s) for s in range(3)],  # twin of V and VK on the varied set (24/11); K's twin = b0s of J1
}


def command(run: Run, device="gpu", resume: Path | None = None, extra=()):
    exp, _ = ARMS[run.arm]
    data, manifest = DATA[run.stage]
    cmd = [sys.executable, str(TRAIN), f"+experiment={exp}", f"data.name={data}", f"manifest={manifest}",
           f"seed={run.seed}", f"run_suffix={run.suffix}", *ARM_OVERRIDES.get(run.arm, []), *DEVICE[device], *extra]
    if resume is not None:
        cmd.append(f"resume_from={resume}")
    return cmd


def latest_last(spt: Path) -> Path | None:
    """Newest last.ckpt among the Manager's run dirs of one run (one per launch)."""
    found = list(Path(spt).glob("runs/*/*/*/checkpoints/last.ckpt"))
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def target_epochs(run: Run, extra=()):
    """max_epochs the run trains to: an override in `extra` wins over the experiment config."""
    for o in extra:
        if o.startswith("trainer.max_epochs="):
            return int(o.split("=", 1)[1])
    return int(OmegaConf.load(LEHAMI / "training" / "configs" / "experiment" / f"{ARMS[run.arm][0]}.yaml")
               .trainer.max_epochs)


def load(ckpt: Path):  # our own Lightning checkpoints: callback states need the full unpickler
    return torch.load(ckpt, map_location="cpu", weights_only=False)


def monitored(state):
    """(score, path) of the selection callback in one last.ckpt, or None if it saved no best."""
    for name, s in state["callbacks"].items():
        if name.startswith("ModelCheckpoint") and s.get("monitor") and s.get("best_model_path"):
            score = s.get("best_model_score")
            return (None if score is None else float(score)), Path(s["best_model_path"])
    return None


def in_cache(path: Path, spt: Path) -> Path:
    """A checkpoint path recorded in another container (Modal records the volume's internal mount,
    /__modal/volumes/<id>/...) mapped into this run's cache: runs/<date>/<time>/<id>/checkpoints/<file>."""
    return path if path.exists() else Path(spt) / "runs" / Path(*path.parts[-5:])


def best_over_launches(spt: Path, mode="min") -> Path:
    """The best checkpoint of the whole run. Each launch writes in a fresh dir, and Lightning then does NOT reload
    best_model_score ("The dirpath has changed ... won't be reloaded"): every launch's last.ckpt only knows the best
    of its own launch. The run's best is the best of these, every launch's best.ckpt staying on disk."""
    found = [m for f in Path(spt).glob("runs/*/*/*/checkpoints/last.ckpt") if (m := monitored(load(f)))]
    found = [(sc, p) for sc, p in found if sc is not None]
    if not found:
        raise RuntimeError(f"no monitored best checkpoint in {spt}: cannot tell which checkpoint is the best")
    score, path = (min if mode == "min" else max)(found, key=lambda x: x[0])
    return in_cache(path, spt)


def publish(run: Run, home: Path, spt: Path, epochs: int):
    """Copy the run's best.ckpt and last.ckpt where LeHami's loaders look, and record what was published."""
    last = latest_last(spt)
    state = load(last)
    if state["epoch"] + 1 < epochs:
        raise RuntimeError(f"{run.key}: last.ckpt is at epoch {state['epoch'] + 1} of {epochs}, the run is not done")
    out = Path(home) / "checkpoints" / run.ckpt_dir_name
    cfg = out / "config.yaml"
    mode = OmegaConf.load(cfg).get("checkpoint_mode", "min") if cfg.exists() else "min"
    best = best_over_launches(spt, mode)
    shutil.copy2(best, out / "best.ckpt")
    shutil.copy2(last, out / "last.ckpt")
    rec = dict(run=run.key, epochs=epochs, global_step=state["global_step"], best_from=str(best), last_from=str(last))
    (out / "done.json").write_text(json.dumps(rec, indent=1))
    return out


def train(run: Run, home: Path, *, spt_root: Path | None = None, device="gpu", extra=()):
    """Train `run` to its last epoch (resuming if a last.ckpt exists), then publish. Returns the checkpoint dir.

    home is $STABLEWM_HOME (datasets/ and checkpoints/); spt_root holds the Manager's caches, one per run
    (default home/spt). The log of every launch is appended to home/logs/<key>.log.
    """
    home = Path(home)
    spt = Path(spt_root or home / "spt") / run.key
    epochs = target_epochs(run, extra)
    last = latest_last(spt)
    if last is None or load(last)["epoch"] + 1 < epochs:
        env = dict(os.environ, STABLEWM_HOME=str(home), SPT_CACHE_DIR=str(spt))
        log = home / "logs" / f"{run.key}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(f"\n=== launch, resume_from={last}\n")
            f.flush()
            subprocess.run(command(run, device, last, extra), env=env, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           check=True)
        last = latest_last(spt)
        if last is None:
            raise RuntimeError(f"{run.key}: training ended without a last.ckpt in {spt}")
    return publish(run, home, spt, epochs)


def epochs_of_last_launch(log_text: str) -> list[int]:
    """Epochs (0-based) that the last launch in a run's log trained, from LeHami's "[Epoch k/n] done" lines."""
    last = log_text.rsplit("=== launch", 1)[-1]
    return [int(line.split("[Epoch ", 1)[1].split("/", 1)[0]) for line in last.splitlines() if "[Epoch " in line]
