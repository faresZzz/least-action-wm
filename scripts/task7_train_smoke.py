"""Task 7: smoke models (200 training steps on the Mac) for the three arms, LeHami's configurations unchanged.

    uv run python scripts/task7_train_smoke.py            # trains what is missing, prints the checkpoint paths

Debug only: these models are never reported (protocol, "Ce qui ne compte pas"). Checkpoints land in
runs/smoke/checkpoints/<model>_weak_pendulum_smoke_<arm>_s0/last.ckpt, next to the config.yaml LeHami's loader needs.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "runs" / "smoke"
TRAIN = ROOT / "third_party" / "LeHami" / "lehami" / "training" / "train.py"
ARMS = {
    "a0q": ("phase2_lehami_sg_sep_conv_w1_swingup_exp079_a0q", "lehami_sg_sep_sreg_q_ms_conv"),
    "b0s": ("phase0_lewm_ms_conv_w1_swingup_exp072_b0s", "lewm_ms_conv"),
    "b3f": ("phase0_lewm_ms_conv_w3_free_swingup_exp099_b3f", "lewm_ms_conv"),
}
STEPS = 200


def ckpt_path(arm: str) -> Path:
    return HOME / "checkpoints" / f"{ARMS[arm][1]}_weak_pendulum_smoke_{arm}_s0" / "last.ckpt"


def train(arm: str) -> Path:
    out = ckpt_path(arm)
    if out.exists():
        return out
    data = HOME / "datasets" / "weak_pendulum.h5"
    if not data.exists():
        data.parent.mkdir(parents=True, exist_ok=True)
        data.symlink_to(ROOT / "data" / "weak_pendulum.h5")
    spt = HOME / "spt" / arm
    env = dict(os.environ, STABLEWM_HOME=str(HOME), SPT_CACHE_DIR=str(spt), OMP_NUM_THREADS="4")
    cmd = [sys.executable, str(TRAIN), f"+experiment={ARMS[arm][0]}", "data.name=weak_pendulum", "seed=0",
           f"run_suffix=_smoke_{arm}_s0", f"+trainer.max_steps={STEPS}", "trainer.accelerator=mps",
           "trainer.precision=32", "trainer.devices=1", "loader.num_workers=0", "loader.persistent_workers=false",
           "loader.prefetch_factor=null", "loader.pin_memory=false", "+trainer.limit_val_batches=2"]
    subprocess.run(cmd, env=env, check=True, cwd=ROOT)
    # stable-pretraining writes its checkpoints under SPT_CACHE_DIR; LeHami's loader wants them beside config.yaml
    last = max(spt.rglob("last.ckpt"), key=lambda p: p.stat().st_mtime)
    shutil.copy2(last, out)
    return out


if __name__ == "__main__":
    for a in sys.argv[1:] or ARMS:
        print(a, train(a), flush=True)
