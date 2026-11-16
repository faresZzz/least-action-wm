"""J0 gate on the Mac or a GPU: LeHami's tables 1 and 2 on our J0 checkpoints (see run/evaluate_j0.py).

    .venv/bin/python scripts/j0_evaluate.py runs/modal/checkpoints --device cpu   # after `modal volume get`
Writes runs/j0_eval/j0_gate.md (and copies it to reports/j0_gate.md).
"""
import argparse
import shutil
from pathlib import Path

from least_action_wm.run.evaluate_j0 import ROOT, evaluate
from least_action_wm.run.train import RUNS

ap = argparse.ArgumentParser()
ap.add_argument("ckpt_root", type=Path, help="dir holding the published checkpoint dirs (checkpoints/)")
ap.add_argument("--device", default="cuda")
ap.add_argument("--work", type=Path, default=ROOT / "runs" / "j0_eval")
ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "pendulum_swingup.h5")
a = ap.parse_args()
ckpts = {r.arm: a.ckpt_root / r.ckpt_dir_name / "best.ckpt" for r in RUNS["J0"]}
rows, ok = evaluate(ckpts, a.dataset, a.work, a.device)
shutil.copy2(a.work / "j0_gate.md", ROOT / "reports" / "j0_gate.md")
print((a.work / "j0_gate.md").read_text())
