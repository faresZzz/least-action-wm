"""How many trainings fit on one GPU at once (closing J0, dossier « où tourner J1 »).

    python -m least_action_wm.run.bench --home <STABLEWM_HOME> --arm b3f --k 1,2,4,6 --steps 300

Runs k trainings of the same arm side by side (different seeds, LeHami's batch and settings unchanged) for `steps`
training steps each, samples the GPU (memory, utilisation) every second with nvidia-smi, and reports each run's speed
from LeHami's "step i/n (x it/s)" log lines. Same script on Modal, RunPod or Vast.ai: only the GPU changes.
Nothing here changes how a run trains: J1 keeps its configurations; only how many run at once is measured.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from least_action_wm.run.train import ROOT, Run, command

SPEED = re.compile(r"step (\d+)/(\d+) \(([\d.]+) it/s\)")


def last_speed(log_text: str) -> float | None:
    """The last it/s that LeHami printed, i.e. the steady speed once the start-up is past (None if never printed)."""
    found = SPEED.findall(log_text)
    return float(found[-1][2]) if found else None


def gpu_sample() -> dict | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u, used, total = (float(x) for x in out.strip().splitlines()[0].split(","))
        return {"util": u, "mem_mib": used, "mem_total_mib": total}
    except Exception:  # noqa: BLE001 - no GPU (Mac check) or no nvidia-smi: report nothing rather than fail
        return None


def run_k(home: Path, arm: str, k: int, steps: int, stage="J1", device="gpu", workers=3) -> dict:
    """k trainings at once; returns per-run speed, wall time, and the GPU samples taken meanwhile."""
    extra = ["trainer.max_epochs=1", f"+trainer.limit_train_batches={steps}", "+trainer.limit_val_batches=1",
             "+trainer.enable_progress_bar=false", f"loader.num_workers={workers}"]
    procs, logs = [], []
    t0 = time.time()
    for i in range(k):
        run = Run(stage, arm, 100 + i)  # seeds of their own: never mixed with the real J1 runs
        spt = home / "spt_bench" / f"k{k}_{i}"
        shutil.rmtree(spt, ignore_errors=True)
        log = home / "logs_bench" / f"k{k}_{i}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, STABLEWM_HOME=str(home), SPT_CACHE_DIR=str(spt))
        f = open(log, "w")
        procs.append((subprocess.Popen(command(run, device, None, extra), env=env, cwd=ROOT, stdout=f,
                                       stderr=subprocess.STDOUT), f))
        logs.append(log)
    samples = []
    while any(p.poll() is None for p, _ in procs):
        s = gpu_sample()
        if s:
            samples.append(s)
        time.sleep(1.0)
    for _, f in procs:
        f.close()
    speeds = []
    for log in logs:  # fallback when the run is shorter than LeHami's 50-step print: steps over the epoch time
        text = log.read_text(errors="replace")
        done = re.findall(r"done in ([\d.]+)s", text)
        speeds.append(last_speed(text) or (steps / float(done[-1]) if done else None))
    busy = [s for s in samples if s["util"] > 0] or samples
    return {"k": k, "arm": arm, "steps": steps, "wall_s": round(time.time() - t0, 1),
            "returncodes": [p.returncode for p, _ in procs], "it_s": speeds,
            "total_it_s": sum(s for s in speeds if s) if all(speeds) else None,
            "gpu_util_mean": sum(s["util"] for s in busy) / len(busy) if busy else None,
            "gpu_mem_max_mib": max((s["mem_mib"] for s in samples), default=None),
            "gpu_mem_total_mib": samples[0]["mem_total_mib"] if samples else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True, type=Path)
    ap.add_argument("--arm", default="b3f")
    ap.add_argument("--k", default="1,2,4,6")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="gpu")  # "cpu" only to check the plumbing on the Mac
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    res = [run_k(a.home, a.arm, int(k), a.steps, device=a.device, workers=a.workers) for k in a.k.split(",")]
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
