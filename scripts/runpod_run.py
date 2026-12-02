"""Run J1 trainings on a RunPod pod from the Mac. Nothing is launched without --go (paid GPU: Captain's go-ahead).

    .venv/bin/python scripts/runpod_run.py go --bench b3f:1,2,4:200 --hours 0.3   # the cents trial: speed on this card
    .venv/bin/python scripts/runpod_run.py check                       # free: lists the pods that still exist
    .venv/bin/python scripts/runpod_run.py plan --runs a0q:0,b0s:0 --k 3 --hours 2   # prints the plan and the cost
    nohup caffeinate -i .venv/bin/python scripts/runpod_run.py go --runs a0q:100 --k 1 --hours 0.4 \
        --extra trainer.max_epochs=1 +trainer.limit_train_batches=200 +trainer.limit_val_batches=1 > runs/runpod/launch.log &

What happens on `go`: the code bundle is sent with `runpodctl send` (one-time code), the pod is created (RunPod's own
PyTorch image, no registry), it receives the bundle, installs from uv.lock, trains k runs side by side, sends everything
back with a second one-time code, and deletes itself. The Mac receives into runs/runpod/<stamp>/ and then checks that
no pod is left. Needs: ~/.config/runpod/api_key (chmod 600) and `runpodctl` on the PATH. The key is never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from least_action_wm.run import runpod as rp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "runpod"
SKIP_DIRS = {".git", "__pycache__", "results", "logs", "outputs", "wandb", ".venv"}
SKIP_SUFFIX = (".h5", ".ckpt", ".egg-info")
RATE = {"NVIDIA GeForce RTX 4090": 0.34, "NVIDIA GeForce RTX 3090": 0.22, "NVIDIA GeForce RTX 5090": 0.69,
        "NVIDIA L40S": 0.79, "NVIDIA RTX A5000": 0.16, "NVIDIA RTX A4000": 0.17, "NVIDIA RTX A4500": 0.19,
        "NVIDIA RTX 4000 Ada Generation": 0.20, "NVIDIA GeForce RTX 3090 Ti": 0.27, "NVIDIA GeForce RTX 4080": 0.27,
        "NVIDIA GeForce RTX 4080 SUPER": 0.28, "NVIDIA RTX A6000": 0.33}  # Community, RunPod catalog 17/11 22:30


def make_bundle(dest: Path, extra: dict | None = None) -> Path:
    """`extra`: arcname -> local file added as is (Vast planner timings: the J0 points)."""
    def keep(ti):  # same exclusions as the Modal image: whole path components, or file suffixes
        parts = Path(ti.name).parts
        return None if any(p in SKIP_DIRS for p in parts) or ti.name.endswith(SKIP_SUFFIX) else ti
    with tarfile.open(dest, "w:gz") as tar:
        for p in ("third_party/LeHami", "third_party/stable-worldmodel", "src", "configs", "pyproject.toml", "uv.lock"):
            tar.add(ROOT / p, arcname=p, filter=keep)
        tar.add(ROOT / "data" / "weak_pendulum.h5", arcname="weak_pendulum.h5")
        if (ROOT / "data" / "weak_pendulum_varie.h5").exists():  # J1-bis (stage J1b)
            tar.add(ROOT / "data" / "weak_pendulum_varie.h5", arcname="weak_pendulum_varie.h5")
        if (ROOT / "data" / "weak_pendulum_boucle.h5").exists():  # data loop (stage J1D)
            tar.add(ROOT / "data" / "weak_pendulum_boucle.h5", arcname="weak_pendulum_boucle.h5")
        for arcname, path in (extra or {}).items():
            tar.add(path, arcname=arcname)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "plan", "go"])
    ap.add_argument("--stage", default="J1")
    ap.add_argument("--runs", default="")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--gpu", default="NVIDIA GeForce RTX 4090")
    ap.add_argument("--cloud", default="COMMUNITY")
    ap.add_argument("--disk", type=int, default=40)
    ap.add_argument("--vcpu", type=int, default=16, help="vCPUs per GPU (k trainings x (1 + 3 loaders) processes)")
    ap.add_argument("--ram", type=int, default=32, help="GB of system RAM per GPU (Modal bench: k=6 fit in 32)")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--bench", default="", help="arm:k1,k2,..:steps, e.g. b3f:1,2,4:200 (speed trial, trains nothing)")
    a = ap.parse_args()

    if a.cmd == "check":
        left = rp.pods_left(rp.api("GET", "/pods", rp.read_key()))
        print(f"{len(left)} pod(s) still exist:", [(p.get("id"), p.get("name"), p.get("desiredStatus")) for p in left])
        raise SystemExit(1 if left else 0)

    rate = RATE.get(a.gpu, 1.0)
    worst = rp.cost(a.hours + 0.5, rate, a.disk, a.hours + 0.5)  # deadline + the wait for delivery
    print(f"{a.gpu} {a.cloud} at about {rate} $/h (docs; real price shown by RunPod): {a.stage} runs {a.runs or '-'}, "
          f"k={a.k}, deadline {a.hours} h -> at most about {worst:.2f} $ (balance must cover 1 h to start)")
    if a.cmd == "plan":
        print("Nothing launched: use `go` (paid GPU needs Captain's go-ahead).")
        return

    key = rp.read_key()
    if rp.pods_left(rp.api("GET", "/pods", key)):
        raise SystemExit("a pod already exists: run `check`, and stop it first")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT / stamp
    out.mkdir(parents=True)
    code_in, code_out = rp.one_time_code(), rp.one_time_code()
    bundle = make_bundle(out / "lawm_bundle.tar.gz")
    hard = int((a.hours + 0.75) * 3600)  # dead-man timer inside the pod: deadline + delivery wait + margin
    job = {"stage": a.stage, "runs": [r for r in a.runs.split(",") if r], "k": a.k, "hours": a.hours,
           "extra": a.extra, "out_code": code_out}
    if a.bench:
        arm, ks, steps = a.bench.split(":")
        job["bench"] = {"arm": arm, "ks": [int(k) for k in ks.split(",")], "steps": int(steps)}
    body = rp.create_body({"LAWM_IN_CODE": code_in, "LAWM_JOB": json.dumps(job), "LAWM_HARD_S": str(hard)},
                          gpu=a.gpu, cloud=a.cloud, disk_gb=a.disk, min_vcpu=a.vcpu, min_ram_gb=a.ram, name=f"lawm-{stamp}")
    send_log = open(out / "send.log", "w")
    sender = subprocess.Popen(["runpodctl", "send", "--code", code_in, str(bundle)], cwd=out, stdout=send_log,
                              stderr=subprocess.STDOUT)
    for _ in range(120):  # runpodctl picks the relay index: the pod must be given the full printed code
        full_in = rp.printed_code((out / "send.log").read_text(errors="replace"))
        if full_in or sender.poll() is not None:
            break
        time.sleep(0.5)
    if not full_in:
        sender.terminate()
        raise SystemExit("runpodctl send printed no code: nothing launched (see send.log)")
    body["env"]["LAWM_IN_CODE"] = full_in
    try:
        try:
            pod = rp.api("POST", "/pods", key, body)
        except RuntimeError:  # no pod created (e.g. no host free): nothing to receive, drop the 200 MB bundle
            sender.terminate()
            shutil.rmtree(out, ignore_errors=True)
            raise
        print("pod created:", pod.get("id"), "- results will land in", out, flush=True)

        def snapshot(tag):  # evidence for RunPod support if the pod misbehaves: what RunPod said about it, no env
            info = subprocess.run(["runpodctl", "pod", "get", pod.get("id")], capture_output=True, text=True,
                                  env={**os.environ, "RUNPOD_API_KEY": key}, check=False).stdout
            try:
                d = {k: v for k, v in json.loads(info).items() if k not in ("env", "dockerStartCmd")}
            except ValueError:
                d = {"raw": info[:2000]}
            d["_at"], d["_tag"] = time.strftime("%Y-%m-%d %H:%M:%S %z"), tag
            with open(out / "pod_snapshots.jsonl", "a") as f:
                f.write(json.dumps(d) + "\n")
            return d
        snapshot("created")
        deadline = time.time() + hard
        t_created, t_seen = time.time(), 0.0
        while sender.poll() is None and time.time() < deadline:  # never listen for results while the bundle is
            time.sleep(5)                                          # still on its way (one relay, one room at a time)
            if time.time() - t_seen > 60:  # a host that never starts its container still bills: give it 20 min
                t_seen = time.time()
                d = snapshot("waiting")
                status = d.get("runtimeStatus")
                if d.get("code") == "not_found" or "not_found" in d.get("raw", ""):  # the pod deleted itself: its host check failed (driver < CUDA 13, bad card)
                    sender.terminate()
                    sender.wait()
                    print("pod deleted itself before the bundle (host check failed)", flush=True)
                    break
                if rp.never_started(status, time.time() - t_created):
                    sender.terminate()
                    sender.wait()
                    print(f"pod never started its container ({status}) after 20 min", flush=True)
                    break
        if sender.returncode != 0:
            try:
                rp.api("DELETE", f"/pods/{pod.get('id')}", key)  # it would only wait for a bundle that never comes
            except RuntimeError:  # already gone (it deleted itself)
                pass
            raise SystemExit(f"the bundle did not reach the pod (send exit {sender.returncode}, see send.log): "
                             "pod deleted")
        print("bundle delivered to the pod", flush=True)
        snapshot("bundle_delivered")
        def got(code):  # a wrong relay index fails at once ("room not ready"); the right one blocks until done
            r = subprocess.run(["runpodctl", "receive", code], cwd=out, timeout=3600, check=False,
                               capture_output=True, text=True)
            return r.returncode == 0 and (out / "result.tar.gz").exists()
        while time.time() < deadline:  # the pod sends its archive when done, with a relay index of its choosing
            if rp.receive_any(code_out, got):
                print("received", out / "result.tar.gz", flush=True)
                break
            time.sleep(60)
    finally:
        sender.terminate()
        left = rp.pods_left(rp.api("GET", "/pods", key))
        print("pods left after the run:", [(p.get("id"), p.get("desiredStatus")) for p in left] or "none")


if __name__ == "__main__":
    main()
