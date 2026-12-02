"""Training of J0 and J1 on Modal (task 10), resumable: one container per run, one Volume for data and checkpoints.

    .venv/bin/modal run scripts/modal_train.py --stage J0                 # prints the plan, launches NOTHING
    .venv/bin/modal run --detach scripts/modal_train.py --stage J0 --go   # paid GPU: only with Captain's go-ahead
    .venv/bin/modal run scripts/modal_train.py --smoke --go               # CPU, 2 tiny epochs + resume (cents)
    LAWM_GPU=L4 .venv/bin/modal run scripts/modal_train.py --smoke --gpu --go   # same on the real GPU path (cents)
    .venv/bin/modal run --detach scripts/modal_train.py --evaluate --go   # J0 gate on the Volume's checkpoints (paid)
    LAWM_GPU=L4 .venv/bin/modal run scripts/modal_train.py --smoke --gpu --evaluate --go   # whole gate, tiny (cents)
    LAWM_GPU=L4 .venv/bin/modal run scripts/modal_train.py --bench --go   # one full J0 epoch per arm on this card
    nohup caffeinate -i .venv/bin/modal run scripts/modal_train.py --rollout --go &   # run_eval.py alone on J0 (17/11)
    nohup caffeinate -i .venv/bin/modal run scripts/modal_train.py --devis --go &     # the quote's GPU timings (17/11)

Each run calls `least_action_wm.run.train.train`, the same code as on the Mac. Modal restarts a preempted container on
the same input, and `train` then resumes from the newest last.ckpt on the Volume; a run already finished is only
published again. Volume `lawm-train`: datasets/ (uploaded once from data/), checkpoints/ (LeHami's layout, best.ckpt
+ last.ckpt + config.yaml + done.json per run), spt/ (the Manager's caches), logs/. Fetch results with
`.venv/bin/modal volume get lawm-train checkpoints/<dir> runs/modal/`. A smoke run lives under smoke/, never mixed
with the real runs; delete it with `.venv/bin/modal volume rm -r lawm-train smoke`. After any launch: `.venv/bin/modal app list`.
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP = "/app"
VOL = "/vol"
GPU = os.environ.get("LAWM_GPU", "L40S")  # the protocol's estimate is on an L40S
BF16_GPUS = {"L4", "A10", "A10G", "L40S", "A100", "A100-40GB", "A100-80GB", "H100", "H200", "B200"}
DATASETS = {"J0": "pendulum_swingup.h5", "J1": "weak_pendulum.h5"}
SKIP = ["**/.git", "**/.git/**", "**/__pycache__/**", "**/*.h5", "**/*.ckpt", "**/results/**", "**/logs/**",
        "**/outputs/**", "**/wandb/**"]
SMOKE = ["trainer.max_epochs=2", "+trainer.limit_train_batches=3", "+trainer.limit_val_batches=1",
         "+trainer.enable_progress_bar=false"]
BENCH = ["trainer.max_epochs=1", "+trainer.enable_progress_bar=false"]  # one full epoch, LeHami's batch unchanged

if GPU not in BF16_GPUS:  # LeHami trains in bf16-mixed; a T4 has no bf16
    raise SystemExit(f"LAWM_GPU={GPU}: LeHami's bf16-mixed needs one of {sorted(BF16_GPUS)}")

app = modal.App("lawm-train")
volume = modal.Volume.from_name("lawm-train", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("uv==0.11.7")
    .env({"UV_PYTHON_DOWNLOADS": "never", "UV_PROJECT_ENVIRONMENT": f"{APP}/.venv"})
    # dependencies first (rebuilt only when the lock or third_party changes), as in Modal's own uv_sync
    .add_local_file(ROOT / "pyproject.toml", f"{APP}/pyproject.toml", copy=True)
    .add_local_file(ROOT / "uv.lock", f"{APP}/uv.lock", copy=True)
    .add_local_dir(ROOT / "third_party" / "LeHami", f"{APP}/third_party/LeHami", copy=True, ignore=SKIP)
    .add_local_dir(ROOT / "third_party" / "stable-worldmodel", f"{APP}/third_party/stable-worldmodel", copy=True,
                   ignore=SKIP)
    .run_commands(f"cd {APP} && uv sync --frozen --no-install-project --compile-bytecode")
    .env({"PATH": f"{APP}/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
    # our code last: a change here rebuilds only this small layer
    .add_local_dir(ROOT / "configs", f"{APP}/configs", copy=True)
    .add_local_dir(ROOT / "src", f"{APP}/src", copy=True, ignore=["**/__pycache__/**", "**/*.egg-info/**"])
    .run_commands(f"cd {APP} && uv pip install --no-deps -e .")
)


def _train(stage, arm, seed, device, extra, sub=""):
    """In the container: datasets copied to local disk, checkpoints and caches on the Volume (under `sub`, so a
    smoke run never mixes with the real run of the same key)."""
    import shutil

    from least_action_wm.run.train import DATA, Run, train

    home = Path("/root/home")
    (home / "datasets").mkdir(parents=True, exist_ok=True)
    name = DATA[stage][0] + ".h5"
    src = Path(VOL) / "datasets" / name
    if not src.exists():
        raise FileNotFoundError(f"{src} is missing: run the entrypoint once to upload data/{name}")
    shutil.copy2(src, home / "datasets" / name)  # random reads of clips go to local disk, not the network
    base = Path(VOL) / sub
    for d in ("checkpoints", "logs"):
        (base / d).mkdir(parents=True, exist_ok=True)
        if not (home / d).exists():
            (home / d).symlink_to(base / d)
    out = train(Run(stage, arm, seed), home, spt_root=base / "spt", device=device, extra=extra)
    volume.commit()
    return str(out)


# A run is estimated at ~0.8 h on an L40S (protocol, not measured): 4 h caps a stuck run (data loader, Volume) at
# 5 times the estimate; one retry for a real error (a preemption is restarted by Modal on its own). Re-set after J0.
TIMEOUT_H = 4


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16384, volumes={VOL: volume}, timeout=TIMEOUT_H * 3600,
              retries=modal.Retries(initial_delay=0.0, max_retries=1), single_use_containers=True)
def train_gpu(stage: str, arm: str, seed: int):
    return _train(stage, arm, seed, "gpu", [])


@app.function(image=image, cpu=2.0, memory=8192, volumes={VOL: volume}, timeout=3600)
def train_cpu(stage: str, arm: str, seed: int, extra: list[str]):
    return _train(stage, arm, seed, "cpu", extra, sub="smoke")


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16384, volumes={VOL: volume}, timeout=1800)
def train_gpu_smoke(stage: str, arm: str, seed: int, extra: list[str], sub: str = "smoke"):
    return _train(stage, arm, seed, "gpu", extra, sub=sub)


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16384, volumes={VOL: volume}, timeout=TIMEOUT_H * 3600)
def evaluate_gpu(sub: str, n_eval: int, planner_seeds: int):
    """J0 gate (run/evaluate_j0.py) on the J0 best.ckpt of the Volume; work on local disk (LeHami's scripts link the
    data set), then copied to <sub>/j0_eval on the Volume, even when a script fails, with its eval.log."""
    import shutil

    from least_action_wm.run.evaluate_j0 import evaluate
    from least_action_wm.run.train import DATA, RUNS

    base, work = Path(VOL) / sub, Path("/root/j0_eval")
    work.mkdir(parents=True, exist_ok=True)
    name = DATA["J0"][0] + ".h5"
    shutil.copy2(Path(VOL) / "datasets" / name, work / name)
    ckpts = {r.arm: base / "checkpoints" / r.ckpt_dir_name / "best.ckpt" for r in RUNS["J0"]}
    try:
        evaluate(ckpts, work / name, work, "cuda", n_eval, planner_seeds)
    finally:
        shutil.copytree(work, base / "j0_eval", dirs_exist_ok=True, symlinks=True,
                        ignore=shutil.ignore_patterns("*.h5", "home"))
        volume.commit()
    return (work / "j0_gate.md").read_text()


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16384, volumes={VOL: volume}, timeout=35 * 60,
              single_use_containers=True)
def rollout_gpu():
    """17/11, accord de Captain (≈ 1 $ sur L40S) : run_eval.py seul sur les best.ckpt de J0 rapatriés et renvoyés sous
    rollout/checkpoints/ ; renvoie les sorties (déroulé et sondes à chaque pas) et le journal, fichier par fichier.
    35 min au plus (≈ 1,3 $) ; pas de réessai."""
    import shutil

    from least_action_wm.run.evaluate_j0 import rollout
    from least_action_wm.run.train import DATA, RUNS

    base, work = Path(VOL) / "rollout", Path("/root/j0_rollout")
    work.mkdir(parents=True, exist_ok=True)
    name = DATA["J0"][0] + ".h5"
    shutil.copy2(Path(VOL) / "datasets" / name, work / name)
    ckpts = {r.arm: base / "checkpoints" / r.ckpt_dir_name / "best.ckpt" for r in RUNS["J0"]}
    try:
        rollout(ckpts, work / name, work, "cuda")
    finally:
        out = {str(f.relative_to(work)): f.read_bytes() for f in work.rglob("*")
               if f.is_file() and (f.name == "eval.log" or "results" in f.relative_to(work).parts)}
    return out


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16384, volumes={VOL: volume}, timeout=5 * 60,
              single_use_containers=True)
def devis_gpu():
    """17/11, accord de Captain (essai L40S < 0,5 $ en tout) : temps des primitives des planificateurs
    (run/devis.py) pour a0q, b0s (points de J0) et b3f (point de son époque chronométrée à 12 h 22, rapatrié).
    Second lancement : le premier (époque de b3f, 238 s) a manqué de mémoire pendant le chronométrage ; celui-ci
    renvoie ce qui est fait même si un modèle échoue. 5 min au plus (≈ 0,19 $), pas de réessai."""
    import json
    import time
    import traceback

    from least_action_wm.models.dynamics import LatentModel
    from least_action_wm.run import devis
    from least_action_wm.run.train import RUNS

    t0, out = time.time(), {"times": {}, "errors": {}}
    ckpts = {r.arm: Path(VOL) / "rollout" / "checkpoints" / r.ckpt_dir_name / "best.ckpt" for r in RUNS["J0"]}
    ckpts["b3f"] = Path(VOL) / "rollout" / "checkpoints" / B3F_DIR / "best.ckpt"
    for arm, path in ckpts.items():
        try:
            t = devis.time_model(LatentModel.from_checkpoint(path, "cuda"), reps=2)
            out["times"][arm] = {k: ({str(kk): v for kk, v in d.items()} if isinstance(d, dict) else d)
                                 for k, d in t.items()}
        except Exception:  # noqa: BLE001 - keep the other models' timings
            out["errors"][arm] = traceback.format_exc()[-2000:]
        out["seconds"] = round(time.time() - t0, 1)
        (Path(VOL) / "devis_gpu.json").write_text(json.dumps(out))  # survives a timeout: read back by the entrypoint
        volume.commit()
    return json.dumps(out)


@app.function(image=image, gpu=GPU, cpu=16.0, memory=32768, volumes={VOL: volume}, timeout=10 * 60,
              single_use_containers=True)
def bench_k_gpu(arm: str, ks: str, steps: int):
    """Dossier « où tourner J1 » : k entraînements de `arm` côte à côte sur une carte (run/bench.py), 200 pas chacun,
    k = 1, 2, 4, 6 ; vitesse de chacun, mémoire et occupation du GPU. 10 min au plus, pas de réessai. Seulement
    avec le feu vert de Captain."""
    import json
    import shutil

    from least_action_wm.run.bench import run_k

    home = Path("/root/home")
    (home / "datasets").mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(VOL) / "datasets" / DATASETS["J1"], home / "datasets" / DATASETS["J1"])
    out = []
    for k in ks.split(","):
        out.append(run_k(home, arm, int(k), steps))
        (Path(VOL) / "bench_k.json").write_text(json.dumps(out))  # survives a timeout, read back by the entrypoint
        volume.commit()
    return json.dumps(out)


B3F_DIR = "lewm_ms_conv_weak_pendulum_J1_b3f_s0"  # its one-epoch point, brought back to runs/j0_devis/checkpoints


def upload_checkpoints():
    """Les best.ckpt de J0 (et leur config.yaml, que run_eval.py relit) depuis runs/modal/checkpoints, sous rollout/."""
    from least_action_wm.run.train import RUNS

    with volume.batch_upload(force=True) as batch:
        for r in RUNS["J0"]:
            d = ROOT / "runs" / "modal" / "checkpoints" / r.ckpt_dir_name
            for f in ("best.ckpt", "config.yaml"):
                if not (d / f).exists():
                    raise SystemExit(f"{d / f} missing: bring the J0 checkpoints back first")
                batch.put_file(str(d / f), f"/rollout/checkpoints/{r.ckpt_dir_name}/{f}")


def upload(stages):
    """Put the datasets the stages need on the Volume, once (they are not in git)."""
    have = {e.path.split("/")[-1] for e in volume.listdir("/datasets")} if _exists("/datasets") else set()
    todo = [DATASETS[s] for s in stages if DATASETS[s] not in have]
    for name in todo:
        if not (ROOT / "data" / name).exists():
            raise SystemExit(f"data/{name} is missing locally: see docs/modal.md (generation)")
    if todo:
        with volume.batch_upload() as batch:
            for name in todo:
                batch.put_file(str(ROOT / "data" / name), f"/datasets/{name}")
        print("uploaded:", ", ".join(todo))


def _exists(path):
    try:
        volume.listdir(path)
        return True
    except Exception:  # noqa: BLE001 - the client raises NotFoundError (not exported in every version)
        return False


@app.local_entrypoint()
def main(stage: str = "J0", arms: str = "", seeds: str = "", go: bool = False, smoke: bool = False,
         gpu: bool = False, evaluate: bool = False, bench: bool = False, rollout: bool = False, devis: bool = False,
         bench_k: str = ""):
    from least_action_wm.run.train import RUNS, epochs_of_last_launch

    runs = [r for r in RUNS[stage] if (not arms or r.arm in arms.split(","))
            and (not seeds or str(r.seed) in seeds.split(","))]
    if evaluate and (stage != "J0" or arms or seeds or (smoke and not gpu)):
        raise SystemExit("--evaluate is the J0 gate: both J0 arms, on the GPU (with --smoke, add --gpu)")
    if bench_k:  # e.g. --bench-k b3f:1,2,4,6
        arm, ks = bench_k.split(":")
        print(f"bench on GPU {GPU}: {ks} trainings of {arm} side by side, 200 steps each; 10 min at most")
        if not go:
            print("Nothing launched: add --go (paid GPU needs Captain's go-ahead).")
            return
        upload(["J1"])
        out = ROOT / "runs" / "j0_devis" / f"bench_k_{GPU}_{arm}.json"
        try:
            out.write_text(bench_k_gpu.remote(arm, ks, 200))
        except Exception as e:  # noqa: BLE001 - keep the values of k already measured
            print("bench_k_gpu failed:", repr(e)[:300])
            out.write_bytes(b"".join(volume.read_file("/bench_k.json")))
        print("written", out, "- now delete the Volume: .venv/bin/modal volume delete lawm-train")
        return
    if devis:
        if smoke or evaluate or bench or rollout or stage != "J0" or arms or seeds:
            raise SystemExit("--devis times b3f's epoch and the planners' primitives on LAWM_GPU, alone")
        print(f"J0 quote on GPU {GPU}: planner primitives of a0q, b0s, b3f (its timed epoch's point); 5 min at most")
        if not go:
            print("Nothing launched: add --go (paid GPU needs Captain's go-ahead).")
            return
        upload_checkpoints()
        out = ROOT / "runs" / "j0_devis"
        with volume.batch_upload(force=True) as batch:
            for f in ("best.ckpt", "config.yaml"):
                batch.put_file(str(out / "checkpoints" / B3F_DIR / f), f"/rollout/checkpoints/{B3F_DIR}/{f}")
        try:
            (out / "devis_gpu.json").write_text(devis_gpu.remote())
        except Exception as e:  # noqa: BLE001 - a timeout still leaves the models already timed on the Volume
            print("devis_gpu failed:", repr(e)[:300])
            (out / "devis_gpu.json").write_bytes(b"".join(volume.read_file("/devis_gpu.json")))
        print("written", out / "devis_gpu.json", "- now delete the Volume: .venv/bin/modal volume delete lawm-train")
        return
    if rollout:
        if smoke or evaluate or bench or stage != "J0" or arms or seeds:
            raise SystemExit("--rollout reruns run_eval.py alone on both J0 checkpoints, on LAWM_GPU")
        print(f"J0 rollout rerun on GPU {GPU}: run_eval.py only, both arms, 35 min at most")
        if not go:
            print("Nothing launched: add --go (paid GPU needs Captain's go-ahead).")
            return
        upload(["J0"])
        upload_checkpoints()
        out = ROOT / "runs" / "j0_rollout"
        for rel, data in rollout_gpu.remote().items():
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / rel).write_bytes(data)
        print("written under", out, "- now delete the Volume: .venv/bin/modal volume delete lawm-train")
        return
    if bench and (smoke or evaluate or stage != "J0"):
        raise SystemExit("--bench times one full J0 epoch per arm on LAWM_GPU, alone")
    if bench:
        print(f"bench GPU {GPU}: one full epoch of " + ", ".join(r.key for r in runs))
    if evaluate:
        print(f"J0 gate on GPU {GPU}" + (" (smoke: tiny checkpoints, 2 episodes, 1 planner seed)" if smoke else ""))
    if smoke and not evaluate:
        runs = runs[:1]
    if gpu and not smoke:
        raise SystemExit("--gpu only goes with --smoke (the real runs are always on the GPU)")
    kind = ("smoke GPU " + GPU if gpu else "smoke CPU") if smoke else "GPU " + GPU
    print(f"{kind}: {len(runs)} run(s): " + ", ".join(r.key for r in runs))
    if not go:
        print("Nothing launched: add --go (paid GPU needs Captain's go-ahead).")
        return
    upload([stage])
    if bench:  # its own folder per card: a finished 1-epoch run would otherwise only be republished on the next card
        for r in runs:
            train_gpu_smoke.remote(r.stage, r.arm, r.seed, BENCH, f"bench_{GPU}")
            log = b"".join(volume.read_file(f"/bench_{GPU}/logs/{r.key}.log")).decode()
            print(GPU, r.key, [l for l in log.splitlines() if "done in" in l])
        return
    if evaluate:
        if smoke:  # tiny checkpoints of both J0 arms first, under smoke/
            for r in runs:
                print(train_gpu_smoke.remote(r.stage, r.arm, r.seed, SMOKE))
        out = ROOT / "runs" / ("j0_eval_smoke" if smoke else "j0_eval")
        out.mkdir(parents=True, exist_ok=True)
        text = evaluate_gpu.remote("smoke" if smoke else "", *((2, 1) if smoke else (50, 3)))
        (out / "j0_gate.md").write_text(text)
        if not smoke:
            (ROOT / "reports" / "j0_gate.md").write_text(text)
        print(text)
        return
    if smoke:  # one epoch, then the same call to 2 epochs: the second launch must resume at epoch 1
        r, fn = runs[0], (train_gpu_smoke if gpu else train_cpu)
        print(fn.remote(r.stage, r.arm, r.seed, SMOKE[1:] + ["trainer.max_epochs=1"]))
        print(fn.remote(r.stage, r.arm, r.seed, SMOKE))
        log = b"".join(volume.read_file(f"/smoke/logs/{r.key}.log")).decode()
        ran = epochs_of_last_launch(log)
        print("second launch trained epochs", ran, "-> resume OK" if ran == [1] else "-> RESUME BROKEN")
        if ran != [1]:
            raise SystemExit(1)
        return
    # spawn, not starmap: with `modal run --detach` the runs go on even if this Mac sleeps or the terminal closes
    for r in runs:
        print(r.key, "->", train_gpu.spawn(r.stage, r.arm, r.seed).object_id)
    print("Follow: .venv/bin/modal app list ; results on the Volume (checkpoints/, logs/).")
