"""Mac launcher: public offers/plan; explicit `go` rents a GPU. No API call on import.

    .venv/bin/python scripts/vast_run.py offers --hours 12
    .venv/bin/python scripts/vast_run.py plan --bench b3f:1,2,4:200 --hours .3
    .venv/bin/python scripts/vast_run.py go --bench b3f:1,2,4:200 --hours .3 --max-cost .5

The cost ceiling is conditional on 15 GB total traffic and prompt cleanup. Stopped
instances retain disks and continue storage billing until explicitly destroyed.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import importlib.util
import json
import math
import subprocess
import time
from pathlib import Path

from least_action_wm.run import vast as v

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/vast"
GB_MOVED = 15
# Only whitelisted metadata enters snapshots: never env, onstart, tokens or raw API responses.
SNAP_FIELDS = ("id", "label", "actual_status", "intended_status", "public_ipaddr", "ports", "ssh_host",
               "ssh_port", "gpu_name", "cuda_max_good", "dph_total", "start_date")


def make_bundle(dest, extra=None):
    # Reuse the existing packer without changing its file or requiring scripts to be installed.
    spec = importlib.util.spec_from_file_location("lawm_runpod_bundle", ROOT / "scripts/runpod_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_bundle(dest, extra)


def generic_env(a, offer) -> dict:
    """CPU-only job (CTE M2, 18/11): use every vCPU Vast gives us. `--run` may hold {jobs} and {threads}; threads =
    the offer's effective vCPUs split evenly between the jobs side by side (at least 1)."""
    if not getattr(a, "run", ""):
        return {}
    threads = max(1, int(float(offer.get("cpu_cores_effective") or 1)) // max(1, a.jobs))
    return {"LAWM_RUN": a.run.format(jobs=a.jobs, threads=threads), "LAWM_WORKDIR": a.workdir,
            "LAWM_FETCH": a.fetch, "LAWM_CPU_ONLY": "1" if a.cpu_only else "0"}


def create_body(job, disk, label, hard, ssh_pub="", extra_env=None):
    # PUT /asks/{id}/, env dict and SSH runtype verified in create__instance/get_runtype:
    # https://github.com/vast-ai/vast-python/blob/master/vast.py
    # gzip + base64: the API page caps onstart at 4048 characters, plain base64 was 4862.
    # https://docs.vast.ai/api-reference/serverless/start-deployment.md
    script = base64.b64encode(gzip.compress(v.BOOT.read_bytes(), mtime=0)).decode()
    # 18/11: a 4090 refused our key for 10 min ("Permission denied (publickey)", direct and proxy) although the
    # account holds it: onstart now installs the public key itself (not a secret) before anything else.
    onstart = ('mkdir -p /root/.ssh && chmod 700 /root/.ssh && [ -n "$LAWM_SSH_PUB" ] && '
               '(grep -qF "$LAWM_SSH_PUB" /root/.ssh/authorized_keys 2>/dev/null || '
               'echo "$LAWM_SSH_PUB" >> /root/.ssh/authorized_keys); chmod 600 /root/.ssh/authorized_keys\n'
               f"echo '{script}' | base64 -d | gunzip > /tmp/lawm_vast_boot.sh\n"
               "nohup bash /tmp/lawm_vast_boot.sh >/tmp/lawm_vast_onstart.log 2>&1 </dev/null &\n")
    return {"client_id": "me", "image": v.IMAGE, "disk": disk, "label": label, "onstart": onstart,
            "runtype": "ssh_direc ssh_proxy", "cancel_unavail": True,
            "env": {"LAWM_JOB": json.dumps(job), "LAWM_HARD_S": str(hard), "LAWM_FETCH_WAIT_MIN": "30",
                    "LAWM_SSH_PUB": ssh_pub, **(extra_env or {})}}


def unrelated(rows, ignore=(), fleet="", own_label=""):
    prefix = f"lawm-fleet-{fleet}-" if fleet else ""
    return [r for r in rows if r.get("id") not in set(ignore)
            and (not prefix or not str(r.get("label", "")).startswith(prefix) or r.get("label") == own_label)]


def check(key, ignore=(), fleet=""):
    """Instances still alive, except `ignore` (another thread's running job, named on the command line)."""
    left = unrelated(v.instances_left(v.list_instances(key)), ignore, fleet)
    print("Instances restantes :", [(r.get("id"), r.get("actual_status")) for r in left], flush=True)
    return 1 if left else 0


def launch(a, offers, job):
    key = v.read_key()
    fleet = getattr(a, "fleet", "")
    blocked = (check(key, getattr(a, "ignore_instance", ()), fleet) if fleet
               else check(key, getattr(a, "ignore_instance", ())))
    if blocked:
        raise RuntimeError("Une instance existe déjà : la traiter avant go")
    ssh_key = Path(a.ssh_key).expanduser()
    public_key = Path(str(ssh_key) + ".pub")
    if not ssh_key.is_file() or not public_key.is_file():
        raise RuntimeError("La clé SSH et son fichier .pub doivent exister avant go")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    ns = time.time_ns()
    label = f"lawm-fleet-{fleet}-{stamp}-{ns}" if fleet else f"lawm-{stamp}-{ns}"
    out = OUT / (f"{stamp}_{ns}" if fleet else stamp)
    out.mkdir(parents=True, exist_ok=False)

    if fleet:
        (out / "live" / "logs").mkdir(parents=True)

    def log(message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S %z')} {message}"
        print(line, flush=True)
        with (out / "launcher.log").open("a") as stream:
            stream.write(line + "\n")

    if getattr(a, "bundle", ""):
        bundle = Path(a.bundle).expanduser()
    else:  # the planners' timings need the J0 points inside the bundle
        from least_action_wm.run.devis_k import bundle_files
        dest = out / "lawm_bundle.tar.gz"
        extra = dict(bundle_files(ROOT)) if job.get("devis") else {}
        if job.get("eval"):
            from least_action_wm.run.eval_j1 import bundle_files as eval_files
            extra.update(eval_files(Path(a.eval_ckpts).expanduser(), job["eval"]["models"].split(",")))
        bundle = make_bundle(dest, extra) if extra else make_bundle(dest)
    # One hour total margin: up to 20min startup/SSH, 30min FETCHED, 10min delivery.
    hard = int((a.hours + 1) * 3600)
    ssh_pub = public_key.read_text().strip()
    instance_id, fetched, delivered, started = None, False, False, time.monotonic()

    def listing(tag):
        rows = v.instances_left(v.list_instances(key))
        mine = next((r for r in rows if r["id"] == instance_id), None)
        safe = {k: mine[k] for k in SNAP_FIELDS if mine and k in mine}
        safe.update(_at=time.strftime("%Y-%m-%d %H:%M:%S %z"), _tag=tag, _exists=mine is not None)
        with (out / "instance_snapshots.jsonl").open("a") as stream:
            stream.write(json.dumps(safe) + "\n")
        return mine

    def destroy():
        # https://docs.vast.ai/api-reference/instances/destroy-instance
        if listing("before_destroy"):
            v.api("DELETE", f"/instances/{instance_id}/", key)
        for _ in range(12):
            if listing("destroy_check") is None:
                return
            time.sleep(5)
        raise RuntimeError("Destruction non confirmée : exécuter check")

    try:
        for offer in offers[:3]:
            ceiling = v.worst_cost(offer, a.hours, a.disk, GB_MOVED)
            if ceiling > a.max_cost:
                raise RuntimeError("Plafond de l'offre suivante au-delà de --max-cost")
            log(f"Offre {offer['id']}, plafond estimé {ceiling:.4f} $ (15 Go)")
            extra = generic_env(a, offer)
            if extra:
                log(f"Commande : {extra['LAWM_RUN']}")
            body = create_body(job, a.disk, label, hard, ssh_pub, extra)
            try:
                response = v.api("PUT", f"/asks/{offer['id']}/", key, body)
                instance_id = int(response["new_contract"])
                break
            except (RuntimeError, KeyError, ValueError, TypeError) as creation_error:
                # A failed HTTP request can have created an instance: reconcile before any retry.
                rows = unrelated(v.instances_left(v.list_instances(key)),
                                 getattr(a, "ignore_instance", ()), fleet, label)
                mine = [r for r in rows if r.get("label") == label]
                if len(mine) == 1:
                    instance_id = mine[0]["id"]
                    break
                if rows:
                    raise RuntimeError("Création ambiguë, instances présentes : aucun nouvel essai") from None
                log(f"Refus de Vast : {creation_error}")
                if not isinstance(creation_error, v.OfferUnavailable):
                    raise RuntimeError("Création ambiguë ou refus non lié à la disponibilité : aucun nouvel essai") from None
                # cancel_unavail avoids pending contracts on an offer that has disappeared.
                log("Offre indisponible, aucune instance présente ; offre suivante")
        if instance_id is None:
            raise RuntimeError("Aucune instance créée après au plus trois essais")
        log(f"Instance {instance_id}, résultats : {out}")
        listing("created")
        # Attach this public key only to this instance; no account-key mutation.
        # https://github.com/vast-ai/vast-python/blob/master/vast.py (attach__ssh)
        try:
            v.api("POST", f"/instances/{instance_id}/ssh/", key, {"ssh_key": public_key.read_text().strip()})
        except RuntimeError as attach_error:  # 17/11: the key is also on the account, Vast attached it already
            if "already associated" not in str(attach_error):
                raise
            log("Clé SSH déjà attachée par le compte")
        common = ["-i", str(ssh_key), "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
                  "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                  "-o", "ServerAliveCountMax=3"]
        ssh, scp, target, running_since = None, None, None, None
        # 17/11: loading (image pull) took 15 min, then SSH never answered in the 5 min left of a 20 min budget
        # counted from creation. Now: 20 min to reach "running", then 10 more min for SSH, direct then proxy.
        while True:
            info = listing("waiting_for_ssh")
            if info is None:
                raise RuntimeError("Instance disparue avant transfert (contrôle d'hôte possible)")
            now = time.monotonic()
            if info.get("actual_status") == "running":
                running_since = running_since or now
                for host, port in v.ssh_addresses(info):
                    attempt = ["ssh", *common, "-p", str(port), f"root@{host}"]
                    ready = subprocess.run([*attempt, "mkdir -p /workspace/app"], capture_output=True, timeout=40)
                    if ready.returncode == 0:
                        target, ssh, scp = f"root@{host}", attempt, ["scp", *common, "-P", str(port)]
                        if fleet:
                            (out / "live" / "ssh.json").write_text(json.dumps({"target": target, "port": port}))
                        log(f"SSH prêt via {host}:{port} ({(now - started) / 60:.1f} min après la création)")
                        break
                    err = ready.stderr.decode(errors="replace").strip().splitlines()
                    log(f"SSH {host}:{port} refusé : {err[-1][:160] if err else ready.returncode}")
                if ssh:
                    break
                if now - running_since > 300:  # the GPU is billed while we wait (18/11: 0.08 $ for nothing)
                    raise RuntimeError("SSH indisponible 5 min après le démarrage")
            elif v.stopped_before_start(info, running_since, now - started):
                # 18/11, twice (4090 Henan, 3990X Puerto Rico): Vast set intended_status "stopped" within a minute and
                # the instance sat in loading/created for the whole 20 min. Give up after 3 min instead.
                raise RuntimeError("Vast a arrêté l'instance avant son démarrage : essayer une autre offre")
            elif v.never_started(info.get("actual_status"), now - started):
                raise RuntimeError("Instance jamais démarrée en 20 min")
            time.sleep(10)
        subprocess.run([*scp, str(bundle), target + ":/workspace/app/lawm_bundle.tar.gz.part"],
                       check=True, timeout=600, capture_output=True)
        subprocess.run([*ssh, "mv /workspace/app/lawm_bundle.tar.gz.part /workspace/app/lawm_bundle.tar.gz"],
                       check=True, timeout=40, capture_output=True)
        delivered = True
        log("Paquet livré")
        # Reserve the last 30min for retrieval / FETCHED before the hard stop.
        deadline = started + hard - 1800
        while time.monotonic() < deadline:
            info = listing("waiting_for_done")
            if fleet and info is not None:
                metadata = {k: info.get(k) for k in ("id", "dph_total", "start_date", "gpu_name")}
                metadata.update(ssh=[target.split("@", 1)[1], int(ssh[-2])], updated=time.time())
                dest = out / "live" / "instance.json"
                dest.with_suffix(".part").write_text(json.dumps(metadata))
                dest.with_suffix(".part").replace(dest)
                try:
                    copied = subprocess.run([*scp, "-r", target + ":/workspace/home/logs/.",
                                             str(out / "live" / "logs")], timeout=40, capture_output=True)
                    if copied.returncode:
                        log("Copie des logs live échouée")
                except (subprocess.SubprocessError, OSError):
                    log("Copie des logs live échouée")
            if info is None or info.get("actual_status") == "stopped":
                break
            try:
                # Keep a fresh copy of boot.log: if the instance dies, the reason stays on the Mac (17/11 trials).
                for name in ("boot.log", "run.log"):
                    subprocess.run([*scp, target + f":/workspace/home/{name}", str(out / name)], timeout=40,
                                   capture_output=True)
                done = subprocess.run([*ssh, "test -f /workspace/home/DONE"], timeout=40, capture_output=True)
                if done.returncode == 0:
                    for name in ("result.tar.gz", "boot.log", "boot_times.txt"):
                        subprocess.run([*scp, target + f":/workspace/home/{name}", str(out / (name + ".part"))],
                                       check=True, timeout=max(1, int(started + hard - time.monotonic() - 60)),
                                       capture_output=True)
                        (out / (name + ".part")).replace(out / name)
                    fetched = True  # all files safely local before acknowledging destructive cleanup
                    subprocess.run([*ssh, "touch /workspace/home/FETCHED"], check=True, timeout=40,
                                   capture_output=True)
                    log("Résultats reçus, FETCHED créé")
                    break
            except (subprocess.SubprocessError, OSError):
                log("SSH/transfert échoué, nouvel essai dans 60 s")
            time.sleep(60)
    except BaseException as exc:
        log(f"Échec du lancement : {type(exc).__name__}")
        raise
    finally:
        try:
            if instance_id is not None:
                if fetched or not delivered:
                    destroy()
                elif listing("retaining_results"):
                    v.api("PUT", f"/instances/{instance_id}/", key, {"state": "stopped"})
                    for _ in range(12):
                        current = listing("stop_check")
                        if current is None or current.get("actual_status") == "stopped":
                            break
                        time.sleep(5)
                    else:
                        raise RuntimeError("Arrêt non confirmé : exécuter check")
                    log("Instance arrêtée, disque conservé pour récupération (stockage encore facturé)")
        finally:
            if fleet:
                try:
                    status = int(instance_id is not None and listing("final_check") is not None)
                except RuntimeError as gone:  # 18/11: the instance destroyed itself after FETCHED -> 404
                    status = 0 if "no_such_instance" in str(gone) else 1
            else:
                status = check(key, getattr(a, "ignore_instance", ()))
    if status or not fetched:
        raise RuntimeError("Fin incomplète : voir launcher.log et check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["offers", "check", "plan", "go"])
    parser.add_argument("--stage", default="J1")
    parser.add_argument("--fleet", default="")
    parser.add_argument("--runs", default="")
    parser.add_argument("--bench", default="")
    parser.add_argument("--ignore-instance", type=int, nargs="*", default=[],
                        help="instances d'un autre travail en cours, à ne pas compter (ex. CTE M2)")
    parser.add_argument("--skip-offer", type=int, nargs="*", default=[], help="offres à écarter (hôte déjà en échec)")
    parser.add_argument("--eval-models", default="", help="J1 evaluation: arm:seed,... (run/eval_j1.py)")
    parser.add_argument("--eval-ckpts", default="", help="local folder of <arm>_s<seed>/{best.ckpt,config.yaml}")
    parser.add_argument("--eval-levels-lam", default="0.1")
    parser.add_argument("--eval-only", default="", help="condition names, comma separated (trial)")
    parser.add_argument("--eval-data", default="weak_pendulum.h5", help="training set of the models (sigma features)")
    parser.add_argument("--eval-split", default="split_weak_pendulum_episode_srnn_K80_val.15_seed42.json")
    parser.add_argument("--eval-l-max", type=float, default=1.0, help="J1-bis V/VK and their twin: 1.4")
    parser.add_argument("--devis", default="", help="ks:reps, e.g. 1,4:2 (planners' timings, run/devis_k.py)")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--hours", type=float, default=2)
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--disk", type=int, default=40)
    parser.add_argument("--vcpu", type=int, default=16)
    parser.add_argument("--ram", type=int, default=32)
    parser.add_argument("--gpu", nargs="+", default=["RTX 3090"], help='Noms Vast entre guillemets, ou séparés par virgule')
    parser.add_argument("--min-cuda", type=float, default=13.0)
    parser.add_argument("--min-cpu-ghz", type=float, default=4.0, help="Fréquence max du CPU de l'hôte (cpu_ghz Vast)")
    parser.add_argument("--max-cost", type=float, default=.5, help="Plafond estimé en $, hypothèse 15 Go")
    parser.add_argument("--ssh-key", default="~/.ssh/vast_ed25519")
    # Generic CPU-only job (CTE M2): a ready bundle, a command, the outputs to bring back.
    parser.add_argument("--bundle", default="", help="paquet .tar.gz tout prêt (sinon le paquet least-action-wm)")
    parser.add_argument("--workdir", default=".", help="dossier du projet dans le paquet (CTE : cte)")
    parser.add_argument("--run", default="", help="commande lancée dans --workdir ; {jobs} et {threads} remplacés")
    parser.add_argument("--jobs", type=int, default=6, help="tâches côte à côte ; threads = vCPU effectifs // jobs")
    parser.add_argument("--fetch", default="", help="motif des fichiers à rapatrier, relatif à --workdir")
    parser.add_argument("--cpu-only", action="store_true", help="aucun GPU requis : pas de filtre CUDA ni de contrôle")
    a = parser.parse_args()
    if a.cmd == "check":
        raise SystemExit(check(v.read_key()))
    if (not math.isfinite(a.hours) or a.hours <= 0 or not math.isfinite(a.max_cost) or a.max_cost <= 0
            or not math.isfinite(a.min_cuda) or min(a.k, a.disk, a.vcpu, a.ram) <= 0):
        parser.error("Ressources, heures et plafond doivent être positifs et finis")
    job = {"stage": a.stage, "runs": [r for r in a.runs.split(",") if r], "k": a.k,
           "hours": a.hours, "extra": a.extra}
    if a.bench:
        arm, ks, steps = a.bench.split(":")
        job["bench"] = {"arm": arm, "ks": [int(k) for k in ks.split(",")], "steps": int(steps)}
    if a.eval_models:
        if not a.eval_ckpts:
            parser.error("--eval-models nécessite --eval-ckpts")
        job["eval"] = {"models": a.eval_models, "levels_lam": a.eval_levels_lam, "only": a.eval_only,
                       "data": a.eval_data, "split": a.eval_split, "l_max": a.eval_l_max}
    if a.devis:
        ks, reps = a.devis.split(":")
        job["devis"] = {"ks": [int(k) for k in ks.split(",")], "reps": int(reps)}
        if min(job["devis"]["ks"]) <= 0 or job["devis"]["reps"] <= 0:
            parser.error("--devis : k et reps positifs")
    if a.run:
        if not (a.bundle and Path(a.bundle).expanduser().is_file() and a.fetch) or a.jobs <= 0:
            parser.error("--run nécessite --bundle (fichier existant), --fetch et --jobs > 0")
    else:
        # Validate stage/run syntax before any rental.
        from least_action_wm.run.pod_job import Job
        Job(**job).to_runs()
        if a.cmd == "go" and not (job["runs"] or a.bench or a.devis or a.eval_models):
            parser.error("go nécessite --runs, --bench, --devis ou --eval-models")
    names = [name.strip() for group in a.gpu for name in group.split(",") if name.strip()]
    query = v.search_query(a.min_cuda, a.vcpu, a.ram, gpu_names=None if a.cpu_only else names,
                           min_cpu_ghz=a.min_cpu_ghz)
    if a.cpu_only:  # any card, any driver: only the CPU, the RAM and the price matter
        query.pop("cuda_max_good", None)
        query.pop("gpu_ram", None)
    query["disk_space"] = {"gte": a.disk}
    offers = v.rank_offers(v.public_offers(query, v.read_key() if a.cmd == "go" else ""), a.disk, GB_MOVED,
                           a.hours, a.hours + 1)
    offers = [o for o in offers if o.get("id") not in set(a.skip_offer)]  # hosts that already failed us
    if not offers:
        raise SystemExit("Aucune offre répondant aux contraintes")
    for offer in offers[:5] if a.cmd == "offers" else offers[:1]:
        print(f"{offer['id']} {offer.get('gpu_name')} {offer.get('geolocation')} "
              f"reliability={offer.get('reliability')} CUDA={offer.get('cuda_max_good')} "
              f"down={offer.get('inet_down')} up={offer.get('inet_up')} Mb/s DLPerf={offer.get('dlperf', 0):.1f} "
              f"CPU={offer.get('cpu_name')} {offer.get('cpu_ghz', 0):.2f}GHz x{offer.get('cpu_cores_effective', 0):.0f} RAM={offer.get('cpu_ram', 0) / 1000:.0f}Go "
              f"PCIe={offer.get('pcie_bw')}Go/s disque={offer.get('disk_bw', 0):.0f}Mo/s "
              f"durée={float(offer['duration']) / 3600:.1f} h "
              f"complet={v.full_cost_per_hour(offer, a.disk, GB_MOVED, a.hours):.4f} $/h "
              f"plafond estimé={v.worst_cost(offer, a.hours, a.disk, GB_MOVED):.4f} $")
    if a.cmd != "go":
        print("Rien loué. Estimation : 15 Go (90 % download), marge 1 h ; disque arrêté facturé jusqu'à destruction.")
        return
    if v.worst_cost(offers[0], a.hours, a.disk, GB_MOVED) > a.max_cost:
        raise SystemExit("Plafond au-delà de --max-cost : rien loué")
    try:
        launch(a, offers, job)
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        # Do not stringify subprocess/API exceptions, which could contain sensitive command output.
        raise SystemExit(str(exc) if isinstance(exc, RuntimeError) else f"Échec {type(exc).__name__} : lancer check") from None


if __name__ == "__main__":
    main()
