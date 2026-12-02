#!/bin/bash
# Runs INSIDE the pod (travels in $LAWM_BOOT, see run/runpod.py). Reads only env vars set by the Mac launcher:
#   LAWM_IN_CODE  one-time code of the code bundle, sent from the Mac with `runpodctl send`
#   LAWM_JOB      the job (JSON), read by least_action_wm.run.pod_job
#   LAWM_HARD_S   dead-man timer in seconds: the pod stops itself at that time whatever happens
# RUNPOD_POD_ID / RUNPOD_API_KEY are injected by RunPod (a key scoped to this pod); the key is never printed.
set -u
# Everything this script prints also goes to boot.log, packed with the results (pod logs are not readable with our key).
mkdir -p /workspace/home && exec > >(tee -a /workspace/home/boot.log) 2>&1
stamp() { echo "$(date +%s) $1" >> /workspace/home/boot_times.txt; echo "== $(date +%H:%M:%S) $1"; }
stamp boot
# Same runpodctl as the Mac (3.1.1), called by its full path everywhere: its codes carry a relay index ("phrase-7")
# that the image's older copy reads differently (17/11: "message authentication failed"). Downloaded with Python (no
# curl needed) and checked against the release's sha256 list; without it the pod stops at once.
RPC=/usr/local/bin/runpodctl-lawm
export RUNPODCTL=$RPC
stop_pod() {   # three ways, the first that works: the API with the pod's own key, the pinned CLI, the image's CLI
  python3 - <<'PY' || $RPC pod stop "$RUNPOD_POD_ID" || runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"
import os, urllib.request
pod, key = os.environ["RUNPOD_POD_ID"], os.environ["RUNPOD_API_KEY"]
for url in (f"https://rest.runpod.io/v1/pods/{pod}/stop", f"https://api.runpod.io/v2/pods/{pod}/stop"):
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="POST", headers={"Authorization": f"Bearer {key}"}), timeout=30)
        raise SystemExit(0)
    except SystemExit:
        raise
    except Exception as e:
        print("stop via", url.split("/")[2], "failed:", type(e).__name__)
raise SystemExit(1)
PY
}
python3 - <<'PY' || { echo "pinned runpodctl not installed: stopping"; stop_pod; exit 1; }
import hashlib, os, urllib.request
V = "3.1.1"; R = f"https://github.com/runpod/runpodctl/releases/download/v{V}"
data = urllib.request.urlopen(f"{R}/runpodctl-linux-amd64", timeout=120).read()
sums = urllib.request.urlopen(f"{R}/checksums_{V}_sha256.txt", timeout=60).read().decode()
want = next(l.split()[0] for l in sums.splitlines() if l.split()[-1] == "runpodctl-linux-amd64")
assert hashlib.sha256(data).hexdigest() == want, "sha256 mismatch"
open("/usr/local/bin/runpodctl-lawm", "wb").write(data); os.chmod("/usr/local/bin/runpodctl-lawm", 0o755)
print("runpodctl", V, "installed, sha256 ok")
PY
$RPC version
# Host check BEFORE the 10-46 min install (17/11 22:49: a 4090 host whose CUDA failed at init, "CUDA unknown error").
# Through the driver itself (libcuda, no torch yet): its CUDA version must be >= 13 (our torch 2.15 is CUDA 13.2), and
# the card must take a context and a small allocation. Otherwise the pod deletes itself; the Mac sees it gone.
delete_pod() {
  python3 - <<'PY' || $RPC pod delete "$RUNPOD_POD_ID"
import os, urllib.request
pod, key = os.environ["RUNPOD_POD_ID"], os.environ["RUNPOD_API_KEY"]
urllib.request.urlopen(urllib.request.Request(f"https://api.runpod.io/v2/pods/{pod}", method="DELETE",
                       headers={"Authorization": f"Bearer {key}"}), timeout=30)
PY
}
nvidia-smi | head -4
python3 - <<'PY' || { echo "HOST CHECK FAILED: deleting the pod"; delete_pod; exit 1; }
import ctypes, sys
c = ctypes.CDLL("libcuda.so.1")
v, dev, ctx, ptr = ctypes.c_int(), ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p()
r = c.cuInit(0); print("cuInit", r)
c.cuDriverGetVersion(ctypes.byref(v)); print("driver CUDA", v.value // 1000, (v.value % 1000) // 10)
ok = r == 0 and v.value >= 13000
ok = ok and c.cuDeviceGet(ctypes.byref(dev), 0) == 0 and c.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
ok = ok and c.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(1 << 28)) == 0
print("host check", "ok" if ok else "FAILED"); sys.exit(0 if ok else 1)
PY
stamp host_ok
# dead-man switch first: if anything below hangs or crashes, the pod still stops (volume disk kept, GPU released)
( sleep "${LAWM_HARD_S:-14400}"; stop_pod ) &
mkdir -p /workspace/app && cd /workspace/app || exit 1
for i in 1 2 3 4 5 6; do   # the Mac sends the bundle at the same time: wait up to ~6 min for it
  $RPC receive "$LAWM_IN_CODE" && break
  sleep 60
done
[ -f lawm_bundle.tar.gz ] || { echo "bundle never arrived"; stop_pod; exit 1; }
stamp bundle_received
tar xzf lawm_bundle.tar.gz
mkdir -p /workspace/home/datasets && mv -f weak_pendulum.h5 /workspace/home/datasets/ 2>/dev/null
pip install -q uv==0.11.7 || { stop_pod; exit 1; }
stamp uv_ready
export UV_PROJECT_ENVIRONMENT=/workspace/app/.venv
# Install timed in two parts (17/11: ~46 min in all on a 3090 host, cause unknown): download + install, then bytecode.
uv sync --frozen --no-install-project && uv pip install --no-deps -e . || { stop_pod; exit 1; }
stamp synced
du -sh ~/.cache/uv /workspace/app/.venv 2>/dev/null
/workspace/app/.venv/bin/python -m compileall -q -j 0 /workspace/app/.venv/lib >/dev/null 2>&1
stamp bytecode
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader   # which card we really got
stamp job_start
/workspace/app/.venv/bin/python -m least_action_wm.run.pod_job
stop_pod   # pod_job deletes the pod itself after delivery; this only runs if it ended some other way
