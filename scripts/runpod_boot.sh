#!/bin/bash
# Runs INSIDE the pod (travels in $SLD_BOOT, see run/runpod.py). Reads only env vars set by the Mac launcher:
#   SLD_IN_CODE  one-time code of the code bundle, sent from the Mac with `runpodctl send`
#   SLD_JOB      the job (JSON), read by least_action_wm.run.pod_job
#   SLD_HARD_S   dead-man timer in seconds: the pod stops itself at that time whatever happens
# RUNPOD_POD_ID / RUNPOD_API_KEY are injected by RunPod (a key scoped to this pod); the key is never printed.
set -u
# Same runpodctl as the Mac (3.1.1), called by its full path everywhere: its codes carry a relay index ("phrase-7")
# that the image's older copy reads differently (17/11: "message authentication failed"). Downloaded with Python (no
# curl needed) and checked against the release's sha256 list; without it the pod stops at once.
RPC=/usr/local/bin/runpodctl-sld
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
open("/usr/local/bin/runpodctl-sld", "wb").write(data); os.chmod("/usr/local/bin/runpodctl-sld", 0o755)
print("runpodctl", V, "installed, sha256 ok")
PY
$RPC version
# dead-man switch first: if anything below hangs or crashes, the pod still stops (volume disk kept, GPU released)
( sleep "${SLD_HARD_S:-14400}"; stop_pod ) &
mkdir -p /workspace/app && cd /workspace/app || exit 1
for i in 1 2 3 4 5 6; do   # the Mac sends the bundle at the same time: wait up to ~6 min for it
  $RPC receive "$SLD_IN_CODE" && break
  sleep 60
done
[ -f sld_bundle.tar.gz ] || { echo "bundle never arrived"; stop_pod; exit 1; }
tar xzf sld_bundle.tar.gz
mkdir -p /workspace/home/datasets && mv -f weak_pendulum.h5 /workspace/home/datasets/ 2>/dev/null
pip install -q uv==0.11.7 || { stop_pod; exit 1; }
export UV_PROJECT_ENVIRONMENT=/workspace/app/.venv
uv sync --frozen --no-install-project --compile-bytecode && uv pip install --no-deps -e . || { stop_pod; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader   # which card we really got
/workspace/app/.venv/bin/python -m least_action_wm.run.pod_job
stop_pod   # pod_job deletes the pod itself after delivery; this only runs if it ended some other way
