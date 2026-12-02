#!/bin/bash
# Vast onstart; no RunPod tools. Never print the environment or injected keys.
# CONTAINER_ID / CONTAINER_API_KEY and self-stop/destroy verified:
# https://docs.vast.ai/guides/instances/docker-environment.md
set -u
# Vast images keep their Python in /venv/main (onstart may not see it on PATH).
[ -d /venv/main/bin ] && export PATH="/venv/main/bin:$PATH"
mkdir -p /workspace/home
exec > >(tee -a /workspace/home/boot.log) 2>&1
stamp() { echo "$(date +%s) $1" >> /workspace/home/boot_times.txt; echo "== $(date +%H:%M:%S) $1"; }
stamp boot
# REST lifecycle verified in https://github.com/vast-ai/vast-python/blob/master/vast.py
# Inline stdlib helper works before bundle/uv installation.
instance_action() {
  LAWM_EXIT_ACTION="$1" python3 - <<'LIFECYCLE'
import json, os, urllib.request
try:
    ident = int(os.environ["CONTAINER_ID"])
    key = os.environ["CONTAINER_API_KEY"]
    destroy = os.environ["LAWM_EXIT_ACTION"] == "destroy"
    request = urllib.request.Request(
        f"https://console.vast.ai/api/v0/instances/{ident}/",
        method="DELETE" if destroy else "PUT",
        data=None if destroy else json.dumps({"state": "stopped"}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.loads(response.read() or b"{}")
        if result.get("success") is False:
            raise RuntimeError()
except Exception:
    print("Lifecycle request failed; Mac must finish lifecycle")
    raise SystemExit(1)
LIFECYCLE
}
stop_instance() { instance_action stop; }
destroy_instance() { instance_action destroy; }
# Start timer BEFORE host check: even a hanging CUDA call must eventually stop.
( sleep "${LAWM_HARD_S:-14400}"; stop_instance ) &
nvidia-smi | head -4
[ "${LAWM_CPU_ONLY:-0}" = 1 ] && echo "CPU-only job: no CUDA host check" || python3 - <<'PY' || { echo "HOST CHECK FAILED: destroying the instance"; destroy_instance; exit 1; }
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
mkdir -p /workspace/app
cd /workspace/app || { stop_instance; exit 1; }
# Mac uploads to .part then renames atomically, so tar never sees a partial upload.
for ((i=0; i<120; i++)); do
  [ -f lawm_bundle.tar.gz ] && break
  sleep 5
done
[ -f lawm_bundle.tar.gz ] || { echo "bundle never arrived"; stop_instance; exit 1; }
stamp bundle_received
tar xzf lawm_bundle.tar.gz || { stop_instance; exit 1; }
mkdir -p /workspace/home/datasets && mv -f weak_pendulum*.h5 /workspace/home/datasets/ 2>/dev/null
python3 -m pip install -q uv==0.11.7 || python3 -m pip install -q --break-system-packages uv==0.11.7 || { stop_instance; exit 1; }
stamp uv_ready
cd "/workspace/app/${LAWM_WORKDIR:-.}" || { stop_instance; exit 1; }
APP=$PWD
export UV_PROJECT_ENVIRONMENT=$APP/.venv
# Install timed in two parts (17/11: ~46 min in all on a 3090 host, cause unknown): download + install, then bytecode.
unset VIRTUAL_ENV   # the image's /venv/main must not receive our packages
uv python install 3.12 || { stop_instance; exit 1; }   # the image has 3.13; the project pins 3.12
uv sync --frozen --no-install-project && uv pip install --python "$APP/.venv/bin/python" --no-deps -e . || { stop_instance; exit 1; }
stamp synced
du -sh ~/.cache/uv "$APP/.venv" 2>/dev/null
"$APP/.venv/bin/python" -m compileall -q -j 0 "$APP/.venv/lib" >/dev/null 2>&1
stamp bytecode
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader   # which card we really got
stamp job_start
if [ -n "${LAWM_RUN:-}" ]; then
  # Generic job (CTE M2, 18/11): the launcher chose the command and its parallelism from the offer's vCPUs.
  echo "run: $LAWM_RUN"; nproc; free -g | head -2
  PATH="$APP/.venv/bin:$PATH" bash -c "$LAWM_RUN" > /workspace/home/run.log 2>&1
  echo "run exit $?" >> /workspace/home/run.log
  stamp run_done
  # shellcheck disable=SC2086  # LAWM_FETCH is a glob on purpose
  tar czf /workspace/home/result.tar.gz -C "$APP" $LAWM_FETCH -C /workspace/home run.log boot.log boot_times.txt
  touch /workspace/home/DONE
  for ((i=0; i<${LAWM_FETCH_WAIT_MIN:-30}*12; i++)); do [ -f /workspace/home/FETCHED ] && break; sleep 5; done
  [ -f /workspace/home/FETCHED ] && destroy_instance || stop_instance
  exit 0
fi
"$APP/.venv/bin/python" -m least_action_wm.run.vast_job
stop_instance
