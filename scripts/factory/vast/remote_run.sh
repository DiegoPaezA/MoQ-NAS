#!/usr/bin/env bash
# Runs ON the vast.ai instance (onstart). Idempotent: a restarted instance resumes the same queue; a job whose lease
# expired is re-claimed and continues from its last epoch checkpoint (same configuration and seed).
set -euo pipefail
W=/workspace/moqnas
CAMPAIGN=${NSS_CAMPAIGN:?NSS_CAMPAIGN not set}
# instance id for the result records: WATCHDOG.json (written by the Mac at deploy time) is the reliable source;
# CONTAINER_ID (set by vast.ai, unverified) is the fallback
_WD_ID=$(python3 -c "import json;print(json.load(open('$W/data/factory/WATCHDOG.json')).get('instance_id') or '')" 2>/dev/null || true)
export NSS_INSTANCE_ID=${NSS_INSTANCE_ID:-${_WD_ID:-${CONTAINER_ID:-unknown}}}
cd "$W"
# instance-side guardian (deadline / spend cap / idle / end of queue -> verified external push -> release), detached from
# any SSH session. Only when the Mac wrote data/factory/WATCHDOG.json at push time. One copy only (flock).
start_watchdog() {
  if [ -f data/factory/WATCHDOG.json ]; then
    if grep -q '"kind": "b2"' data/factory/WATCHDOG.json && [ -f /root/.config/b2/credentials ]; then
      command -v b2 >/dev/null || pip install -q b2==5.0.3
    fi
    nohup setsid flock -n /tmp/moqnas_watchdog.lock python3 scripts/factory/vast/instance_watchdog.py run \
      >> /workspace/watchdog.out 2>&1 < /dev/null &
  fi
}
clear_flags() { rm -f data/factory/QUEUE_DONE data/factory/QUEUE_INCOMPLETE data/factory/WATCHDOG_DONE.json; }   # flags describe THIS run only
# NSS_WATCHDOG_EARLY=1: the guardian starts before the installation, so a failed or endless setup is bounded too
# (setup_stop_min); SETUP_IN_PROGRESS stays until the worker is about to start. Default: it starts after the setup.
rm -f data/factory/SETUP_IN_PROGRESS
if [ "${NSS_WATCHDOG_EARLY:-0}" = "1" ]; then
  mkdir -p data/factory; clear_flags; touch data/factory/SETUP_IN_PROGRESS; start_watchdog
fi
# 1. software: pinned stack (skipped when the own image already provides it)
python3 -c "import torch,sys; sys.exit(0 if torch.__version__.split('+')[0]=='$(grep -oP '(?<=torch==)\S+' docker/requirements-nss-cuda.txt)' else 1)" 2>/dev/null \
  || pip install --extra-index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}" -r docker/requirements-nss-cuda.txt
# 2. preflight: code bundle = commit, GPU, bf16, dataset hash
python3 scripts/factory/vast/preflight.py --campaign "$CAMPAIGN"
[ "${NSS_WATCHDOG_EARLY:-0}" = "1" ] || clear_flags
# 2a. GPU-resident loader: used only if its batches are bit-identical to the reference loader ON THIS GPU (otherwise the
#     reference loader runs: slower, never different). Protocol and dataset are those of the campaign's jobs.
rm -f data/factory/GPU_LOADER_OK data/factory/GPU_LOADER_MISMATCH
if [ "${NSS_GPU_LOADER:-0}" = "1" ]; then
  read -r PROT DSET < <(python3 - "$CAMPAIGN" <<'PY'
import sys, sqlite3, json
db = sqlite3.connect(f"data/factory/queue/{sys.argv[1]}.sqlite", timeout=30)
j = json.loads(db.execute("SELECT job_json FROM jobs LIMIT 1").fetchone()[0])
print(j["train_protocol_version"], j["dataset_id"])
PY
)
  python3 scripts/factory/loader_parity.py --device cuda --protocol "$PROT" --dataset "$DSET" \
    || echo "GPU loader parity FAILED or not run: the reference CPU loader will be used"
fi
# 2b. guardian (default start; with NSS_WATCHDOG_EARLY it is already running and the lock keeps a single copy)
[ "${NSS_WATCHDOG_EARLY:-0}" = "1" ] || start_watchdog
rm -f data/factory/SETUP_IN_PROGRESS
# 3. work: one worker per GPU until the queue is empty; results are immutable files under data/factory/results.
#    The worker is relaunched (with growing waits, at most NSS_WORKER_RESTARTS times) if it exits while jobs remain,
#    e.g. after an error outside a job; a budget STOP_NEW is respected (no relaunch).
remaining() {   # jobs not yet finished: queued + running + failed_retryable
  python3 - "$CAMPAIGN" <<'PY'
import sys, sqlite3
db = sqlite3.connect(f"data/factory/queue/{sys.argv[1]}.sqlite", timeout=30)
c = dict(db.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
print(c.get("queued", 0) + c.get("running", 0) + c.get("failed_retryable", 0))
PY
}
for attempt in $(seq 1 "${NSS_WORKER_RESTARTS:-5}"); do
  python3 scripts/factory/run_worker.py --campaign "$CAMPAIGN" --provider vastai --device cuda --max-jobs 100000 \
    && echo "worker exited cleanly (attempt $attempt)" || echo "worker FAILED with status $? (attempt $attempt)"
  REM=$(remaining || echo unknown)
  [ "$REM" = "0" ] && break
  [ -f data/factory/STOP_NEW ] && { echo "STOP_NEW present with $REM jobs left: no relaunch"; break; }
  echo "$REM jobs left; relaunching in $((30 * attempt)) s"; sleep $((30 * attempt))
done
# 3b. throughput probe on the 45k pool (F2/F3 cost; timings only, never labels)
[ "$(remaining || echo unknown)" = "0" ] && { python3 scripts/factory/nss_throughput_probe.py --device cuda --precision bf16 --steps 120 --tag n3 || true; }
# 4. manifest of everything to back up (checked locally before destroy); QUEUE_DONE only when no job is left
python3 scripts/factory/vast/backup.py manifest --root data/factory --out data/factory/BACKUP_MANIFEST.json
if [ "$(remaining || echo unknown)" = "0" ]; then touch data/factory/QUEUE_DONE; else touch data/factory/QUEUE_INCOMPLETE; fi
