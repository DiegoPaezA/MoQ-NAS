#!/usr/bin/env bash
# Runs ON the vast.ai instance (onstart). Idempotent: a restarted instance resumes the same queue; a job whose lease
# expired is re-claimed and continues from its last epoch checkpoint (same configuration and seed).
set -euo pipefail
W=/workspace/moqnas
CAMPAIGN=${NSS_CAMPAIGN:?NSS_CAMPAIGN not set}
export NSS_INSTANCE_ID=${NSS_INSTANCE_ID:-${CONTAINER_ID:-unknown}}   # CONTAINER_ID: set by vast.ai (unverified)
cd "$W"
# 1. software: pinned stack (skipped when the own image already provides it)
python3 -c "import torch,sys; sys.exit(0 if torch.__version__.split('+')[0]=='$(grep -oP '(?<=torch==)\S+' docker/requirements-nss-cuda.txt)' else 1)" 2>/dev/null \
  || pip install --extra-index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}" -r docker/requirements-nss-cuda.txt
# 2. preflight: code bundle = commit, GPU, bf16, dataset hash
python3 scripts/factory/vast/preflight.py --campaign "$CAMPAIGN"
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
