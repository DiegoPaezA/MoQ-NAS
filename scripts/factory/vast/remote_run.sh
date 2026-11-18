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
# 3. work: one worker per GPU until the queue is empty; results are immutable files under data/factory/results
python3 scripts/factory/run_worker.py --campaign "$CAMPAIGN" --provider vastai --device cuda --max-jobs 100000
# 3b. throughput probe on the 45k pool (F2/F3 cost; timings only, never labels)
python3 scripts/factory/nss_throughput_probe.py --device cuda --precision bf16 --steps 120 --tag n3 || true
# 4. end-of-queue marker + manifest of everything to back up (checked locally before destroy)
python3 scripts/factory/vast/backup.py manifest --root data/factory --out data/factory/BACKUP_MANIFEST.json
touch data/factory/QUEUE_DONE
