#!/usr/bin/env bash
# Local -> instance: the exact commit (git archive, no working-tree changes), the split manifests, the catalog,
# the protocols and the queue. Usage: sync_push.sh <ssh_host> <ssh_port> [--dry-run]
set -euo pipefail
HOST=$1; PORT=$2; DRY=${3:-}
ROOT=$(git rev-parse --show-toplevel); cd "$ROOT"
test -z "$(git status --porcelain)" || { echo "working tree not clean: commit first"; exit 1; }
SHA=$(git rev-parse HEAD)
TMP=$(mktemp -d); git archive --format=tar.gz -o "$TMP/code.tgz" "$SHA"; echo "$SHA" > "$TMP/CODE_SHA"
RUN="ssh -p $PORT -i ${SSH_KEY:-$HOME/.ssh/moqnas_vast} -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new root@$HOST"
CMDS=("$RUN mkdir -p /workspace/moqnas/data/factory"
      "scp -P $PORT -i ${SSH_KEY:-$HOME/.ssh/moqnas_vast} -o IdentitiesOnly=yes $TMP/code.tgz $TMP/CODE_SHA root@$HOST:/workspace/"
      "$RUN \"tar -xzf /workspace/code.tgz -C /workspace/moqnas\""
      "rsync -az -e 'ssh -p $PORT -i ${SSH_KEY:-$HOME/.ssh/moqnas_vast} -o IdentitiesOnly=yes' data/factory/splits data/factory/catalog data/factory/queue root@$HOST:/workspace/moqnas/data/factory/")
# instance-side guardian: its configuration is computed by the Mac from the real balance (never from the repository)
[ -f data/factory/WATCHDOG.json ] || echo "WARNING: no data/factory/WATCHDOG.json -> the instance has NO autonomous limits (attended mode only; run budget_supervisor.py watchdog-config first)" >&2
if [ -f data/factory/WATCHDOG.json ]; then
  CMDS+=("rsync -az -e 'ssh -p $PORT -i ${SSH_KEY:-$HOME/.ssh/moqnas_vast} -o IdentitiesOnly=yes' data/factory/WATCHDOG.json root@$HOST:/workspace/moqnas/data/factory/")
fi
# write-only B2 key for the instance (a SEPARATE restricted key, never the owner key): ~/.config/b2/instance_credentials
if [ -f "$HOME/.config/b2/instance_credentials" ]; then
  CMDS+=("$RUN \"mkdir -p /root/.config/b2 && chmod 700 /root/.config/b2\"")
  CMDS+=("scp -P $PORT -i ${SSH_KEY:-$HOME/.ssh/moqnas_vast} -o IdentitiesOnly=yes $HOME/.config/b2/instance_credentials root@$HOST:/root/.config/b2/credentials")
  CMDS+=("$RUN \"chmod 600 /root/.config/b2/credentials\"")
fi
# CODE_SHA LAST: the onstart script starts remote_run.sh as soon as it appears, and the guardian (with NSS_WATCHDOG_EARLY at
# once) needs its configuration and credentials already in place
CMDS+=("$RUN cp /workspace/CODE_SHA /workspace/moqnas/")
for c in "${CMDS[@]}"; do if [ "$DRY" = "--dry-run" ]; then echo "[dry-run] $c"; else eval "$c"; fi; done
