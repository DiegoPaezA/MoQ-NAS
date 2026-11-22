#!/usr/bin/env bash
# Instance -> local backup, every N minutes while the instance lives (results, queue with its events, logs; the
# epoch checkpoints too so that a lost instance can be resumed elsewhere). Usage: sync_pull.sh <host> <port> <id> [minutes]
set -euo pipefail
HOST=$1; PORT=$2; ID=$3; EVERY=${4:-15}
ROOT=$(git rev-parse --show-toplevel); DEST="$ROOT/data/factory/vast/instance_$ID"; mkdir -p "$DEST"
while true; do
  rsync -az -e "ssh -p $PORT -i ${SSH_KEY:-$HOME/.ssh/moqnas_vast} -o IdentitiesOnly=yes" root@"$HOST":/workspace/moqnas/data/factory/{results,queue,checkpoints,BACKUP_MANIFEST.json,QUEUE_DONE} "$DEST/" 2>/dev/null || true
  rsync -az -e "ssh -p $PORT -i ${SSH_KEY:-$HOME/.ssh/moqnas_vast} -o IdentitiesOnly=yes" root@"$HOST":/workspace/remote_run.log "$DEST/" 2>/dev/null || true
  date "+%F %T pulled"; test -f "$DEST/QUEUE_DONE" && { echo "queue done"; break; }
  sleep $((EVERY*60))
done
