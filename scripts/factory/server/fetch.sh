#!/usr/bin/env bash
# Server -> local: status, a consistent snapshot of the queue, results and logs, into data/factory/server/<campaign>/.
# Safe while the campaign runs; it changes nothing in the campaign. Weights are not copied unless --with-checkpoints.
# Usage: fetch.sh <ssh_alias> <remote_dir> <campaign> [--with-checkpoints]
set -euo pipefail
HOST=$1; DIR=$2; CAMPAIGN=$3; EXTRA=${4:-}
ROOT=$(git rev-parse --show-toplevel); OUT="$ROOT/data/factory/server/$CAMPAIGN"; mkdir -p "$OUT/queue"
O=(-o BatchMode=yes -o ForwardAgent=no)
RSH="ssh -o BatchMode=yes -o ForwardAgent=no"
ssh "${O[@]}" "$HOST" "cd $DIR && mkdir -p data/factory/results && PYTHONDONTWRITEBYTECODE=1 env/bin/python scripts/factory/server/unattended_runner.py status --campaign $CAMPAIGN && env/bin/python -c \"
import sqlite3
a = sqlite3.connect('data/factory/queue/$CAMPAIGN.sqlite', timeout=30); b = sqlite3.connect('data/factory/runner/$CAMPAIGN.snapshot.sqlite')
a.backup(b); b.close()\""
rm -f "$OUT/queue/$CAMPAIGN.sqlite" "$OUT/queue/$CAMPAIGN.sqlite-wal" "$OUT/queue/$CAMPAIGN.sqlite-shm"
rsync -az -e "$RSH" "$HOST:$DIR/data/factory/runner/$CAMPAIGN.snapshot.sqlite" "$OUT/queue/$CAMPAIGN.sqlite"
rsync -az --exclude '.tmp-*' -e "$RSH" "$HOST:$DIR/data/factory/results" "$HOST:$DIR/data/factory/runner" "$HOST:$DIR/CODE_SHA" "$OUT/"
[ "$EXTRA" = "--with-checkpoints" ] && rsync -az --exclude '.tmp-*' -e "$RSH" "$HOST:$DIR/data/factory/checkpoints" "$OUT/"
echo "results fetched: $(find "$OUT/results" -name result.json 2>/dev/null | wc -l | tr -d ' ') in $OUT"
