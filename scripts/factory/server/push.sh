#!/usr/bin/env bash
# Local -> server: the exact commit (git archive), the split manifests, the catalog and ONE queue. A queue that already
# exists on the server is never overwritten (it holds the progress). Needs an environment already installed there.
# Usage: push.sh <ssh_alias> <remote_dir> <campaign>
set -euo pipefail
HOST=$1; DIR=$2; CAMPAIGN=$3
ROOT=$(git rev-parse --show-toplevel); cd "$ROOT"
test -z "$(git status --porcelain)" || { echo "working tree not clean: commit first"; exit 1; }
test -f "data/factory/queue/$CAMPAIGN.sqlite" || { echo "no local queue $CAMPAIGN"; exit 1; }
SHA=$(git rev-parse HEAD)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
git archive --format=tar.gz -o "$TMP/code.tgz" "$SHA"; echo "$SHA" > "$TMP/CODE_SHA"
O=(-o BatchMode=yes -o ForwardAgent=no)
RSH="ssh -o BatchMode=yes -o ForwardAgent=no"
# the code of a campaign in progress is not replaced
ssh "${O[@]}" "$HOST" "if ls $DIR/data/factory/results/*/*/result.json >/dev/null 2>&1 && [ \"\$(cat $DIR/CODE_SHA)\" != $SHA ]; then echo 'results of another commit exist: not replacing the code'; exit 1; fi; mkdir -p $DIR/data/factory/queue"
scp -q "${O[@]}" "$TMP/code.tgz" "$TMP/CODE_SHA" "$HOST:$DIR/"
ssh "${O[@]}" "$HOST" "cd $DIR && tar -xzf code.tgz && rm code.tgz"
rsync -az -e "$RSH" data/factory/splits data/factory/catalog "$HOST:$DIR/data/factory/"
rsync -az --ignore-existing -e "$RSH" "data/factory/queue/$CAMPAIGN.sqlite" "data/factory/queue/${CAMPAIGN}_matrix.json" "$HOST:$DIR/data/factory/queue/"
ssh "${O[@]}" "$HOST" "sync"
echo "pushed $SHA to $HOST:$DIR"
