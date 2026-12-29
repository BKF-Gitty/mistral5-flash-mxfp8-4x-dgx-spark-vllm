#!/usr/bin/env bash
# Long-context check against the serving cluster, saved as bench/results/longctx-<label>.txt.
# Usage: scripts/longctx.sh <label> [approx prompt tokens...]      (default: 250000 490000)
# For each size, plants three facts at 10%, 50% and 90% of a fresh document and asks for them back, then reports
# prefill speed, decode speed over the answer, and recall. A ~490K-token prompt takes about 6 minutes to read.
source "$(dirname "$0")/common.sh"
L=${1:?usage: scripts/longctx.sh <label> [tokens...]}; shift; SIZES=${*:-250000 490000}; C=${NODES[1]}; RD="$REMOTE_DIR/bench"
OUT="$ROOT/bench/results/longctx-$L.txt"; mkdir -p "$ROOT/bench/results"
rsync -a --delete --exclude results --exclude __pycache__ -e "ssh ${SSH_OPTS[*]}" "$ROOT/bench/" "$C:$RD/"
on "$C" "export MHOST=$MASTER_IP:$PORT MODEL=$SERVED_NAME; cd ~/$RD && python3 longctx.py $SIZES 2>&1" | tee "$OUT"
echo "saved bench/results/longctx-$L.txt"
