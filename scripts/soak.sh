#!/usr/bin/env bash
# Mixed-load soak against the serving cluster, saved as bench/results/soak-<label>.txt.
# Usage: scripts/soak.sh <label> [minutes=30]      SOAK_LONG_TOKENS=400000 makes the long request ~400K tokens
# Waves of 1-6 users at once (chat, prose, Arabic, 4K-document work, JSON, tool calls, sampled requests) and a
# ~120K-token request every 12th wave. Every response is checked. Afterwards, counts errors in each rank's log.
source "$(dirname "$0")/common.sh"
L=${1:?usage: scripts/soak.sh <label> [minutes]}; M=${2:-30}; C=${NODES[1]}; RD="$REMOTE_DIR/bench"
OUT="$ROOT/bench/results/soak-$L.txt"; mkdir -p "$ROOT/bench/results"
rsync -a --delete --exclude results --exclude __pycache__ -e "ssh ${SSH_OPTS[*]}" "$ROOT/bench/" "$C:$RD/"
{ echo "== soak $L ${M} min  $(date '+%F %T')"
  on "$C" "export MHOST=$MASTER_IP:$PORT MODEL=$SERVED_NAME SOAK_LONG_TOKENS=${SOAK_LONG_TOKENS:-118000}; cd ~/$RD && python3 soak.py $M 2>&1"
  echo "== errors in each rank's log (Traceback / ERROR / CUDA error / illegal memory access)"
  for i in 0 1 2 3; do
    echo "rank $i: $(on "${NODES[$i]}" "docker logs vllm_mistral5 2>&1 | grep -ciE 'traceback|\bERROR\b|cuda error|illegal memory'")"
  done; } 2>&1 | tee "$OUT"
echo "saved bench/results/soak-$L.txt"
