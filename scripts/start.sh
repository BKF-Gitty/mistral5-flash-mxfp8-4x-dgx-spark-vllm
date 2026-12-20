#!/usr/bin/env bash
# Start all four ranks with a profile (default profiles/recommended.env), then wait until rank 0 answers.
# Usage: scripts/start.sh [profile.env]      Startup takes about 6 minutes (weights, then CUDA graph capture).
source "$(dirname "$0")/common.sh"
[ $# -ge 1 ] && PROFILE=$1
[ -f "$PROFILE" ] || { echo "no profile $PROFILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$PROFILE"
: "${MTP_K:?profile must set MTP_K}"; FLAGS=${FLAGS:-}; NO_OVERLAY=${NO_OVERLAY:-0}
ENVS="RANK=%d NNODES=$NNODES MASTER_IP=$MASTER_IP MASTER_PORT=$MASTER_PORT PORT=$PORT FABRIC_IF=$FABRIC_IF RAIL1=$RAIL1 RAIL2=$RAIL2"
ENVS+=" MODEL_DIR=$MODEL_DIR SERVED_NAME=$SERVED_NAME IMAGE=$IMAGE CACHE_DIR=$CACHE_DIR GMU=$GMU MAXLEN=$MAXLEN SEQS=$SEQS"
ENVS+=" MTP_K=$MTP_K FLAGS=$FLAGS NO_OVERLAY=$NO_OVERLAY BATCHED=${BATCHED:-}"
echo "profile: $PROFILE"
for i in 3 2 1 0; do
  # shellcheck disable=SC2059
  e=$(printf "$ENVS" "$i")
  on "${NODES[$i]}" "cd ~/$REMOTE_DIR && env $e OVERLAY=\$HOME/$REMOTE_DIR/overlay bash launch-rank.sh" 2>&1 | sed "s/^/[rank $i] /" &
done
wait
exec "$(dirname "$0")/ready.sh"
