#!/usr/bin/env bash
# Wait until rank 0 serves /v1/models (default timeout 25 minutes). Exits 1, with rank 0's last log lines, if a rank dies.
source "$(dirname "$0")/common.sh"
T=${1:-1500}; t0=$(date +%s)
while :; do
  on "${NODES[0]}" "curl -sf -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null" && { echo "ready after $(( $(date +%s)-t0 ))s"; exit 0; }
  for i in 0 1 2 3; do
    on "${NODES[$i]}" "docker ps -q --filter name=^/vllm_mistral5$ | grep -q ." || {
      echo "rank $i container is gone"; on "${NODES[$i]}" "docker logs --tail 40 vllm_mistral5 2>&1"; exit 1; }
  done
  [ $(( $(date +%s)-t0 )) -gt "$T" ] && { echo "not ready after ${T}s"; on "${NODES[0]}" "docker logs --tail 30 vllm_mistral5 2>&1"; exit 1; }
  sleep 15
done
