#!/usr/bin/env bash
# Stop and remove the rank container on all four nodes, then show each node's free memory.
source "$(dirname "$0")/common.sh"
for n in "${NODES[@]}"; do on "$n" 'docker rm -f vllm_mistral5 >/dev/null 2>&1; true' & done; wait
exec "$(dirname "$0")/status.sh"
