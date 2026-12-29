#!/usr/bin/env bash
# One line per node: container state, host memory available, and which overlay commit is installed.
source "$(dirname "$0")/common.sh"
for i in 0 1 2 3; do
  on "${NODES[$i]}" "echo \"rank $i \$(hostname -s): \$(docker ps --filter name=^/vllm_mistral5$ --format '{{.Status}}' | grep . || echo stopped)" \
    "avail=\$(( \$(awk '/MemAvailable/{print \$2}' /proc/meminfo) / 1048576 ))GiB overlay=\$(cat ~/$REMOTE_DIR/overlay.ref 2>/dev/null || echo none)\""
done
