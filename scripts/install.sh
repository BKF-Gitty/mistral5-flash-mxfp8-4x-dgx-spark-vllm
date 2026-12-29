#!/usr/bin/env bash
# Copy the launcher and overlay/ (this recipe's changes to the image's Python packages) to every node.
# The overlay is copied over site-packages when each container starts, so the image itself is never modified.
source "$(dirname "$0")/common.sh"
REF=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)
for n in "${NODES[@]}"; do
  on "$n" "mkdir -p ~/$REMOTE_DIR"
  rsync -a --delete -e "ssh ${SSH_OPTS[*]}" "$ROOT/scripts/launch-rank.sh" "$n:$REMOTE_DIR/"
  rsync -a --delete --exclude __pycache__ -e "ssh ${SSH_OPTS[*]}" "$ROOT/overlay/" "$n:$REMOTE_DIR/overlay/"
  on "$n" "echo $REF > ~/$REMOTE_DIR/overlay.ref" && echo "installed $REF on $n"
done
