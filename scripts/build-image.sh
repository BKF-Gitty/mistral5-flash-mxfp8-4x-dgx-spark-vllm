#!/usr/bin/env bash
# Build the serving image on every node from benjaminpetit/nemochonk-gb10 at commit ead53fb (Apache-2.0):
# the official vLLM nightly of Mistral's fork's base commit, Mistral's fork (Mistral5-NemoChonk-Preview @16916ca)
# on top, and a three-line patch that routes GB10 (SM121) to the fork's Hopper/Triton kernels. No CUDA compiling.
# About 43 GB per node; the nightly base image is downloaded once per node.
source "$(dirname "$0")/common.sh"
GB10_REPO=https://github.com/benjaminpetit/nemochonk-gb10.git
GB10_COMMIT=ead53fb38c0da0d883950fd27db8a23ac46ab802
for n in "${NODES[@]}"; do
  on "$n" "set -e; d=\$(mktemp -d); git clone -q $GB10_REPO \$d && git -C \$d checkout -q $GB10_COMMIT \
    && docker build -q -t $IMAGE \$d && rm -rf \$d && docker image inspect $IMAGE --format '{{.Id}}'" 2>&1 | sed "s/^/[$n] /" &
done
wait
