#!/usr/bin/env bash
# Runs ON EACH NODE (scripts/start.sh copies it there and calls it). Starts one tensor-parallel rank of
# Mistral 5 Flash in the container `vllm_mistral5`. Rank 0 serves the OpenAI-compatible API on $PORT.
# Every setting arrives as an environment variable from start.sh (cluster.env + the profile).
set -euo pipefail
: "${RANK:?}" "${NNODES:?}" "${MASTER_IP:?}" "${MASTER_PORT:?}" "${PORT:?}" "${FABRIC_IF:?}" "${RAIL1:?}" "${RAIL2:?}"
: "${MODEL_DIR:?}" "${SERVED_NAME:?}" "${IMAGE:?}" "${CACHE_DIR:?}" "${GMU:?}" "${MAXLEN:?}" "${SEQS:?}" "${MTP_K:?}"
FLAGS="${FLAGS:-}"; OVERLAY="${OVERLAY:?}"; NO_OVERLAY="${NO_OVERLAY:-0}"; NAME=vllm_mistral5; MODEL_CT=/models/$(basename "$MODEL_DIR")

FABIP=$(ip -4 -o addr show "$FABRIC_IF" 2>/dev/null | awk '{print $4}' | cut -d/ -f1)
[ -n "$FABIP" ] || { echo "FATAL: no IPv4 on $FABRIC_IF" >&2; exit 1; }
for dev in "$RAIL1" "$RAIL2"; do [ -d "/sys/class/infiniband/$dev" ] || { echo "FATAL: missing RDMA device $dev" >&2; exit 1; }; done
[ -f "$MODEL_DIR/params.json" ] || { echo "FATAL: no params.json in $MODEL_DIR" >&2; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "FATAL: image $IMAGE not present (scripts/build-image.sh)" >&2; exit 1; }
[ "$NO_OVERLAY" = 1 ] || [ -d "$OVERLAY" ] || { echo "FATAL: overlay missing at $OVERLAY (scripts/install.sh)" >&2; exit 1; }
# NO_OVERLAY=1 (profiles/stock.env) runs the image exactly as built: the baseline every result is compared with.
OVL=(-v "$OVERLAY:/overlay:ro"); [ "$NO_OVERLAY" = 1 ] && OVL=()
mkdir -p "$CACHE_DIR"
docker rm -f "$NAME" >/dev/null 2>&1 || true
AVAIL_GB=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
[ "$AVAIL_GB" -ge 100 ] || { echo "FATAL: MemAvailable ${AVAIL_GB} GiB < 100 GiB: something else is using this node's memory" >&2; exit 4; }

HEADLESS=(); [ "$RANK" -eq 0 ] || HEADLESS=(--headless)
ENVF=(); for kv in ${FLAGS//,/ }; do ENVF+=(-e "$kv"); done
echo "rank=$RANK fabip=$FABIP mtp_k=$MTP_K flags=${FLAGS:-none} overlay=$([ "$NO_OVERLAY" = 1 ] && echo off || echo on) avail=${AVAIL_GB}GiB"

# VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0: the fork's own fused all-reduce uses torch symmetric memory and works on
# one node only (multi-node fails with 'Failed to send fd'). This recipe's RoCE path replaces it.
docker run -d --name "$NAME" --restart no \
  --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  --network host --ipc host --shm-size 32g --gpus all \
  --device /dev/infiniband:/dev/infiniband \
  -v "$MODEL_DIR:$MODEL_CT:ro" -v "$CACHE_DIR:/cache" "${OVL[@]}" \
  -e VLLM_HOST_IP="$FABIP" -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e OMP_NUM_THREADS=8 \
  -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA="$RAIL1,$RAIL2" \
  -e NCCL_SOCKET_IFNAME="$FABRIC_IF" -e GLOO_SOCKET_IFNAME="$FABRIC_IF" -e TP_SOCKET_IFNAME="$FABRIC_IF" \
  -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET \
  -e NCCL_NVLS_ENABLE=0 -e NCCL_CROSS_NIC=1 -e NCCL_CUMEM_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 \
  -e NCCL_DEBUG=WARN -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
  -e VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0 \
  "${ENVF[@]}" \
  --entrypoint sh "$IMAGE" -c 'if [ -d /overlay ]; then cp -r /overlay/. /usr/local/lib/python3.14/dist-packages/ && echo "overlay applied"; fi; exec "$@"' sh \
    vllm serve "$MODEL_CT" \
    --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port "$PORT" \
    --tokenizer-mode mistral --config-format mistral --load-format mistral \
    --tensor-parallel-size "$NNODES" \
    --gpu-memory-utilization "$GMU" --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" ${BATCHED:+--max-num-batched-tokens "$BATCHED"} \
    --speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $MTP_K}" \
    --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
    --distributed-executor-backend mp --nnodes "$NNODES" --node-rank "$RANK" \
    --master-addr "$MASTER_IP" --master-port "$MASTER_PORT" "${HEADLESS[@]}"

sleep 3
docker ps --filter "name=^/${NAME}$" --format '{{.Names}} {{.Status}}' | grep -q . || { echo "$NAME exited" >&2; docker logs --tail 40 "$NAME" >&2; exit 1; }
