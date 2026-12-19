# Hy4 (770B MoE + DFly2) at TP8 on 8x NVIDIA DGX Spark

This recipe runs [`tencent/Hy4`](https://huggingface.co/tencent/Hy4), a 770B-parameter mixture-of-experts model
(~49B active) with a built-in DFly2 speculative drafter. It serves the model **tensor-parallel across 8 NVIDIA DGX
Spark (GB10)** nodes on a patched [TensorFold](https://github.com/atakann/TensorFold/tree/hy4-flash). It builds on
[spn259's 4-node recipe](https://github.com/spn259/hy4-770b-4x-dgx-spark-tensorfold) and adds:

- one engine patch, [`patches/0002-hy4-tp8-8x-spark.patch`](patches/0002-hy4-tp8-8x-spark.patch), which goes
  on top of upstream TensorFold and spn259's patch `0001`;
- an 8-way NVFP4 weight pipeline, and a tool that reshards the routed experts into a tensor-parallel layout;
- ops scripts (start, stop, memory guards, bench, soak), all driven by one `cluster.env`;
- GPU test harnesses that check the new kernels byte for byte against the old ones.

**Built with:** Google Gemini and Anthropic Claude, two AI models working together under the repository owner's
direction. See [How it was built](#how-it-was-built).

> Model weights are **not** included or redistributed. They come from Tencent under the Tencent Hy License.

## Results (8x GB10, TP8, single stream)

Final build (patch 0002 with the recommended switches, 128K context, 16K thinking budget). Temperature 0, the
prompts in `scripts/bench.py`. Decode tok/s comes from rank 0's own log and excludes prefill. Tokens per round
wander between runs (the model's output, and so the drafter's luck, changes with the drafts); ms/round and the
soak below are the steadier measures.

| workload | decode tok/s | tokens / round | ms / round |
|---|---|---|---|
| code (thinking off) | **58.6** | 3.98 | 67.9 |
| prose (thinking off) | **35.6** | 1.79 | 50.3 |
| JSON (thinking off) | **57.9** | 3.95 | 68.4 |
| thinking high | **50.1** | 3.12 | 62.3 |

- **Cold prefill** (new prompt, server warmed up): **1,500 tok/s at 8K, 1,441 at 60K (42 s), 1,412 at 118K (84 s)**.
  Before the prefill work below it was ~1,254 / 1,102 / 957. The first request after a restart also pays for graph
  capture and is slower (a 60K prompt took ~64 s).
- **Quality:** 6/6 on the bench's factual checks, on every build.
- **Long context (128K):** a 118K-token prompt recalled 3/3 facts planted at 10%, 50% and 90% depth. Follow-up turns
  reuse the cached prefix (0.2 s to first token). With 118K already in context, decode runs at prose ~31 / code
  ~55 tok/s.
- **30-minute mixed soak at 128K context:** 165 requests (code, prose, tool calls, thinking, plus a 60K prompt every
  10 minutes), **0 errors**. Lowest MemAvailable on any node was 42 GiB, and the guard raised no alerts. Live
  averages: code 62.9, prose 37.9, tool 68.5, think 53.6 tok/s; 60K prompts took 41.7-42.2 s. (Tool calls are
  ~20-30 tokens, so their tok/s mostly reflects the reply's length: this build's reply was 29 tokens, the last
  one's 16.)
- **Requests that cross 2,048 tokens no longer crash the engine** (a drafter bug; see "Always on" in
  [docs/CHANGES.md](docs/CHANGES.md)). `scripts/cross2048.py` is the regression test.

### Progression

Each step adds to the one before. Full trial tables are in [docs/RESULTS.md](docs/RESULTS.md), and what each change
does is in [docs/CHANGES.md](docs/CHANGES.md).

| build | code | prose | json | think | ms/round code / prose | cold prefill 8K / 60K |
|---|---|---|---|---|---|---|
| upstream + 0001 (drafts fixed at 6) | 29.0 | 12.5 | 27.0 | 24.2 | ~155 / ~154 | 688 / 507 |
| + hyper-connection kernels, BF16 sums | 33.8 | 13.2 | 28.4 | 25.4 | | 820 / 578 |
| + RoCE8 sums, adaptive drafts, prefill V2 | 34.2 | 18.7 | 30.9 | 27.5 | 126.4 / 97.5 | 1,177 / 1,045 |
| + shared-expert split-K | 36.4 | 20.9 | 35.3 | 30.7 | 113.8 / 87.9 | 1,181 / 1,010 |
| + tensor-parallel routed experts (resharded weights) | 42.8 | 26.4 | 42.0 | 37.3 | 97.9 / 73.4 | 1,243 / 1,099 |
| + tensor-core attention projections | 44.2 | 26.9 | 41.9 | 38.1 | 94.9 / 66.3 | 1,247 / 1,102 |
| + drafter sharding, FP8 drafter MLPs | 51.1 | 29.2 | 50.7 | 44.8 | 81.0 / 60.1 | |
| + decode glue kernels | 55.6 | 32.7 | 54.0 | 44.9 | 78.8 / 57.1 | 1,254 / 1,043 |
| + faster RoCE all-gathers | 57.4 | 34.2 | 56.1 | 46.1 | 76.2 / 54.7 | (unchanged) |
| + prefill scratch fix, 128K context (one bench run, same decode path) | 55.0 | 34.5 | 56.4 | 54.9 | | 118K: 845 (first request) |
| + drafter fix at the 2,048-token crossing, 16K thinking budget | 53.0 | 34.6 | 56.4 | 55.3 | | ~1,254 / 1,102; 118K: 957 |
| + indexer rows split across ranks, radix top-k select | 53.9 | 34.7 | 55.5 | 44.0 | | 1,266 / 1,229; 118K: 1,199 |
| + sequence-parallel prefill sums, folded MoE combine | 56.2 | 34.4 | 54.3 | 45.9 | 73.8 / 55.1 (118K: 97.8 / 66.3)* | 1,519 / 1,455; 118K: 1,411 |
| + decode indexer on the tensor-core scorer, sharded q_a / kv_a | | | | | 70.9 / 51.9 (118K: 86.1 / 62.1)* | (unchanged) |
| **+ few-row split top-k select, FP8 drafter head (final)** | **58.6** | **35.6** | **57.9** | **50.1** | **68.3 / 50.3 (118K: 81.2 / 60.0)*** | 1,500 / 1,441; 118K: 1,412 |

A one-token step (drafting off) went from 67.4 ms to 49.5 ms. The prefill-fix through sequence-parallel rows are one
bench run each at 128K context, measured on a warmed-up server; their decode differences are run-to-run noise (the
decode path did not change), and "think" varies with how long the model chooses to think. From the drafter-fix row
on, prefill is measured after a warm-up request; the 845 above it was the first request after startup.
\* ms/round from `scripts/decab.py` (fixed prompts: short, and follow-ups at 118K of context), the same requests on
every build, so these compare directly.

## Hardware and software

- **8x NVIDIA DGX Spark (GB10, sm_121, 128 GB LPDDR5x shared by CPU and GPU)**, one rank per node. ConnectX-7 with both 200G RoCEv2
  ports cabled to **one switch**, so every node is one hop from every other. The engine's RoCE all-gathers need
  that; on a ring they fall back to NCCL. One node (rank 0, the "hub") runs the scripts and must reach the other
  seven by key-based ssh.
- **Disk:** a full run keeps the FP8 download eighth (~97 GB), the converted parts, the expert-parallel checkpoint
  and the resharded experts on each node. Plan for roughly 400 GB free NVMe per node (an estimate; delete the FP8
  download after conversion to save ~97 GB).
- **TensorFold** [atakann/TensorFold](https://github.com/atakann/TensorFold) branch `hy4-flash`, commit
  `3da0ab5b3110360f7445167e657ac4eb03cb7603`
  - plus [spn259 patch 0001](https://github.com/spn259/hy4-770b-4x-dgx-spark-tensorfold/blob/cba92aa8562c0c597690084e2cd00c6dbfe145cb/patches/0001-hy4-770b-cuda-dsa-ring-tp4.patch)
    (commit `cba92aa`, sha256 `549a9ed9...`, checked by the build);
  - plus **patch 0002** from this repo.
- **Zig 0.17.0** (TensorFold's `minimum_zig_version`; fetched and sha256-checked by `scripts/fetch-upstream.sh`).
- **CUDA 13.3**, in the container `nvidia/cuda:13.3.1-devel-ubuntu24.04`, building for **sm_121a**
  (`-Dsm=121a -Dnative-fp-decode=true`). Do not build with a host nvcc 13.0: its ptxas can hang on sm_121a kernels.
- NCCL 2.31.2 on the host (prefill-size sums and startup), Docker with the NVIDIA container runtime, and Python 3.
- The quantizer runs in a PyTorch + CUDA container (`TORCH_IMAGE` in `cluster.env`).

## Step by step

All commands run on the hub from the repo root unless a step says "on each node".

### 0. Configure

```bash
cp cluster.env.example cluster.env
$EDITOR cluster.env      # node IPs, users, hostnames, ssh options, model paths, HCA/NIC names, ports
```

Every script reads `cluster.env`, and nothing about your site is hard-coded anywhere else. The defaults name the
two RoCE ports of a DGX Spark (`rocep1s0f1`, `roceP2p1s0f1`); check yours with `ibv_devices`.

### 1. Get the weights: quantize `tencent/Hy4-FP8` 8 ways

This is what was done for the results above. Each node downloads and converts only its own eighth of the 245
shards, on its own GPU. Then the hub exchanges the pieces, so each node ends up with a complete expert-parallel
rank folder.

```bash
scripts/fetch-upstream.sh                      # pinned TensorFold, spn259 recipe (patch 0001, quantize_hy4.py), Zig
weights/make-part-lists.py weights/lists       # 8 download lists with sha256 (set HF_TOKEN if the repo is gated)
weights/push-tools.sh                          # tools + lists + cluster.env -> ~/$HY4_DIR/weights on every node
# on each node K (0..7), with nothing else using the GPU or most of the memory:
bash ~/hy4/weights/pull-part.sh K              # its eighth of Hy4-FP8 (re-runnable, checksummed)
bash ~/hy4/weights/convert-part.sh K           # FP8 -> ModelOpt NVFP4 experts (+BF16 attention/drafter), 8 buckets
# back on the hub, once every node printed "convert done":
weights/swap-parts.sh                          # exchange pieces via the hub; hard-link $HY4_EP_MODEL/rank<r>
```

The quantizer is spn259's NVFP4 math, used unchanged (`quantize_hy4.py`, fetched at a pinned commit). Our
`weights/quantize_hy4_local.py` wraps it to read local shards and write 8 expert buckets instead of 4.

*Not tested:* spn259 also publishes pre-sharded **TP4** weights
([spnichol/Hy4-NVFP4-DFly2](https://huggingface.co/spnichol/Hy4-NVFP4-DFly2)). The tools here expect an 8-way
expert-parallel layout (rank r holds experts 32r..32r+31, with `world: 8` in its index metadata), so using those
would mean splitting each TP4 rank's 64 experts into two buckets. That has not been done or verified.

### 2. Reshard the routed experts into the tensor-parallel layout

`TF_HY4_MOE_TP=1` needs every rank to hold a 1/8 slice of all 256 experts instead of 32 whole experts:

```bash
python3 -I weights/reshard_moe_tp.py selftest                 # no writes: checks the cut against a byte reference
python3 -I weights/reshard_moe_tp.py plan                     # probes all nodes, disk check; writes nothing
python3 -I weights/reshard_moe_tp.py run --yes --common symlink
```

It takes about 6 minutes for all 8 nodes and is standard library only. Safety rules:
- hosts come **only** from `cluster.env`: exactly 8 well-formed, distinct entries, and each worker checks its own
  hostname;
- the source `$HY4_EP_MODEL` is opened read-only;
- the destination `$HY4_MODEL` must not exist yet, and every file is created new (`O_EXCL`);
- every transferred file is checked by sha256, every header is checked, and a sample of experts is re-cut from the
  source and compared byte for byte.

`--common symlink` (what was used) links the non-expert files to the source folders, so **keep `$HY4_EP_MODEL`**.
The default, `--common copy`, makes the new folders independent at the cost of ~47 GB more per node.

### 3. Build the engine

```bash
scripts/build.sh            # upstream @3da0ab5b3 + 0001 + 0002, built in the CUDA 13.3 container
                            # -> ~/$HY4_DIR/bin/tensorfold-native (start.sh copies it to the other nodes)
tests/build-tests