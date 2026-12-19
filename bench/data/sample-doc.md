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
tests/build-tests.sh        # optional: compile the GPU harnesses (add --run on an idle GPU)
```

Manual equivalent:
```bash
git clone -b hy4-flash https://github.com/atakann/TensorFold && cd TensorFold
git checkout 3da0ab5b3110360f7445167e657ac4eb03cb7603
git apply /path/to/0001-hy4-770b-cuda-dsa-ring-tp4.patch
git apply /path/to/hy4-tp8-recipe/patches/0002-hy4-tp8-8x-spark.patch
docker run --rm --user $(id -u):$(id -g) -e HOME=/src/.home -v /path/to/zig-0.17.0:/zig:ro -v $PWD:/src -w /src \
  nvidia/cuda:13.3.1-devel-ubuntu24.04 \
  /zig/zig build native -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121a -Dnative-fp-decode=true
```

### 4. Start, use, stop

```bash
scripts/start.sh            # preflight on all 8 nodes, sync engine + scripts, launch, start the guard
tail -f ~/hy4/run/rank0.log # wait for "serving hy4"
curl -s http://<hub>:8895/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "hy4", "messages": [{"role": "user", "content": "Write a Python LRU cache."}],
  "chat_template_kwargs": {"reasoning_effort": "no_think"}, "max_tokens": 512}'
scripts/stop.sh             # STOP EVERYTHING
```

- **`scripts/stop.sh` is the one command to remember.** It stops every rank and every guard on all 8 nodes (TERM,
  then KILL after a 20 s drain), then prints each node's free memory. Run it any time, as often as you like. It
  exits non-zero if anything is still running or a node is unreachable.
- `start.sh` refuses to launch if any node has less than `START_MIN_FREE_GIB` (100) GiB available, already runs a
  rank, or lacks its weights. There is **no auto-restart**.
- Use a different binary or switch set: `HY4_BIN=tensorfold-native-x HY4_ENV="TF_HY4_... HY4_MODEL=/path" scripts/start.sh`.
  `HY4_ENV=""` gives plain upstream + 0001 behaviour (plus the always-on changes); point `HY4_MODEL` at
  `$HY4_EP_MODEL` for that.
- Benchmarks: `python3 scripts/bench.py all`, `python3 scripts/longctx.py 118000`, `python3 scripts/soak.py 1800`,
  `python3 scripts/cross2048.py` (the 2,048-crossing regression), `python3 scripts/thinkbudget.py`,
  `python3 scripts/decab.py` (decode ms/round and output hashes, short and at 30K / 118K of context), and
  `scripts/trial.sh <label> <binary> "<switches>"` / `scripts/prefill-ab.sh ...` for a full restart + A/B.

### Memory and safety

GB10's GPU allocates from the same 128 GB as the OS. Running it out can **hard-lock a node** instead of failing an
allocation, and a node that is out of memory stops answering ssh before anything gets killed. So there are two
independent guards, and both are always on:

| guard | where | trips when | action |
|---|---|---|---|
| `localguard.sh` | every node, next to its rank; needs no network | MemAvailable < `LOCAL_FLOOR_GIB` (6) | kills the local rank |
| `guard.sh` | hub | any node < `GUARD_FLOOR_GIB` (8) GiB; a rank died while others live (3 checks); a node missed 3 checks | runs `stop.sh` on all nodes |

At 128K context (`HY4_CONTEXT=131072`), each node holds ~67.6 GiB on the GPU: ~62 GiB of weights plus the attention
cache, which costs about 95 KB per token on every node. After a 118K-token prompt every node still had 41-44 GiB
available. Before the prefill scratch fix (see [docs/CHANGES.md](docs/CHANGES.md)), scratch memory grew with the
square of the prompt length: ~7 GiB at 60K, and a 118K prompt drove nodes to 7 GiB free and tripped the guard.
At 64K the soak's minimum was 32 GiB. TensorFold keeps `RESERVE_GIB` (12) unallocated. Do not build, convert or run harnesses on a node that is
serving unless you have checked its headroom.

## Environment switches

Every switch defaults to off/upstream behaviour, and rank 0's value wins on all ranks. A malformed value on any rank
makes every rank exit with a message.

**Recommended serving set** (the default `HY4_SERVE_ENV`; these produced the results above):
```
TF_HY4_ROCE8=1 TF_HY4_DRAFTS=auto TF_HY4_PREFILL_V2=1 TF_HY4_SHARED_SPLIT=auto TF_HY4_MOE_TP=1
TF_HY4_ATTN_PROJ=2 TF_HY4_FAST_ROUND=2 TF_HY4_GLUE=all TF_HY4_ROCE_FAST=3 TF_HY4_INDEX_SPLIT=1
TF_HY4_FAST_SELECT=1 TF_HY4_SEQ_PARALLEL=1 TF_HY4_COMBINE_FIX=1 TF_HY4_DECODE_INDEX=1
TF_HY4_SELECT_SPLIT=1 TF_HY4_DRAFT_HEAD=1 HY4_THINK_BUDGET=16384   HY4_MODEL=<resharded dir>
```

| switch | values (default first) | what it does | recommended | exact? |
|---|---|---|---|---|
| `TF_HY4_FP8` | (upstream) on, `0` | attention projection weights quantized BF16 -> FP8 E4M3 on load; `0` keeps BF16 (not tested here; `TF_HY4_ATTN_PROJ` runs on the FP8 weights) | on (`rank.sh` sets `1`) | - |
| `TF_HY4_ROCE8` | `0`, `1`, `ref` | sums <= 512 KiB over one-shot RoCE writes on 8 ranks (rank-order FP32 sum); `ref` = same sum over NCCL all-gather, for comparison | `1` | deterministic; not NCCL's order |
| `TF_HY4_DRAFTS` | `6`, `1`..`6`, `auto` | drafts per round; `auto` picks 1/2/4/6 each round from DFly2's confidence head and a calibrated cost model | `auto` | lossless |
| `TF_HY4_DRAFTS_CONF` | on, `0` | `0`: adaptive mode ignores the confidence head (acceptance EWMA only) | on | lossless |
| `TF_HY4_ROW_COST_MS` | `102.5,9.62` | round-cost model T(k) = t0 + slope*k used by `auto` | default | lossless |
| `TF_HY4_PREFILL_V2` | `0`, `1`, `2` | prefill kernels: `1` FlashMLA-style attention + 128x128 W8A16 projections + tensor-core DSA scoring; `2` adds W8A8 FP8 projections | `1` | BF16-noise level |
| `TF_HY4_SHARED_SPLIT` | `0`, `1`/`auto`, `N` | split-K decode gate-up for the shared expert and dense MLP | `auto` | reassociation |
| `TF_HY4_MOE_TP` | `0`, `1`/`auto`, `nosplit`, `2`/`4`/`6`/`8`/`12` | tensor-parallel routed experts (needs the resharded checkpoint) with adaptive or fixed split-K | `1` | reassociation |
| `TF_HY4_ATTN_PROJ` | `0`, `1`/`auto`, `2`/`shard` | small-M FP8 tensor-core attention projections + fused norms; `2` also shards q_a/kv_a and all-gathers them (needs `ROCE8=1`) | `2` | **bit-exact** |
| `TF_HY4_FAST_ROUND` | `0`, `1`, `2` | drafter: sharded correction/fusion matrices, padded head gathers, folded round calls; `2` adds FP8 drafter MLPs | `2` | lossless |
| `TF_HY4_GLUE` | `0`, `1`/`auto`, `all`, `0x00`-`0x1f`, list | decode glue: `hc` 0x02, `memsets` 0x04, `overlap` 0x08, `mla_glue` 0x10 (auto = these four, bit-exact); `mla` 0x01 split-KV attention (in `all`) | `all` | auto bit-exact; `all` width-invariant |
| `TF_HY4_ROCE_FAST` | `0`, `1`, `2`, `3` | bit 0: per-rail pinned proxy threads, cyclic peers, selective signaling; bit 1: fused gather + rank-order sum (+ epilogue) kernel | `3` | **bit-exact** |
| `TF_HY4_INDEX_SPLIT` | `0`, `1` | prompt steps of 64+ rows: each rank scores and picks top-k for 1/8 of the DSA indexer's rows, then an in-place NCCL all-gather shares the lists (it was replicated on all 8) | `1` | **bit-exact** |
| `TF_HY4_FAST_SELECT` | `0`, `1` | radix top-2048 select for the indexer, one read of the scores: 4.7-4.9x faster at 64K+ keys, slower below ~16K (tenths of a ms) | `1` | **bit-exact** (same lists, same order) |
| `TF_HY4_SEQ_PARALLEL` | `0`, `1` | prompt steps of 1,024+ rows: each layer's sum becomes a reduce-scatter, each rank runs hc_post / hc_pre / norm on its 1/8 of the rows, then one all-gather | `1` | **numerics change**: NCCL reduce-scatter sums in a different order than all-reduce; the row blocking itself is bit-exact in the harness |
| `TF_HY4_COMBINE_FIX` | `0`, `1` | prompt MoE: skips the one-expert copy combine of the shared expert and folds its add into the routed combine | `1` | **bit-exact** |
| `TF_HY4_DECODE_INDEX` | `0`, `1` | decode and verify steps (under 8 rows) score the DSA indexer with the 8-row tensor-core kernel instead of one CTA per row (which re-read every key per row) | `1` | **bit-exact** |
| `TF_HY4_SELECT_SPLIT` | `0`, `1` | top-2048 select for 1-16 rows at 8K+ keys spreads each row over many CTAs (it used at most 7 of 48 SMs); ~2x faster per launch | `1` | **bit-exact** (same lists, same order) |
| `TF_HY4_DRAFT_HEAD` | `0`, `1` | the drafter proposes tokens with a per-row FP8 copy of the lm_head shard (+89 MiB per rank); the target still verifies with BF16 | `1` | lossless |
| `TF_HY4_ROCE_CPUS` | auto, `c0[,c1]` | CPUs for the two rail proxy threads (default: picked from the allowed CPU set) | auto | - |
| `TF_ROCE_HCA` | from `NCCL_IB_HCA` | RoCE device names for the engine's all-gathers (else an include-form `NCCL_IB_HCA`, else the two Spark rails) | unset | - |
| `TF_ROCE` | on, `0` | `0` disables the engine's RoCE all-gathers (everything over NCCL) | on | - |
| `TF_NVFP4_DECODE_WARPS` | (upstream) | NVFP4 decode warps; `1` was tried, no change | unset | - |

Script-level variables, passed through `HY4_ENV`:
- `HY4_MODEL=<dir>`: checkpoint root holding `rank0..7`;
- `HY4_NO_DRAFTS=1`: plain one-token decode;
- `HY4_NSYS=1`: run rank 0 under `nsys launch`;
- `HY4_THINK_BUDGET=<tokens>`: default cap on thinking tokens (`--thinking-budget`; see below);
- `HY4_LOOP_GUARD=1`: close the think block early when the reasoning starts repeating (`--loop-guard`; off by default).

## Thinking budget

With thinking on (`"chat_template_kwargs": {"reasoning_effort": "high"}`; Hy4's template accepts only `no_think`
and `high`), the server caps the think block at `HY4_THINK_BUDGET` tokens (16,384 in the recommended set). At the
cap it emits Hy4's think-close token and the model writes its answer. A request can set its own cap with a
top-level `"thinking_budget": N`, or `-1` for no cap. This uses TensorFold's generic budget and loop-guard support;
no engine code was added for it.

Why 16K: published studies of budget forcing on reasoning and knowledge-work tasks show quality curves flattening
somewhere between ~4K and ~16K thinking tokens, and hard truncation below the knee hurts more than not thinking at
all. 16K stays above the knee and still bounds a runaway request to about 6 minutes of decode. Two caveats:
- at Tencent's recommended temperature 0.9, a forced close can lead the model to keep reasoning inside the answer
  (reported by jakejharris for Hy4 on TensorFold); keep `max_tokens` well above the budget;
- the loop guard is off by default: it can cut genuine long reasoning short. `scripts/thinkbudget.py` checks both
  a tiny per-request budget and the server default.

## Known limitations

- **Not batch-invariant across verify widths.** The target's numerics depend slightly on how many rows a round
  verifies, so long greedy outputs change whenever the drafter makes different choices. Changing a drafter switch
  can therefore change long outputs even though every draft is verified. This was already true of the upstream
  engine.
- **Long outputs past 2,048 tokens of context are not exactly repeatable with `TF_HY4_DRAFTS=auto`.** Short prompts
  repeat byte for byte. At 30K-118K of context, two fresh starts of the same build can differ. With drafting off
  (`HY4_NO_DRAFTS=1`) or a fixed depth (`TF_HY4_DRAFTS=6`) they are identical, so prefill and the target are
  deterministic: a small run-to-run difference in the drafter flips adaptive depth choices, which changes verify
  widths (above). One race in the drafter's key list was found and fixed (always on); the remaining source is not
  found yet. Use a fixed draft count when you need exact repeats.
- **Prose is acceptance-bound:** about 1.8 accepted tokens per round, versus about 4.0-4.4 on code. A round's fixed
  cost is still ~45-55 ms: per-layer gathers (~8 ms, latency-bound), routed experts (bandwidth-bound), MLA, and the
  drafter's sequential stage.
- **The target's lm_head stays BF16.** An FP8 head for the target changed greedy output on 3 of 10 prompts (98.4%
  argmax agreement), so FP8 is used only for draft proposals (`TF_HY4_DRAFT_HEAD`), where it is lossless.
- **No structured output:** `response_format` (JSON schema) and `tool_choice: "required"` or a named tool need
  constrained decoding, which TensorFold's Hy4 path refuses ("structured output is not built for Hy4-flash yet"),
  even with `libtfgrammar` built (`scripts/build.sh --grammar`). `tool_choice: "auto"` works; the soak ran tool calls
  that way. This comes from reading the engine source, not from a run on the final build.
- **Text only:** image parts are refused (the Hy4 vision tower has no native kernels in TensorFold).
- **Long context costs decode speed and time.** At 118K tokens of context, decode is about a tenth slower (prose
  ~31, code ~55 tok/s), and a cold 118K prompt takes ~84 s. The 30-minute soak ran at 128K context with 60K
  prompts; 118K prompts were checked by the long-context test. Above 128K was not tried.
- **`TF_HY4_SEQ_PARALLEL` is not bit-identical to the replicated path**: NCCL's reduce-scatter adds the 8 partials in a
  different order than its all-reduce, so prompt-step activations differ at the BF16-rounding level. Quality, needle
  recall and the bench were unchanged; leave it off if you need byte-identical prefill against older builds.
- **Single stream** (`--parallel 1`). Concurrent requests queue and run one after another (checked with 3 at once:
  all completed); a request queued behind a long thinking run waits for it. The one-token path (`--no-drafts`) is
  not CUDA-graphed.
- **Prefill** is ~1,400-1,500 tok/s from 8K to 118K. What remains is mostly the routed experts and attention of
  each 2,048-row chunk; the indexer, which grew with depth, is now split 8 ways.
- Tested only on the hardware above. The scripts assume one switch-connected 8-node cluster and a hub that reaches
  every node.

## How it was built

The engineering was done by **AI models working together, under the repository owner's direction**:

- **Google Gemini** (`gemini-4-neon-high` and `gemini-4-carbon-high`, through the `agy` CLI) wrote most of the
  kernels and engine patches, analysed the nsys traces, and surveyed the community's Spark work.
- **Anthropic Claude** (Claude Code, Opus 5.5) orchestrated the work, reviewed every patch against the source, fixed
  bugs, and wrote the bitwise test harnesses and the resharding tool (a rewrite). It also merged the stacks and ran
  the cluster trials and soaks.

The workflow for each change: **Gemini writes the patch -> Claude reviews and fixes it and writes a bitwise
harness against the real kernels -> the harness runs on a GB10 GPU -> A/B on the 8-node cluster (quality + speed +
output hashes) -> 30-minute soak before promotion.** The reviews caught real bugs, among them:
- a resharder that could have written to the wrong machines;
- an agreement-bit collision between two switches;
- attention output that depended on the verify width;
- a RoCE send-queue overflow at 2 and 4 ranks;
- a drafter graph replay that clobbered the target's hidden state.

Details are in [docs/CHANGES.md](docs/CHANGES.md).

The 128K and prefill round used the same pipeline with work assigned by strength: Gemini's Hydrogen model ran
the research sweeps (budget-forcing studies, how vLLM and TensorFold shard the indexer and hyper-connections), its
Neon model wrote the radix select and indexer-split kernels, and its Carbon model was kept for the hardest design
questions. Claude profiled prefill with nsys, root-caused the 2,048-token crash and the scratch-arena growth, wrote
the sequence-parallel and combine changes, wrote the split and SP harnesses, and ran the A/B trials and the soak.

The decode round worked the same way. Claude profiled decode with nsys, found the indexer re-reading every key per
row at depth, switched decode to the existing tensor-core scorer, and wrote its harness. It also traced the
long-context run-to-run differences to the drafter, fixing one ordering race there and leaving a fixed draft count
as the way to get exact repeats. In parallel, Gemini's Neon model wrote the few-row split top-k select and the FP8
drafter head, with their harnesses. On the GPU, one Neon harness needed a compile fix, and the select's real speed-up
was 2x rather than the 5x Neon estimated. Claude merged the two, ran the A/B and the soak, and promoted the build.

## Credits

- **[tencent/Hy4](https://huggingface.co/tencent/Hy4)**, Tencent: the model and its DFly2 drafter. Weights are under
  the Tencent Hy License and are not redistributed here.
- **[atakann/TensorFold](https://github.com/atakann/TensorFold/tree/hy4-flash)** (`hy4-flash` branch of
  TensorFold, by the TensorFold contributors), Apache-2.0: the inference engine. **Code from:** patch 0002 modifies
  TensorFold source files and adds three new ones; see the header of the patch and [NOTICE](NOTICE).
- **[spn259/hy4-770b-4x-dgx-spark-tensorfold](https://github.com/spn259/hy4-770b-4x-dgx-spark-tensorfold)** by
  Steven Nichols: the Hy4 port this builds on. **Code from:**
  - patch `0001` (Hy4 family support, DSA indexer kernels, IndexCache, ring-safe all-gather), applied unchanged;
  - `quantize_hy4.py` (streaming NVFP4 quantizer), used unchanged; `weights/quantize_hy4_local.py` is derived from it;
  - the build recipe (Zig 0.17, CUDA 13.3 container, sm_121a flags).
- **[jjang-ai/hy4-dgx-spark](https://github.com/jjang-ai/hy4-dgx-spark)** (Hy4 TP4 on SGLang). **Ideas from**, no
  code:
  - Hy4's DFly2 checkpoint carries a trained `confidence_head.proj` that can choose the draft depth each round (their
    StairCut controller). `TF_HY4_DRAFTS=auto` uses that head with its own controller.
  - Their stack TP-shards the routed experts (SGLang's default). That prompted us to measure the expert-parallel
    straggler cost, which led to `TF_HY4_MOE_TP`.
- **[jakejharris/jjh-hy4-dgx-spark](https://github.com/jakejharris/jjh-hy4-dgx-spark)** (Hy4 TP4 on TensorFold).
  **Ideas from**, no code:
  - a strict rank-0-first FP32 sum, so replicated computations agree on every rank, and fusing the RoCE gather with
    that sum and the hyper-connection update (used in `TF_HY4_ROCE8` and `TF_HY4_ROCE_FAST=3`);
  - pricing draft depth from a fixed, calibrated row-cost model instead of live timers (`TF_HY4_ROW_COST_MS`);
  - their write-up of verify-width BF16 drift, which explains the batch-invariance note above;
  - their findings on Hy4 thinking budgets (forced closes at temperature 0.9), which shaped the budget defaults.
- **[vllm-project/vllm](https://github.com/vllm-project/vllm)**, Apache-2.0. **Ideas from**, no code:
  - ShardQ ([vllm-project/vllm#67490](https://github.com/vllm-project/vllm/pull/67490)): give each tensor-parallel
    rank a slice of the prompt's query rows, so the sparse-attention indexer scores only those (`TF_HY4_INDEX_SPLIT`;
    ShardQ uses zigzag slices and all-to-alls, here it is contiguous blocks and one all-gather of the top-k lists);
  - token-sharded hyper-connections ([vllm-project/vllm#67659](https://github.com/vllm-project/vllm/pull/67659)):
    reduce-scatter, per-rank hyper-connection math, all-gather (`TF_HY4_SEQ_PARALLEL`).
- **TensorFold's GLM indexer row split** (`glm/cuda_sparse.zig`,
  [ashhart/TensorFold@780b491](https://github.com/ashhart/TensorFold/commit/780b491219d9db6453056c76418f3afd8eec0efb)),
  already in the base tree but used only by the GLM family: the block layout (`per = ceil(rows / world)`) that
  `TF_HY4_INDEX_SPLIT` follows for Hy4.
- **[ciprianveg/gb10-tensorfold](https://github.com/ciprianveg/gb10-tensorfold)**: their GLM-5.3 TP8 results on the
  same hardware class were our yardstick for round time and prefill. Numbers only.
- [mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar) (optional `--grammar` build), [Zig](https://ziglang.org),
  NVIDIA CUDA and NCCL.

## License

- This repository (scripts, docs, tests, and patch 0002) is licensed under the **Apache License 2.0**; see
  [LICENSE](LICENSE). Patch 0002 is a derivative work of TensorFold (Apache-2.0); see [NOTICE](NOTICE).
- `weights/quantize_hy4_local.py` is derived from spn259's `quantize_hy4.py` (published under MIT / Apache-2.0) and
  keeps its attribution header. Patch 0001 and `quantize_hy4.py` are fetched from their repository, not copied here.
- **Model weights are under the Tencent Hy License.** They are not included, and the resharded or quantized
  checkpoints you produce remain subject to it.
