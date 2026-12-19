# What each change does

Every change lives in `overlay/` (a copy of the files it modifies or adds, laid out like the image's
`site-packages`) and sits behind its own environment variable, off by default. With no variables set, the overlay
behaves like the stock image. `profiles/recommended.env` turns on the set measured in [RESULTS.md](RESULTS.md).

This recipe is the companion original-quality recipe plus one change that trades a little accuracy for speed:
section 0, 8-bit non-expert weights. Sections 1-7 are identical in both recipes and leave the arithmetic exactly as
it was, or change only the order in which FP32 sums are added. The measured accuracy cost of section 0 is in
"Accuracy" in [RESULTS.md](RESULTS.md).

Profile of the stock build, per drafting round (rank 0, nsys): about 87 ms of GPU work for ~2.45 accepted tokens.
BF16 non-expert matrix-vector products 41.6 ms, MoE experts 12.8 ms, NCCL all-reduce 12.2 ms (147 calls of
~84 us), the drafter's three full-vocabulary heads 9.1 ms, the target head 3.2 ms, the FP32 router 2.7 ms.

## 0. 8-bit non-expert weights (the one change that is not exact)

`VLLM_MISTRAL5_ONLINE_MXFP8=1`, `VLLM_MISTRAL5_SM121_MXFP8_DECODE=1`

The checkpoint stores every non-expert weight (attention and GDP projections, dense FFNs, shared experts, the MoE
latent projections, the drafter's linears) in BF16, and the routed experts in MXFP4. At decode, reading the BF16
weights is the largest cost. This change quantizes them to MXFP8 (FP8 E4M3 values with one shared power-of-two
scale per 32) **while the model loads**, so the download is the official checkpoint and nothing else. The target
head stays BF16 with FP32 logits, so the final choice of each token still uses the original head weights.

- **Why MXFP8 and not per-channel FP8:** on the real weights, one scale per output row gave 85-103% relative error
  on rows with outliers; per-32 scales gave about 4%.
- **Kernels:** for 8 or fewer rows (decode, verify), custom GB10 W8A16 kernels read the FP8 values and scales that
  b12x already stores and accumulate in FP32 (84-94% of peak bandwidth); larger batches go to b12x's MXFP8 GEMM,
  which on SM12x is preferred over CUTLASS (based on
  [PR #19](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/19); the online-quantization idea is from
  [issue #20](https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/20)). Both sit in one custom op, so
  `torch.compile` sees a single graph.
- **Memory:** weights drop to ~59 GiB per Spark, leaving ~12 GiB more for the KV cache.
- **Cost:** a small, measurable change in the model's next-token distribution, larger on Arabic than on English.
  See "Accuracy" in [RESULTS.md](RESULTS.md) before choosing this recipe over the original-quality one.

## 1. One-shot RoCE sums across the four nodes

`VLLM_ROCENANTE_ALLREDUCE=1`, `VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL=1`

On a multi-node GB10 cluster the fork falls back to NCCL for every tensor-parallel sum: ~84 us each, 147 per
round. FlashInfer already ships RoCEnante (`b12x.comm.roce`), a one-shot RDMA all-reduce and all-gather for small
messages; this change wires it into vLLM's TP communicator for messages up to 2 MiB (NCCL keeps larger ones, such
as prefill chunks) and records it inside the CUDA graphs. A 4 x 5632 BF16 all-reduce drops from 67 us to 20.5 us
and the drafter's logits all-gather from 497 us to 179 us.

The second flag fuses the sum with the model's 3-stream "wide residual" update and RMSNorm at each of the
92 wide-residual boundaries of a forward pass (one per attention or feed-forward sub-layer of the 52 layers), in one
CUDA kernel, which removes 92 launches per forward pass. The fork's own fused version uses
torch symmetric memory and only works on one node, which is why it is switched off
(`VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`) in the launcher.

Startup runs a self-test of every collective and logs `ROCENANTE_READY`. Both RoCE ports must be cabled to one
switch.

## 2. MoE input preparation without the wait

`VLLM_ML5_MOE_FAST_PROCESS_INPUT=1`

The profile showed 6.3 ms per round in Humming's `process_input` kernel. That turned out to be a profiling
artifact: Humming launches it early with programmatic dependent launch (PDL), and the kernel waits on the GPU for
the previous GEMM, so the profiler charges the wait to it. Its real work is about 1 us. With that understood, the
change fuses the clamped squared-ReLU epilogue into the expert GEMM, turns PDL off for this kernel and uses a
single-CTA align. Results are bit-identical; MoE time during prefill drops 7-10%. The expert GEMMs themselves
already run at 97-99% of the GB10's measured memory bandwidth, so they were left alone.

## 3. BF16 router with FP32 output

`VLLM_MISTRAL5_SM121_ROUTER_BF16=1`

The fork runs each MoE router (512 experts) as an FP32 GEMM. Its weights are BF16 in the checkpoint and its input
is BF16, so every product is exact in FP32 either way. This change runs it as BF16 x BF16 with FP32 accumulation
and FP32 output (`ll_bf16` for 1-4 rows, cuBLAS above, the crossover measured on GB10), and does the same for the
GDP decay projection. Only the summation order changes; over 16,384 test tokens the chosen top-10 experts matched
the FP32 router on every token. Based on [PR #23](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/23).

## 4. Smarter drafting

`VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT=nvfp4`, `VLLM_MISTRAL5_DRAFT_VOCAB_SIZE=98304`, `VLLM_MISTRAL5_DRAFT_INPLACE_META=1`,
`VLLM_MISTRAL5_DRAFT_LOCAL_ARGMAX=1`, `VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD`, `_MIN_K=2`, `_MODE=survival`, `MTP_K`

The model's built-in MTP drafter guesses the next few tokens and the full model checks all of them in one pass.
The full model verifies every guess with its own BF16 weights, so none of these changes can alter what the model
outputs; they only change how many guesses are right and how much the guessing costs.

- **Cheaper drafter head.** The drafter's head is stored in NVFP4 (Marlin W4A16) instead of BF16, and it scores
  only the 98,304 tokens that matter for English and Arabic (FR-Spec style): all 15,260 Arabic tokens of the
  Tekken v15 vocabulary are kept, and the list covers 99.4% of tokens in held-out text. The target model's head is
  untouched and still scores all 262,144 tokens. Head time per round fell 64%. (A 32K list missed 9% of tokens and
  was slower overall.) The quantized draft head builds on
  [PR #18](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/18).
- **Early exit.** The drafter now drafts up to `MTP_K` tokens but stops once its running confidence (the product of
  its top-1 probabilities) falls below the threshold, never before 2. Only for 1-2 requests at once; with more, the
  draft length stays fixed.
- **Sync-free early exit.** Deciding to stop on the CPU costs a GPU-to-CPU sync (`.item()`), which drains the
  scheduler's look-ahead: ~2.5-3 ms per round. `VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT=1` makes the decision on the GPU
  instead: later draft steps sit inside CUDA graph conditional nodes, skipped draft slots are written as `-1`, and
  the fixed-width verify pass marks them as padding so the MoE layers skip them. A `-1` slot can never be accepted,
  and the model's recurrent state is rolled back to the accepted length exactly as for any rejected guess.
  Host gap per round fell from 2.89 ms to 0.36 ms.
- **Draft-path clean-ups.** The sparse-attention and indexer metadata for draft steps is updated in place inside
  the CUDA graph instead of being rebuilt eagerly; each rank finds its local best token and the ranks exchange
  16 bytes instead of all their logits (draft all-gather -70%).

## 5. Exact BF16 matrix-vector kernel for decode

`VLLM_MISTRAL5_SM121_BF16_DECODE=1`

In this recipe the 8-bit kernels of section 0 handle the non-expert linears; this BF16 kernel still covers the BF16 target head, the router and any linear left in BF16.
With BF16 weights, reading those weights is most of the time per round. vLLM's built-in skinny-GEMM plans target
other hidden sizes and miss all of this model's 5632-wide shapes. This kernel handles every unquantized
non-expert linear, the target head and the router when 8 or fewer rows go through them (decode and verify):
one weight row per CTA, read once with 16-byte streaming loads, dot products against all rows in registers with
plain IEEE FP32 `fmaf` (no fast-math), a deterministic shared-memory reduction, no atomics and no workspace.
It reaches 250-266 GB/s, 92-97% of the GB10's memory bandwidth. Prefill keeps the existing GEMMs.

## 6. Exact glue kernels

`VLLM_MISTRAL5_GLUE_FUSION=1`

- **GDP decode**: the 22 small operations per gated-delta-product layer and token (SiLU, softplus, exp, L2 norm,
  the three Householder updates and the state copies for rollback) become one kernel computing in FP32. Output and
  state match the eager FP32 reference exactly (max error 0.0). Ideas from
  [PR #15](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/15) (fused Householder decode) and
  [PR #26](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/26) (narrow BV tiles on SM12x).
- **Indexer LayerNorm** (5632 wide): one 704-thread kernel, FP32; at most 1 BF16 ULP from ATen on rounding ties.
- **Draft top-1 and log-sum-exp**: 31 small operations per draft step become 2 kernels.

Kernel launches per round fell from 2,152 to 1,221; small elementwise kernels from 946 to 90.

## 7. Shared expert in parallel with the MoE sum

`VLLM_MISTRAL5_MOE_SHARED_OVERLAP=1`

During decode (16 tokens or fewer), each MoE layer's shared expert now runs on a side stream while the routed
experts' one-CTA RoCE all-reduce runs on the main stream. The all-reduce is enqueued first so the shared expert's
1,792 CTAs cannot starve it. Bit-exact: the same operations on the same data, only overlapped.

## Tried and not adopted

- `NCCL_ALGO=allreduce:tree`: 92 us per all-reduce against 84 us for ring.
- Indexer sharing across draft steps: not exact.
- A CUDA-graph conditional *verify* (one graph per width): works, but GB10 charged 4.2 ms per round to launch the
  conditional nodes of a ~2,000-node graph; the fixed-width verify with padding is used instead.
- Further precision cuts: 4-bit non-expert weights, an INT8 or MXFP8 target head, W4A8 MoE. Stopped or dropped
  under the owner's rule that quality matters most; the MXFP8 target head was also slower.
