# Single-GB10 Kernel & Integration Tests (`release/8bit`)

Self-contained harnesses verifying every kernel and optimization in the **8-bit recipe** (`release/8bit`) on **one NVIDIA DGX Spark (GB10, `sm_121`)** inside `nemochonk-vllm:ead53fb`. **No model weights required.**

## Test Suite

| Script | Features Covered | Expected Result |
|---|---|---|
| `test_mxfp8_and_router.py` | PR #19 `B12xMxfp8LinearKernel` priority, `VLLM_MISTRAL5_ONLINE_MXFP8=1` (vision exclusion, target `lm_head` BF16), `VLLM_MISTRAL5_SM121_MXFP8_DECODE=1` (`M<=8` CUDA graph + `M>8` b12x prefill + `torch.compile(fullgraph=True)` single graph), `VLLM_MISTRAL5_SM121_ROUTER_BF16=1`, `VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT=nvfp4` (full + FR-Spec 96K, `fp8` rejected), default-OFF | `ALL 8-BIT MXFP8 + ROUTER + NVFP4 DRAFT HEAD TESTS PASSED!` (`cos > 0.999` MXFP8, `unique_graphs=1`, router `max_abs_diff < 5e-4`) |
| `test_roce_wide_residual.py` | `VLLM_ROCENANTE_ALLREDUCE` / `VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL` default-OFF & limits, `nvcc` compilation of `_roce_wide_residual.cu`, BF16 + MXFP8 flag support, simulated-peer GPU execution for BF16/FP32 streams + MXFP8 quant & swizzled E8M0 scale padding zero-fill | `ALL 8-BIT ROCE FUSED WIDE-RESIDUAL TESTS PASSED!` (`ns_err < 2e-2`, MXFP8 `cos > 0.999`, scale padding zeroed) |
| `test_moe_fast_process_input.py` | `VLLM_ML5_MOE_FAST_PROCESS_INPUT=1`: fused `CLAMPED_RELU2_NO_MUL` Humming epilogue bit-exactness (`0 bit diffs`), single-CTA `ml5_fast_moe_align_block_size_512`, CUPTI `0` `process_input_kernel` launches, CUDA graph replay, `torch.compile(fullgraph=True)` | `ALL FAST MOE PROCESS_INPUT TESTS PASSED!` |
| `test_spec_decode_and_frspec.py` | Multi-`q` CUDA graph schedule, 20-step variable-width GDP conv1d+SSM rollback, TP4 16B-quad local argmax + `p_max` + FR-Spec `98304` table (and 32K/64K absence), in-place `SparseMQA` + `KimiK3Indexer` draft metadata across 64-token page boundaries | `ALL SPEC-DECODE + FR-SPEC TESTS PASSED!` |
| `test_syncfree_early_exit.py` | `VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT=1`: nested CUDA graph conditional `IF`-node draft early exit (`min_k=0,1,2`, `survival`/`step`), trailing `-1` masking, Option 1B GPU `is_padding` MoE-skip mask (`k_max=4,5`) | `ALL SYNC-FREE EARLY EXIT TESTS PASSED!` |
| `test_sm121_glue_fusion.py` | `VLLM_MISTRAL5_GLUE_FUSION=1`: fused GDP Householder decode + 12-step fixed-width CUDA-graph rollback, 704-thread LayerNorm `H=5632`, fused draft local max+LSE quad + post-AG reduce | `ALL SM121 GLUE FUSION TESTS PASSED!` |
| `test_sm121_bf16_gemv.py` | `VLLM_MISTRAL5_SM121_BF16_DECODE=1`: exact IEEE-FP32-acc BF16 GEMV across all 14 ML5 shapes × `M=1..8`, `UnquantizedLinearMethod.apply` (M=16 fallback, bias fallback, CUDA graph); pass `--bench` for cold-L2 timings | `ALL SM121 EXACT BF16 GEMV TESTS PASSED!` (`FP32 < 2e-5`, `BF16 <= 1 ULP`) |
| `test_indexer_row_split.py` | `VLLM_MISTRAL5_INDEXER_ROW_SPLIT=1`: default-OFF check, multi-chunk coalescing, simulated TP4 prefill query-row split + dim-0 all-gather across `N=1..2048` (unaligned padding, mixed decode+prefill, multi-request, 150K multi-chunk, `min_rows`/`min_seqlen=16384` fallbacks) | `ALL INDEXER ROW-SPLIT (H1) TESTS PASSED!` (`0` sorted diffs vs replicated) |
| `test_indexer_key_split.py` | `VLLM_MISTRAL5_INDEXER_KEY_SPLIT=1`: default-OFF check, Triton page-interleaved decode key-split metadata kernel (`page=64`), simulated TP4 decode key-split + `pack_dcp_topk_candidates_cutedsl` + `stable_topk_from_gathered_candidates_cutedsl` merge across `B=1,5,16` × `L=0..500K`, standalone and nested sync-free CUDA graph `IF`-node capture/replay | `ALL INDEXER KEY-SPLIT (H2) TESTS PASSED!` (`0` non-tie diffs, short/long branch switching) |

## How to Run (One GB10)

From a host with `nemochonk-vllm:ead53fb` and this checkout at `$REPO`:

```bash
docker run --rm --gpus all --entrypoint bash \
  -v "$REPO/overlay:/overlay:ro" \
  -v "$REPO/tests:/tests:ro" \
  nemochonk-vllm:ead53fb -lc '
    cp -r /overlay/. /usr/local/lib/python3.14/dist-packages/
    for t in /tests/test_*.py; do
      echo "=== Running $t ==="
      python3 "$t" || exit 1
    done
  '
```
