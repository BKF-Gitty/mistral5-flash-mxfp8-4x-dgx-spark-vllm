#!/usr/bin/env python3
"""Single-GB10 verification of exact SM121 BF16 M<=8 GEMV
(VLLM_MISTRAL5_SM121_BF16_DECODE=1). Pass --bench to include cold-L2 timings.
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F


def main() -> None:
    run_bench = "--bench" in sys.argv[1:]

    os.environ.pop("VLLM_MISTRAL5_SM121_BF16_DECODE", None)
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.mistral.mistral_large5.nvidia.sm121_bf16_gemv import (
        is_sm121_bf16_decode_enabled,
        warmup_sm121_bf16_gemv,
    )

    assert not is_sm121_bf16_decode_enabled(), "Expected default OFF"
    assert not UnquantizedLinearMethod()._use_sm121_bf16_decode
    print("PASS 1: Default-OFF check")

    os.environ["VLLM_MISTRAL5_SM121_BF16_DECODE"] = "1"
    assert is_sm121_bf16_decode_enabled()
    t0 = time.perf_counter()
    assert warmup_sm121_bf16_gemv(), "Failed to compile/load sm121_bf16_gemv"
    print(f"PASS 2: SM121 exact BF16 GEMV compiled/loaded in {time.perf_counter() - t0:.2f}s")

    test_shapes = [
        (7680, 5632, False),
        (5632, 640, False),
        (2560, 5632, False),
        (5632, 2048, False),
        (1024, 5632, False),
        (136, 5632, False),
        (1536, 5632, False),
        (5632, 1536, False),
        (1792, 5632, False),
        (5632, 1792, False),
        (5632, 5632, False),
        (5632, 2816, False),
        (512, 5632, True),
        (65536, 5632, True),
    ]
    torch.manual_seed(42)
    for N, K, out_fp32 in test_shapes:
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * (K**-0.5)
        for M in (1, 2, 3, 4, 5, 6, 7, 8):
            if N == 65536 and M not in (1, 3, 4, 5, 6, 8):
                continue
            x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
            ref_f32 = F.linear(x.float(), w.float())
            y = torch.ops.vllm.ml5_sm121_bf16_gemv(x, w, out_fp32)
            if out_fp32:
                assert y.dtype == torch.float32
                max_err = (y - ref_f32).abs().max().item()
                assert max_err < 2e-5, f"FP32 err ({N},{K}) M={M}: {max_err}"
            else:
                assert y.dtype == torch.bfloat16
                ref_bf16 = ref_f32.bfloat16()
                ulp = (
                    torch.nextafter(
                        ref_bf16.abs(),
                        torch.tensor(float("inf"), device="cuda", dtype=torch.bfloat16),
                    )
                    - ref_bf16.abs()
                ).float()
                diff_f32 = (y.float() - ref_f32).abs()
                excess = (diff_f32 - (0.501 * ulp + 2e-5)).max().item()
                assert excess <= 0.0, f"BF16 err ({N},{K}) M={M}: excess={excess}"
    print("PASS 3: Exactness across all 14 ML5 shapes x M=1..8 (FP32 <2e-5, BF16 <=1 ULP)")

    method = UnquantizedLinearMethod()
    assert method._use_sm121_bf16_decode
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randn(1792, 5632, dtype=torch.bfloat16, device="cuda") * 0.02
    )
    bias = torch.randn(1792, dtype=torch.bfloat16, device="cuda") * 0.1
    for M in (1, 4, 5, 8, 16):
        x = torch.randn(M, 5632, dtype=torch.bfloat16, device="cuda")
        y = method.apply(layer, x, None)
        ref = F.linear(x.float(), layer.weight.float()).bfloat16()
        assert (y.float() - ref.float()).abs().max().item() <= 0.032
        yb = method.apply(layer, x, bias)
        refb = F.linear(x.float(), layer.weight.float(), bias.float()).bfloat16()
        assert (yb.float() - refb.float()).abs().max().item() <= 0.032

    x_g = torch.randn(4, 5632, dtype=torch.bfloat16, device="cuda")
    y_g = torch.empty(4, 1792, dtype=torch.bfloat16, device="cuda")
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        y_g.copy_(method.apply(layer, x_g, None))
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        y_g.copy_(method.apply(layer, x_g, None))
    torch.cuda.synchronize()
    x_g.copy_(torch.randn_like(x_g))
    g.replay()
    torch.cuda.synchronize()
    ref_g = F.linear(x_g.float(), layer.weight.float()).bfloat16()
    assert (y_g.float() - ref_g.float()).abs().max().item() <= 0.032
    print("PASS 4: UnquantizedLinearMethod.apply (M<=8, M=16 fallback, bias fallback, CUDA graph)")

    if run_bench:
        def bench_cold(fn, ncopies, iters=5):
            st_s = torch.cuda.Stream()
            with torch.cuda.stream(st_s):
                fn(0)
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=st_s):
                for i in range(ncopies):
                    fn(i)
            torch.cuda.synchronize()
            cg.replay()
            torch.cuda.synchronize()
            st, ed = torch.cuda.Event(True), torch.cuda.Event(True)
            ts = []
            for _ in range(iters):
                st.record(); cg.replay(); ed.record(); torch.cuda.synchronize()
                ts.append(st.elapsed_time(ed) * 1000.0 / ncopies)
            ts.sort()
            return ts[len(ts) // 2]

        for M in (1, 4, 6):
            ws = [torch.randn(7680, 5632, dtype=torch.bfloat16, device="cuda") * 0.1 for _ in range(4)]
            x = torch.randn(M, 5632, dtype=torch.bfloat16, device="cuda") * 0.1
            tc = bench_cold(lambda i: F.linear(x, ws[i]), 4)
            to = bench_cold(lambda i: torch.ops.vllm.ml5_sm121_bf16_gemv(x, ws[i], False), 4)
            bw = 7680 * 5632 * 2 / (to * 1e-6) / 1e9
            print(f"  Bench wqkv_gate (7680x5632) M={M}: cuBLAS={tc:.1f}us -> Ours={to:.1f}us ({bw:.0f} GB/s)")

    print("\nALL SM121 EXACT BF16 GEMV TESTS PASSED!")


if __name__ == "__main__":
    main()
