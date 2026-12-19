#!/usr/bin/env python3
"""Single-GB10 overlay test for fast MoE process_input epilogue fusion & fast align
(VLLM_ML5_MOE_FAST_PROCESS_INPUT=1).
"""
from __future__ import annotations

import os

import torch
from torch.profiler import ProfilerActivity, profile

from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingIndexedExperts,
)
from vllm.model_executor.layers.fused_moe.ml5_fast_moe_align import (
    ml5_fast_moe_align_block_size,
)
from vllm.model_executor.layers.quantization.utils.humming import (
    make_humming_moe_quant_config,
)

E = 512
TOPK = 10
H = 1536
I = 1792
CLAMP_LIMIT = 16.0
device = torch.device("cuda:0")
torch.manual_seed(1234)


def make_raw_mxfp4_weights():
    w13 = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=device)
    w13_scale = torch.randint(120, 128, (E, I, H // 32), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    w2_scale = torch.randint(120, 128, (E, H, I // 32), dtype=torch.uint8, device=device)
    return w13, w2, w13_scale, w2_scale


def build_experts(raw_weights, fast_flag: str = "0", batch_invariant: bool = False):
    os.environ["VLLM_ML5_MOE_FAST_PROCESS_INPUT"] = fast_flag
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if batch_invariant else "0"
    w13, w2, w13_scale, w2_scale = [t.clone() for t in raw_weights]
    moe_cfg = FusedMoEConfig(
        num_experts=E,
        experts_per_token=TOPK,
        hidden_dim=H,
        intermediate_size=I,
        num_local_experts=E,
        num_logical_experts=E,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        device=device,
        routing_method=RoutingMethodType.SigmoidRenorm,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        moe_backend="humming",
        activation_clamped_relu2_limit=CLAMP_LIMIT,
        intermediate_size_per_partition=I,
    )
    layer = torch.nn.Module()
    layer.moe_config = moe_cfg
    layer.params_dtype = torch.bfloat16
    layer.layer_name = "test_moe"
    HummingIndexedExperts.prepare_mxfp4_weights(
        layer, w13, w2, w13_scale, w2_scale, None, None, activation_key=None
    )
    quant_cfg = make_humming_moe_quant_config(
        quant_dtype=None,
        weight_dtype=torch.uint8,
        w1_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        humming_configs=layer.humming_configs,
    )
    experts = HummingIndexedExperts(moe_config=moe_cfg, quant_config=quant_cfg)
    return experts, layer


def run_experts(experts, layer, x, topk_ids, topk_weights, alias_output_ws1=True, alias_input_ws1=False):
    M = x.size(0)
    ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
        M=M,
        N=I,
        K=H,
        topk=TOPK,
        global_num_experts=E,
        local_num_experts=E,
        expert_tokens_meta=None,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
    )
    ws1 = torch.empty(ws1_shape, dtype=torch.bfloat16, device=device)
    ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device=device)
    if alias_input_ws1:
        x_in = ws1[: x.numel()].view_as(x)
        x_in.copy_(x)
    else:
        x_in = x
    if alias_output_ws1 and not alias_input_ws1:
        out = ws1[: M * H].view(out_shape)
    else:
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=device)
    experts.apply(
        output=out,
        hidden_states=x_in,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        global_num_experts=E,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=ws1,
        workspace2=ws2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    return out.clone()


def run_w13_act_only(exp_stock, lay_stock, exp_fast, lay_fast, x, topk_ids):
    M = x.size(0)
    kw1_s, _, _ = exp_stock.prepare_humming_moe_kwargs(topk_ids, None, None)
    kw1_f, _, _ = exp_fast.prepare_humming_moe_kwargs(topk_ids, None, None)
    kw1_f["compute_config"] = exp_fast._w13_fused_compute_config_str
    kw1_f["tuning_config"] = exp_fast._w13_fused_tuning_config_str

    g1_s = torch.zeros((M * TOPK, I), dtype=torch.bfloat16, device=device)
    act_s = torch.zeros((M * TOPK, I), dtype=torch.bfloat16, device=device)
    act_f = torch.zeros((M * TOPK, I), dtype=torch.bfloat16, device=device)
    exp_stock.humming_forward("w13", x, lay_stock.w13_weight, None, g1_s, None, **kw1_s)
    exp_stock.process_input("w2", g1_s, act_s, activation=MoEActivation.CLAMPED_RELU2_NO_MUL)
    exp_fast.humming_forward("w13", x, lay_fast.w13_weight, None, act_f, None, **kw1_f)
    torch.cuda.synchronize()
    valid_rows = topk_ids.view(-1) >= 0
    return act_s[valid_rows], act_f[valid_rows]


def cupti_summary(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    stats = {}
    for ev in prof.key_averages():
        if ev.device_time_total > 0:
            stats[ev.key] = (ev.count, ev.device_time_total / max(ev.count, 1))
    return stats


def make_inputs(M, mode="normal", seed=0):
    g = torch.Generator(device=device).manual_seed(1000 + seed)
    x = torch.randn((M, H), dtype=torch.bfloat16, device=device, generator=g) * 0.5
    if mode == "normal":
        topk_ids = torch.randint(0, E, (M, TOPK), dtype=torch.int32, device=device, generator=g)
    elif mode == "neg1_pad":
        topk_ids = torch.randint(0, E, (M, TOPK), dtype=torch.int32, device=device, generator=g)
        if M > 1:
            topk_ids[M // 2 :, :] = -1
        else:
            topk_ids[:, TOPK // 2 :] = -1
    elif mode == "all_zero":
        topk_ids = torch.zeros((M, TOPK), dtype=torch.int32, device=device)
    elif mode == "all_neg1":
        topk_ids = torch.full((M, TOPK), -1, dtype=torch.int32, device=device)
    else:
        raise ValueError(mode)
    topk_weights = torch.softmax(
        torch.randn((M, TOPK), dtype=torch.float32, device=device, generator=g), dim=-1
    )
    return x, topk_ids, topk_weights


def main():
    raw_weights = make_raw_mxfp4_weights()
    exp_stock, lay_stock = build_experts(raw_weights, fast_flag="0", batch_invariant=False)
    exp_fast, lay_fast = build_experts(raw_weights, fast_flag="1", batch_invariant=False)

    assert not exp_stock._disable_process_input_pdl
    assert not exp_stock._fuse_clamped_relu2_epilogue
    assert not exp_stock._use_fast_moe_align
    assert exp_fast._disable_process_input_pdl
    assert exp_fast._fuse_clamped_relu2_epilogue
    assert exp_fast._use_fast_moe_align
    print("PASS 0: Default-OFF and fast-path init flags verified")

    cases = [
        (1, "normal"),
        (2, "normal"),
        (4, "normal"),
        (4, "neg1_pad"),
        (4, "all_zero"),
        (4, "all_neg1"),
        (8, "normal"),
        (2048, "normal"),
    ]
    for idx, (M, mode) in enumerate(cases):
        x, topk_ids, _ = make_inputs(M, mode=mode, seed=idx)
        act_s, act_f = run_w13_act_only(exp_stock, lay_stock, exp_fast, lay_fast, x, topk_ids)
        bit_diffs = (act_s.view(torch.uint16) != act_f.view(torch.uint16)).sum().item()
        assert bit_diffs == 0, f"w13+act mismatch at M={M} mode={mode}: {bit_diffs}"
    print("PASS 1: Direct w13 + CLAMPED_RELU2_NO_MUL epilogue bit-exact (0 diffs)")

    exp_s_det, lay_s_det = build_experts(raw_weights, fast_flag="0", batch_invariant=True)
    exp_f_det, lay_f_det = build_experts(raw_weights, fast_flag="1", batch_invariant=True)
    for idx, (M, mode) in enumerate(cases + [(32, "normal")]):
        x, topk_ids, topk_weights = make_inputs(M, mode=mode, seed=idx)
        out_s = run_experts(exp_s_det, lay_s_det, x, topk_ids, topk_weights, alias_output_ws1=True)
        out_f = run_experts(exp_f_det, lay_f_det, x, topk_ids, topk_weights, alias_output_ws1=True)
        torch.cuda.synchronize()
        valid_tok = (topk_ids >= 0).any(dim=1)
        bit_diffs = (
            out_s[valid_tok].view(torch.uint16) != out_f[valid_tok].view(torch.uint16)
        ).sum().item()
        assert bit_diffs == 0, f"Full apply(det) mismatch M={M} mode={mode}: {bit_diffs}"

    x4, ids4, w4 = make_inputs(4, seed=99)
    out_s = run_experts(exp_s_det, lay_s_det, x4, ids4, w4, alias_output_ws1=False, alias_input_ws1=True)
    out_f = run_experts(exp_f_det, lay_f_det, x4, ids4, w4, alias_output_ws1=False, alias_input_ws1=True)
    assert (out_s.view(torch.uint16) == out_f.view(torch.uint16)).all().item()
    print("PASS 2: Full apply() bit-exact under VLLM_BATCH_INVARIANT=1 (including aliasing)")

    for M in (4, 2048):
        x, ids, w = make_inputs(M, seed=200 + M)
        s_stock = cupti_summary(lambda: run_experts(exp_stock, lay_stock, x, ids, w), iters=5)
        s_fast = cupti_summary(lambda: run_experts(exp_fast, lay_fast, x, ids, w), iters=5)
        pi_stock = [k for k in s_stock if "process_input" in k]
        pi_fast = [k for k in s_fast if "process_input" in k]
        fa_fast = [k for k in s_fast if "ml5_fast_moe_align" in k]
        assert len(pi_stock) > 0
        assert len(pi_fast) == 0, f"Unexpected process_input launches: {pi_fast}"
        assert len(fa_fast) == (1 if M <= 8 else 0)
    print("PASS 3: CUPTI verified 0 process_input launches and fast_align dispatch")

    for label, e_s, l_s, e_f, l_f, exact in [
        ("det", exp_s_det, lay_s_det, exp_f_det, lay_f_det, True),
        ("prod", exp_stock, lay_stock, exp_fast, lay_fast, False),
    ]:
        for M in (1, 4, 8):
            x_buf, ids_buf, w_buf = make_inputs(M, seed=300 + M)
            ws1_shape, ws2_shape, out_shape = e_f.workspace_shapes(
                M, I, H, TOPK, E, E, None, MoEActivation.CLAMPED_RELU2_NO_MUL
            )
            ws1 = torch.empty(ws1_shape, dtype=torch.bfloat16, device=device)
            ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device=device)
            out_buf = ws1[: M * H].view(out_shape)

            def call_fast():
                e_f.apply(
                    output=out_buf,
                    hidden_states=x_buf,
                    w1=l_f.w13_weight,
                    w2=l_f.w2_weight,
                    topk_weights=w_buf,
                    topk_ids=ids_buf,
                    activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
                    global_num_experts=E,
                    expert_map=None,
                    a1q_scale=None,
                    a2_scale=None,
                    workspace13=ws1,
                    workspace2=ws2,
                    expert_tokens_meta=None,
                    apply_router_weight_on_input=False,
                )

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    call_fast()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                call_fast()

            for trial, mode in enumerate(("normal", "neg1_pad", "normal")):
                nx, nids, nw = make_inputs(M, mode=mode, seed=400 + M * 10 + trial)
                x_buf.copy_(nx)
                ids_buf.copy_(nids)
                w_buf.copy_(nw)
                g.replay()
                torch.cuda.synchronize()
                ref = run_experts(e_s, l_s, nx, nids, nw)
                torch.cuda.synchronize()
                valid_tok = (nids >= 0).any(dim=1)
                ob_v, ref_v = out_buf[valid_tok], ref[valid_tok]
                if exact:
                    assert (ob_v.view(torch.uint16) == ref_v.view(torch.uint16)).all().item()
                else:
                    cos = torch.nn.functional.cosine_similarity(
                        ob_v.float().flatten(), ref_v.float().flatten(), dim=0
                    ).item()
                    assert cos > 0.99999, f"CUDA graph drift cos={cos}"
    print("PASS 4: CUDA Graph capture & mutated replay verified (M=1, 4, 8)")

    @torch.compile(fullgraph=True)
    def compiled_align(ids):
        return ml5_fast_moe_align_block_size(ids, 8, E)

    _, ids4, _ = make_inputs(4, seed=555)
    _, _, ntp = compiled_align(ids4)
    torch.cuda.synchronize()
    assert ntp.item() > 0 and ntp.item() % 8 == 0
    print("PASS 5: torch.compile(fullgraph=True) custom op verified")
    print("\nALL FAST MOE PROCESS_INPUT TESTS PASSED!")


if __name__ == "__main__":
    with set_forward_context(None, vllm_config=VllmConfig()):
        main()
