#!/usr/bin/env python3
"""Single-GB10 verification of SM121 glue-fusion kernels (VLLM_MISTRAL5_GLUE_FUSION=1):
  3A. Fused GDP Householder decode + fixed-width CUDA-graph rollback
  3B. 704-thread LayerNorm H=5632 BF16 (indexer q_input_norm)
  3C. Fused draft local argmax+LSE quad + post-AllGather reduce (TP4)
"""
from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F


def main() -> None:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.models.mistral.mistral_large5.nvidia.gdp import (
        compute_log_decay,
        gated_delta_net_decode,
    )
    from vllm.models.mistral.mistral_large5.nvidia.sm121_glue_fusion import (
        _load_library,
        is_sm121_glue_fusion_enabled,
        sm121_draft_local_max_lse_quad,
        sm121_draft_post_ag_reduce,
        sm121_gdp_fused_decode,
    )

    os.environ.pop("VLLM_MISTRAL5_GLUE_FUSION", None)
    assert not is_sm121_glue_fusion_enabled(), "Glue fusion must default OFF"
    print("PASS Default-OFF check")

    t0 = time.perf_counter()
    _load_library()
    print(f"CUDA glue fusion extension compiled/loaded in {time.perf_counter() - t0:.2f}s")

    device = torch.device("cuda")
    torch.manual_seed(42)

    # 3A: Fused GDP Householder Decode
    print("\n=== TEST 3A: Fused GDP Householder Decode (H=10, K=128, V=64, NH=3) ===")
    H = HV = 10
    K, V, NH = 128, 64, 3
    q_dim, k_dim, v_dim = H * K, H * NH * K, HV * NH * V
    conv_dim, out_dim = q_dim + k_dim + v_dim, HV * V

    a_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(HV, device=device, dtype=torch.float32) * 0.3
    lower_bound = -10.0

    for B, M, use_lb, use_spec in [
        (1, 3, False, True),
        (1, 4, True, True),
        (1, 5, True, True),
        (1, 6, True, True),
        (2, 5, True, True),
        (4, 1, True, False),
    ]:
        total_toks = B * M
        qkv_gate = torch.randn(total_toks, conv_dim + out_dim, device=device, dtype=torch.bfloat16) * 0.3
        mixed_qkv = qkv_gate[:, :conv_dim]
        decay_beta = torch.randn(total_toks, HV * (1 + NH), device=device, dtype=torch.bfloat16) * 0.5
        decay, beta_flat = decay_beta.split([HV, HV * NH], dim=-1)

        ssm_ref = torch.randn(1 + B * 6, HV, V, K, device=device, dtype=torch.float32) * 0.2
        ssm_ref[0].zero_()
        ssm_fused = ssm_ref.clone()

        if use_spec:
            state_indices = torch.arange(1, 1 + B * 6, dtype=torch.int32, device=device).view(B, 6)
            query_start_loc = torch.arange(0, total_toks + 1, M, dtype=torch.int32, device=device)
            num_accepted = torch.randint(1, 6, (B,), dtype=torch.int32, device=device)
        else:
            state_indices = torch.arange(1, 1 + B, dtype=torch.int32, device=device).view(B, 1)
            query_start_loc = torch.arange(0, B + 1, dtype=torch.int32, device=device)
            num_accepted = None

        q, k, v = mixed_qkv.split([q_dim, k_dim, v_dim], dim=-1)
        g_ref = compute_log_decay(a_log, decay, dt_bias, lower_bound if use_lb else None)
        b_ref = beta_flat.unflatten(-1, (HV, NH)).float().sigmoid()
        out_ref = gated_delta_net_decode(
            q.view(total_toks, H, K),
            k.view(total_toks, H, NH, K),
            v.view(total_toks, HV, NH, V),
            g_ref,
            b_ref,
            ssm_ref,
            state_indices,
            query_start_loc,
            num_accepted,
        )

        out_fused = torch.empty(total_toks, HV, V, device=device, dtype=torch.bfloat16)
        sm121_gdp_fused_decode(
            mixed_qkv, decay, beta_flat, a_log, dt_bias,
            lower_bound if use_lb else None, ssm_fused, state_indices,
            query_start_loc, num_accepted, out_fused, H, HV, NH,
        )
        torch.cuda.synchronize()
        out_err = (out_fused.float() - out_ref.float()).abs().max().item()
        ssm_err = (ssm_fused - ssm_ref).abs().max().item()
        assert out_err <= 2e-2 and ssm_err <= 1e-4
        print(f"  PASS B={B} M={M} lb={use_lb} spec={use_spec}: out_err={out_err:.6f} ssm_err={ssm_err:.6f}")

    # NULL_BLOCK_ID=0 safety
    state_indices_pad = torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int32, device=device)
    out_pad = torch.full((4, HV, V), 9.0, device=device, dtype=torch.bfloat16)
    ssm_pad = torch.ones(2, HV, V, K, device=device, dtype=torch.float32)
    sm121_gdp_fused_decode(
        mixed_qkv[:4], decay[:4], beta_flat[:4], a_log, dt_bias, lower_bound,
        ssm_pad, state_indices_pad,
        torch.tensor([0, 4], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        out_pad, H, HV, NH,
    )
    torch.cuda.synchronize()
    assert out_pad.abs().max().item() == 0.0 and (ssm_pad == 1.0).all().item()
    print("  PASS NULL_BLOCK_ID=0 safety check")

    # 12-step fixed-width M=6 CUDA-graph rollback test (matches Option 1B verify graph)
    conv_width = 4
    conv_weight = torch.randn(conv_dim, conv_width, device=device, dtype=torch.bfloat16) * 0.1
    gt_conv = torch.zeros(2, conv_dim, conv_width - 1, device=device, dtype=torch.bfloat16)
    gt_ssm = torch.zeros(2, HV, V, K, device=device, dtype=torch.float32)
    spec_conv = torch.zeros(2, conv_dim, conv_width - 1 + 5, device=device, dtype=torch.bfloat16)
    spec_ssm = torch.zeros(7, HV, V, K, device=device, dtype=torch.float32)
    sidx_rb = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int32, device=device)
    buf_x = torch.zeros(6, conv_dim, device=device, dtype=torch.bfloat16)
    buf_dec = torch.zeros(6, HV, device=device, dtype=torch.bfloat16)
    buf_beta = torch.zeros(6, HV * NH, device=device, dtype=torch.bfloat16)
    buf_acc = torch.tensor([1], dtype=torch.int32, device=device)
    buf_out = torch.zeros(6, HV, V, device=device, dtype=torch.bfloat16)
    qsl_6 = torch.tensor([0, 6], dtype=torch.int32, device=device)

    def _run_fixed_verify():
        conv_o = causal_conv1d_update(
            buf_x, spec_conv, conv_weight, None, "silu",
            conv_state_indices=sidx_rb[:, 0], num_accepted_tokens=buf_acc,
            query_start_loc=qsl_6, max_query_len=6, validate_data=False,
        )
        sm121_gdp_fused_decode(
            conv_o, buf_dec, buf_beta, a_log, dt_bias, lower_bound,
            spec_ssm, sidx_rb, qsl_6, buf_acc, buf_out, H, HV, NH,
        )

    _run_fixed_verify()
    torch.cuda.synchronize()
    gt_conv.zero_(); gt_ssm.zero_(); spec_conv.zero_(); spec_ssm.zero_()

    g_rb = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_rb):
        _run_fixed_verify()

    prev_acc = 1
    max_rb_out = max_rb_ssm = 0.0
    for acc_d in [5, 2, 0, 3, 0, 1, 2, 4, 3, 0, 5, 1]:
        sx = torch.randn(6, conv_dim, device=device, dtype=torch.bfloat16) * 0.25
        sd = torch.randn(6, HV, device=device, dtype=torch.bfloat16) * 0.4
        sb = torch.randn(6, HV * NH, device=device, dtype=torch.bfloat16) * 0.4
        buf_x.copy_(sx); buf_dec.copy_(sd); buf_beta.copy_(sb); buf_acc.fill_(prev_acc)
        g_rb.replay()
        torch.cuda.synchronize()
        n_comm = 1 + acc_d
        gt_outs = []
        for t in range(n_comm):
            co = causal_conv1d_update(
                sx[t : t + 1], gt_conv, conv_weight, None, "silu",
                conv_state_indices=torch.tensor([1], dtype=torch.int32, device=device),
                validate_data=False,
            )
            q, k, v = co.split([q_dim, k_dim, v_dim], dim=-1)
            gv = compute_log_decay(a_log, sd[t : t + 1], dt_bias, lower_bound)
            bv_t = sb[t : t + 1].unflatten(-1, (HV, NH)).float().sigmoid()
            gt_outs.append(
                gated_delta_net_decode(
                    q.view(1, H, K), k.view(1, H, NH, K), v.view(1, HV, NH, V),
                    gv, bv_t, gt_ssm,
                    torch.tensor([[1]], dtype=torch.int32, device=device),
                    torch.tensor([0, 1], dtype=torch.int32, device=device), None,
                )[0]
            )
        max_rb_out = max(max_rb_out, (buf_out[:n_comm] - torch.stack(gt_outs)).abs().max().item())
        max_rb_ssm = max(max_rb_ssm, (spec_ssm[int(sidx_rb[0, n_comm - 1])] - gt_ssm[1]).abs().max().item())
        prev_acc = n_comm
    assert max_rb_out < 1e-4 and max_rb_ssm < 1e-4
    print(f"  PASS 12-step fixed-width M=6 rollback: out_err={max_rb_out:.6f} ssm_err={max_rb_ssm:.6f}")

    # 3B: Fast LayerNorm H=5632 BF16
    print("\n=== TEST 3B: Fast LayerNorm H=5632 BF16 ===")
    ln_w = torch.randn(5632, device=device, dtype=torch.bfloat16)
    ln_b = torch.randn(5632, device=device, dtype=torch.bfloat16)
    for M in (1, 3, 4, 5, 6, 16):
        x = torch.randn(M, 5632, device=device, dtype=torch.bfloat16)
        ref = F.layer_norm(x, (5632,), ln_w, ln_b, eps=1e-6)
        got = torch.ops.vllm.ml5_fast_layernorm_5632(x, ln_w, ln_b, 1e-6)
        err = (got.float() - ref.float()).abs().max().item()
        assert err <= 0.032, f"LN M={M} err={err}"
    print("  PASS M=1,3,4,5,6,16 (max_err <= 0.032)")

    # 3C: Fused Draft Local Argmax+LSE Quad + Post-AG Reduce
    print("\n=== TEST 3C: Fused Draft Local Argmax+LSE Quad + Post-AG Reduce ===")
    V_local = 24576
    frspec_ids = torch.arange(0, V_local * 4, dtype=torch.int64, device=device) * 2
    for dtype in (torch.float32, torch.bfloat16):
        for M in (1, 2):
            shards = [torch.randn(M, V_local, device=device, dtype=dtype) * 4.0 for _ in range(4)]
            ref_quads, fus_quads = [], []
            for r in range(4):
                lf = shards[r].float()
                mv, mi = lf.max(dim=-1)
                lse = torch.logsumexp(lf, dim=-1)
                r_ids = frspec_ids[r * V_local : (r + 1) * V_local]
                ref_quads.append(torch.stack([mv, r_ids[mi].float(), lse, torch.zeros_like(mv)], dim=-1))
                q_r, _, _ = sm121_draft_local_max_lse_quad(shards[r], V_local, r_ids, 0, 4)
                fus_quads.append(q_r)
            ref_gath = torch.cat(ref_quads, dim=-1).view(M, 4, 4)
            rmv, rri = ref_gath[:, :, 0].max(dim=-1)
            rtok = ref_gath[:, :, 1].gather(-1, rri.unsqueeze(-1)).squeeze(-1).to(torch.int64)
            rprob = torch.exp(rmv - torch.logsumexp(ref_gath[:, :, 2], dim=-1))

            fus_gath = torch.cat(fus_quads, dim=-1).view(M, 4, 4)
            ftok, fprob = sm121_draft_post_ag_reduce(fus_gath, 4)
            assert torch.equal(ftok, rtok)
            perr = (fprob - rprob).abs().max().item()
            assert perr < 1e-5
            print(f"  PASS M={M} {dtype}: exact argmax, prob_err={perr:.2e}")

    print("\nALL SM121 GLUE FUSION TESTS PASSED!")


if __name__ == "__main__":
    main()
