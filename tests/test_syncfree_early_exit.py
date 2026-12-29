#!/usr/bin/env python3
"""Single-GB10 verification of sync-free GPU-conditional draft early exit
and fixed-width verify GPU MoE padding mask (VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT=1).
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import torch


def test_default_off():
    print("\n=== TEST 1: Sync-free early exit Default-OFF & query-len map ===")
    for k in (
        "VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT",
        "VLLM_MISTRAL5_SYNCFREE_MAX_REQS",
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD",
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_MIN_K",
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_MAX_REQS",
    ):
        os.environ.pop(k, None)

    from vllm.config.vllm import VllmConfig

    fake_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        speculative_config=SimpleNamespace(
            uses_dynamic_speculative_decoding=lambda: False
        ),
        num_speculative_tokens=4,
    )
    assert VllmConfig.get_decode_cudagraph_query_lens(fake_cfg, 5) == {5: 8}

    os.environ["VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD"] = "0.55"
    os.environ["VLLM_MISTRAL5_DYNAMIC_DRAFT_MIN_K"] = "2"
    os.environ["VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT"] = "1"
    assert VllmConfig.get_decode_cudagraph_query_lens(fake_cfg, 5) == {3: 1, 4: 1, 5: 8}
    for k in (
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD",
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_MIN_K",
        "VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT",
    ):
        os.environ.pop(k, None)
    print("PASS Test 1")


def test_syncfree_draft_conditional_graph():
    print("\n=== TEST 2: Sync-free nested conditional Draft CUDA graph ===")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
        AutoRegressiveSpeculator,
    )

    device = torch.device("cuda")
    pool = torch.cuda.graph_pool_handle()

    for min_k, mode in [(2, "survival"), (1, "survival"), (0, "survival"), (2, "step")]:
        k_max = 5 if (min_k == 2 and mode == "survival") else 4
        harness = SimpleNamespace(
            num_speculative_steps=k_max,
            dynamic_draft_min_k=min_k,
            dynamic_draft_mode=mode,
            dynamic_draft_threshold=0.55,
            dynamic_draft_drop0_threshold=0.30,
            syncfree_max_reqs=1,
            advance_draft_positions=True,
            idx_mapping=torch.zeros(2, dtype=torch.int64, device=device),
            input_buffers=SimpleNamespace(
                positions=torch.zeros(2, dtype=torch.int32, device=device),
                query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
            ),
            current_draft_step=torch.zeros((), dtype=torch.int64, device=device),
            draft_tokens=torch.zeros((2, k_max), dtype=torch.int64, device=device),
            _step_confidences=torch.ones((2, k_max), dtype=torch.float32, device=device),
            _last_step_confidence=torch.ones(2, dtype=torch.float32, device=device),
            _ee_enabled_step=torch.zeros((), dtype=torch.bool, device=device),
            _ee_cum_conf=torch.ones((), dtype=torch.float32, device=device),
            _ee_pred_bufs=[torch.ones((), dtype=torch.bool, device=device) for _ in range(k_max)],
            _ee_actual_k=torch.full((), k_max, dtype=torch.int32, device=device),
            _ee_hist_gpu=torch.zeros(k_max + 1, dtype=torch.int64, device=device),
        )
        sim_confs = torch.ones(k_max, dtype=torch.float32, device=device)
        step_exec_counts = torch.zeros(k_max, dtype=torch.int32, device=device)

        def _fake_decode(num_reqs, num_tokens_padded, attn_metadata, slot_mappings,
                         num_tokens_across_dp, cudagraph_runtime_mode, num_speculative_steps):
            step_idx = harness.current_draft_step
            idx_1d = step_idx.view(1)
            step_exec_counts.index_add_(0, idx_1d, torch.ones(1, dtype=torch.int32, device=device))
            tok_val = (100 + step_idx).view(1, 1).expand(num_reqs, 1)
            harness.draft_tokens[:num_reqs].index_copy_(1, idx_1d, tok_val)
            c_val = sim_confs.index_select(0, idx_1d).expand(num_reqs)
            harness._last_step_confidence[:num_reqs].copy_(c_val)
            harness._step_confidences[:num_reqs].index_copy_(1, idx_1d, c_val.unsqueeze(1))

        harness._decode = _fake_decode
        harness._fused_multi_step_decode = lambda *a, **kw: None
        harness._fused_conditional_multi_step_decode = (
            AutoRegressiveSpeculator._fused_conditional_multi_step_decode.__get__(
                harness, SimpleNamespace
            )
        )

        harness._ee_enabled_step.fill_(False)
        harness._fused_conditional_multi_step_decode(1, 1, None, None, None, CUDAGraphMode.NONE, k_max)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            harness._fused_conditional_multi_step_decode(1, 1, None, None, None, CUDAGraphMode.FULL, k_max)

        if mode == "survival" and min_k == 2:
            cases = [
                ([0.40, 0.90, 0.90, 0.90, 0.90], True, 2),
                ([0.80, 0.80, 0.70, 0.90, 0.90], True, 3),
                ([0.90, 0.90, 0.90, 0.60, 0.90], True, 4),
                ([0.95, 0.95, 0.95, 0.95, 0.95], True, 5),
                ([0.10, 0.10, 0.10, 0.10, 0.10], False, 5),
            ]
        elif mode == "survival" and min_k == 1:
            cases = [
                ([0.40, 0.90, 0.90, 0.90], True, 1),
                ([0.70, 0.70, 0.90, 0.90], True, 2),
                ([0.80, 0.80, 0.70, 0.90], True, 3),
                ([0.95, 0.95, 0.95, 0.95], True, 4),
            ]
        elif mode == "survival":
            cases = [
                ([0.20, 0.90, 0.90, 0.90], True, 0),
                ([0.40, 0.90, 0.90, 0.90], True, 1),
                ([0.70, 0.70, 0.90, 0.90], True, 2),
                ([0.90, 0.90, 0.90, 0.90], True, 4),
            ]
        else:
            cases = [
                ([0.20, 0.80, 0.40, 0.90], True, 3),
                ([0.90, 0.40, 0.90, 0.90], True, 2),
                ([0.10, 0.80, 0.80, 0.10], True, 4),
            ]

        harness._ee_hist_gpu.zero_()
        exp_hist = [0] * (k_max + 1)
        for conf_vals, ee_on, exp_k in cases:
            step_exec_counts.zero_()
            harness.draft_tokens.fill_(999)
            harness.draft_tokens[0, 0] = 100
            sim_confs.copy_(torch.tensor(conf_vals, dtype=torch.float32, device=device))
            harness._step_confidences[0, 0] = conf_vals[0]
            harness._last_step_confidence[0] = conf_vals[0]
            harness._ee_enabled_step.fill_(ee_on)
            g.replay()
            torch.cuda.synchronize()
            assert int(harness._ee_actual_k.item()) == exp_k
            exp_toks = [100 + c if c < exp_k else -1 for c in range(k_max)]
            assert harness.draft_tokens[0].tolist() == exp_toks
            exp_exec = [0] + [1 if s < max(1, exp_k) and s < exp_k else 0 for s in range(1, k_max)]
            if min_k == 0 and exp_k == 0:
                exp_exec = [0] * k_max
            assert step_exec_counts.tolist() == exp_exec
            if ee_on:
                exp_hist[exp_k] += 1
        assert harness._ee_hist_gpu.tolist() == exp_hist
        print(f"  PASS min_k={min_k} mode={mode} k_max={k_max}")
    print("PASS Test 2")


def test_syncfree_moe_padding_mask():
    print("\n=== TEST 3: GPU is_padding MoE-skip mask for fixed-width verify ===")
    from vllm.v1.worker.gpu.cudagraph_utils import (
        _mask_syncfree_invalid_draft_padding_kernel,
    )

    device = torch.device("cuda")
    for k_max in (4, 5):
        m_max = 1 + k_max
        draft_tokens = torch.full((4, k_max), -1, dtype=torch.int64, device=device)
        idx_mapping = torch.tensor([2, 0], dtype=torch.int64, device=device)
        query_start_loc = torch.tensor([0, m_max, 2 * m_max], dtype=torch.int32, device=device)

        for k0 in range(k_max + 1):
            for k1 in (0, 2, k_max):
                draft_tokens[2].copy_(
                    torch.tensor([100 + i for i in range(k0)] + [-1] * (k_max - k0), device=device)
                )
                draft_tokens[0].copy_(
                    torch.tensor([200 + i for i in range(k1)] + [-1] * (k_max - k1), device=device)
                )
                is_padding = torch.zeros(2 * m_max, dtype=torch.bool, device=device)
                _mask_syncfree_invalid_draft_padding_kernel[(2,)](
                    draft_tokens,
                    draft_tokens.stride(0),
                    idx_mapping,
                    query_start_loc,
                    is_padding,
                    K_MAX=k_max,
                    num_warps=1,
                )
                torch.cuda.synchronize()
                exp0 = [False] * (1 + k0) + [True] * (k_max - k0)
                exp1 = [False] * (1 + k1) + [True] * (k_max - k1)
                assert is_padding.tolist() == exp0 + exp1, (
                    f"k_max={k_max} ({k0},{k1}): got {is_padding.tolist()} != {exp0 + exp1}"
                )
        print(f"  PASS k_max={k_max}: all valid_k combinations masked accurately")
    print("PASS Test 3")


if __name__ == "__main__":
    test_default_off()
    test_syncfree_draft_conditional_graph()
    test_syncfree_moe_padding_mask()
    print("\nALL SYNC-FREE EARLY EXIT TESTS PASSED!")
