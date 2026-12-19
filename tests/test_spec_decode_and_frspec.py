#!/usr/bin/env python3
"""Single-GB10 verification of dynamic draft CUDA graph schedule, GDP rollback,
TP4 16B-quad local argmax + FR-Spec 98304 vocab table, and in-place draft metadata.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import torch


def test_default_off():
    print("\n=== TEST 1: Default-OFF + multi-q CUDA graph schedule ===")
    for k in (
        "VLLM_MISTRAL5_DRAFT_INPLACE_META",
        "VLLM_MISTRAL5_DRAFT_LOCAL_ARGMAX",
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD",
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_MIN_K",
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_MAX_REQS",
        "VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT",
        "VLLM_MISTRAL5_DRAFT_VOCAB_SIZE",
        "VLLM_MISTRAL5_DRAFT_VOCAB_PATH",
        "VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT",
    ):
        os.environ.pop(k, None)

    from vllm.config.vllm import VllmConfig
    from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig

    spec = SimpleNamespace(
        draft_lm_head_quantization=None, use_local_argmax_reduction=False
    )
    EagleSpeculatorConfig.apply_options(spec)
    assert spec.use_local_argmax_reduction is False
    assert spec.draft_lm_head_quantization is None

    fake_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        speculative_config=SimpleNamespace(
            uses_dynamic_speculative_decoding=lambda: False
        ),
        num_speculative_tokens=4,
    )
    assert VllmConfig.get_decode_cudagraph_query_lens(fake_cfg, 5) == {5: 8}

    os.environ["VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD"] = "0.45"
    os.environ["VLLM_MISTRAL5_DYNAMIC_DRAFT_MIN_K"] = "2"
    os.environ["VLLM_MISTRAL5_DYNAMIC_DRAFT_MAX_REQS"] = "2"
    assert VllmConfig.get_decode_cudagraph_query_lens(fake_cfg, 5) == {3: 2, 4: 2, 5: 8}
    os.environ["VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT"] = "1"
    assert VllmConfig.get_decode_cudagraph_query_lens(fake_cfg, 5) == {3: 1, 4: 1, 5: 8}
    for k in (
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD",
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_MIN_K",
        "VLLM_MISTRAL5_DYNAMIC_DRAFT_MAX_REQS",
        "VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT",
    ):
        os.environ.pop(k, None)
    print("PASS Test 1")


def test_gdp_variable_width_rollback():
    print("\n=== TEST 2: GDP conv1d + SSM rollback across variable widths q in 1..5 ===")
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.models.mistral.mistral_large5.nvidia.gdp import gated_delta_net_decode

    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    k_max = 4
    num_heads, num_householder, head_dim, conv_width = 4, 2, 64, 4
    q_dim = num_heads * head_dim
    k_dim = num_heads * num_householder * head_dim
    v_dim = num_heads * num_householder * head_dim
    conv_dim = q_dim + k_dim + v_dim
    conv_weight = torch.randn(conv_dim, conv_width, device=device, dtype=dtype) * 0.1

    gt_conv = torch.zeros(2, conv_dim, conv_width - 1, device=device, dtype=dtype)
    gt_ssm = torch.zeros(2, num_heads, head_dim, head_dim, device=device, dtype=torch.float32)
    spec_conv = torch.zeros(2, conv_dim, conv_width - 1 + k_max, device=device, dtype=dtype)
    spec_ssm = torch.zeros(1 + (k_max + 1), num_heads, head_dim, head_dim, device=device, dtype=torch.float32)
    state_indices = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int32, device=device)

    q_graphs, q_bufs = {}, {}
    for q in range(1, k_max + 2):
        buf_x = torch.zeros(q, conv_dim, device=device, dtype=dtype)
        buf_g = torch.zeros(q, num_heads, device=device, dtype=torch.float32)
        buf_beta = torch.zeros(q, num_heads, num_householder, device=device, dtype=torch.float32)
        buf_qsl = torch.tensor([0, q], dtype=torch.int32, device=device)
        buf_acc = torch.tensor([1], dtype=torch.int32, device=device)
        buf_out = torch.zeros(q, num_heads, head_dim, device=device, dtype=dtype)
        tmp_conv, tmp_ssm = spec_conv.clone(), spec_ssm.clone()

        def run_step(bx, bg, bb, bqsl, bacc, bout, sc, ss):
            x_conv = causal_conv1d_update(
                bx, sc, conv_weight, None, "silu",
                conv_state_indices=state_indices[:, 0],
                num_accepted_tokens=bacc,
                query_start_loc=bqsl,
                max_query_len=k_max + 1,
                validate_data=False,
            )
            qq = x_conv[:, :q_dim].view(-1, num_heads, head_dim)
            kk = x_conv[:, q_dim : q_dim + k_dim].view(-1, num_heads, num_householder, head_dim)
            vv = x_conv[:, q_dim + k_dim :].view(-1, num_heads, num_householder, head_dim)
            bout.copy_(gated_delta_net_decode(qq, kk, vv, bg, bb, ss, state_indices, bqsl, bacc))

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                run_step(buf_x, buf_g, buf_beta, buf_qsl, buf_acc, buf_out, tmp_conv, tmp_ssm)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        saved_conv, saved_ssm = spec_conv.clone(), spec_ssm.clone()
        with torch.cuda.graph(g):
            run_step(buf_x, buf_g, buf_beta, buf_qsl, buf_acc, buf_out, spec_conv, spec_ssm)
        spec_conv.copy_(saved_conv)
        spec_ssm.copy_(saved_ssm)
        q_graphs[q] = g
        q_bufs[q] = (buf_x, buf_g, buf_beta, buf_acc, buf_out, buf_qsl)

    schedule = [
        (4, 3), (2, 1), (1, 1), (5, 5), (1, 1), (3, 2), (2, 2), (4, 1),
        (1, 1), (3, 3), (5, 2), (2, 1), (4, 4), (1, 1), (2, 2), (5, 4),
        (3, 1), (1, 1), (4, 2), (3, 3),
    ]
    prev_accepted = 1
    max_out_err = 0.0
    for step_idx, (q_curr, a_curr) in enumerate(schedule):
        x_step = torch.randn(q_curr, conv_dim, device=device, dtype=dtype) * 0.25
        g_step = -torch.rand(q_curr, num_heads, device=device, dtype=torch.float32) * 0.5
        beta_step = torch.sigmoid(torch.randn(q_curr, num_heads, num_householder, device=device, dtype=torch.float32))
        bx, bg, bb, bacc, bout, _ = q_bufs[q_curr]
        bx.copy_(x_step); bg.copy_(g_step); bb.copy_(beta_step); bacc.fill_(prev_accepted)
        q_graphs[q_curr].replay()
        torch.cuda.synchronize()

        gt_outs = []
        for t in range(a_curr):
            x_conv = causal_conv1d_update(
                x_step[t : t + 1].clone(), gt_conv, conv_weight, None, "silu",
                conv_state_indices=torch.tensor([1], dtype=torch.int32, device=device),
                validate_data=False,
            )
            qq = x_conv[:, :q_dim].view(1, num_heads, head_dim)
            kk = x_conv[:, q_dim : q_dim + k_dim].view(1, num_heads, num_householder, head_dim)
            vv = x_conv[:, q_dim + k_dim :].view(1, num_heads, num_householder, head_dim)
            gt_outs.append(
                gated_delta_net_decode(
                    qq, kk, vv, g_step[t : t + 1], beta_step[t : t + 1], gt_ssm,
                    torch.tensor([[1]], dtype=torch.int32, device=device),
                    torch.tensor([0, 1], dtype=torch.int32, device=device), None,
                )
            )
        err = (bout[:a_curr].float() - torch.cat(gt_outs, dim=0).float()).abs().max().item()
        max_out_err = max(max_out_err, err)
        assert err < 1e-2, f"Step {step_idx}: err={err}"
        ssm_err = (spec_ssm[state_indices[0, a_curr - 1]] - gt_ssm[1]).abs().max().item()
        assert ssm_err < 1e-4, f"Step {step_idx}: ssm_err={ssm_err}"
        prev_accepted = a_curr
    print(f"PASS Test 2 (20 steps, max_out_err={max_out_err:.6f})")


def test_logits_processor_and_frspec():
    print("\n=== TEST 3: Local argmax + exact p_max + FR-Spec 98304 ===")
    from vllm.model_executor.layers.quantization.online.lm_head import (
        _load_frspec_token_ids,
    )

    device = torch.device("cuda")
    torch.manual_seed(7)
    vocab, tp_size = 262144, 4
    shard_n = vocab // tp_size
    full_logits = torch.randn(2, vocab, device=device, dtype=torch.float32) * 3.0
    full_logits[0, 170000] = 14.5
    full_logits[1, 12345] = 16.2
    ref_tok = full_logits.argmax(dim=-1)
    ref_prob = torch.softmax(full_logits, dim=-1).max(dim=-1).values

    quads_conf = []
    for r in range(tp_size):
        shard = full_logits[:, r * shard_n : (r + 1) * shard_n]
        lm_vals, lm_idx = shard.max(dim=-1)
        lse = torch.logsumexp(shard, dim=-1)
        g_idx = lm_idx + r * shard_n
        quads_conf.append(torch.stack([lm_vals, g_idx.float(), lse, torch.zeros_like(lm_vals)], dim=-1))

    gathered = torch.cat(quads_conf, dim=-1).view(2, tp_size, 4)
    assert quads_conf[0].element_size() * quads_conf[0].shape[-1] == 16
    max_vals, max_rank = gathered[:, :, 0].max(dim=-1)
    got_tok = gathered[:, :, 1].gather(-1, max_rank.unsqueeze(-1)).squeeze(-1).to(torch.int64)
    got_prob = torch.exp(max_vals - torch.logsumexp(gathered[:, :, 2], dim=-1))
    assert torch.equal(got_tok, ref_tok)
    assert (got_prob - ref_prob).abs().max().item() < 1e-6

    # Verify unused 32K/64K tables are removed
    for removed_sz in (32768, 65536):
        try:
            _load_frspec_token_ids(vocab, tp_size=4, vocab_size=removed_sz)
            raise AssertionError(f"frspec_vocab_{removed_sz}.bin should be removed")
        except FileNotFoundError:
            pass

    # Verify 98304 table loads and remaps exactly
    ids = _load_frspec_token_ids(vocab, tp_size=4, vocab_size=98304)
    assert ids.numel() == 98304
    assert (ids[1:] > ids[:-1]).all()
    assert int(ids.max()) < vocab
    high_ids = int((ids >= 65536).sum())
    assert high_ids > 3000

    sub_logits = full_logits[:, ids.to(device)]
    ref_sub_tok = ids.to(device)[sub_logits.argmax(dim=-1)]
    ref_sub_prob = torch.softmax(sub_logits, dim=-1).max(dim=-1).values
    n_local = 98304 // tp_size
    quads = []
    for r in range(tp_size):
        r_ids = ids[r * n_local : (r + 1) * n_local].to(device)
        r_logits = full_logits[:, r_ids]
        mv, mi = r_logits.max(dim=-1)
        lse = torch.logsumexp(r_logits, dim=-1)
        quads.append(torch.stack([mv, r_ids[mi].float(), lse, torch.zeros_like(mv)], dim=-1))
    g = torch.cat(quads, dim=-1).view(2, tp_size, 4)
    mv, mr = g[:, :, 0].max(dim=-1)
    gtok = g[:, :, 1].gather(-1, mr.unsqueeze(-1)).squeeze(-1).to(torch.int64)
    gprob = torch.exp(mv - torch.logsumexp(g[:, :, 2], dim=-1))
    assert torch.equal(gtok, ref_sub_tok)
    assert (gprob - ref_sub_prob).abs().max().item() < 1e-6
    print(f"PASS Test 3 (FR-Spec 98304 exact, high_ids={high_ids}; 32K/64K confirmed absent)")


def test_inplace_draft_metadata():
    print("\n=== TEST 4: In-place SparseMQA + KimiK3Indexer draft metadata ===")
    os.environ["VLLM_MISTRAL5_DRAFT_INPLACE_META"] = "1"
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
        SparseMQAMetadata,
        SparseMQAMetadataBuilder,
    )
    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_compressed_slot_mapping,
    )

    device = torch.device("cuda")
    fake_vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
    )
    builder = SparseMQAMetadataBuilder(
        SimpleNamespace(dtype=torch.bfloat16, block_size=64),
        ["mtp.attn"],
        fake_vllm_cfg,
        device,
    )
    assert builder.supports_draft_decode_metadata_update is True
    meta = SparseMQAMetadata(
        num_actual_tokens=4,
        block_table=torch.zeros((4, 4), dtype=torch.int32, device=device),
        slot_mapping=torch.zeros(4, dtype=torch.int64, device=device),
        token_to_req=builder.token_to_req_buffer[:4],
    )
    builder.token_to_req_buffer[:4].zero_()
    builder.update_draft_decode_metadata(meta)
    assert torch.equal(meta.token_to_req, torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device))

    block_table = torch.tensor([[5, 9, 0, 0], [0, 0, 0, 0]], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([63, 0], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    arange_i64 = torch.arange(2, dtype=torch.int64, device=device)
    slot_out = torch.zeros(2, dtype=torch.int64, device=device)

    def inplace_refresh():
        valid = (seq_lens > 0) & (block_table[:, 0] >= 0)
        sentinel = torch.where(valid, arange_i64, -1)
        get_compressed_slot_mapping(
            2, sentinel, qsl, seq_lens, block_table, 64, compress_ratio=1, out=slot_out
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        inplace_refresh()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        inplace_refresh()

    for sl, exp0 in [(63, 5 * 64 + 62), (64, 5 * 64 + 63), (65, 9 * 64 + 0), (66, 9 * 64 + 1)]:
        seq_lens[0] = sl
        g.replay()
        torch.cuda.synchronize()
        assert slot_out.tolist() == [exp0, -1]
    print("PASS Test 4")


if __name__ == "__main__":
    test_default_off()
    test_gdp_variable_width_rollback()
    test_logits_processor_and_frspec()
    test_inplace_draft_metadata()
    print("\nALL SPEC-DECODE + FR-SPEC TESTS PASSED!")
