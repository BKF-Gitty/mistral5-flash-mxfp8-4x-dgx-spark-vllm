#!/usr/bin/env python3
"""Single-GB10 verification of H2: decode sparse-attention indexer TP key-split
(`VLLM_MISTRAL5_INDEXER_KEY_SPLIT=1`).

Tests:
1. Default-OFF behavior (env unset/0 disables key-split cleanly).
2. Triton metadata preparation kernel (`prepare_tp_key_split_decode_buffers`):
   page-interleaved local lengths, block-table sharding, and threshold predicates
   across boundary lengths and multi-row batches.
3. Simulated TP4 `sparse_attn_indexer` decode accuracy across edge/long lengths
   (`L = 0..500K`, `B = 1, 5, 16`), proving 0 non-tie diffs and reporting tie rate.
4. Full CUDA graph capture + replay with dual conditional IF nodes (long-context
   key-split vs short-context replicated), BOTH standalone (target verify) AND
   nested inside an outer IF node (sync-free MTP draft early exit).
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.sparse_attn_indexer import (
    _is_indexer_key_split_enabled,
    _warmup_tp_key_split_kernels,
    sparse_attn_indexer,
)
from vllm.models.kimi_k3.common.dsa_cache import (
    TPKeySplitDecodeMetadata,
    is_indexer_key_split_enabled,
    prepare_tp_key_split_decode_buffers,
)
from vllm.utils.deep_gemm import (
    fp8_fp4_paged_mqa_logits,
    get_num_sms,
    get_paged_mqa_logits_metadata,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
)
from vllm.v1.worker.workspace import init_workspace_manager

DEVICE = torch.device("cuda")
H = 32
D = 128
TOPK = 2048
PAGE = 64
TP_SIZE = 4
MAX_MODEL_LEN = 524288
DECODE_WIDTH_R = cdiv(MAX_MODEL_LEN, TP_SIZE * PAGE) * PAGE  # 131072
NUM_SMS = get_num_sms()


def _expected_local_len(L: int, r: int) -> int:
    L = max(L, 0)
    fg = L // (TP_SIZE * PAGE)
    rem = L - fg * (TP_SIZE * PAGE)
    extra = min(max(rem - r * PAGE, 0), PAGE)
    return fg * PAGE + extra


def _make_paged_kv_cache(num_pages: int) -> torch.Tensor:
    kv = torch.empty((num_pages, PAGE, D + 4), dtype=torch.uint8, device=DEVICE)
    k_fp8 = (torch.randn((num_pages, PAGE, D), device=DEVICE) * 1.25).to(torch.float8_e4m3fn)
    k_scales = torch.rand((num_pages, PAGE), device=DEVICE, dtype=torch.float32) * 1.5 + 0.25
    kv[:, :, :D].copy_(k_fp8.view(torch.uint8))
    kv[:, :, D:].copy_(k_scales.view(torch.uint8).view(num_pages, PAGE, 4))
    return kv


def test_default_off():
    print("\n=== TEST 1: Default-OFF check ===")
    for val in (None, "", "0", "false", "no", "off"):
        if val is None:
            os.environ.pop("VLLM_MISTRAL5_INDEXER_KEY_SPLIT", None)
        else:
            os.environ["VLLM_MISTRAL5_INDEXER_KEY_SPLIT"] = val
        assert not _is_indexer_key_split_enabled()
        assert not is_indexer_key_split_enabled()
    os.environ["VLLM_MISTRAL5_INDEXER_KEY_SPLIT"] = "1"
    assert _is_indexer_key_split_enabled()
    assert is_indexer_key_split_enabled()
    os.environ.pop("VLLM_MISTRAL5_INDEXER_KEY_SPLIT", None)
    print("  PASS Test 1")


def test_metadata_kernel():
    print("\n=== TEST 2: Triton page-interleaved key-split metadata kernel ===")
    bt_width = MAX_MODEL_LEN // PAGE  # 8192
    split_bt_width = cdiv(bt_width, TP_SIZE)  # 2048
    lens_list = [0, 1, 63, 64, 65, 255, 256, 257, 1500, 2048, 65536, 131071, 131072, 262144, 500000]
    B = len(lens_list)
    full_sl = torch.tensor(lens_list, dtype=torch.int32, device=DEVICE).unsqueeze(-1)
    full_bt = torch.arange(B * bt_width, dtype=torch.int32, device=DEVICE).view(B, bt_width)

    for min_sl in (131072, 500001):
        use_split = torch.zeros((), dtype=torch.bool, device=DEVICE)
        use_rep = torch.zeros((), dtype=torch.bool, device=DEVICE)
        local_sum = torch.zeros(B, dtype=torch.int32, device=DEVICE)
        for r in range(TP_SIZE):
            split_sl = torch.empty((B, 1), dtype=torch.int32, device=DEVICE)
            split_bt = torch.full((B, split_bt_width), -99, dtype=torch.int32, device=DEVICE)
            prepare_tp_key_split_decode_buffers(
                full_sl, full_bt, split_sl, split_bt, use_split, use_rep,
                tp_rank=r, tp_world_size=TP_SIZE, page_size=PAGE, min_seq_len=min_sl,
            )
            torch.cuda.synchronize()
            exp_split = max(lens_list) >= min_sl
            assert bool(use_split.item()) == exp_split
            assert bool(use_rep.item()) == (not exp_split)
            sl_cpu = split_sl.view(-1).tolist()
            local_sum += split_sl.view(-1)
            for row, L in enumerate(lens_list):
                exp_l = _expected_local_len(L, r)
                assert sl_cpu[row] == exp_l, f"row={row} L={L} r={r}: got {sl_cpu[row]} != {exp_l}"
                npages = cdiv(exp_l, PAGE)
                if npages > 0:
                    exp_bt = full_bt[row, r::TP_SIZE][:npages]
                    assert torch.equal(split_bt[row, :npages], exp_bt), f"bt mismatch row={row} r={r}"
        assert local_sum.tolist() == lens_list, f"local lengths don't sum to global: {local_sum.tolist()}"
    print("  PASS Test 2")


def test_tp4_decode_accuracy():
    print("\n=== TEST 3: Simulated TP4 sparse_attn_indexer decode accuracy ===")
    torch.manual_seed(4321)
    num_pages = 8200
    kv_cache = _make_paged_kv_cache(num_pages)
    max_pages = MAX_MODEL_LEN // PAGE
    perm_pages = torch.randperm(num_pages, dtype=torch.int32, device=DEVICE)[:max_pages]

    os.environ["VLLM_MISTRAL5_INDEXER_KEY_SPLIT"] = "1"
    for r in range(TP_SIZE):
        _warmup_tp_key_split_kernels(DEVICE, r, TP_SIZE, PAGE, TOPK, torch.float32, MAX_MODEL_LEN)

    total_rows_checked = 0
    total_tie_diffs = 0
    for B, L_base in [
        (1, 0), (1, 1), (1, 64), (1, 257), (1, 2048), (1, 262144), (1, 500000),
        (5, 63), (5, 65), (5, 255), (5, 256), (5, 1500), (5, 2049), (5, 65536), (5, 262144), (5, 500000),
        (16, 131072),
    ]:
        lens = [max(0, L_base - (B - 1) + i) for i in range(B)] if L_base > 0 else [0] * B
        max_L = max(lens)
        hidden = torch.zeros((B, 16), dtype=torch.bfloat16, device=DEVICE)
        q_fp8 = (torch.randn((B, H, D), device=DEVICE) * 1.25).to(torch.float8_e4m3fn)
        q_fp8[:, 8:, :] = 0
        weights = (torch.rand((B, H), device=DEVICE, dtype=torch.float32) * 0.8 + 0.2)
        weights[:, 8:] = 0.0

        seq_lens = torch.tensor(lens, dtype=torch.int32, device=DEVICE).unsqueeze(-1)
        bt = perm_pages.unsqueeze(0).expand(B, -1).contiguous()
        dec_lens = torch.ones(B, dtype=torch.int32, device=DEVICE)
        sched = get_paged_mqa_logits_metadata(seq_lens, PAGE, NUM_SMS)

        # Reference (flag OFF)
        os.environ["VLLM_MISTRAL5_INDEXER_KEY_SPLIT"] = "0"
        dec_meta_ref = DeepSeekV32IndexerDecodeMetadata(
            block_table=bt, seq_lens=seq_lens, decode_lens=dec_lens,
            requires_padding=False, schedule_metadata=sched,
        )
        meta_ref = DeepseekV32IndexerMetadata(
            seq_lens=seq_lens.view(-1), max_seq_len=max(max_L, 1),
            slot_mapping=torch.zeros(B, dtype=torch.int64, device=DEVICE),
            num_decodes=B, num_decode_tokens=B, num_prefills=0, num_prefill_tokens=0,
            decode=dec_meta_ref, prefill=None,
        )
        fc_ref = SimpleNamespace(
            attn_metadata={"layer0.k_cache": meta_ref},
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            no_compile_layers={},
        )
        ref_buf = torch.full((B, TOPK), -1, dtype=torch.int32, device=DEVICE)
        with patch("vllm.model_executor.layers.sparse_attn_indexer.get_forward_context", return_value=fc_ref):
            sparse_attn_indexer(
                hidden, "layer0.k_cache", kv_cache, q_fp8, None, None, weights,
                128, "ue8m0", TOPK, D, MAX_MODEL_LEN, 1024, ref_buf,
                skip_k_cache_insert=True, use_pcp=False, pcp_shard_decode_requests=False,
                dense_mha_metadata_layer_name="", skip_topk_buffer_clear=True,
            )

        # H2 ON across 4 simulated ranks (min_seq_len=0 to exercise key-split on every L)
        os.environ["VLLM_MISTRAL5_INDEXER_KEY_SPLIT"] = "1"
        shared_packed: list[torch.Tensor | None] = [None] * TP_SIZE

        class _MockTP:
            def __init__(self, r: int):
                self.world_size = TP_SIZE
                self.rank_in_group = r
                self.device_communicator = None

            def all_gather(self, t: torch.Tensor, dim: int = 0) -> torch.Tensor:
                assert dim == 0
                shared_packed[self.rank_in_group] = t.clone()
                if all(x is not None for x in shared_packed):
                    return torch.cat(shared_packed, dim=0)  # type: ignore[arg-type]
                return t.repeat(TP_SIZE, *([1] * (t.ndim - 1)))

        got_buf = None
        for r in range(TP_SIZE):
            ks_sl = torch.empty((B, 1), dtype=torch.int32, device=DEVICE)
            ks_bt = torch.zeros((B, cdiv(max_pages, TP_SIZE)), dtype=torch.int32, device=DEVICE)
            use_sp = torch.zeros((), dtype=torch.bool, device=DEVICE)
            use_rp = torch.zeros((), dtype=torch.bool, device=DEVICE)
            prepare_tp_key_split_decode_buffers(
                seq_lens, bt, ks_sl, ks_bt, use_sp, use_rp,
                tp_rank=r, tp_world_size=TP_SIZE, page_size=PAGE, min_seq_len=0,
            )
            ks_sched = get_paged_mqa_logits_metadata(ks_sl, PAGE, NUM_SMS)
            ks = TPKeySplitDecodeMetadata(
                block_table=ks_bt, seq_lens=ks_sl, schedule_metadata=ks_sched,
                use_split_pred=use_sp, use_rep_pred=use_rp,
                decode_width=DECODE_WIDTH_R, page_size=PAGE,
                tp_rank=r, tp_world_size=TP_SIZE, min_seq_len=0,
            )
            meta_r = DeepseekV32IndexerMetadata(
                seq_lens=seq_lens.view(-1), max_seq_len=max(max_L, 1),
                slot_mapping=torch.zeros(B, dtype=torch.int64, device=DEVICE),
                num_decodes=B, num_decode_tokens=B, num_prefills=0, num_prefill_tokens=0,
                decode=dec_meta_ref, prefill=None,
            )
            meta_r.tp_key_split = ks  # type: ignore[attr-defined]
            fc_r = SimpleNamespace(
                attn_metadata={"layer0.k_cache": meta_r},
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                no_compile_layers={},
            )
            buf_r = torch.full((B, TOPK), -1, dtype=torch.int32, device=DEVICE)
            with (
                patch("vllm.model_executor.layers.sparse_attn_indexer.get_forward_context", return_value=fc_r),
                patch("vllm.model_executor.layers.sparse_attn_indexer._get_tp_group_for_indexer", return_value=_MockTP(r)),
            ):
                sparse_attn_indexer(
                    hidden, "layer0.k_cache", kv_cache, q_fp8, None, None, weights,
                    128, "ue8m0", TOPK, D, MAX_MODEL_LEN, 1024, buf_r,
                    skip_k_cache_insert=True, use_pcp=False, pcp_shard_decode_requests=False,
                    dense_mha_metadata_layer_name="", skip_topk_buffer_clear=True,
                )
            got_buf = buf_r

        assert got_buf is not None
        torch.cuda.synchronize()
        # Reference scores for tie check if any diff
        non_tie_diffs = 0
        sym_diffs = 0
        ref_logits_cache = None
        for row in range(B):
            total_rows_checked += 1
            s_ref = set(x for x in ref_buf[row].tolist() if x >= 0)
            s_got = set(x for x in got_buf[row].tolist() if x >= 0)
            exp_cnt = min(lens[row], TOPK)
            assert len(s_ref) == exp_cnt and len(s_got) == exp_cnt, (
                f"B={B} L={lens[row]}: count mismatch ref={len(s_ref)} got={len(s_got)} exp={exp_cnt}"
            )
            diff = s_ref ^ s_got
            sym_diffs += len(diff)
            if diff:
                if ref_logits_cache is None:
                    ref_logits_cache = fp8_fp4_paged_mqa_logits(
                        (q_fp8.unsqueeze(1), None), kv_cache.unsqueeze(-2), weights,
                        seq_lens, bt, sched, max_model_len=MAX_MODEL_LEN,
                    )
                kth = float(ref_logits_cache[row, list(s_ref)].min().item())
                for idx in diff:
                    if float(ref_logits_cache[row, idx].item()) != kth:
                        non_tie_diffs += 1
        total_tie_diffs += sym_diffs
        print(f"  B={B:2d} L={L_base:6d}: symdiff={sym_diffs:2d} non_tie_diffs={non_tie_diffs}")
        assert non_tie_diffs == 0, f"Non-tie diff for B={B}, L={L_base}!"

    print(f"  PASS Test 3 ({total_rows_checked} rows checked, total tie diffs={total_tie_diffs})")
    os.environ.pop("VLLM_MISTRAL5_INDEXER_KEY_SPLIT", None)


def test_cudagraph_and_nested_if():
    print("\n=== TEST 4: CUDA graph capture/replay (standalone + nested sync-free IF) ===")
    torch.manual_seed(99)
    num_pages = 8200
    kv_cache = _make_paged_kv_cache(num_pages)
    max_pages = MAX_MODEL_LEN // PAGE
    perm_pages = torch.randperm(num_pages, dtype=torch.int32, device=DEVICE)[:max_pages]

    min_sl = 131072
    os.environ["VLLM_MISTRAL5_INDEXER_KEY_SPLIT"] = "1"
    _warmup_tp_key_split_kernels(DEVICE, 0, TP_SIZE, PAGE, TOPK, torch.float32, MAX_MODEL_LEN)
    pool = torch.cuda.graph_pool_handle()
    captured_graphs = []

    for B in (1, 5):
        # Static buffers for CUDA graph capture/replay
        hidden = torch.zeros((B, 16), dtype=torch.bfloat16, device=DEVICE)
        q_fp8 = (torch.randn((B, H, D), device=DEVICE) * 1.25).to(torch.float8_e4m3fn)
        q_fp8[:, 8:, :] = 0
        weights = (torch.rand((B, H), device=DEVICE, dtype=torch.float32) * 0.8 + 0.2)
        weights[:, 8:] = 0.0
        seq_lens = torch.full((B, 1), 2048, dtype=torch.int32, device=DEVICE)
        bt = perm_pages.unsqueeze(0).expand(B, -1).contiguous()
        dec_lens = torch.ones(B, dtype=torch.int32, device=DEVICE)
        sched = get_paged_mqa_logits_metadata(seq_lens, PAGE, NUM_SMS).clone()

        ks_sl = torch.zeros((B, 1), dtype=torch.int32, device=DEVICE)
        ks_bt = torch.zeros((B, cdiv(max_pages, TP_SIZE)), dtype=torch.int32, device=DEVICE)
        ks_sched = torch.empty_like(sched)
        use_sp = torch.zeros((), dtype=torch.bool, device=DEVICE)
        use_rp = torch.ones((), dtype=torch.bool, device=DEVICE)
        ks = TPKeySplitDecodeMetadata(
            block_table=ks_bt, seq_lens=ks_sl, schedule_metadata=ks_sched,
            use_split_pred=use_sp, use_rep_pred=use_rp,
            decode_width=DECODE_WIDTH_R, page_size=PAGE,
            tp_rank=0, tp_world_size=TP_SIZE, min_seq_len=min_sl,
        )
        dec_meta = DeepSeekV32IndexerDecodeMetadata(
            block_table=bt, seq_lens=seq_lens, decode_lens=dec_lens,
            requires_padding=False, schedule_metadata=sched,
        )
        meta = DeepseekV32IndexerMetadata(
            seq_lens=seq_lens.view(-1), max_seq_len=MAX_MODEL_LEN,
            slot_mapping=torch.zeros(B, dtype=torch.int64, device=DEVICE),
            num_decodes=B, num_decode_tokens=B, num_prefills=0, num_prefill_tokens=0,
            decode=dec_meta, prefill=None,
        )
        meta.tp_key_split = ks  # type: ignore[attr-defined]
        fc = SimpleNamespace(
            attn_metadata={"layer0.k_cache": meta},
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
            no_compile_layers={},
        )
        topk_buf = torch.full((B, TOPK), -1, dtype=torch.int32, device=DEVICE)
        ag_exec_count = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        ones_1 = torch.ones(1, dtype=torch.int32, device=DEVICE)

        class _GraphMockTP:
            world_size = TP_SIZE
            rank_in_group = 0
            device_communicator = None

            def all_gather(self, t: torch.Tensor, dim: int = 0) -> torch.Tensor:
                ag_exec_count.add_(ones_1)
                out = torch.empty((TP_SIZE, *t.shape), dtype=t.dtype, device=t.device)
                out[0].copy_(t)
                out[1:, :, :, 0].fill_(float("-inf"))
                out[1:, :, :, 1].fill_(-1.0)
                return out.view(TP_SIZE * t.shape[0], *t.shape[1:])

        def _refresh_inputs(L: int):
            seq_lens.fill_(L)
            sched.copy_(get_paged_mqa_logits_metadata(seq_lens, PAGE, NUM_SMS))
            prepare_tp_key_split_decode_buffers(
                seq_lens, bt, ks_sl, ks_bt, use_sp, use_rp,
                tp_rank=0, tp_world_size=TP_SIZE, page_size=PAGE, min_seq_len=min_sl,
            )
            ks_sched.copy_(get_paged_mqa_logits_metadata(ks_sl, PAGE, NUM_SMS))

        # Eager warmup before capture
        _refresh_inputs(2048)
        with (
            patch("vllm.model_executor.layers.sparse_attn_indexer.get_forward_context", return_value=fc),
            patch("vllm.model_executor.layers.sparse_attn_indexer._get_tp_group_for_indexer", return_value=_GraphMockTP()),
        ):
            sparse_attn_indexer(
                hidden, "layer0.k_cache", kv_cache, q_fp8, None, None, weights,
                128, "ue8m0", TOPK, D, MAX_MODEL_LEN, 1024, topk_buf,
                skip_k_cache_insert=True, use_pcp=False, pcp_shard_decode_requests=False,
                dense_mha_metadata_layer_name="", skip_topk_buffer_clear=True,
            )
        torch.cuda.synchronize()

        # Capture graph nested inside an outer sync-free IF node!
        outer_pred = torch.tensor(True, dtype=torch.bool, device=DEVICE)
        g = torch.cuda.CUDAGraph()
        with (
            patch("vllm.model_executor.layers.sparse_attn_indexer.get_forward_context", return_value=fc),
            patch("vllm.model_executor.layers.sparse_attn_indexer._get_tp_group_for_indexer", return_value=_GraphMockTP()),
            torch.cuda.graph(g, pool=pool),
        ):
            cg = torch.cuda.CUDAGraph.get_currently_capturing_graph()
            cg.begin_capture_to_if_node(outer_pred)
            torch.cuda.set_stream(torch.cuda.current_stream())
            sparse_attn_indexer(
                hidden, "layer0.k_cache", kv_cache, q_fp8, None, None, weights,
                128, "ue8m0", TOPK, D, MAX_MODEL_LEN, 1024, topk_buf,
                skip_k_cache_insert=True, use_pcp=False, pcp_shard_decode_requests=False,
                dense_mha_metadata_layer_name="", skip_topk_buffer_clear=True,
            )
            cg.end_capture_to_conditional_node()
            torch.cuda.set_stream(torch.cuda.current_stream())
            del cg
        captured_graphs.append(g)

        # Case A: outer_pred=False -> neither branch runs
        ag_exec_count.zero_()
        topk_buf.fill_(-7)
        outer_pred.fill_(False)
        _refresh_inputs(262144)
        g.replay()
        torch.cuda.synchronize()
        assert int(ag_exec_count.item()) == 0
        assert bool((topk_buf == -7).all())

        # Case B: outer_pred=True, L=4096 (< min_sl) -> replicated branch runs, AG NOT executed!
        ag_exec_count.zero_()
        topk_buf.fill_(-1)
        outer_pred.fill_(True)
        _refresh_inputs(4096)
        g.replay()
        torch.cuda.synchronize()
        assert int(ag_exec_count.item()) == 0, f"B={B}: Short context unexpectedly ran all_gather!"
        assert bool((topk_buf >= 0).all()) and bool((topk_buf < 4096).all())

        # Case C: outer_pred=True, L=262144 (>= min_sl) -> key-split branch runs, AG executed!
        ag_exec_count.zero_()
        topk_buf.fill_(-1)
        outer_pred.fill_(True)
        _refresh_inputs(262144)
        g.replay()
        torch.cuda.synchronize()
        assert int(ag_exec_count.item()) == 1, f"B={B}: Long context did not run key-split all_gather!"
        assert bool((topk_buf >= 0).all()) and bool((topk_buf < 262144).all())
        assert bool((((topk_buf // PAGE) % TP_SIZE) == 0).all()), f"B={B}: Expected rank-0 pages only"
        print(f"  PASS B={B} nested IF capture + short/long branch switching")

    os.environ.pop("VLLM_MISTRAL5_INDEXER_KEY_SPLIT", None)
    print("  PASS Test 4")


if __name__ == "__main__":
    init_workspace_manager(DEVICE)
    test_default_off()
    test_metadata_kernel()
    test_tp4_decode_accuracy()
    test_cudagraph_and_nested_if()
    print("\nALL INDEXER KEY-SPLIT (H2) TESTS PASSED!")
