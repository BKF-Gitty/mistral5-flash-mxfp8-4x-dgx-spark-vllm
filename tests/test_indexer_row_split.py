#!/usr/bin/env python3
"""Single-GB10 verification of H1: prefill sparse-attention indexer TP row-split
(`VLLM_MISTRAL5_INDEXER_ROW_SPLIT=1`).

Tests:
1. Default-OFF behavior: flag unset/0 disables row-split and runs unchanged.
2. Chunk coalescing invariants (consecutive `skip_kv_gather=True` sub-chunks
   merge; distinct KV-gather chunks stay separate).
3. Simulated TP4 execution of `sparse_attn_indexer` (full custom op path with
   real `cp_gather_indexer_k_quant_cache`, `sm120_fp8_mqa_logits`,
   `topKPerRowPrefill`) comparing the full `topk_indices_buffer` against the
   flag-OFF replicated path across:
   - Divisible and non-divisible row counts (`N = 1, 2, 3, 4, 5, 7, 17, 65, 257, 894, 2048`)
   - Depths from short (`< topk`, verifying `-1` padding) through long (`150K`, multi-chunk)
   - Multi-request chunks and multi-group chunks (2 distinct KV gathers)
   - Mixed prefill + decode batches (verifying decode prefix in `topk_indices_buffer`
     is preserved and untouched by the prefill all-gather)
   - Strictly non-tied logits proving 100% sorted bit-identity of every row.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.sparse_attn_indexer import (
    _coalesce_prefill_chunks,
    _is_indexer_row_split_enabled,
    _run_prefill_tp_row_split,
    sparse_attn_indexer,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
    dense_logits_rows,
)
from vllm.v1.worker.workspace import init_workspace_manager

DEVICE = torch.device("cuda")
H = 32
D = 128
TOPK = 2048
PAGE = 64
TP_SIZE = 4


class _MockTPGroup:
    """In-process TP4 simulator capturing each rank's shard and returning the
    exact dim-0 all-gather once all ranks have produced their shard."""

    def __init__(self, world_size: int, rank: int, shared_shards: list[torch.Tensor | None]):
        self.world_size = world_size
        self.rank_in_group = rank
        self.device_communicator = None
        self._shared_shards = shared_shards

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        assert dim == 0
        self._shared_shards[self.rank_in_group] = tensor.clone()
        # In phase 1 we collect shards; in phase 2 every rank gets the full cat.
        if all(s is not None for s in self._shared_shards):
            return torch.cat(self._shared_shards, dim=0)  # type: ignore[arg-type]
        return tensor.repeat(self.world_size, *([1] * (tensor.ndim - 1)))


def _make_kv_cache(num_pages: int) -> torch.Tensor:
    kv_cache = torch.empty((num_pages, PAGE, D + 4), dtype=torch.uint8, device=DEVICE)
    # Use deterministic non-degenerate FP8 keys + unique per-token scales to avoid
    # artificial all-zero ties when verifying strict bit-identity.
    k_fp8 = (torch.randn((num_pages, PAGE, D), device=DEVICE) * 1.25).to(torch.float8_e4m3fn)
    # Positive scales spanning [0.25, 1.75]
    k_scales = torch.rand((num_pages, PAGE), device=DEVICE, dtype=torch.float32) * 1.5 + 0.25
    kv_cache[:, :, :D].copy_(k_fp8.view(torch.uint8))
    kv_cache[:, :, D:].copy_(k_scales.view(torch.uint8).view(num_pages, PAGE, 4))
    return kv_cache


def _build_chunks(
    req_specs: list[tuple[int, int]],
    token_offset: int,
    block_table_pool: torch.Tensor,
    max_logits_bytes: int,
    separate_groups: bool = False,
) -> list[DeepseekV32IndexerPrefillChunkMetadata]:
    """Build realistic DeepseekV32IndexerPrefillChunkMetadata matching mla/indexer.py."""
    chunks: list[DeepseekV32IndexerPrefillChunkMetadata] = []
    if separate_groups:
        req_groups = [[spec] for spec in req_specs]
    else:
        req_groups = [req_specs]

    cur_tok = token_offset
    page_cursor = 0
    for grp in req_groups:
        total_kv = sum(d for _, d in grp)
        max_k = max(d for _, d in grp)
        num_reqs = len(grp)
        max_pages = max((d + PAGE - 1) // PAGE for _, d in grp)
        bt = torch.zeros((num_reqs, max_pages), dtype=torch.int32, device=DEVICE)
        cu_seq_lens = [0]
        ks_parts = []
        ke_parts = []
        kv_off = 0
        for r_idx, (q_len, seq_len) in enumerate(grp):
            npages = (seq_len + PAGE - 1) // PAGE
            bt[r_idx, :npages] = block_table_pool[page_cursor : page_cursor + npages]
            page_cursor += npages
            cu_seq_lens.append(kv_off + seq_len)
            ks_parts.append(torch.full((q_len,), kv_off, dtype=torch.int32, device=DEVICE))
            start_pos = max(0, seq_len - q_len)
            ke_parts.append(
                (kv_off + torch.arange(start_pos + 1, start_pos + q_len + 1, dtype=torch.int32, device=DEVICE))
                .clamp(max=kv_off + seq_len)
            )
            kv_off += seq_len
        cu_seq_lens_t = torch.tensor(cu_seq_lens, dtype=torch.int32, device=DEVICE)
        all_ks = torch.cat(ks_parts, dim=0)
        all_ke = torch.cat(ke_parts, dim=0)
        total_q = int(all_ks.shape[0])
        max_q = dense_logits_rows(max_k, max_logits_bytes)
        for q_off in range(0, total_q, max_q):
            sub_m = min(max_q, total_q - q_off)
            chunks.append(
                DeepseekV32IndexerPrefillChunkMetadata(
                    block_table=bt,
                    cu_seqlen_ks=all_ks[q_off : q_off + sub_m],
                    cu_seqlen_ke=all_ke[q_off : q_off + sub_m],
                    cu_seq_lens=cu_seq_lens_t,
                    token_to_seq=torch.zeros(total_kv, dtype=torch.int32, device=DEVICE),
                    total_seq_lens=total_kv,
                    max_seqlen_k=max_k,
                    token_start=cur_tok + q_off,
                    token_end=cur_tok + q_off + sub_m,
                    num_reqs=num_reqs,
                    req_start=0,
                    skip_kv_gather=(q_off > 0),
                    local_cu_seq_lens=cu_seq_lens_t,
                    local_total_seq_lens=total_kv,
                    max_local_total_seq_lens=total_kv,
                )
            )
        cur_tok += total_q
    return chunks


def test_default_off():
    print("\n=== TEST 1: Default-OFF & chunk coalescing ===")
    for val in (None, "", "0", "false", "off", "no"):
        if val is None:
            os.environ.pop("VLLM_MISTRAL5_INDEXER_ROW_SPLIT", None)
        else:
            os.environ["VLLM_MISTRAL5_INDEXER_ROW_SPLIT"] = val
        assert not _is_indexer_row_split_enabled(), f"Expected OFF for {val!r}"
    os.environ["VLLM_MISTRAL5_INDEXER_ROW_SPLIT"] = "1"
    assert _is_indexer_row_split_enabled()
    os.environ.pop("VLLM_MISTRAL5_INDEXER_ROW_SPLIT", None)

    # Check chunk coalescing logic
    dummy_t = torch.zeros(1, dtype=torch.int32)
    def mk(ts, te, skip, maxk, tot):
        return DeepseekV32IndexerPrefillChunkMetadata(
            block_table=dummy_t, cu_seqlen_ks=dummy_t, cu_seqlen_ke=dummy_t,
            cu_seq_lens=dummy_t, token_to_seq=dummy_t, total_seq_lens=tot,
            max_seqlen_k=maxk, token_start=ts, token_end=te, num_reqs=1,
            skip_kv_gather=skip, local_cu_seq_lens=dummy_t,
            local_total_seq_lens=tot, max_local_total_seq_lens=tot,
        )
    # 3 sub-chunks of req0 + 2 sub-chunks of req1 -> 2 groups
    c = [
        mk(0, 500, False, 200000, 200000),
        mk(500, 1000, True, 200000, 200000),
        mk(1000, 1200, True, 200000, 200000),
        mk(1200, 1700, False, 100000, 100000),
        mk(1700, 2048, True, 100000, 100000),
    ]
    grps = _coalesce_prefill_chunks(c)
    assert len(grps) == 2 and len(grps[0]) == 3 and len(grps[1]) == 2
    print("  PASS Test 1")


def test_tp4_bit_identity():
    print("\n=== TEST 2: Simulated TP4 sparse_attn_indexer bit-identity ===")
    torch.manual_seed(1234)
    num_pages = 3000  # 192K tokens of paged K cache
    kv_cache = _make_kv_cache(num_pages)
    page_pool = torch.randperm(num_pages, dtype=torch.int32, device=DEVICE)
    max_logits_bytes = 512 * 1024 * 1024

    cases = [
        # (label, req_specs, decode_prefix_tokens, separate_groups, min_rows, min_seqlen, expect_ag)
        ("N=1_min1", [(1, 4096)], 0, False, 1, 0, True),
        ("N=2_min1", [(2, 4096)], 0, False, 1, 0, True),
        ("N=3_min1", [(3, 4096)], 0, False, 1, 0, True),
        ("N=3_below_min4", [(3, 4096)], 0, False, 4, 0, False),
        ("N=4_short_lt_topk", [(4, 500)], 0, False, 4, 0, True),
        ("N=5_pad_short", [(5, 2048)], 0, False, 4, 0, True),
        ("N=7_pad", [(7, 8192)], 0, False, 4, 0, True),
        ("N=17_mixed_dec5", [(17, 16384)], 5, False, 4, 0, True),
        ("N=65_multi_req", [(30, 16384), (35, 24576)], 3, False, 4, 0, True),
        ("N=257_two_groups", [(129, 32768), (128, 49152)], 4, True, 4, 0, True),
        ("N=1025_long_150k_multichunk", [(1025, 150000)], 0, False, 4, 0, True),
        ("N=2048_long_150k_3chunks", [(2048, 150000)], 0, False, 4, 0, True),
        ("N=64_below_min_seqlen_16k", [(64, 8192)], 0, False, 4, 16384, False),
    ]

    for label, req_specs, dec_prefix, sep_grps, min_rows, min_seqlen, expect_ag in cases:
        prefill_tokens = sum(q for q, _ in req_specs)
        total_tokens = dec_prefix + prefill_tokens
        chunks = _build_chunks(req_specs, dec_prefix, page_pool, max_logits_bytes, separate_groups=sep_grps)
        max_seq = max(d for _, d in req_specs)
        total_kv = max(c.max_local_total_seq_lens for c in chunks)

        hidden = torch.zeros((total_tokens, 16), dtype=torch.bfloat16, device=DEVICE)
        q_fp8 = (torch.randn((total_tokens, H, D), device=DEVICE) * 1.25).to(torch.float8_e4m3fn)
        q_fp8[:, 8:, :] = 0
        # Strictly positive weights avoid mass ReLU zero-ties across 150K keys
        weights = (torch.rand((total_tokens, H), device=DEVICE, dtype=torch.float32) * 0.8 + 0.2)
        weights[:, 8:] = 0.0

        meta = DeepseekV32IndexerMetadata(
            seq_lens=torch.tensor([d for _, d in req_specs], dtype=torch.int32, device=DEVICE),
            max_seq_len=max_seq,
            slot_mapping=torch.zeros(total_tokens, dtype=torch.int64, device=DEVICE),
            num_decodes=0,
            num_decode_tokens=dec_prefix,
            num_prefills=len(req_specs),
            num_prefill_tokens=prefill_tokens,
            decode=None,
            prefill=DeepseekV32IndexerPrefillMetadata(chunks=chunks, max_prefill_seq_len=max_seq),
        )
        fake_fc = SimpleNamespace(
            attn_metadata={"layer0.k_cache": meta},
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            no_compile_layers={},
        )

        # Sentinel pattern in decode prefix to verify prefill row-split NEVER touches decode rows
        dec_sentinel = torch.arange(dec_prefix * TOPK, dtype=torch.int32, device=DEVICE).view(dec_prefix, TOPK) + 777

        # 1. Reference: flag OFF
        os.environ["VLLM_MISTRAL5_INDEXER_ROW_SPLIT"] = "0"
        ref_buf = torch.full((total_tokens, TOPK), -1, dtype=torch.int32, device=DEVICE)
        if dec_prefix > 0:
            ref_buf[:dec_prefix].copy_(dec_sentinel)
        with patch("vllm.model_executor.layers.sparse_attn_indexer.get_forward_context", return_value=fake_fc):
            sparse_attn_indexer(
                hidden, "layer0.k_cache", kv_cache, q_fp8, None, None, weights,
                128, "ue8m0", TOPK, D, 524288, total_kv, ref_buf,
                skip_k_cache_insert=True, use_pcp=False, pcp_shard_decode_requests=False,
                dense_mha_metadata_layer_name="", skip_topk_buffer_clear=True,
            )

        # 2. H1 ON across 4 simulated ranks
        os.environ["VLLM_MISTRAL5_INDEXER_ROW_SPLIT"] = "1"
        os.environ["VLLM_MISTRAL5_INDEXER_ROW_SPLIT_MIN_ROWS"] = str(min_rows)
        os.environ["VLLM_MISTRAL5_INDEXER_ROW_SPLIT_MIN_SEQLEN"] = str(min_seqlen)
        # Collect per-group shards across ranks, then verify every rank gets exact full buffer
        # For multi-group cases, track per-call shard lists.
        num_calls = len(_coalesce_prefill_chunks(chunks))
        per_call_shards: list[list[torch.Tensor | None]] = [[None] * TP_SIZE for _ in range(num_calls)]

        class _MultiCallMockTP:
            def __init__(self, rank: int):
                self.world_size = TP_SIZE
                self.rank_in_group = rank
                self.device_communicator = None
                self._call = 0

            def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
                assert dim == 0
                c = self._call
                self._call += 1
                per_call_shards[c][self.rank_in_group] = tensor.clone()
                if all(x is not None for x in per_call_shards[c]):
                    return torch.cat(per_call_shards[c], dim=0)  # type: ignore[arg-type]
                return tensor.repeat(TP_SIZE, 1)

        rank_bufs = []
        for r in range(TP_SIZE):
            buf_r = torch.full((total_tokens, TOPK), -1, dtype=torch.int32, device=DEVICE)
            if dec_prefix > 0:
                buf_r[:dec_prefix].copy_(dec_sentinel)
            mock_tp = _MultiCallMockTP(r)
            with (
                patch("vllm.model_executor.layers.sparse_attn_indexer.get_forward_context", return_value=fake_fc),
                patch("vllm.model_executor.layers.sparse_attn_indexer._get_tp_group_for_indexer", return_value=mock_tp),
            ):
                sparse_attn_indexer(
                    hidden, "layer0.k_cache", kv_cache, q_fp8, None, None, weights,
                    128, "ue8m0", TOPK, D, 524288, total_kv, buf_r,
                    skip_k_cache_insert=True, use_pcp=False, pcp_shard_decode_requests=False,
                    dense_mha_metadata_layer_name="", skip_topk_buffer_clear=True,
                )
            rank_bufs.append(buf_r)

        # Rank 3 ran last so its `all_gather` received all 4 ranks' real shards;
        # verify rank 3's full buffer matches ref_buf bit-identically (as sorted sets)
        # AND decode prefix is bit-for-bit preserved!
        got_buf = rank_bufs[TP_SIZE - 1]
        torch.cuda.synchronize()
        if dec_prefix > 0:
            assert torch.equal(got_buf[:dec_prefix], dec_sentinel), f"{label}: decode prefix corrupted!"
        ref_sorted = ref_buf[dec_prefix:].sort(dim=-1).values
        got_sorted = got_buf[dec_prefix:].sort(dim=-1).values
        exact = torch.equal(ref_sorted, got_sorted)
        diffs = int((ref_sorted != got_sorted).sum().item())
        print(f"  {label:28s}: chunks={len(chunks)} groups={num_calls} | sorted_BIT_IDENTICAL={exact} (diffs={diffs})")
        assert exact, f"{label}: {diffs} diffs vs replicated!"
        any_ag = any(x is not None for row in per_call_shards for x in row)
        assert any_ag == expect_ag, f"{label}: expect_ag={expect_ag}, got any_ag={any_ag}"

    os.environ.pop("VLLM_MISTRAL5_INDEXER_ROW_SPLIT", None)
    os.environ.pop("VLLM_MISTRAL5_INDEXER_ROW_SPLIT_MIN_ROWS", None)
    os.environ.pop("VLLM_MISTRAL5_INDEXER_ROW_SPLIT_MIN_SEQLEN", None)
    print("  PASS Test 2")


if __name__ == "__main__":
    init_workspace_manager(DEVICE)
    test_default_off()
    test_tp4_bit_identity()
    print("\nALL INDEXER ROW-SPLIT (H1) TESTS PASSED!")
