# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1 DSA indexer cache, shared by the NVIDIA and ROCm stacks."""

import math
import os
from dataclasses import dataclass, fields, replace
from typing import Self

import torch

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import (
    get_tp_group,
    model_parallel_is_initialized,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.sparse_attn_indexer import MXFP4_BLOCK_SIZE
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    get_num_sms,
    get_paged_mqa_logits_metadata,
    has_deep_gemm,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backend import AttentionBackend, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.compressor_utils import (
    get_compressed_slot_mapping,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerBackend,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerMetadataBuilder,
    dsa_indexer_uses_fp4,
)
from vllm.v1.kv_cache_interface import (
    DS_MLA_STATE_CONTENT_BYTES,
    KVCacheLayerConfig,
    KVCacheSpec,
    MLAAttentionSpec,
    get_kv_quant_mode,
)
from vllm.v1.kv_cache_layout import KVCacheLayout


logger = init_logger(__name__)

_FALSY_ENV = frozenset(("", "0", "false", "no", "off"))
_ENV_INDEXER_KEY_SPLIT = "VLLM_MISTRAL5_INDEXER_KEY_SPLIT"
_ENV_INDEXER_KEY_SPLIT_MIN_SEQ_LEN = "VLLM_MISTRAL5_INDEXER_KEY_SPLIT_MIN_SEQ_LEN"
_DEFAULT_KEY_SPLIT_MIN_SEQ_LEN = 131072


def is_indexer_key_split_enabled() -> bool:
    return (
        os.environ.get(_ENV_INDEXER_KEY_SPLIT, "0").strip().lower() not in _FALSY_ENV
    )


def indexer_key_split_min_seq_len() -> int:
    raw = os.environ.get(
        _ENV_INDEXER_KEY_SPLIT_MIN_SEQ_LEN, str(_DEFAULT_KEY_SPLIT_MIN_SEQ_LEN)
    ).strip()
    return max(0, int(raw)) if raw else _DEFAULT_KEY_SPLIT_MIN_SEQ_LEN


@dataclass(slots=True)
class TPKeySplitDecodeMetadata:
    """Static-buffer decode metadata for 4-way TP key-split indexer (H2)."""

    block_table: torch.Tensor
    seq_lens: torch.Tensor
    schedule_metadata: torch.Tensor
    use_split_pred: torch.Tensor
    use_rep_pred: torch.Tensor
    decode_width: int
    page_size: int
    tp_rank: int
    tp_world_size: int
    min_seq_len: int


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "full_bt_stride",
        "split_bt_stride",
        "full_bt_width",
        "split_bt_width",
        "min_seq_len",
    ]
)
def _prepare_tp_key_split_decode_kernel(
    full_seq_lens_ptr,
    full_bt_ptr,
    split_seq_lens_ptr,
    split_bt_ptr,
    use_split_pred_ptr,
    use_rep_pred_ptr,
    num_rows,
    full_bt_stride,
    split_bt_stride,
    full_bt_width,
    split_bt_width,
    min_seq_len,
    TP_RANK: tl.constexpr,
    TP_WORLD: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < num_rows:
        L = tl.load(full_seq_lens_ptr + pid)
        L = tl.maximum(L, 0)
        group_stride = TP_WORLD * PAGE_SIZE
        full_groups = L // group_stride
        rem = L - full_groups * group_stride
        extra = tl.minimum(tl.maximum(rem - TP_RANK * PAGE_SIZE, 0), PAGE_SIZE)
        local_L = full_groups * PAGE_SIZE + extra
        tl.store(split_seq_lens_ptr + pid, local_L)

        num_local_pages = (local_L + PAGE_SIZE - 1) // PAGE_SIZE
        copy_pages = tl.minimum(tl.maximum(num_local_pages, 1), split_bt_width)
        src_row = full_bt_ptr + pid.to(tl.int64) * full_bt_stride
        dst_row = split_bt_ptr + pid.to(tl.int64) * split_bt_stride
        for start in range(0, copy_pages, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < copy_pages
            src_cols = offs * TP_WORLD + TP_RANK
            in_bounds = mask & (src_cols < full_bt_width)
            blk = tl.load(src_row + src_cols, mask=in_bounds, other=0)
            tl.store(dst_row + offs, blk, mask=mask)

    if pid == 0:
        max_L = tl.full((), 0, tl.int32)
        for r in range(0, num_rows):
            val = tl.load(full_seq_lens_ptr + r)
            max_L = tl.maximum(max_L, val)
        use_split = max_L >= min_seq_len
        tl.store(use_split_pred_ptr, use_split)
        tl.store(use_rep_pred_ptr, ~use_split)


def prepare_tp_key_split_decode_buffers(
    full_seq_lens: torch.Tensor,
    full_block_table: torch.Tensor,
    split_seq_lens: torch.Tensor,
    split_block_table: torch.Tensor,
    use_split_pred: torch.Tensor,
    use_rep_pred: torch.Tensor,
    *,
    tp_rank: int,
    tp_world_size: int,
    page_size: int,
    min_seq_len: int,
) -> None:
    """Populate per-rank page-interleaved decode block table, local seq_lens,
    and GPU branch predicates without host synchronization."""
    num_rows = full_seq_lens.numel()
    if num_rows <= 0:
        use_split_pred.fill_(False)
        use_rep_pred.fill_(True)
        return
    full_sl_1d = full_seq_lens.reshape(-1)
    split_sl_1d = split_seq_lens.reshape(-1)
    assert full_sl_1d.is_contiguous() and split_sl_1d.is_contiguous()
    _prepare_tp_key_split_decode_kernel[(num_rows,)](
        full_sl_1d,
        full_block_table,
        split_sl_1d,
        split_block_table,
        use_split_pred,
        use_rep_pred,
        num_rows,
        full_block_table.stride(0),
        split_block_table.stride(0),
        full_block_table.shape[1],
        split_block_table.shape[1],
        int(min_seq_len),
        TP_RANK=tp_rank,
        TP_WORLD=tp_world_size,
        PAGE_SIZE=page_size,
        BLOCK_SIZE=256,
        num_warps=4,
    )


def kimi_k3_indexer_uses_fp4(vllm_config: VllmConfig) -> bool:
    """FP8 (132 B/token) indexer keys by default (`indexer_kv_dtype='auto'`);
    MXFP4 (68 B/token) only when requested with `--attention-config
    '{"indexer_kv_dtype": "mxfp4"}'`. MXFP4 needs SM10x (checked by
    `dsa_indexer_uses_fp4`), the fused key insert (layernorm k-norm, no indexer
    RoPE) and no PCP; anything else raises instead of writing another format."""
    if not dsa_indexer_uses_fp4(vllm_config):
        return False
    text_config = getattr(vllm_config.model_config, "hf_text_config", None)
    dsa_config = getattr(text_config, "dsa_config", None)
    if dsa_config is not None and not (
        getattr(dsa_config, "index_k_norm_type", "rmsnorm") == "layernorm"
        and getattr(dsa_config, "index_rope_dim", 0) == 0
    ):
        raise ValueError(
            "indexer_kv_dtype='mxfp4' needs the fused Kimi K3 DSA key insert "
            "(index_k_norm_type='layernorm', index_rope_dim=0)."
        )
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if getattr(parallel_config, "prefill_context_parallel_size", 1) > 1:
        raise ValueError(
            "indexer_kv_dtype='mxfp4' is not supported with prefill context "
            "parallelism for Kimi K3 DSA."
        )
    return True


def indexer_cache_entry_bytes(head_dim: int, use_fp4_cache: bool) -> int:
    """Indexer key cache bytes per token: FP8 values + one 4 B scale, or MXFP4
    values (two per byte) + one UE8M0 byte per 32 values."""
    if use_fp4_cache:
        return head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE
    return head_dim + 4


class KimiK3IndexerMetadataBuilder(DeepseekV32IndexerMetadataBuilder):
    """Writes the indexer keys at slots derived from the block table, as the
    compressed indexers are written: in a packed block row the block table
    addresses 64-token kernel pages, which manager slots do not."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.use_pcp:
            raise NotImplementedError("Kimi-K3.1 packed DSA caches with PCP")
        # The K3.1 key format, validated as KimiK3DSAIndexer selects it.
        self.indexer_uses_fp4 = kimi_k3_indexer_uses_fp4(self.vllm_config)
        max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        self.slot_mapping_buffer = torch.zeros(
            max_tokens,
            dtype=torch.int64,
            device=self.device,
        )
        self._slot_arange_i64 = torch.arange(
            max_tokens,
            dtype=torch.int64,
            device=self.device,
        )
        self._draft_inplace_meta = (
            os.environ.get("VLLM_MISTRAL5_DRAFT_INPLACE_META", "0") == "1"
        )
        self._tp_key_split_enabled = (
            is_indexer_key_split_enabled()
            and current_platform.is_cuda()
            and has_deep_gemm()
            and self.dcp_world_size == 1
            and not self.use_pcp
            and not self.indexer_uses_fp4
            and self.compress_ratio == 1
            and model_parallel_is_initialized()
            and get_tp_group().world_size > 1
        )
        if self._tp_key_split_enabled:
            tp_group = get_tp_group()
            self._ks_tp_rank = tp_group.rank_in_group
            self._ks_tp_world_size = tp_group.world_size
            self._ks_page_size = int(self.kv_cache_spec.num_states)
            self._ks_min_seq_len = indexer_key_split_min_seq_len()
            max_decode_tokens = self.expanded_block_table_buffer.shape[0]
            bt_width = self.expanded_block_table_buffer.shape[1]
            split_bt_width = cdiv(bt_width, self._ks_tp_world_size)
            self._ks_block_table_buffer = torch.zeros(
                (max_decode_tokens, split_bt_width),
                dtype=torch.int32,
                device=self.device,
            )
            self._ks_seq_lens_buffer = torch.zeros(
                (max_decode_tokens,),
                dtype=torch.int32,
                device=self.device,
            )
            self._ks_schedule_metadata_buffer = torch.empty_like(
                self.scheduler_metadata_buffer
            )
            self._ks_use_split_pred = torch.zeros(
                (), dtype=torch.bool, device=self.device
            )
            self._ks_use_rep_pred = torch.ones(
                (), dtype=torch.bool, device=self.device
            )
            max_model_len = self.vllm_config.model_config.max_model_len
            self._ks_decode_width = (
                cdiv(max_model_len, self._ks_tp_world_size * self._ks_page_size)
                * self._ks_page_size
            )
            # Warm up Triton kernel eagerly before any CUDA graph capture.
            prepare_tp_key_split_decode_buffers(
                self.decode_seq_lens_buffer[:1],
                self.expanded_block_table_buffer[:1],
                self._ks_seq_lens_buffer[:1],
                self._ks_block_table_buffer[:1],
                self._ks_use_split_pred,
                self._ks_use_rep_pred,
                tp_rank=self._ks_tp_rank,
                tp_world_size=self._ks_tp_world_size,
                page_size=self._ks_page_size,
                min_seq_len=self._ks_min_seq_len,
            )
            logger.info_once(
                "ML5_INDEXER_KEY_SPLIT metadata ready: tp_world=%d page=%d "
                "decode_width=%d min_seq_len=%d",
                self._ks_tp_world_size,
                self._ks_page_size,
                self._ks_decode_width,
                self._ks_min_seq_len,
            )

    def _refresh_tp_key_split(
        self,
        ks: TPKeySplitDecodeMetadata,
        full_seq_lens: torch.Tensor,
        full_block_table: torch.Tensor,
    ) -> None:
        prepare_tp_key_split_decode_buffers(
            full_seq_lens,
            full_block_table,
            ks.seq_lens,
            ks.block_table,
            ks.use_split_pred,
            ks.use_rep_pred,
            tp_rank=ks.tp_rank,
            tp_world_size=ks.tp_world_size,
            page_size=ks.page_size,
            min_seq_len=ks.min_seq_len,
        )
        sched = get_paged_mqa_logits_metadata(
            ks.seq_lens,
            ks.page_size,
            ks.schedule_metadata.shape[0] - 1,
        )
        ks.schedule_metadata.copy_(sched)

    def update_draft_decode_metadata(
        self, metadata: DeepseekV32IndexerMetadata
    ) -> None:
        super().update_draft_decode_metadata(metadata)
        decode = metadata.decode
        if (
            self._tp_key_split_enabled
            and decode is not None
            and metadata.num_decode_tokens > 0
        ):
            ks = getattr(metadata, "tp_key_split", None)
            if ks is not None:
                self._refresh_tp_key_split(ks, decode.seq_lens, decode.block_table)
        if not self._draft_inplace_meta or self.compress_ratio > 1:
            return
        assert decode is not None
        n = metadata.num_decode_tokens
        if n <= 0:
            return
        # SelfAddressedMLASpec derives 64-token kernel-page slots from the
        # block table + seq_lens (compress_ratio=1). The base class only
        # refreshes slot_mapping when compress_ratio > 1, so we refresh it
        # in place here so each draft step writes its own indexer K-cache slot.
        valid = (metadata.seq_lens[:n] > 0) & (decode.block_table[:n, 0] >= 0)
        sentinel_slots = torch.where(valid, self._slot_arange_i64[:n], -1)
        get_compressed_slot_mapping(
            n,
            sentinel_slots,
            self.arange_buffer[: n + 1],
            metadata.seq_lens[:n],
            decode.block_table,
            self.kv_cache_spec.block_size,
            compress_ratio=1,
            out=metadata.slot_mapping,
            dcp_world_size=self.dcp_world_size,
            cp_interleave=self.cp_kv_cache_interleave_size,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV32IndexerMetadata:
        slot_mapping = get_compressed_slot_mapping(
            common_attn_metadata.num_actual_tokens,
            common_attn_metadata.slot_mapping,
            common_attn_metadata.query_start_loc,
            common_attn_metadata.seq_lens,
            common_attn_metadata.block_table_tensor,
            self.kv_cache_spec.block_size,
            compress_ratio=1,
            out=self.slot_mapping_buffer,
            dcp_world_size=self.dcp_world_size,
            cp_interleave=self.cp_kv_cache_interleave_size,
        )
        metadata = super().build(
            common_prefix_len,
            replace(common_attn_metadata, slot_mapping=slot_mapping),
            fast_build,
        )
        if self.indexer_uses_fp4 and current_platform.is_rocm() and metadata.prefill:
            from vllm.models.kimi_k3.amd.ops.fp4_indexer_prefill import (
                prepare_prefill_metadata,
            )

            metadata.prefill = prepare_prefill_metadata(
                metadata.prefill,
                self.dcp_world_size,
                self.dcp_rank,
                self.cp_kv_cache_interleave_size,
            )
        if (
            self._tp_key_split_enabled
            and metadata.decode is not None
            and not metadata.decode.requires_padding
            and metadata.decode.indices is None
            and metadata.decode.global_seq_lens is None
            and metadata.decode.seq_lens.ndim == 2
            and metadata.decode.seq_lens.shape[1] == 1
        ):
            decode = metadata.decode
            num_rows = decode.seq_lens.shape[0]
            ks_seq_lens = self._ks_seq_lens_buffer[:num_rows].unsqueeze(-1)
            ks_bt = self._ks_block_table_buffer[:num_rows]
            ks_sched = self._ks_schedule_metadata_buffer[
                : decode.schedule_metadata.shape[0]
            ]
            ks = TPKeySplitDecodeMetadata(
                block_table=ks_bt,
                seq_lens=ks_seq_lens,
                schedule_metadata=ks_sched,
                use_split_pred=self._ks_use_split_pred,
                use_rep_pred=self._ks_use_rep_pred,
                decode_width=self._ks_decode_width,
                page_size=self._ks_page_size,
                tp_rank=self._ks_tp_rank,
                tp_world_size=self._ks_tp_world_size,
                min_seq_len=self._ks_min_seq_len,
            )
            self._refresh_tp_key_split(ks, decode.seq_lens, decode.block_table)
            metadata.tp_key_split = ks  # type: ignore[attr-defined]
        return metadata


class KimiK3IndexerBackend(DeepseekV32IndexerBackend):
    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        # The packed indexer cache is block-flat; the FP4 and ROCm FP8 kernels
        # tile it by 64 tokens.
        return [64]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # Pack the indexer pages beside the MLA pages inside each block, so a
        # KDA state page sizes the whole block row rather than one MLA page.
        return (KVCacheLayout.BLHNC,)

    @staticmethod
    def get_builder_cls() -> type[KimiK3IndexerMetadataBuilder]:
        return KimiK3IndexerMetadataBuilder


@dataclass(frozen=True, kw_only=True)
class SelfAddressedMLASpec(MLAAttentionSpec):
    """An MLA cache written at slots that already address its kernel blocks."""

    @property
    def uses_slot_mapping(self) -> bool:
        return False

    @classmethod
    def from_spec(cls, spec: KVCacheSpec) -> Self:
        return cls(**{f.name: getattr(spec, f.name) for f in fields(spec) if f.init})


class KimiK3IndexerCache(DeepseekV32IndexerCache):
    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        layer_config = super().get_kv_cache_config(vllm_config)
        return replace(
            layer_config, spec=SelfAddressedMLASpec.from_spec(layer_config.spec)
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return KimiK3IndexerBackend


# Block sizes stay divisible across TP sizes up to this one, so P/D can pair
# blocks of different TP sizes.
_PD_REFERENCE_TP = 16


def dense_mla_draft_bytes_per_token(vllm_config: VllmConfig) -> int:
    """Per-token bytes of a dense MLA draft's caches, which share the DSA row:
    their full-attention MLA specs group with the target's (see
    `configure_dense_draft`)."""
    spec_config = vllm_config.speculative_config
    if spec_config is None or spec_config.method not in ("eagle3", "dspark"):
        return 0
    draft_model_config = spec_config.draft_model_config
    draft_config = draft_model_config.hf_text_config
    kv_lora_rank = getattr(draft_config, "kv_lora_rank", None)
    if kv_lora_rank is None:
        return 0
    cache_dtype = spec_config.kv_cache_dtype or vllm_config.cache_config.cache_dtype
    page = MLAAttentionSpec(
        block_size=1,
        num_kv_heads=1,
        head_size=kv_lora_rank + draft_config.qk_rope_head_dim,
        dtype=kv_cache_dtype_str_to_dtype(cache_dtype, draft_model_config),
        cache_dtype_str=cache_dtype,
        kv_quant_mode=get_kv_quant_mode(cache_dtype),
        state_content_bytes=DS_MLA_STATE_CONTENT_BYTES.get(cache_dtype),
    ).page_size_bytes
    return draft_config.num_hidden_layers * page


def packed_dsa_block_size(
    vllm_config: VllmConfig,
    mla_bytes_per_token: int,
    state_bytes: int,
    alignment: int,
) -> int | None:
    """Block size of the packed cache of a KDA-hybrid DSA model, else None.

    A block row holds every DSA layer's MLA and indexer pages, plus a dense
    MLA draft's pages; size it to fit as many KDA states as there are DSA
    layers. The KDA state shards with TP and the row does not, so the block is
    rounded at `_PD_REFERENCE_TP` and scaled by `_PD_REFERENCE_TP / tp`.
    Block sizes of different TP sizes stay divisible, and the rounding stays
    fine: a power of two would leave up to half the row empty once spec
    decoding grows the conv state past one.
    """
    text_config = vllm_config.model_config.hf_text_config
    dsa_config = getattr(text_config, "dsa_config", None)
    linear_attn_config = getattr(text_config, "linear_attn_config", None)
    if dsa_config is None or linear_attn_config is None:
        return None
    num_dsa = len(linear_attn_config["full_attn_layers"])
    num_states = len(linear_attn_config["kda_layers"])
    states_per_row = cdiv(num_states, cdiv(num_states, num_dsa))
    # The indexer keeps fp8 values plus one fp32 scale per token, or MXFP4.
    index_bytes = indexer_cache_entry_bytes(
        dsa_config.index_head_dim, kimi_k3_indexer_uses_fp4(vllm_config)
    )
    row_bytes_per_token = num_dsa * (
        mla_bytes_per_token + index_bytes
    ) + dense_mla_draft_bytes_per_token(vllm_config)
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    reference_tp = math.lcm(_PD_REFERENCE_TP, tp_size)
    # TP-invariant: the unsharded state bytes, in reference-TP block units.
    reference_units = cdiv(
        states_per_row * state_bytes * tp_size,
        alignment * reference_tp * row_bytes_per_token,
    )
    return alignment * reference_units * (reference_tp // tp_size)
