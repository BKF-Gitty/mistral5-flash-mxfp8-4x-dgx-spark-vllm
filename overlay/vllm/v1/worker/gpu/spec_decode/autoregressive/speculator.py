# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import abstractmethod
import math
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


class AutoRegressiveSpeculator(DraftModelSpeculator):
    """Shared CUDA graph and decode loop for autoregressive speculators."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        self.current_draft_step = torch.tensor(0, dtype=torch.int64, device=device)
        self.last_token_indices = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        self.prefill_cudagraph_manager: SpeculatorCudaGraphManager | None = None
        self.decode_cudagraph_manager: SpeculatorCudaGraphManager | None = None

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Subclasses create prefill_cudagraph_manager before calling this.
        # PIECEWISE cudagraphs are not supported for draft decodes.
        decode_mode = (
            CUDAGraphMode.FULL_DECODE_ONLY
            if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            else CUDAGraphMode.NONE
        )
        self.decode_cudagraph_manager = SpeculatorCudaGraphManager(
            self.vllm_config,
            self.device,
            decode_mode,
            decode_query_lens={1: self.max_num_reqs},
            decode_request_sizes=(
                self.vllm_config.get_draft_decode_cudagraph_request_sizes()
            ),
        )

    @abstractmethod
    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Run the draft prefill and sample draft token zero."""

    @abstractmethod
    def _decode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        num_speculative_steps: int,
    ) -> None:
        """Generate the current draft token and prepare the next decode step."""

    @abstractmethod
    def _prepare_decode_inputs(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
    ) -> None:
        """Prepare initial decode inputs for this speculator."""

    def _prefill_capture_inputs(
        self,
    ) -> tuple[InputBuffers, list[list[AttentionGroup]]]:
        return self.input_buffers, self.attn_groups

    def _prefill_capture_slot_mappings(self) -> torch.Tensor | None:
        return None

    def _configure_decode_metadata_update(self) -> None:
        if self.num_speculative_steps == 1:
            self.supports_decode_metadata_update = False
            return
        super()._configure_decode_metadata_update()

    def on_prefill_begin(self, num_reqs: int) -> None: ...

    def on_prefill_end(self, num_reqs: int) -> None: ...

    def on_multi_step_decode_begin(self, num_reqs: int) -> None: ...

    def on_multi_step_decode_end(self, num_reqs: int) -> None: ...

    @property
    def advance_draft_positions(self) -> bool:
        """Whether each draft step writes a new KV position."""
        return True

    def capture(self) -> None:
        logger.info("Capturing autoregressive speculator...")
        self.last_token_indices.zero_()
        # As in dummy runs, -1 keeps draft steps from writing KV through a
        # request-state row's stale block ids.
        self.idx_mapping.fill_(-1)
        self.current_draft_step.zero_()

        assert self.prefill_cudagraph_manager is not None
        if self.prefill_cudagraph_manager.use_breakable_cg:
            self.prefill_cudagraph_manager.init_breakable_cg_runner(self.model)

        input_buffers, attn_groups = self._prefill_capture_inputs()
        self.on_prefill_begin(self.max_num_reqs)
        self.prefill_cudagraph_manager.capture(
            self._prefill,
            self.model_state,
            input_buffers,
            self.block_tables,
            attn_groups,
            self.kv_cache_config,
            progress_bar_desc="Capturing prefill CUDA graphs",
            slot_mappings_buffer=self._prefill_capture_slot_mappings(),
        )
        self.on_prefill_end(self.max_num_reqs)

        # Skip decode capture if verification is off or prefill produces the only draft.
        if self.vllm_config.num_spec_tokens_for_verification <= 1:
            return

        assert self.decode_cudagraph_manager is not None
        self.on_multi_step_decode_begin(self.max_num_reqs)
        use_syncfree_cond = (
            self.supports_decode_metadata_update and self.syncfree_early_exit
        )
        use_single_step_inplace = (
            self.supports_decode_metadata_update
            and self.dynamic_draft_enabled
            and not use_syncfree_cond
        )
        if use_syncfree_cond:
            self._ee_enabled_step.fill_(False)
            decode_fn = self._fused_conditional_multi_step_decode
        elif use_single_step_inplace:
            decode_fn = self._single_step_decode_inplace
        elif self.supports_decode_metadata_update:
            decode_fn = self._fused_multi_step_decode
        else:
            decode_fn = self._decode
        self.decode_cudagraph_manager.capture(
            decode_fn,
            self.model_state,
            self.input_buffers,
            self.block_tables,
            self.attn_groups,
            self.kv_cache_config,
            progress_bar_desc="Capturing decode CUDA graphs",
            specialize_spec_tokens=self.supports_decode_metadata_update
            and not use_single_step_inplace
            and not use_syncfree_cond
            and self.speculative_config.uses_dynamic_speculative_decoding(),
        )
        self.on_multi_step_decode_end(self.max_num_reqs)

    def _should_early_exit_step(
        self,
        num_reqs: int,
        step: int,
        cum_conf: float,
        min_k: int,
    ) -> tuple[bool, float]:
        produced = step + 1
        if produced < min_k:
            # Skip GPU->CPU sync completely for guaranteed minimum draft steps.
            return False, cum_conf
        if cum_conf < 0.0:
            # First sync at step == min_k - 1: pull steps 0..step in one small D2H.
            probs = (
                self._step_confidences[:num_reqs, :produced]
                .max(dim=0)
                .values.tolist()
            )
            if probs:
                self._dynamic_draft_p0_samples.append(float(probs[0]))
            if self.dynamic_draft_mode == "step":
                score = float(probs[-1])
                cum_conf = score
            else:
                cum_conf = float(math.prod(probs))
                score = cum_conf
            return score < self.dynamic_draft_threshold, cum_conf
        p_s = float(self._last_step_confidence[:num_reqs].max().item())
        if self.dynamic_draft_mode == "step":
            score = p_s
        else:
            cum_conf = cum_conf * p_s
            score = cum_conf
        return score < self.dynamic_draft_threshold, cum_conf

    def _run_multi_step_decode(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        num_reqs: int,
        skip_attn: bool,
        dp_sync_state: DPSyncState | None,
        seq_lens_cpu_upper_bound: torch.Tensor,
        is_profile: bool,
        num_speculative_steps: int,
        early_exit_cum_conf: float | None = None,
    ) -> int:
        decode_batch_sync, num_batch_tokens = None, num_reqs
        if dp_sync_state is not None:
            # Padded dummy batches can exceed the requests the DP sync covers.
            num_reqs = min(num_reqs, dp_sync_state.num_reqs)
            decode_batch_sync, num_batch_tokens = self._build_uniform_batch_dp_sync(
                dp_sync_state, num_reqs
            )
        decode_batch_desc, decode_batch_sync = dispatch_cg_and_sync_dp(
            self.decode_cudagraph_manager,
            num_reqs,
            num_batch_tokens,
            uniform_token_count=1,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile,
            dp_sync_state=decode_batch_sync,
            parallel_config=self.vllm_config.parallel_config,
        )
        if self.decode_cudagraph_manager is not None:
            decode_batch_desc = self.decode_cudagraph_manager.specialize_spec_tokens(
                decode_batch_desc, num_speculative_steps
            )

        self._prepare_decode_inputs(
            input_batch, num_rejected, num_reqs, skip_attn, decode_batch_desc
        )

        num_tokens_across_dp = (
            decode_batch_sync.num_tokens_across_dp
            if decode_batch_sync is not None
            else None
        )

        self.on_multi_step_decode_begin(num_reqs)
        if self.supports_decode_metadata_update and self.syncfree_early_exit:
            self._run_fused_multi_step_decode(
                num_reqs,
                skip_attn,
                decode_batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
                num_speculative_steps,
            )
            k_actual = num_speculative_steps
        elif self.supports_decode_metadata_update and self.dynamic_draft_enabled:
            k_actual = self._run_single_step_decode_inplace(
                num_reqs,
                skip_attn,
                decode_batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
                num_speculative_steps,
                early_exit_cum_conf=early_exit_cum_conf,
            )
        elif self.supports_decode_metadata_update:
            self._run_fused_multi_step_decode(
                num_reqs,
                skip_attn,
                decode_batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
                num_speculative_steps,
            )
            k_actual = num_speculative_steps
        else:
            k_actual = self._multi_step_decode(
                num_reqs,
                skip_attn,
                decode_batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
                num_speculative_steps,
                early_exit_cum_conf=early_exit_cum_conf,
            )
        self.on_multi_step_decode_end(num_reqs)
        return k_actual

    def _multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
        num_tokens_across_dp: torch.Tensor | None,
        seq_lens_cpu_upper_bound: torch.Tensor,
        num_speculative_steps: int,
        early_exit_cum_conf: float | None = None,
    ) -> int:
        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        idx_mapping = self.idx_mapping[:num_reqs]

        attn_metadata = None
        slot_mappings_by_layer = None
        cum_conf = early_exit_cum_conf
        min_k = min(self.dynamic_draft_min_k, num_speculative_steps)
        for step in range(1, num_speculative_steps):
            if not skip_attn and (self.advance_draft_positions or step == 1):
                slot_mappings = self.block_tables.compute_slot_mappings(
                    idx_mapping,
                    query_start_loc,
                    positions,
                    batch_desc.num_tokens,
                )
                slot_mappings_by_layer = build_slot_mappings_by_layer(
                    slot_mappings, self.kv_cache_config
                )
                attn_metadata = self._build_uniform_attn_metadata(
                    num_reqs=num_reqs,
                    batch_desc=batch_desc,
                    num_query_per_req=1,
                    seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                    step=step,
                )

            self.current_draft_step.fill_(step)
            if batch_desc.cg_mode == CUDAGraphMode.FULL:
                assert self.decode_cudagraph_manager is not None
                self.decode_cudagraph_manager.run_fullgraph(batch_desc)
            else:
                self._decode(
                    num_reqs,
                    batch_desc.num_tokens,
                    attn_metadata,
                    slot_mappings_by_layer,
                    num_tokens_across_dp,
                    batch_desc.cg_mode,
                    num_speculative_steps,
                )

            if cum_conf is not None and step < num_speculative_steps - 1:
                should_stop, cum_conf = self._should_early_exit_step(
                    num_reqs, step, cum_conf, min_k
                )
                if should_stop:
                    return step + 1
        return num_speculative_steps

    def _single_step_decode_inplace(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        num_speculative_steps: int,
    ) -> None:
        if attn_metadata is not None:
            self.block_tables.compute_slot_mappings(
                self.idx_mapping[:num_reqs],
                self.input_buffers.query_start_loc[: num_reqs + 1],
                self.input_buffers.positions[:num_reqs],
                num_tokens_padded,
            )
            self._update_draft_decode_metadata(attn_metadata, num_reqs)
        self._decode(
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
            num_speculative_steps,
        )

    def _run_single_step_decode_inplace(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
        num_tokens_across_dp: torch.Tensor | None,
        seq_lens_cpu_upper_bound: torch.Tensor,
        num_speculative_steps: int,
        early_exit_cum_conf: float | None = None,
    ) -> int:
        attn_metadata = None
        slot_mappings_by_layer = None
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            self._map_kernel_block_tables()
            assert self.decode_cudagraph_manager is not None
        elif not skip_attn:
            slot_mappings = self.block_tables.compute_slot_mappings(
                self.idx_mapping[:num_reqs],
                self.input_buffers.query_start_loc[: num_reqs + 1],
                self.input_buffers.positions[:num_reqs],
                batch_desc.num_tokens,
            )
            slot_mappings_by_layer = build_slot_mappings_by_layer(
                slot_mappings, self.kv_cache_config
            )
            attn_metadata = self._build_uniform_attn_metadata(
                batch_desc=batch_desc,
                num_reqs=num_reqs,
                num_query_per_req=1,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=1,
            )

        cum_conf = early_exit_cum_conf
        min_k = min(self.dynamic_draft_min_k, num_speculative_steps)
        for step in range(1, num_speculative_steps):
            self.current_draft_step.fill_(step)
            if batch_desc.cg_mode == CUDAGraphMode.FULL:
                assert self.decode_cudagraph_manager is not None
                self.decode_cudagraph_manager.run_fullgraph(batch_desc)
            else:
                self._single_step_decode_inplace(
                    num_reqs,
                    batch_desc.num_tokens,
                    attn_metadata,
                    slot_mappings_by_layer,
                    num_tokens_across_dp,
                    batch_desc.cg_mode,
                    num_speculative_steps,
                )

            if cum_conf is not None and step < num_speculative_steps - 1:
                should_stop, cum_conf = self._should_early_exit_step(
                    num_reqs, step, cum_conf, min_k
                )
                if should_stop:
                    return step + 1
        return num_speculative_steps

    def _run_fused_multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
        num_tokens_across_dp: torch.Tensor | None,
        seq_lens_cpu_upper_bound: torch.Tensor,
        num_speculative_steps: int,
    ) -> None:
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            self._map_kernel_block_tables()
            assert self.decode_cudagraph_manager is not None
            self.decode_cudagraph_manager.run_fullgraph(batch_desc)
            return

        attn_metadata = None
        slot_mappings_by_layer = None
        if not skip_attn:
            slot_mappings = self.block_tables.compute_slot_mappings(
                self.idx_mapping[:num_reqs],
                self.input_buffers.query_start_loc[: num_reqs + 1],
                self.input_buffers.positions[:num_reqs],
                batch_desc.num_tokens,
            )
            slot_mappings_by_layer = build_slot_mappings_by_layer(
                slot_mappings, self.kv_cache_config
            )
            attn_metadata = self._build_uniform_attn_metadata(
                batch_desc=batch_desc,
                num_reqs=num_reqs,
                num_query_per_req=1,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=1,
            )

        self._fused_multi_step_decode(
            num_reqs,
            batch_desc.num_tokens,
            attn_metadata,
            slot_mappings_by_layer,
            num_tokens_across_dp,
            batch_desc.cg_mode,
            num_speculative_steps,
        )

    def _fused_multi_step_decode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        num_speculative_steps: int,
    ) -> None:
        idx_mapping = self.idx_mapping[:num_reqs]
        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]

        for step in range(1, num_speculative_steps):
            if attn_metadata is not None and (
                self.advance_draft_positions or step == 1
            ):
                self.block_tables.compute_slot_mappings(
                    idx_mapping,
                    query_start_loc,
                    positions,
                    num_tokens_padded,
                )
                self._update_draft_decode_metadata(attn_metadata, num_reqs)

            self.current_draft_step.fill_(step)
            self._decode(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                num_speculative_steps,
            )

    def _fused_conditional_multi_step_decode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        num_speculative_steps: int,
    ) -> None:
        """Multi-step draft decode with GPU-side CUDA graph IF-node early exit.

        For `num_reqs <= syncfree_max_reqs`, steps `step >= max(1, min_k)` are
        nested inside CUDA graph conditional IF nodes whose predicates are
        computed on GPU from draft step confidences, eliminating all host syncs.
        Trailing uncomputed columns of `self.draft_tokens` are masked to -1 on
        GPU so the target verifier rejects them deterministically.
        """
        min_k = min(self.dynamic_draft_min_k, num_speculative_steps)
        if num_reqs > self.syncfree_max_reqs or min_k >= num_speculative_steps:
            self._fused_multi_step_decode(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                num_speculative_steps,
            )
            return

        idx_mapping = self.idx_mapping[:num_reqs]
        positions = self.input_buffers.positions[:num_reqs]
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        first_cond_step = max(1, min_k)
        is_step_mode = self.dynamic_draft_mode == "step"

        def _run_step(step: int) -> None:
            if attn_metadata is not None and (
                self.advance_draft_positions or step == 1
            ):
                self.block_tables.compute_slot_mappings(
                    idx_mapping,
                    query_start_loc,
                    positions,
                    num_tokens_padded,
                )
                self._update_draft_decode_metadata(attn_metadata, num_reqs)
            self.current_draft_step.fill_(step)
            self._decode(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                num_speculative_steps,
            )

        # Unconditional prefix decode steps (steps 1 .. first_cond_step - 1).
        for step in range(1, first_cond_step):
            _run_step(step)

        _ee_eval_prefix_kernel[(1,)](
            self._step_confidences,
            self._step_confidences.stride(0),
            self._ee_enabled_step,
            self._ee_cum_conf,
            self._ee_actual_k,
            self._ee_pred_bufs[first_cond_step],
            float(self.dynamic_draft_threshold),
            float(self.dynamic_draft_drop0_threshold),
            NUM_REQS=num_reqs,
            FIRST_COND_STEP=first_cond_step,
            MIN_K=min_k,
            IS_STEP_MODE=is_step_mode,
            num_warps=1,
        )

        capturing = (
            cudagraph_runtime_mode == CUDAGraphMode.FULL
            and torch.cuda.is_current_stream_capturing()
        )
        cg = (
            torch.cuda.CUDAGraph.get_currently_capturing_graph()
            if capturing
            else None
        )

        open_if_nodes = 0
        for step in range(first_cond_step, num_speculative_steps):
            if cg is not None:
                cg.begin_capture_to_if_node(self._ee_pred_bufs[step])
                # Resync vLLM's cached current_stream() TLS to the IF body stream.
                torch.cuda.set_stream(torch.cuda.current_stream())
                open_if_nodes += 1
            _run_step(step)
            if step < num_speculative_steps - 1:
                _ee_eval_step_kernel[(1,)](
                    self._last_step_confidence,
                    self._ee_enabled_step,
                    self._ee_cum_conf,
                    self._ee_actual_k,
                    self._ee_pred_bufs[step + 1],
                    float(self.dynamic_draft_threshold),
                    NUM_REQS=num_reqs,
                    PRODUCED_K=step + 1,
                    IS_STEP_MODE=is_step_mode,
                    num_warps=1,
                )
            else:
                _ee_mark_final_step_kernel[(1,)](
                    self._ee_actual_k,
                    FINAL_K=num_speculative_steps,
                    num_warps=1,
                )

        for _ in range(open_if_nodes):
            assert cg is not None
            cg.end_capture_to_conditional_node()
            torch.cuda.set_stream(torch.cuda.current_stream())

        _ee_finalize_drafts_kernel[(1,)](
            self.draft_tokens,
            self.draft_tokens.stride(0),
            self._ee_actual_k,
            self._ee_enabled_step,
            self._ee_hist_gpu,
            NUM_REQS=num_reqs,
            NUM_SPEC_STEPS=self.num_speculative_steps,
            num_warps=1,
        )


@triton.jit
def _ee_eval_prefix_kernel(
    step_conf_ptr,
    step_conf_stride,
    ee_enabled_ptr,
    cum_conf_ptr,
    actual_k_ptr,
    pred_out_ptr,
    threshold,
    drop0_threshold,
    NUM_REQS: tl.constexpr,
    FIRST_COND_STEP: tl.constexpr,
    MIN_K: tl.constexpr,
    IS_STEP_MODE: tl.constexpr,
):
    ee_enabled = tl.load(ee_enabled_ptr) != 0
    cum = tl.full((), 1.0, tl.float32)
    p0 = tl.full((), 1.0, tl.float32)
    last_p = tl.full((), 1.0, tl.float32)
    for s in tl.static_range(FIRST_COND_STEP):
        p_s = tl.full((), 0.0, tl.float32)
        for r in tl.static_range(NUM_REQS):
            v = tl.load(step_conf_ptr + r * step_conf_stride + s)
            p_s = tl.maximum(p_s, v)
        if s == 0:
            p0 = p_s
        last_p = p_s
        cum = cum * p_s

    score = last_p if IS_STEP_MODE else cum
    tl.store(cum_conf_ptr, score)

    if MIN_K == 0:
        drop0 = ee_enabled & (p0 < drop0_threshold)
        stop1 = ee_enabled & (score < threshold)
        k_val = tl.where(drop0, 0, 1).to(tl.int32)
        cont = (~drop0) & (~stop1)
    else:
        k_val = tl.full((), FIRST_COND_STEP, tl.int32)
        cont = (~ee_enabled) | (score >= threshold)

    tl.store(actual_k_ptr, k_val)
    tl.store(pred_out_ptr, cont)


@triton.jit
def _ee_eval_step_kernel(
    last_conf_ptr,
    ee_enabled_ptr,
    cum_conf_ptr,
    actual_k_ptr,
    pred_out_ptr,
    threshold,
    NUM_REQS: tl.constexpr,
    PRODUCED_K: tl.constexpr,
    IS_STEP_MODE: tl.constexpr,
):
    ee_enabled = tl.load(ee_enabled_ptr) != 0
    p_s = tl.full((), 0.0, tl.float32)
    for r in tl.static_range(NUM_REQS):
        v = tl.load(last_conf_ptr + r)
        p_s = tl.maximum(p_s, v)

    prev = tl.load(cum_conf_ptr)
    score = p_s if IS_STEP_MODE else (prev * p_s)
    tl.store(cum_conf_ptr, score)
    tl.store(actual_k_ptr, PRODUCED_K)
    cont = (~ee_enabled) | (score >= threshold)
    tl.store(pred_out_ptr, cont)


@triton.jit
def _ee_mark_final_step_kernel(
    actual_k_ptr,
    FINAL_K: tl.constexpr,
):
    tl.store(actual_k_ptr, FINAL_K)


@triton.jit
def _ee_finalize_drafts_kernel(
    draft_tokens_ptr,
    draft_tokens_stride,
    actual_k_ptr,
    ee_enabled_ptr,
    hist_ptr,
    NUM_REQS: tl.constexpr,
    NUM_SPEC_STEPS: tl.constexpr,
):
    k_act = tl.load(actual_k_ptr)
    ee_enabled = tl.load(ee_enabled_ptr) != 0
    for r in tl.static_range(NUM_REQS):
        for c in tl.static_range(NUM_SPEC_STEPS):
            if c >= k_act:
                tl.store(draft_tokens_ptr + r * draft_tokens_stride + c, -1)
    if ee_enabled:
        prev = tl.load(hist_ptr + k_act)
        tl.store(hist_ptr + k_act, prev + 1)
