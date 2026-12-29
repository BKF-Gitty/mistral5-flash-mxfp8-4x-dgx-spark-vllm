# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-CTA fast moe_align_block_size for small decode batches (numel <= 256, E <= 512)."""

from __future__ import annotations

import fcntl
import functools
import os
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

FAST_ALIGN_MAX_NUMEL = 256
FAST_ALIGN_MAX_EXPERTS = 512

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

// Single-CTA (256 threads) moe_align_block_size for numel <= 256, num_experts <= 512,
// expert_map == nullptr, ignore_invalid_experts == true.
// Produces exact block counts, expert_ids, num_tokens_post_pad, and per-expert token
// membership matching vLLM's moe_align_block_size (token order within an expert block
// does not affect GEMM rows).
__global__ void ml5_fast_moe_align_block_size_512_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_pad,
    int32_t numel,
    int32_t max_num_tokens_padded,
    int32_t num_experts,
    int32_t block_size)
{
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[512];
    __shared__ int32_t s_warp_sums[8];

    const int tid = threadIdx.x;

    // Zero counts (2 experts per thread)
    s_cnt[tid] = 0;
    s_cnt[tid + 256] = 0;
    __syncthreads();

    // Count & assign per-expert slot via SMEM atomicAdd (valid ids in [0, num_experts))
    int32_t my_eid = -1;
    int32_t my_slot = 0;
    if (tid < numel) {
        int32_t eid = topk_ids[tid];
        if (eid >= 0 && eid < num_experts) {
            my_eid = eid;
            my_slot = atomicAdd(&s_cnt[eid], 1);
        }
    }
    __syncthreads();

    // Each thread owns 2 consecutive experts: e0 = 2*tid, e1 = 2*tid + 1
    const int e0 = tid * 2;
    const int e1 = e0 + 1;
    const int32_t c0 = (e0 < num_experts) ? s_cnt[e0] : 0;
    const int32_t c1 = (e1 < num_experts) ? s_cnt[e1] : 0;
    const int32_t b0 = (c0 > 0) ? ((c0 + block_size - 1) / block_size) : 0;
    const int32_t b1 = (c1 > 0) ? ((c1 + block_size - 1) / block_size) : 0;
    const int32_t bsum = b0 + b1;

    // Warp-level inclusive prefix sum on block counts
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int32_t val = bsum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    if (lane == 31) s_warp_sums[warp] = val;
    __syncthreads();

    // Prefix sum across the 8 warps in warp 0
    if (warp == 0) {
        int32_t wv = (lane < 8) ? s_warp_sums[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int32_t n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 8) s_warp_sums[lane] = wv;
    }
    __syncthreads();

    const int32_t warp_base = (warp > 0) ? s_warp_sums[warp - 1] : 0;
    const int32_t blk_end = warp_base + val;
    const int32_t blk_start = blk_end - bsum;

    if (b0 > 0) {
        s_off[e0] = blk_start * block_size;
        for (int k = 0; k < b0; ++k) {
            expert_ids[blk_start + k] = e0;
        }
    }
    if (b1 > 0) {
        const int32_t b1_start = blk_start + b0;
        s_off[e1] = b1_start * block_size;
        for (int k = 0; k < b1; ++k) {
            expert_ids[b1_start + k] = e1;
        }
    }

    const int32_t total_blocks = s_warp_sums[7];
    const int32_t total_padded = total_blocks * block_size;
    if (tid == 0) {
        num_tokens_post_pad[0] = total_padded;
    }

    // Fill sorted_ids with sentinel = numel
    for (int i = tid; i < max_num_tokens_padded; i += 256) {
        sorted_ids[i] = numel;
    }
    __syncthreads();

    // Scatter valid token indices into their expert's padded block
    if (my_eid >= 0) {
        sorted_ids[s_off[my_eid] + my_slot] = tid;
    }
}

void ml5_fast_moe_align_block_size_512(
    torch::Tensor topk_ids,
    int64_t num_experts,
    int64_t block_size,
    torch::Tensor sorted_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad)
{
    const int32_t numel = static_cast<int32_t>(topk_ids.numel());
    const int32_t max_num_tokens_padded = static_cast<int32_t>(sorted_ids.numel());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(topk_ids.device().index());
    ml5_fast_moe_align_block_size_512_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        sorted_ids.data_ptr<int32_t>(),
        expert_ids.data_ptr<int32_t>(),
        num_tokens_post_pad.data_ptr<int32_t>(),
        numel,
        max_num_tokens_padded,
        static_cast<int32_t>(num_experts),
        static_cast<int32_t>(block_size));
}
"""

_CPP_SRC = """
void ml5_fast_moe_align_block_size_512(
    torch::Tensor topk_ids,
    int64_t num_experts,
    int64_t block_size,
    torch::Tensor sorted_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad);
"""

_EXT: Any = None
_EXT_FAILED = False


@functools.cache
def _load_extension() -> Any | None:
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        arch_suffix = "a" if major >= 9 else ""
        cache_root = os.environ.get("VLLM_CACHE_ROOT", "/tmp")
        build_dir = Path(cache_root) / f"ml5_fast_moe_align_v1_sm{major}{minor}"
        build_dir.mkdir(parents=True, exist_ok=True)
        lock_path = build_dir / ".build.lock"
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                logger.info(
                    "Loading ML5 fast moe_align_block_size extension (cache=%s)",
                    build_dir,
                )
                _EXT = load_inline(
                    name=f"ml5_fast_moe_align_v1_sm{major}{minor}",
                    cpp_sources=[_CPP_SRC],
                    cuda_sources=[_CUDA_SRC],
                    functions=["ml5_fast_moe_align_block_size_512"],
                    build_directory=str(build_dir),
                    extra_cuda_cflags=[
                        "-O3",
                        f"-arch=sm_{major}{minor}{arch_suffix}",
                    ],
                    verbose=False,
                )
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
        return _EXT
    except Exception as exc:
        _EXT_FAILED = True
        logger.warning(
            "Failed to build ML5 fast moe_align_block_size extension; "
            "falling back to stock moe_align_block_size: %s",
            exc,
        )
        return None


def warmup_ml5_fast_moe_align() -> bool:
    """Compile/load the CUDA extension eagerly before CUDA graph capture."""
    if not torch.cuda.is_available():
        return False
    return _load_extension() is not None


def _ml5_fast_moe_align_impl(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    ext = _load_extension()
    assert ext is not None, "ML5 fast moe_align_block_size extension unavailable"
    ext.ml5_fast_moe_align_block_size_512(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
    )


def _ml5_fast_moe_align_fake(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    del topk_ids, num_experts, block_size, sorted_ids, expert_ids, num_tokens_post_pad


direct_register_custom_op(
    op_name="ml5_fast_moe_align_block_size_512",
    op_func=_ml5_fast_moe_align_impl,
    mutates_args=["sorted_ids", "expert_ids", "num_tokens_post_pad"],
    fake_impl=_ml5_fast_moe_align_fake,
)


def ml5_fast_moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast single-CTA drop-in for moe_align_block_size on small decode batches."""
    numel = topk_ids.numel()
    max_num_tokens_padded = numel + num_experts * (block_size - 1)
    if numel < num_experts:
        max_num_tokens_padded = min(numel * block_size, max_num_tokens_padded)
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)
    torch.ops.vllm.ml5_fast_moe_align_block_size_512(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
    )
    return sorted_ids, expert_ids, num_tokens_post_pad
