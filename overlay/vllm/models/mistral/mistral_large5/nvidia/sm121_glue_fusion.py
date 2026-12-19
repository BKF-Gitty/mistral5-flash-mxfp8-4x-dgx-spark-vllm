# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM121 glue-fusion kernels (Stream F Item 3).

Activated by ``VLLM_MISTRAL5_GLUE_FUSION=1`` (default OFF):
  1. Fused GDP Householder decode (log_decay + beta sigmoid + strided
     Householder recurrence + 1x/token state snapshot + direct BF16 output).
  2. Fast 704-thread LayerNorm for H=5632 BF16 (indexer q_input_norm).
  3. Fused draft local argmax+LSE quad builder and post-AllGather reducer.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream, direct_register_custom_op

logger = init_logger(__name__)

ENV_GLUE_FUSION = "VLLM_MISTRAL5_GLUE_FUSION"
_FALSY = frozenset(("", "0", "false", "no", "off"))

_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def is_sm121_glue_fusion_enabled() -> bool:
    raw = os.environ.get(ENV_GLUE_FUSION, "")
    return (
        raw.strip().lower() not in _FALSY
        and current_platform.is_cuda()
        and torch.cuda.is_available()
    )


def _cache_dir() -> Path:
    if os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        return Path("/cache/vllm/sm121_glue_fusion")
    return Path.home() / ".cache" / "vllm" / "sm121_glue_fusion"


def _cuda_arch_flag() -> str:
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    return f"sm_{major}{minor}{suffix}"


def _load_library() -> ctypes.CDLL:
    cu_path = Path(__file__).with_name("_sm121_glue_fusion.cu")
    if not cu_path.is_file():
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")
    arch = _cuda_arch_flag()
    src_hash = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    key = f"{arch}_{src_hash}"
    cached = _LIB_CACHE.get(key)
    if cached is not None:
        return cached

    out_dir = _cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"sm121_glue_fusion_{key}.so"
    if not so_path.is_file():
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".sm121_glue_{key}_", suffix=".so", dir=str(out_dir)
        )
        os.close(fd)
        try:
            # No --use_fast_math: keep IEEE FP32 sqrtf/expf/log1pf accuracy
            # matching FLA + PyTorch to <1e-5.
            cmd = [
                "nvcc",
                "-O3",
                f"-arch={arch}",
                "--compiler-options",
                "-fPIC",
                "-shared",
                str(cu_path),
                "-o",
                tmp_name,
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp_name, so_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))

    fn_gdp = lib.sm121_launch_gdp_fused_decode
    fn_gdp.restype = ctypes.c_int
    fn_gdp.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_uint64,
    ]

    fn_ln = lib.sm121_launch_layernorm_5632_bf16
    fn_ln.restype = ctypes.c_int
    fn_ln.argtypes = [
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_uint64,
    ]

    fn_q = lib.sm121_launch_draft_local_max_lse_quad
    fn_q.restype = ctypes.c_int
    fn_q.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]

    fn_ag = lib.sm121_launch_draft_post_ag_reduce
    fn_ag.restype = ctypes.c_int
    fn_ag.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]

    _LIB_CACHE[key] = lib
    return lib


def warmup_sm121_glue_fusion() -> bool:
    if not is_sm121_glue_fusion_enabled():
        return False
    _load_library()
    return True


def sm121_gdp_fused_decode(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta_logits_flat: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    num_householder: int,
    *,
    bv: int | None = None,
) -> None:
    """In-place fused GDP Householder decode writing directly into `output`."""
    assert mixed_qkv.is_cuda and mixed_qkv.dtype == torch.bfloat16
    assert decay.dtype == torch.bfloat16 and beta_logits_flat.dtype == torch.bfloat16
    assert ssm_state.dtype == torch.float32
    assert output.dtype == torch.bfloat16
    assert mixed_qkv.stride(-1) == 1
    assert decay.stride(-1) == 1
    assert beta_logits_flat.stride(-1) == 1
    assert output.stride(-1) == 1
    assert ssm_state.shape[2] == 64 and ssm_state.shape[3] == 128
    assert ssm_state.stride(3) == 1 and ssm_state.stride(2) == 128

    if not a_log.is_contiguous():
        a_log = a_log.contiguous()
    if not dt_bias.is_contiguous():
        dt_bias = dt_bias.contiguous()
    if not query_start_loc.is_contiguous():
        query_start_loc = query_start_loc.contiguous()
    if num_accepted_tokens is not None and not num_accepted_tokens.is_contiguous():
        num_accepted_tokens = num_accepted_tokens.contiguous()

    b = state_indices.shape[0]
    if b == 0:
        return
    idx_s0 = state_indices.stride(0)
    idx_s1 = state_indices.stride(1) if state_indices.ndim > 1 else 1
    out_s0 = output.stride(0)
    out_s1 = output.stride(1)

    lib = _load_library()
    rc = lib.sm121_launch_gdp_fused_decode(
        b,
        num_k_heads,
        num_v_heads,
        num_householder,
        2 if bv is None else bv,
        mixed_qkv.data_ptr(),
        mixed_qkv.stride(0),
        decay.data_ptr(),
        decay.stride(0),
        beta_logits_flat.data_ptr(),
        beta_logits_flat.stride(0),
        a_log.data_ptr(),
        dt_bias.data_ptr(),
        1 if decay_lower_bound is not None else 0,
        float(decay_lower_bound) if decay_lower_bound is not None else 0.0,
        ssm_state.data_ptr(),
        ssm_state.stride(0),
        state_indices.data_ptr(),
        idx_s0,
        idx_s1,
        query_start_loc.data_ptr(),
        num_accepted_tokens.data_ptr() if num_accepted_tokens is not None else 0,
        output.data_ptr(),
        out_s0,
        out_s1,
        int(torch.cuda.current_stream().cuda_stream),
    )
    if rc != 0:
        raise RuntimeError(f"sm121_launch_gdp_fused_decode failed with rc={rc}")


def _ml5_fast_layernorm_5632_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    orig_shape = x.shape
    flat = x.reshape(-1, 5632)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    w = weight.contiguous()
    b = bias.contiguous() if bias is not None else None
    out = torch.empty_like(flat)
    lib = _load_library()
    rc = lib.sm121_launch_layernorm_5632_bf16(
        flat.shape[0],
        flat.data_ptr(),
        w.data_ptr(),
        b.data_ptr() if b is not None else 0,
        out.data_ptr(),
        float(eps),
        int(torch.cuda.current_stream().cuda_stream),
    )
    if rc != 0:
        raise RuntimeError(f"sm121_launch_layernorm_5632_bf16 failed with rc={rc}")
    return out.reshape(orig_shape)


def _ml5_fast_layernorm_5632_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    del weight, bias, eps
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="ml5_fast_layernorm_5632",
    op_func=_ml5_fast_layernorm_5632_impl,
    fake_impl=_ml5_fast_layernorm_5632_fake,
)


def sm121_draft_local_max_lse_quad(
    logits: torch.Tensor,
    valid_v: int,
    frspec_ids: torch.Tensor | None,
    vocab_start: int,
    tp_size: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Fused local max + argmax + logsumexp -> [M, 4] quad (or direct tp=1 output)."""
    assert logits.ndim == 2 and logits.stride(-1) == 1
    assert logits.dtype in (torch.float32, torch.bfloat16)
    m = logits.shape[0]
    is_fp32 = 1 if logits.dtype == torch.float32 else 0
    lib = _load_library()
    stream_raw = int(torch.cuda.current_stream().cuda_stream)

    if tp_size == 1:
        top_tokens = torch.empty((m,), dtype=torch.int64, device=logits.device)
        top_probs = torch.empty((m,), dtype=torch.float32, device=logits.device)
        rc = lib.sm121_launch_draft_local_max_lse_quad(
            m,
            valid_v,
            is_fp32,
            logits.data_ptr(),
            logits.stride(0),
            frspec_ids.data_ptr() if frspec_ids is not None else 0,
            vocab_start,
            0,
            top_tokens.data_ptr(),
            top_probs.data_ptr(),
            stream_raw,
        )
        if rc != 0:
            raise RuntimeError(f"sm121_launch_draft_local_max_lse_quad failed rc={rc}")
        return None, top_tokens, top_probs

    out_quad = torch.empty((m, 4), dtype=torch.float32, device=logits.device)
    rc = lib.sm121_launch_draft_local_max_lse_quad(
        m,
        valid_v,
        is_fp32,
        logits.data_ptr(),
        logits.stride(0),
        frspec_ids.data_ptr() if frspec_ids is not None else 0,
        vocab_start,
        out_quad.data_ptr(),
        0,
        0,
        stream_raw,
    )
    if rc != 0:
        raise RuntimeError(f"sm121_launch_draft_local_max_lse_quad failed rc={rc}")
    return out_quad, None, None


def sm121_draft_post_ag_reduce(
    gathered: torch.Tensor, tp_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused deterministic post-AllGather reduction of [M, tp_size, 4] quads."""
    if not gathered.is_contiguous():
        gathered = gathered.contiguous()
    m = gathered.shape[0]
    top_tokens = torch.empty((m,), dtype=torch.int64, device=gathered.device)
    top_probs = torch.empty((m,), dtype=torch.float32, device=gathered.device)
    lib = _load_library()
    rc = lib.sm121_launch_draft_post_ag_reduce(
        m,
        tp_size,
        gathered.data_ptr(),
        top_tokens.data_ptr(),
        top_probs.data_ptr(),
        int(torch.cuda.current_stream().cuda_stream),
    )
    if rc != 0:
        raise RuntimeError(f"sm121_launch_draft_post_ag_reduce failed rc={rc}")
    return top_tokens, top_probs
