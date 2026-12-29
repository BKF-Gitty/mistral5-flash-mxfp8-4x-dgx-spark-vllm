# SPDX-License-Identifier: Apache-2.0
"""Opt-in exact SM121 (GB10) small-M (M <= 8) BF16 GEMV custom op.

Enabled via ``VLLM_MISTRAL5_SM121_BF16_DECODE=1`` (default OFF).
Preserves original BF16 weights and BF16 activations with exact IEEE FP32
accumulation (compiled without ``--use_fast_math``) and zero extra workspace
memory, achieving 245-266 GB/s (90-97% of GB10's 273 GB/s LPDDR5x ceiling)
across all Mistral 5 Flash non-expert linears and the FP32-output target
``lm_head`` at ``M <= 8``.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

ENV_SM121_BF16_DECODE = "VLLM_MISTRAL5_SM121_BF16_DECODE"
_FALSY = frozenset(("", "0", "false", "no", "off"))

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_AVAILABLE: bool | None = None


def is_sm121_bf16_decode_enabled() -> bool:
    raw = os.getenv(ENV_SM121_BF16_DECODE)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def _cache_dir() -> Path:
    env_dir = os.getenv("VLLM_MISTRAL5_BF16_GEMV_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    if os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        return Path("/cache/vllm/sm121_bf16_gemv")
    return Path.home() / ".cache" / "vllm" / "sm121_bf16_gemv"


def _cuda_arch_flag() -> str:
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    return f"sm_{major}{minor}{suffix}"


def _load_library() -> ctypes.CDLL:
    cu_path = Path(__file__).with_name("_sm121_bf16_gemv.cu")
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
    so_path = out_dir / f"sm121_bf16_gemv_{key}.so"
    if not so_path.is_file():
        t0 = time.perf_counter()
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".sm121_bf16_gemv_{key}_", suffix=".so", dir=str(out_dir)
        )
        os.close(fd)
        try:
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
            logger.info(
                "SM121 exact BF16 GEMV extension compiled in %.2fs (%s)",
                time.perf_counter() - t0,
                so_path.name,
            )
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    lib.sm121_launch_bf16_gemv.restype = ctypes.c_int
    lib.sm121_launch_bf16_gemv.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    _LIB_CACHE[key] = lib
    return lib


def warmup_sm121_bf16_gemv() -> bool:
    """Eagerly compile/load the exact SM121 BF16 GEMV library before capture."""
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    if not torch.cuda.is_available():
        _AVAILABLE = False
        return False
    try:
        _load_library()
        _AVAILABLE = True
        logger.info("SM121 exact BF16 decode GEMV enabled (M<=8, FP32 acc)")
    except Exception as exc:  # noqa: BLE001
        logger.warning("SM121 exact BF16 GEMV unavailable: %s", exc)
        _AVAILABLE = False
    return _AVAILABLE


def _ml5_sm121_bf16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_fp32: bool,
) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    if m == 0 or n == 0:
        return out
    lib = _load_library()
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    rc = lib.sm121_launch_bf16_gemv(
        m,
        n,
        k,
        1 if out_fp32 else 0,
        x.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(
            f"sm121_launch_bf16_gemv failed with rc={rc} "
            f"(M={m}, N={n}, K={k}, out_fp32={out_fp32})"
        )
    return out


def _ml5_sm121_bf16_gemv_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_fp32: bool,
) -> torch.Tensor:
    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    return torch.empty((x.shape[0], weight.shape[0]), dtype=out_dtype, device=x.device)


direct_register_custom_op(
    op_name="ml5_sm121_bf16_gemv",
    op_func=_ml5_sm121_bf16_gemv,
    fake_impl=_ml5_sm121_bf16_gemv_fake,
)
