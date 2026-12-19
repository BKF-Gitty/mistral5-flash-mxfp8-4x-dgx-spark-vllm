# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RoCEnante fused TP all-reduce + ML5 3-stream wide-residual write/read + RMSNorm.

Shares the active ``b12x.comm.roce.RoceOneshotAllReduce`` pinned region, RDMA
proxy thread, device epoch, power-of-two stage/tail counters, and timeout
poisoning protocol so fused layer boundaries interleave seamlessly with
standalone RoCEnante all-reduces and all-gathers inside the same CUDA graph.

Opt-in via ``VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL=1`` (default off; requires
``VLLM_ROCENANTE_ALLREDUCE=1``).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch

from vllm.distributed import get_tp_group
from vllm.distributed.device_communicators.rocenante_all_reduce import (
    is_rocenante_enabled,
)
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.platforms import current_platform

logger = logging.getLogger(__name__)

ENV_FUSED_WIDE = "VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL"
ENV_FUSED_WIDE_MAX_TOKENS = "VLLM_ROCENANTE_FUSED_WIDE_MAX_TOKENS"
DEFAULT_FUSED_WIDE_MAX_TOKENS = 16

_SUPPORTED_HIDDEN = 5632
_SUPPORTED_STREAMS = 3
_SUPPORTED_WORLD_SIZES = (2, 4)
_SUPPORTED_RAIL_COUNTS = (1, 2)
_PACK_BYTES = 16
_FALSY = frozenset(("", "0", "false", "no", "off"))

# Bitmask: (extra_update<<0)|(sn1<<1)|(q1<<2)|(read2<<3)|(sn2<<4)|(q2<<5)
_SUPPORTED_FLAGS: frozenset[int] = frozenset(
    (eu << 0) | (sn1 << 1) | (q1 << 2) | (r2 << 3) | (sn2 << 4) | (q2 << 5)
    for eu, sn1, q1, r2, sn2, q2 in (
        # BF16 variants
        (0, 1, 0, 0, 0, 0),
        (1, 1, 0, 0, 0, 0),
        (0, 1, 0, 1, 1, 0),
        (1, 1, 0, 1, 1, 0),
        # MXFP8 variants
        (0, 0, 1, 0, 0, 0),
        (0, 1, 1, 0, 0, 0),
        (1, 0, 1, 0, 0, 0),
        (1, 1, 1, 0, 0, 0),
        (0, 0, 1, 1, 1, 0),
        (0, 1, 1, 1, 1, 0),
        (0, 0, 1, 1, 1, 1),
        (0, 1, 1, 1, 1, 1),
        (1, 0, 1, 1, 1, 0),
        (1, 1, 1, 1, 1, 0),
        (1, 0, 1, 1, 1, 1),
        (1, 1, 1, 1, 1, 1),
    )
)

_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def is_rocenante_fused_wide_residual_flag_enabled() -> bool:
    raw = os.getenv(ENV_FUSED_WIDE)
    if raw is None:
        return False
    return raw.strip().lower() not in _FALSY


def is_rocenante_fused_wide_residual_enabled(
    hidden_size: int,
    *,
    tp_size: int | None = None,
    dcp_size: int = 1,
) -> bool:
    """Return True when RoCEnante fused wide-residual is opted in and eligible."""
    if not is_rocenante_fused_wide_residual_flag_enabled():
        return False
    if not is_rocenante_enabled():
        return False
    if dcp_size != 1:
        return False
    if tp_size is not None and tp_size not in _SUPPORTED_WORLD_SIZES:
        return False
    if hidden_size != _SUPPORTED_HIDDEN:
        return False
    if not current_platform.is_cuda() or not torch.cuda.is_available():
        return False
    if not model_parallel_is_initialized():
        return False
    tp_group = get_tp_group()
    if tp_group.world_size not in _SUPPORTED_WORLD_SIZES:
        return False
    dev_comm = getattr(tp_group, "device_communicator", None)
    roce_comm = getattr(dev_comm, "roce_ar_comm", None)
    if roce_comm is None or roce_comm.disabled:
        return False
    raw = roce_comm.raw_runtime
    if raw is None or raw.rail_count not in _SUPPORTED_RAIL_COUNTS:
        return False
    return True


def _cache_dir() -> Path:
    env_dir = os.getenv("B12X_ROCE_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    if os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        return Path("/cache/b12x/roce")
    return Path.home() / ".cache" / "b12x" / "roce"


def _cuda_arch_flag() -> str:
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    return f"sm_{major}{minor}{suffix}"


def _load_fused_library() -> ctypes.CDLL:
    cu_path = Path(__file__).with_name("_roce_wide_residual.cu")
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
    so_path = out_dir / f"roce_wide_residual_{key}.so"
    if not so_path.is_file():
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".roce_wr_{key}_", suffix=".so", dir=str(out_dir)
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
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    lib = ctypes.CDLL(str(so_path))
    fn = lib.roce_launch_fused_wide_residual
    fn.restype = ctypes.c_int
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    _LIB_CACHE[key] = lib
    return lib


def pick_grid_x(num_tokens: int, max_blocks: int) -> int:
    """Return a power-of-two CTA count <= ``max_blocks`` (1 CTA/token up to cap)."""
    if num_tokens <= 1:
        return 1
    return min(1 << (num_tokens - 1).bit_length(), int(max_blocks))


class RoceWideResidual:
    """Fused RoCEnante all-reduce + ML5 3-stream wide-residual launcher."""

    def __init__(self, roce_comm: Any, hidden_size: int, num_streams: int) -> None:
        if hidden_size != _SUPPORTED_HIDDEN or num_streams != _SUPPORTED_STREAMS:
            raise ValueError(
                f"RoceWideResidual supports hidden={_SUPPORTED_HIDDEN}, "
                f"streams={_SUPPORTED_STREAMS}; got hidden={hidden_size}, "
                f"streams={num_streams}"
            )
        rt = roce_comm.raw_runtime
        if rt is None:
            raise RuntimeError("RoCEnante runtime is not initialized")
        if rt.world_size not in _SUPPORTED_WORLD_SIZES:
            raise ValueError(f"Unsupported world_size={rt.world_size}")
        if rt.rail_count not in _SUPPORTED_RAIL_COUNTS:
            raise ValueError(f"Unsupported rail_count={rt.rail_count}")

        self._roce_comm = roce_comm
        self._rt = rt
        self.tp = rt.world_size
        self.hidden_size = hidden_size
        self.num_streams = num_streams

        max_by_slot = rt.max_size // (hidden_size * 2)
        env_cap = int(
            os.getenv(ENV_FUSED_WIDE_MAX_TOKENS, str(DEFAULT_FUSED_WIDE_MAX_TOKENS))
        )
        if env_cap <= 0:
            raise ValueError(f"{ENV_FUSED_WIDE_MAX_TOKENS} must be > 0, got {env_cap}")
        self.capacity = min(env_cap, max_by_slot)
        if self.capacity <= 0:
            raise ValueError(
                f"RoCEnante max_size={rt.max_size} too small for hidden={hidden_size}"
            )
        self._lib = _load_fused_library()
        self._announced = False

    @staticmethod
    def encode_flags(
        *,
        has_extra_update: bool,
        store_normed1: bool,
        quantize1: bool,
        read2: bool,
        store_normed2: bool,
        quantize2: bool,
    ) -> int:
        return (
            (int(has_extra_update) << 0)
            | (int(store_normed1) << 1)
            | (int(quantize1) << 2)
            | (int(read2) << 3)
            | (int(read2 and store_normed2) << 4)
            | (int(read2 and quantize2) << 5)
        )

    @classmethod
    def supports_flags(cls, flags: int) -> bool:
        return flags in _SUPPORTED_FLAGS

    def run_into(
        self,
        *,
        partial: torch.Tensor,
        streams: torch.Tensor,
        extra_update: torch.Tensor | None,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
        max_forget: float,
        read_logit1: torch.Tensor,
        gamma1: torch.Tensor,
        eps1: float,
        read_logit2: torch.Tensor | None,
        gamma2: torch.Tensor | None,
        eps2: float,
        flags: int,
        outputs: tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
    ) -> None:
        rt = self._rt
        if self._roce_comm.disabled or rt._closed or rt._proxy is None:
            raise RuntimeError("RoCEnante runtime is closed")
        num_tokens = streams.shape[0]
        if num_tokens <= 0 or num_tokens > self.capacity:
            raise ValueError(
                f"num_tokens={num_tokens} outside [1, {self.capacity}]"
            )
        if streams.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"Unsupported streams.dtype={streams.dtype}")
        streams_is_bf16 = int(streams.dtype == torch.bfloat16)
        new_streams, out1, q1, scale1, out2, q2, scale2 = outputs
        read2 = read_logit2 is not None
        grid_x = pick_grid_x(num_tokens, rt._blocks)
        stage_c, tail_c = rt._counter_addresses(grid_x)

        with rt._lock:
            rt.check_health()
            with torch.cuda.device(rt.device):
                capturing = torch.cuda.is_current_stream_capturing()
                src = partial
                if src.data_ptr() % _PACK_BYTES != 0:
                    src = rt._aligned_scratch(0, partial)
                    src.copy_(partial)
                ext = extra_update
                if ext is not None and ext.data_ptr() % _PACK_BYTES != 0:
                    ext = rt._aligned_scratch(1, extra_update)
                    ext.copy_(extra_update)
                if not self._announced:
                    self._announced = True
                    logger.info(
                        "ROCENANTE_FUSED_WIDE_RESIDUAL_ROUTE rank=%d first_M=%d "
                        "streams=%s flags=0x%x grid_x=%d max_tokens=%d",
                        rt.rank,
                        num_tokens,
                        str(streams.dtype).replace("torch.", ""),
                        flags,
                        grid_x,
                        self.capacity,
                    )
                rt._order_stream(capturing)
                stream_ptr = torch.cuda.current_stream(rt.device).cuda_stream
                rc = self._lib.roce_launch_fused_wide_residual(
                    rt.world_size,
                    rt.rail_count,
                    streams_is_bf16,
                    flags,
                    grid_x,
                    ctypes.c_void_p(stream_ptr),
                    src.data_ptr(),
                    num_tokens,
                    rt.rank,
                    rt._recv_base,
                    rt._flag_base,
                    rt._send_base,
                    rt._ctrl_base,
                    rt._slot_bytes,
                    rt._layout.flag_stride,
                    rt._epoch_address,
                    stage_c,
                    tail_c,
                    rt._poison_address,
                    rt.spin_limit,
                    streams.data_ptr(),
                    0 if ext is None else ext.data_ptr(),
                    write_logit.data_ptr(),
                    retention_logit.data_ptr(),
                    float(max_forget),
                    read_logit1.data_ptr(),
                    gamma1.data_ptr(),
                    float(eps1),
                    0 if not read2 else read_logit2.data_ptr(),
                    0 if (not read2 or gamma2 is None) else gamma2.data_ptr(),
                    float(eps2 if read2 else 0.0),
                    new_streams.data_ptr(),
                    0 if out1 is None else out1.data_ptr(),
                    0 if q1 is None else q1.data_ptr(),
                    0 if scale1 is None else scale1.data_ptr(),
                    0 if out2 is None else out2.data_ptr(),
                    0 if q2 is None else q2.data_ptr(),
                    0 if scale2 is None else scale2.data_ptr(),
                )
                if rc != 0:
                    raise RuntimeError(
                        f"roce_launch_fused_wide_residual failed with rc={rc} "
                        f"(world={rt.world_size}, rails={rt.rail_count}, flags=0x{flags:x})"
                    )
                rt._mark_stream(capturing)
        if not capturing:
            rt.check_health()
