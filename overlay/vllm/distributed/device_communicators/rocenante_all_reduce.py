# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RoCEnante (``b12x.comm.roce``) one-shot RDMA all-reduce / all-gather backend.

Targets multi-node tensor-parallel decode collectives on DGX Spark (GB10)
clusters over ConnectX-7 RoCEv2.  Opt-in via ``VLLM_ROCENANTE_ALLREDUCE=1``
(default off).

Contract:
- Constructed collectively over ``cpu_group`` (Gloo) so no extra NCCL
  communicator is allocated (~3.4 GiB unified memory saved per rank).
- Capability, size thresholds, and startup policy are voted collectively over
  ``cpu_group`` before creating any RDMA resources, so every rank agrees on
  enablement and exact size thresholds.
- Per-call dispatch depends strictly on rank-invariant tensor metadata (dtype,
  shape, contiguity, byte size), never on pointers or local state.
- Launchers and alignment/gather scratch are prepared ahead of CUDA graph
  capture; ``capture()`` synchronizes the device around capture stream switches
  so eager warmups and graph captures cannot race on the single-channel epoch.
- Runtime timeouts or proxy errors are fail-stop via ``check_health()``.
"""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

REQUIRED_B12X_ROCE_API_VERSION = 1
PACK_BYTES = 16
PREPARED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

ENV_ENABLE = "VLLM_ROCENANTE_ALLREDUCE"
ENV_MAX_SIZE = "VLLM_ROCENANTE_MAX_SIZE"
ENV_ALLGATHER = "VLLM_ROCENANTE_ALLGATHER"
ENV_GATHER_MAX_SIZE = "VLLM_ROCENANTE_GATHER_MAX_SIZE"
ENV_REQUIRE = "VLLM_ROCENANTE_REQUIRE"
ENV_SELFTEST = "VLLM_ROCENANTE_SELFTEST"

# Default thresholds (updated after 4x Spark microbenchmark if needed):
# - All-reduce: 512 KiB covers decode/verify M=1..40 at H=5632 BF16 (up to 450 KiB)
#   and all latent MoE ARs, while keeping large prefill chunks on NCCL.
# - All-gather: 2 MiB covers FP32 vocab logits shards for M=1..8 (256 KiB..2 MiB/rank).
DEFAULT_MAX_SIZE = "2MiB"
DEFAULT_GATHER_MAX_SIZE = "2MiB"
# On GB10 unified LPDDR5x, system-scope flag polls are ~150 ns each, so the
# b12x default of 20M polls is only ~3 s (tight during startup JIT skew).
# 200M polls gives ~30 s headroom while still failing fast on a dead peer.
DEFAULT_SPIN_LIMIT = 200_000_000

_FALSY = frozenset(("", "0", "false", "no", "off"))


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in _FALSY


def is_rocenante_enabled() -> bool:
    """Return True when ``VLLM_ROCENANTE_ALLREDUCE`` opts into RoCEnante."""
    return _env_flag(ENV_ENABLE, default=False)


def _parse_byte_size(value: str) -> int:
    """Parse byte sizes like ``2MiB``, ``512KB``, ``1048576`` (binary units)."""
    match = re.fullmatch(r"\s*([+-]?\d+)\s*([kmgt]?i?b?)?\s*", str(value).lower())
    if match is None:
        raise ValueError(f"invalid byte size: {value!r}")
    amount = int(match.group(1))
    suffix = match.group(2) or ""
    multipliers = {
        "": 1,
        "b": 1,
        "k": 1 << 10,
        "kb": 1 << 10,
        "kib": 1 << 10,
        "m": 1 << 20,
        "mb": 1 << 20,
        "mib": 1 << 20,
        "g": 1 << 30,
        "gb": 1 << 30,
        "gib": 1 << 30,
        "t": 1 << 40,
        "tb": 1 << 40,
        "tib": 1 << 40,
    }
    try:
        return amount * multipliers[suffix]
    except KeyError as exc:
        raise ValueError(f"invalid byte-size suffix: {suffix!r}") from exc


def read_limits() -> tuple[int, int]:
    """Return ``(max_allreduce_bytes, max_allgather_shard_bytes)``."""
    max_size = _parse_byte_size(os.getenv(ENV_MAX_SIZE, DEFAULT_MAX_SIZE))
    if max_size < PACK_BYTES or max_size % PACK_BYTES != 0:
        raise ValueError(
            f"{ENV_MAX_SIZE}={max_size} must be a positive multiple of {PACK_BYTES} bytes"
        )
    if not _env_flag(ENV_ALLGATHER, default=True):
        max_gather = 0
    else:
        max_gather = _parse_byte_size(
            os.getenv(ENV_GATHER_MAX_SIZE, DEFAULT_GATHER_MAX_SIZE)
        )
    if max_gather < 0 or max_gather % PACK_BYTES != 0:
        raise ValueError(
            f"{ENV_GATHER_MAX_SIZE}={max_gather} must be 0 or a multiple of {PACK_BYTES} bytes"
        )
    return max_size, max_gather


def _startup_policy() -> dict[str, bool]:
    return {
        "require": _env_flag(ENV_REQUIRE, default=False),
        "selftest": _env_flag(ENV_SELFTEST, default=True),
    }


def _import_roce():
    from b12x.comm import roce

    return roce


def _uses_plan_api(roce: Any) -> bool:
    return callable(getattr(roce, "plan", None)) and callable(
        getattr(roce, "query_from_runtime", None)
    )


class _LegacyRuntime:
    """Adapter for older b12x.comm.roce without the preparation-plan API."""

    api = "legacy"

    def __init__(self, runtime: Any) -> None:
        self._rt = runtime

    @property
    def raw_runtime(self) -> Any:
        return self._rt

    def prepare(self, dtypes: tuple[torch.dtype, ...]) -> None:
        self._rt.prepare(dtypes)

    def all_reduce(
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return (
            self._rt.all_reduce(inp)
            if out is None
            else self._rt.all_reduce(inp, out=out)
        )

    def all_gather(
        self, inp: torch.Tensor, dim: int, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return (
            self._rt.all_gather(inp, dim=dim)
            if out is None
            else self._rt.all_gather(inp, dim=dim, out=out)
        )

    def close(self) -> None:
        self._rt.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rt, name)


class _PlannedRuntime:
    """Adapter for FlashInfer's prepared-plan ``b12x.comm.roce`` API."""

    api = "plan"

    def __init__(self, roce: Any, runtime: Any, device: torch.device) -> None:
        self._roce = roce
        self._rt = runtime
        self._device = device
        self._plan: Any | None = None
        self._session: Any | None = None
        self._dtypes: tuple[torch.dtype, ...] = ()

    @property
    def raw_runtime(self) -> Any:
        return self._rt

    def prepare(self, dtypes: tuple[torch.dtype, ...]) -> None:
        dtypes = tuple(dtypes)
        if self._plan is not None:
            if not set(dtypes) <= set(self._dtypes):
                raise RuntimeError(
                    f"RoCEnante plan prepared for {self._dtypes}, asked for {dtypes}"
                )
            return
        from b12x.preparation import PreparationSession, PreparedCall

        names = tuple(str(d).replace("torch.", "") for d in dtypes)
        query = self._roce.query_from_runtime(
            self._rt,
            surface="AllReduce.all_reduce",
            call={"dtypes": names},
            topology="roce_rdma",
            peer_hosts=tuple(f"rank-{r}" for r in range(self._rt.world_size)),
        )
        plan = self._roce.plan(query, runtime=self._rt)

        # No collective during preparation so a rank that fails compilation
        # cannot strand peers in an RDMA wait; the caller votes over Gloo first.
        def _noop_prepare(_state: object) -> PreparedCall:
            return PreparedCall(run=lambda: None)

        session = PreparationSession(
            device=self._device, autotune=False, compile_workers=0
        )
        try:
            session.prepare(
                (plan.request(name="vllm_rocenante", prepare_call=_noop_prepare),)
            )
        except BaseException:
            session.close()
            raise
        self._plan = plan
        self._session = session
        self._dtypes = dtypes

    def all_reduce(
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._rt.all_reduce(inp, out=out, plan=self._plan)

    def all_gather(
        self, inp: torch.Tensor, dim: int, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._rt.all_gather(inp, dim=dim, out=out, plan=self._plan)

    def close(self) -> None:
        try:
            if self._session is not None:
                self._session.close()
        finally:
            self._session = None
            self._plan = None
            self._rt.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rt, name)


class RocenanteAllReduce:
    """vLLM lifecycle wrapper for FlashInfer's b12x RoCEnante RDMA runtime."""

    def __init__(
        self,
        group: ProcessGroup,
        device_group: ProcessGroup | None,
        device: int | str | torch.device,
    ) -> None:
        self.disabled = True
        self.group = group
        self.device_group = device_group
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self.max_size = 0
        self.max_gather = 0
        self._runtime: _PlannedRuntime | _LegacyRuntime | None = None
        self._announced_ar = False
        self._announced_ag = False
        self._policy_mismatch = False
        self._require = _env_flag(ENV_REQUIRE, default=False)

        if not current_platform.is_cuda():
            self._give_up("requires the CUDA platform")
            return
        if self.world_size <= 1:
            return
        if device_group is None:
            self._give_up("requires a CUDA device process group")
            return
        if all(in_the_same_node_as(group, source_rank=0)):
            logger.info_once(
                "RoCEnante skipped: TP group is single-node; staying on local backends."
            )
            return

        # Persist compiled _roce_proxy.so under /cache if available and unset.
        if not os.getenv("B12X_ROCE_CACHE_DIR") and os.path.isdir("/cache") and os.access("/cache", os.W_OK):
            os.environ["B12X_ROCE_CACHE_DIR"] = "/cache/b12x/roce"
        if not os.getenv("B12X_ROCE_SPIN_LIMIT"):
            os.environ["B12X_ROCE_SPIN_LIMIT"] = str(DEFAULT_SPIN_LIMIT)

        reason, limits = self._local_capability()
        policy = _startup_policy()
        verdict = self._exchange_vote(reason, limits, policy)
        if verdict is not None:
            self._give_up(
                f"disabled on every rank: {verdict}", fatal=self._policy_mismatch
            )
            return

        assert limits is not None
        max_size, max_gather = limits
        roce = _import_roce()
        error: str | None = None
        try:
            # Exchange QP metadata over the Gloo cpu_group to avoid creating
            # another NCCL communicator.
            rt = roce.AllReduce.from_exchange_group(
                exchange_group=group,
                device=self.device,
                max_size=max_size,
                max_gather_bytes=max(max_gather, PACK_BYTES),
            )
            wrapped: _PlannedRuntime | _LegacyRuntime = (
                _PlannedRuntime(roce, rt, self.device)
                if _uses_plan_api(roce)
                else _LegacyRuntime(rt)
            )
            self._runtime = wrapped
            wrapped.prepare(PREPARED_DTYPES)
        except Exception as exc:  # noqa: BLE001 - reported collectively below
            error = f"rank {self.rank}: {exc}"

        errors = [e for e in self._gather_objects(error) if e]
        if errors:
            if self._runtime is not None:
                self._runtime.close()
                self._runtime = None
            self._give_up("initialization failed: " + "; ".join(errors))
            return

        self.max_size = max_size
        self.max_gather = max_gather

        if policy["selftest"]:
            st_error: str | None = None
            try:
                self._self_test()
            except Exception as exc:  # noqa: BLE001 - reported collectively below
                st_error = f"rank {self.rank}: self-test: {exc}"
            st_errors = [e for e in self._gather_objects(st_error) if e]
            if st_errors:
                if self._runtime is not None:
                    self._runtime.close()
                    self._runtime = None
                self._give_up("self-test failed: " + "; ".join(st_errors))
                return

        self.disabled = False
        stats = self.stats()
        logger.info(
            "ROCENANTE_READY rank=%d world=%d api=%s hcas=%s rails=%s "
            "all_reduce_max=%d all_gather_max=%d slot_bytes=%s spin_limit=%s %s",
            self.rank,
            self.world_size,
            getattr(self._runtime, "api", "?"),
            ",".join(getattr(self._runtime, "hca_names", ()) or ()),
            stats.get("rails", "?"),
            self.max_size,
            self.max_gather,
            stats.get("slot_bytes", "?"),
            stats.get("spin_limit", "?"),
            json.dumps(stats, sort_keys=True, default=str),
        )

    @property
    def raw_runtime(self) -> Any | None:
        """Return the underlying ``RoceOneshotAllReduce`` (for Phase 2 fused ops)."""
        if self.disabled or self._runtime is None:
            return None
        return self._runtime.raw_runtime

    def _give_up(self, why: str, fatal: bool = False) -> None:
        self.disabled = True
        if fatal or self._require:
            raise RuntimeError(
                f"{ENV_ENABLE}=1 but RoCEnante is {why} "
                f"(set {ENV_REQUIRE}=0 to fall back to NCCL)"
            )
        logger.warning("RoCEnante %s; collectives stay on PyNCCL.", why)

    def _local_capability(self) -> tuple[str | None, tuple[int, int] | None]:
        try:
            roce = _import_roce()
        except Exception as exc:  # noqa: BLE001
            return f"b12x.comm.roce is not importable: {exc}", None
        api = getattr(roce, "API_VERSION", None)
        if api != REQUIRED_B12X_ROCE_API_VERSION:
            return (
                f"b12x.comm.roce API version {api} != {REQUIRED_B12X_ROCE_API_VERSION}"
            ), None
        try:
            supported = roce.is_supported(self.device)
        except Exception as exc:  # noqa: BLE001
            return f"b12x.comm.roce.is_supported raised: {exc}", None
        if not supported:
            return "requires an integrated GPU with an active RDMA device", None
        try:
            limits = read_limits()
        except Exception as exc:  # noqa: BLE001
            return f"invalid size limit: {exc}", None
        return None, limits

    def _gather_objects(self, obj: Any) -> list[Any]:
        out: list[Any] = [None] * self.world_size
        dist.all_gather_object(out, obj, group=self.group)
        return out

    def _exchange_vote(
        self,
        reason: str | None,
        limits: tuple[int, int] | None,
        policy: dict[str, bool],
    ) -> str | None:
        votes = self._gather_objects((reason, limits, policy))
        ref_policy = votes[0][2]
        diff_policy = [
            f"rank {i}: {p}" for i, (_, _, p) in enumerate(votes) if p != ref_policy
        ]
        self._policy_mismatch = bool(diff_policy)
        problems: list[str] = []
        if diff_policy:
            problems.append(
                f"startup policy differs across ranks (rank 0: {ref_policy}; "
                + "; ".join(diff_policy)
                + ")"
            )
        problems.extend(f"rank {i}: {r}" for i, (r, _, _) in enumerate(votes) if r)
        if problems:
            return "; ".join(problems)
        ref_limits = votes[0][1]
        diff_limits = [
            f"rank {i}: {lim}"
            for i, (_, lim, _) in enumerate(votes)
            if lim != ref_limits
        ]
        if diff_limits:
            return (
                f"size limits differ across ranks (rank 0: {ref_limits}; "
                + "; ".join(diff_limits)
                + ")"
            )
        return None

    def _self_test(self) -> None:
        assert self._runtime is not None
        expected_sum = self.world_size * (self.world_size + 1) // 2
        problems: list[str] = []
        for dtype in PREPARED_DTYPES:
            x = torch.full(
                (64,), float(self.rank + 1), dtype=dtype, device=self.device
            )
            if not self._runtime.should_allreduce(x):
                raise RuntimeError(f"probe tensor ({dtype}) not eligible for RoCE AR")
            y = self._runtime.all_reduce(x)
            if not bool((y == expected_sum).all()):
                problems.append(
                    f"{dtype} AR got {y[:4].tolist()}, expected {expected_sum}"
                )
        if self.max_gather > 0:
            g0 = torch.full(
                (2, 8), float(self.rank), dtype=torch.bfloat16, device=self.device
            )
            out0 = self._runtime.all_gather(g0, 0)
            want0 = torch.arange(self.world_size, device=self.device).repeat_interleave(
                2
            )
            if not bool((out0[:, 0].float() == want0.float()).all()):
                problems.append(f"dim=0 AG got {out0[:, 0].tolist()}")
            out1 = self._runtime.all_gather(g0, -1)
            want1 = torch.arange(self.world_size, device=self.device).repeat_interleave(
                8
            )
            if not bool((out1[0].float() == want1.float()).all()):
                problems.append(f"dim=-1 AG got {out1[0, ::8].tolist()}")
        torch.cuda.synchronize(self.device)
        self._runtime.check_health()
        if problems:
            raise RuntimeError("; ".join(problems))

    def check_health(self) -> None:
        """Fail-stop check (~50 ns host read, no GPU sync)."""
        if self.disabled or self._runtime is None:
            return
        self._runtime.check_health()

    def stats(self) -> dict[str, Any]:
        if self._runtime is None:
            return {}
        return self._runtime.stats()

    def should_all_reduce(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and self._runtime is not None
            and self._runtime.should_allreduce(inp)
        )

    def all_reduce(
        self, inp: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert self._runtime is not None
        if not self._announced_ar:
            self._announced_ar = True
            logger.info(
                "ROCENANTE_ROUTE all_reduce rank=%d first=%d bytes (%s, shape=%s); "
                "PyNCCL above %d bytes",
                self.rank,
                inp.numel() * inp.element_size(),
                str(inp.dtype).replace("torch.", ""),
                tuple(inp.shape),
                self.max_size,
            )
        return self._runtime.all_reduce(inp, out=out)

    def should_all_gather(self, inp: torch.Tensor, dim: int = -1) -> bool:
        return (
            not self.disabled
            and self._runtime is not None
            and self.max_gather > 0
            and self._runtime.should_all_gather(inp, dim)
        )

    def all_gather(
        self, inp: torch.Tensor, dim: int = -1, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert self._runtime is not None
        if not self._announced_ag:
            self._announced_ag = True
            logger.info(
                "ROCENANTE_ROUTE all_gather rank=%d first shard=%s (%s) dim=%d; "
                "PyNCCL above %d bytes",
                self.rank,
                tuple(inp.shape),
                str(inp.dtype).replace("torch.", ""),
                dim,
                self.max_gather,
            )
        return self._runtime.all_gather(inp, dim=dim, out=out)

    @contextmanager
    def capture(self, stream: torch.cuda.Stream | None = None):
        """Guard CUDA graph capture (FULL, PIECEWISE, and speculator graphs).

        Synchronizes the device on entry and exit so eager warmups on the
        capture stream cannot race with ``main_stream`` when the runtime clears
        its cross-stream ordering event.
        """
        if self.disabled or self._runtime is None:
            yield
            return
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize(self.device)
        with self._runtime.capture(stream=stream):
            try:
                yield
            finally:
                if not torch.cuda.is_current_stream_capturing():
                    torch.cuda.synchronize(self.device)

    def destroy(self) -> None:
        rt, self._runtime = self._runtime, None
        self.disabled = True
        if rt is not None:
            rt.close()
