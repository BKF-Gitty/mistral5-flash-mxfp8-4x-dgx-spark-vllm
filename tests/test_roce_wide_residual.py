#!/usr/bin/env python3
"""Single-GB10 verification of RoCEnante config + compiled fused wide-residual
CUDA kernel (BF16 and MXFP8 variants, simulated peer buffers) on release/8bit.
"""
from __future__ import annotations

import ctypes
import os

import torch

from vllm.distributed.device_communicators.rocenante_all_reduce import (
    _parse_byte_size,
    is_rocenante_enabled,
    read_limits,
)
from vllm.models.mistral.mistral_large5.nvidia._roce_wide_residual_ops import (
    RoceWideResidual,
    _load_fused_library,
    is_rocenante_fused_wide_residual_flag_enabled,
    pick_grid_x,
)

HIDDEN = 5632
STREAMS = 3


def _ref_wide_residual(
    partials: list[torch.Tensor],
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
):
    acc = torch.zeros_like(partials[0], dtype=torch.float32)
    for p in partials:
        acc = acc + p.float()
    acc = acc.bfloat16().float()
    if extra_update is not None:
        acc = acc + extra_update.float()

    w_s = torch.sigmoid(write_logit) * 2.0
    ret_s = 1.0 - max_forget * torch.sigmoid(-retention_logit)
    r1_s = torch.sigmoid(read_logit1)
    r2_s = torch.sigmoid(read_logit2) if read_logit2 is not None else None
    is_bf16 = streams.dtype == torch.bfloat16
    if is_bf16:
        r1_s = r1_s.bfloat16().float()
        if r2_s is not None:
            r2_s = r2_s.bfloat16().float()

    new_s_list = []
    mix1 = torch.zeros_like(acc)
    mix2 = torch.zeros_like(acc) if read_logit2 is not None else None
    for s in range(STREAMS):
        xn = acc * w_s[s] + streams[:, s].float() * ret_s[s]
        if is_bf16:
            xn = xn.bfloat16().float()
        new_s_list.append(xn.to(streams.dtype))
        mix1 = mix1 + r1_s[s] * xn
        if mix2 is not None and r2_s is not None:
            mix2 = mix2 + r2_s[s] * xn
    new_streams = torch.stack(new_s_list, dim=1)

    mix1 = mix1.bfloat16().float()
    inv1 = torch.rsqrt((mix1 * mix1).mean(dim=-1, keepdim=True) + eps1)
    out1 = (mix1 * inv1 * gamma1.float()).bfloat16()

    out2 = None
    if mix2 is not None and gamma2 is not None:
        mix2 = mix2.bfloat16().float()
        inv2 = torch.rsqrt((mix2 * mix2).mean(dim=-1, keepdim=True) + eps2)
        out2 = (mix2 * inv2 * gamma2.float()).bfloat16()
    return new_streams, out1, out2


def _swizzled_scale_offset(row: int, group: int) -> int:
    return (
        (group & 3)
        + (group >> 2) * 512
        + (row & 31) * 16
        + ((row & 127) >> 5) * 4
        + (row >> 7) * 128 * (HIDDEN // 32)
    )


def main() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)

    # 1. Default-OFF & limit parsing
    for k in ("VLLM_ROCENANTE_ALLREDUCE", "VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL"):
        os.environ.pop(k, None)
    assert not is_rocenante_enabled()
    assert not is_rocenante_fused_wide_residual_flag_enabled()
    assert _parse_byte_size("2MiB") == 2 * 1024 * 1024
    assert read_limits() == (2 * 1024 * 1024, 2 * 1024 * 1024)
    assert pick_grid_x(1, 8) == 1 and pick_grid_x(5, 8) == 8
    print("PASS 1: Default-OFF and limit parsing")

    # 2. Compile & load fused CUDA library
    lib = _load_fused_library()
    print("PASS 2: Compiled/loaded _roce_wide_residual.cu")

    # 3. Verify BF16 + MXFP8 flags supported on release/8bit
    bf16_flags = [
        (0, 1, 0, 0, 0, 0),
        (1, 1, 0, 0, 0, 0),
        (0, 1, 0, 1, 1, 0),
        (1, 1, 0, 1, 1, 0),
    ]
    mxfp8_flags = [
        (0, 0, 1, 0, 0, 0),
        (1, 1, 1, 1, 1, 1),
    ]
    for eu, sn1, q1, r2, sn2, q2 in bf16_flags + mxfp8_flags:
        fl = RoceWideResidual.encode_flags(
            has_extra_update=bool(eu),
            store_normed1=bool(sn1),
            quantize1=bool(q1),
            read2=bool(r2),
            store_normed2=bool(sn2),
            quantize2=bool(q2),
        )
        assert RoceWideResidual.supports_flags(fl), f"Expected flags 0x{fl:x} supported"
    print("PASS 3: Supported BF16 + MXFP8 flag bitmasks verified")

    # 4. Execute compiled CUDA kernel with simulated peer RDMA buffers on 1 GB10
    slot_bytes = 16 * HIDDEN * 2
    flag_stride = 64  # uint32 stride in elements? No, byte stride!
    flag_stride_bytes = 64

    write_logit = torch.tensor([0.2, -0.3, 0.5], dtype=torch.float32, device=device)
    retention_logit = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
    read_logit1 = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float32, device=device)
    read_logit2 = torch.tensor([-0.1, 0.4, -0.5], dtype=torch.float32, device=device)
    gamma1 = torch.randn(HIDDEN, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    gamma2 = torch.randn(HIDDEN, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    max_forget = 0.25
    eps1 = eps2 = 1e-6

    cases = [
        (4, 2, torch.bfloat16, 1, (0, 1, 0, 0, 0, 0)),
        (4, 2, torch.bfloat16, 4, (1, 1, 0, 1, 1, 0)),
        (4, 2, torch.float32, 4, (1, 1, 0, 1, 1, 0)),
        (2, 1, torch.bfloat16, 8, (0, 1, 0, 1, 1, 0)),
        (4, 2, torch.bfloat16, 4, (1, 1, 1, 1, 1, 1)),
        (4, 2, torch.bfloat16, 5, (0, 0, 1, 0, 0, 0)),
    ]

    for world, rails, s_dtype, m, (eu, sn1, q1, r2, sn2, q2) in cases:
        flags = RoceWideResidual.encode_flags(
            has_extra_update=bool(eu),
            store_normed1=bool(sn1),
            quantize1=bool(q1),
            read2=bool(r2),
            store_normed2=bool(sn2),
            quantize2=bool(q2),
        )
        grid_x = pick_grid_x(m, 8)
        partials = [
            torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=device) * 0.25
            for _ in range(world)
        ]
        streams = torch.randn(m, STREAMS, HIDDEN, dtype=s_dtype, device=device) * 0.25
        extra = (
            torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=device) * 0.25
            if eu
            else None
        )

        # Allocate simulated RoCE buffers (seq=1 -> slot=1)
        recv_buf = torch.zeros(world * 2 * slot_bytes, dtype=torch.uint8, device=device)
        send_buf = torch.zeros(2 * slot_bytes, dtype=torch.uint8, device=device)
        flag_buf = torch.zeros(
            world * 2 * rails * flag_stride_bytes, dtype=torch.uint8, device=device
        )
        ctrl_buf = torch.zeros(64, dtype=torch.uint8, device=device)
        epoch = torch.zeros(1, dtype=torch.int32, device=device)
        stage_c = torch.zeros(1, dtype=torch.int32, device=device)
        tail_c = torch.zeros(1, dtype=torch.int32, device=device)
        poison = torch.zeros(1, dtype=torch.int32, device=device)

        # Populate peer partials into recv[src, slot=1] and set peer flags = seq (1)
        nbytes = m * HIDDEN * 2
        for src in range(1, world):
            off = (src * 2 + 1) * slot_bytes
            recv_buf[off : off + nbytes].copy_(partials[src].view(torch.uint8).reshape(-1))
            for rail in range(rails):
                foff = ((src * 2 + 1) * rails + rail) * flag_stride_bytes
                flag_buf[foff : foff + 4].view(torch.int32).fill_(1)

        new_streams = torch.empty_like(streams)
        out1 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device) if sn1 else None
        out2 = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=device) if (r2 and sn2) else None
        padded_m = ((m + 127) // 128) * 128
        sf_size = padded_m * (HIDDEN // 32)
        q1_t = torch.empty(m, HIDDEN, dtype=torch.uint8, device=device) if q1 else None
        s1_t = torch.full((sf_size,), 0xFF, dtype=torch.uint8, device=device) if q1 else None
        q2_t = torch.empty(m, HIDDEN, dtype=torch.uint8, device=device) if (r2 and q2) else None
        s2_t = torch.full((sf_size,), 0xFF, dtype=torch.uint8, device=device) if (r2 and q2) else None

        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        rc = lib.roce_launch_fused_wide_residual(
            world,
            rails,
            int(s_dtype == torch.bfloat16),
            flags,
            grid_x,
            ctypes.c_void_p(stream_ptr),
            partials[0].data_ptr(),
            m,
            0,
            recv_buf.data_ptr(),
            flag_buf.data_ptr(),
            send_buf.data_ptr(),
            ctrl_buf.data_ptr(),
            slot_bytes,
            flag_stride_bytes,
            epoch.data_ptr(),
            stage_c.data_ptr(),
            tail_c.data_ptr(),
            poison.data_ptr(),
            100000,
            streams.data_ptr(),
            0 if extra is None else extra.data_ptr(),
            write_logit.data_ptr(),
            retention_logit.data_ptr(),
            float(max_forget),
            read_logit1.data_ptr(),
            gamma1.data_ptr(),
            float(eps1),
            0 if not r2 else read_logit2.data_ptr(),
            0 if not r2 else gamma2.data_ptr(),
            float(eps2 if r2 else 0.0),
            new_streams.data_ptr(),
            0 if out1 is None else out1.data_ptr(),
            0 if q1_t is None else q1_t.data_ptr(),
            0 if s1_t is None else s1_t.data_ptr(),
            0 if out2 is None else out2.data_ptr(),
            0 if q2_t is None else q2_t.data_ptr(),
            0 if s2_t is None else s2_t.data_ptr(),
        )
        assert rc == 0, f"Kernel launch failed rc={rc}"
        torch.cuda.synchronize()
        assert int(epoch.item()) == 1, f"Epoch did not advance: {epoch.item()}"
        assert int(poison.item()) == 0, "Unexpected poison"

        ref_ns, ref_o1, ref_o2 = _ref_wide_residual(
            partials,
            streams,
            extra,
            write_logit,
            retention_logit,
            max_forget,
            read_logit1,
            gamma1,
            eps1,
            read_logit2 if r2 else None,
            gamma2 if r2 else None,
            eps2,
        )
        ns_err = (new_streams.float() - ref_ns.float()).abs().max().item()
        assert ns_err < 2e-2, f"new_streams err={ns_err}"
        if out1 is not None:
            o1_err = (out1.float() - ref_o1.float()).abs().max().item()
            assert o1_err < 2e-2, f"out1 err={o1_err}"
        if out2 is not None and ref_o2 is not None:
            o2_err = (out2.float() - ref_o2.float()).abs().max().item()
            assert o2_err < 2e-2, f"out2 err={o2_err}"
        if q1_t is not None and s1_t is not None:
            # Verify scale padding rows [m..padded_m) were zero-filled
            s1_cpu = s1_t.cpu()
            for r_pad in (m, m + 1, padded_m - 1):
                for g_col in (0, 7, 175):
                    assert s1_cpu[_swizzled_scale_offset(r_pad, g_col)].item() == 0
            # Verify dequantized MXFP8 matches ref_o1 closely
            q1_f = q1_t.view(torch.float8_e4m3fn).float().cpu()
            deq = torch.empty_like(q1_f)
            for row in range(m):
                for g_col in range(HIDDEN // 32):
                    e8m0 = int(s1_cpu[_swizzled_scale_offset(row, g_col)].item())
                    sc = float(2.0 ** (e8m0 - 127)) if e8m0 > 0 else 0.0
                    deq[row, g_col * 32 : (g_col + 1) * 32] = (
                        q1_f[row, g_col * 32 : (g_col + 1) * 32] * sc
                    )
            cos = torch.nn.functional.cosine_similarity(
                deq.flatten(), ref_o1.float().cpu().flatten(), dim=0
            ).item()
            assert cos > 0.999, f"MXFP8 dequant cos={cos}"
        print(
            f"  PASS world={world} rails={rails} {str(s_dtype).split('.')[-1]:8s} "
            f"M={m} flags=0x{flags:02x}: ns_err={ns_err:.5f}"
        )

    print("\nALL 8-BIT ROCE FUSED WIDE-RESIDUAL TESTS PASSED!")


if __name__ == "__main__":
    main()
