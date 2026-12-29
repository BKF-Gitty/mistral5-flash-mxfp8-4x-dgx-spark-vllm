// Fused RoCEnante one-shot all-reduce + ML5 3-stream wide-residual write/read + RMSNorm (+ MXFP8 quant).
//
// Shares the exact RoCEnante pinned region, proxy thread, epoch, stage/tail counters,
// and poison protocol of b12x.comm.roce.RoceOneshotAllReduce so fused and standalone
// collectives interleave seamlessly inside the same CUDA graph.
//
// Specialized for hidden_size = 5632 (704 bf16x8 packs -> 704 threads = 22 warps/CTA),
// num_streams = 3, BF16 or FP32 residual streams, BF16 update/extra_update/weights.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

static constexpr int kHidden = 5632;
static constexpr int kPacks = kHidden / 8;  // 704 = 22 * 32
static constexpr int kWarps = kPacks / 32;  // 22
static constexpr int kStreams = 3;
static constexpr int kPackBytes = 16;

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(uint64_t addr) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr));
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(uint64_t addr) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr));
    return v;
}

__device__ __forceinline__ uint32_t atomic_add_relaxed_gpu_u32(uint64_t addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val));
    return old;
}

__device__ __forceinline__ void st_release_gpu_u32(uint64_t addr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint64_t addr, uint32_t val) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ void fence_sc_sys() {
    asm volatile("fence.sc.sys;" ::: "memory");
}

__device__ __forceinline__ void fence_sc_gpu() {
    asm volatile("fence.sc.gpu;" ::: "memory");
}

__device__ __forceinline__ uint32_t spin_until_eq_acquire_sys(
    uint64_t addr, uint32_t expected, uint32_t limit) {
    uint32_t timed_out;
    asm volatile(
        "{\n"
        "  .reg .pred pending, expired;\n"
        "  .reg .b32 seen, polls;\n"
        "  mov.u32 polls, 0;\n"
        "  mov.u32 %0, 0;\n"
        "roce_wr_wait:\n"
        "  ld.acquire.sys.global.u32 seen, [%1];\n"
        "  setp.ne.u32 pending, seen, %2;\n"
        "  @!pending bra roce_wr_done;\n"
        "  add.u32 polls, polls, 1;\n"
        "  setp.ge.u32 expired, polls, %3;\n"
        "  @!expired bra roce_wr_wait;\n"
        "  mov.u32 %0, 1;\n"
        "roce_wr_done:\n"
        "}\n"
        : "=r"(timed_out)
        : "l"(addr), "r"(expected), "r"(limit)
        : "memory");
    return timed_out;
}

__device__ __forceinline__ uint4 ld_global_v4_u32(uint64_t addr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    return v;
}

__device__ __forceinline__ uint4 ld_relaxed_sys_v4_u32(uint64_t addr) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr));
    return v;
}

__device__ __forceinline__ void st_global_v4_u32(uint64_t addr, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void unpack_bf16x8(uint4 p, float out[8]) {
    const uint32_t w[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
        float2 f2 = __bfloat1622float2(b2);
        out[2 * i] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

__device__ __forceinline__ void accum_bf16x8(uint4 p, float acc[8]) {
    const uint32_t w[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
        float2 f2 = __bfloat1622float2(b2);
        acc[2 * i] += f2.x;
        acc[2 * i + 1] += f2.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat16 lo = __float2bfloat16_rn(in[2 * i]);
        __nv_bfloat16 hi = __float2bfloat16_rn(in[2 * i + 1]);
        __nv_bfloat162 b2 = __halves2bfloat162(lo, hi);
        w[i] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void store_mxfp8_pack(
    const float out_f[8],
    uint8_t* q_ptr,
    uint8_t* scale_ptr,
    int row,
    int tidx,
    int lane) {
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        local_max = fmaxf(local_max, fabsf(out_f[i]));
    }
    // 4 consecutive lanes = 32 elements = 1 MXFP8 block.
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    int32_t bits = __float_as_int(local_max * (1.0f / 448.0f));
    int32_t exponent = (bits >> 23) & 0xFF;
    int32_t mantissa = bits & 0x7FFFFF;
    int32_t round_up = (mantissa != 0) && ((exponent != 0) || (mantissa > 0x400000));
    int32_t e8m0 = exponent + round_up;
    if (e8m0 > 254) e8m0 = 254;
    float inv_scale = (e8m0 == 0) ? 0.0f : __int_as_float((254 - e8m0) << 23);

    uint8_t qbytes[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float qv = fminf(fmaxf(out_f[i] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 fp8(qv);
        qbytes[i] = *reinterpret_cast<const uint8_t*>(&fp8);
    }
    uint2 qvec = *reinterpret_cast<const uint2*>(qbytes);
    *reinterpret_cast<uint2*>(q_ptr + (int64_t)row * kHidden + (int64_t)tidx * 8) = qvec;

    if ((lane & 3) == 0) {
        int group = tidx >> 2;  // 0..175
        int64_t sf_offs = (int64_t)(group & 3)
            + (int64_t)(group >> 2) * 512
            + (int64_t)(row & 31) * 16
            + (int64_t)((row & 127) >> 5) * 4
            + (int64_t)(row >> 7) * 128 * (kHidden / 32);
        scale_ptr[sf_offs] = static_cast<uint8_t>(e8m0);
    }
}

template <bool STREAMS_BF16>
struct StreamPrefetch;

template <>
struct StreamPrefetch<true> {
    uint4 v[kStreams];

    __device__ __forceinline__ void load(uint64_t base, int row, int tidx) {
        uint64_t row_base = base + (int64_t)row * (kStreams * kHidden * 2);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            v[s] = ld_global_v4_u32(row_base + ((int64_t)s * kPacks + tidx) * kPackBytes);
        }
    }
};

template <>
struct StreamPrefetch<false> {
    float4 lo[kStreams];
    float4 hi[kStreams];

    __device__ __forceinline__ void load(uint64_t base, int row, int tidx) {
        const float* row_in = reinterpret_cast<const float*>(base) + (int64_t)row * (kStreams * kHidden);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float* sp = row_in + (int64_t)s * kHidden + (int64_t)tidx * 8;
            lo[s] = *reinterpret_cast<const float4*>(sp);
            hi[s] = *reinterpret_cast<const float4*>(sp + 4);
        }
    }
};

template <
    int WORLD,
    int RAILS,
    bool STREAMS_BF16,
    bool EXTRA_UPDATE,
    bool STORE_NORMED1,
    bool QUANTIZE1,
    bool READ2,
    bool STORE_NORMED2,
    bool QUANTIZE2>
__global__ void __launch_bounds__(kPacks, 1) roce_fused_wide_residual_kernel(
    // RoCEnante transport arguments
    const uint64_t update_base,
    const int num_tokens,
    const int rank,
    const uint64_t recv_base,
    const uint64_t flag_base,
    const uint64_t send_base,
    const uint64_t ctrl_base,
    const int64_t slot_bytes,
    const int flag_stride,
    const uint64_t epoch_ptr,
    const uint64_t stage_counter_ptr,
    const uint64_t tail_counter_ptr,
    const uint64_t poison_ptr,
    const uint32_t spin_limit,
    // Wide-residual arguments
    const uint64_t streams_base,
    const uint64_t extra_update_base,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float max_forget,
    const float* __restrict__ read_logit1,
    const uint64_t weight1_base,
    const float eps1,
    const float* __restrict__ read_logit2,
    const uint64_t weight2_base,
    const float eps2,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* __restrict__ q1_ptr,
    uint8_t* __restrict__ scale1_ptr,
    uint64_t out2_base,
    uint8_t* __restrict__ q2_ptr,
    uint8_t* __restrict__ scale2_ptr) {

    const int tidx = threadIdx.x;
    const int bidx = blockIdx.x;
    const int gdim = gridDim.x;
    const int warp = tidx >> 5;
    const int lane = tidx & 31;

    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_ptr);
    const uint32_t seq = epoch + 1u;
    const int64_t slot = static_cast<int64_t>(seq & 1u);
    const uint64_t send_slot = send_base + slot * slot_bytes;
    const uint32_t nbytes = static_cast<uint32_t>(num_tokens) * (kHidden * 2u);

    if (ld_relaxed_gpu_u32(poison_ptr) != 0u) {
        return;
    }

    // 1. Stage local update into pinned send[slot]; retain row==bidx in registers.
    uint4 my_u0 = make_uint4(0u, 0u, 0u, 0u);
    for (int row = bidx; row < num_tokens; row += gdim) {
        int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
        uint4 u = ld_global_v4_u32(update_base + byte_off);
        st_global_v4_u32(send_slot + byte_off, u);
        if (row == bidx) {
            my_u0 = u;
        }
    }
    __syncthreads();

    // 2. Last block to finish staging rings the proxy doorbell.
    if (tidx == 0) {
        fence_sc_sys();
        uint32_t prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            st_relaxed_sys_u32(ctrl_base + 4, nbytes);
            st_relaxed_sys_u32(ctrl_base + 16 + slot * 4, nbytes);
            fence_sc_sys();
            st_relaxed_sys_u32(ctrl_base, seq);
        }
    }

    // 2.5 Prefetch weights, scalar logits, and row0 streams/extra_update while RDMA is in flight!
    float w_s[kStreams];
    float ret_s[kStreams];
    float r1_s[kStreams];
    float r2_s[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        w_s[s] = (1.0f / (1.0f + expf(-write_logit[s]))) * 2.0f;
        ret_s[s] = fmaf(1.0f / (1.0f + expf(retention_logit[s])), -max_forget, 1.0f);
        float f1 = 1.0f / (1.0f + expf(-read_logit1[s]));
        if constexpr (STREAMS_BF16) {
            f1 = __bfloat162float(__float2bfloat16_rn(f1));
        }
        r1_s[s] = f1;
        if constexpr (READ2) {
            float f2 = 1.0f / (1.0f + expf(-read_logit2[s]));
            if constexpr (STREAMS_BF16) {
                f2 = __bfloat162float(__float2bfloat16_rn(f2));
            }
            r2_s[s] = f2;
        }
    }
    uint4 g1_raw = ld_global_v4_u32(weight1_base + (int64_t)tidx * kPackBytes);
    uint4 g2_raw = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (READ2) {
        g2_raw = ld_global_v4_u32(weight2_base + (int64_t)tidx * kPackBytes);
    }

    StreamPrefetch<STREAMS_BF16> s0;
    uint4 eu0 = make_uint4(0u, 0u, 0u, 0u);
    if (bidx < num_tokens) {
        s0.load(streams_base, bidx, tidx);
        if constexpr (EXTRA_UPDATE) {
            eu0 = ld_global_v4_u32(
                extra_update_base + ((int64_t)bidx * kPacks + tidx) * kPackBytes);
        }
    }

    // 3. Wait for every peer's payload-stripe flags.
    if (tidx < WORLD * RAILS) {
        int peer = tidx / RAILS;
        int rail = tidx - peer * RAILS;
        if (peer != rank) {
            uint64_t flag_addr = flag_base
                + (((int64_t)peer * 2 + slot) * RAILS + rail) * (int64_t)flag_stride;
            uint32_t timed_out = spin_until_eq_acquire_sys(flag_addr, seq, spin_limit);
            if (timed_out != 0u) {
                st_relaxed_sys_u32(ctrl_base + 12, static_cast<uint32_t>(peer));
                st_relaxed_sys_u32(ctrl_base + 24, static_cast<uint32_t>(rail));
                st_relaxed_sys_u32(ctrl_base + 8, seq);
                st_release_gpu_u32(poison_ptr, seq);
            }
        }
    }
    __syncthreads();

    __shared__ float smem1[kWarps];
    __shared__ float smem2[kWarps];

    if (ld_relaxed_gpu_u32(poison_ptr) == 0u) {
        // 4. Reduce in strict rank order + wide-residual write/read + RMSNorm (+ MXFP8 quant).
        for (int row = bidx; row < num_tokens; row += gdim) {
            int64_t byte_off = ((int64_t)row * kPacks + tidx) * kPackBytes;
            float acc[8];
#pragma unroll
            for (int src = 0; src < WORLD; ++src) {
                uint4 words;
                if (src == rank) {
                    words = (row == bidx) ? my_u0 : ld_global_v4_u32(update_base + byte_off);
                } else {
                    uint64_t peer_slot = recv_base + ((int64_t)src * 2 + slot) * slot_bytes;
                    words = ld_relaxed_sys_v4_u32(peer_slot + byte_off);
                }
                if (src == 0) {
                    unpack_bf16x8(words, acc);
                } else {
                    accum_bf16x8(words, acc);
                }
            }
            // Match unfused RoCEnante BF16 rounding point before wide-residual update.
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = __bfloat162float(__float2bfloat16_rn(acc[i]));
            }
            if constexpr (EXTRA_UPDATE) {
                uint4 eu = (row == bidx)
                    ? eu0
                    : ld_global_v4_u32(extra_update_base + byte_off);
                accum_bf16x8(eu, acc);
            }

            float mix1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float mix2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            if constexpr (STREAMS_BF16) {
                uint64_t row_in = streams_base + (int64_t)row * (kStreams * kHidden * 2);
                uint64_t row_out = new_streams_base + (int64_t)row * (kStreams * kHidden * 2);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    uint4 raw = (row == bidx)
                        ? s0.v[s]
                        : ld_global_v4_u32(row_in + ((int64_t)s * kPacks + tidx) * kPackBytes);
                    float xv[8];
                    unpack_bf16x8(raw, xv);
                    const float ws = w_s[s];
                    const float rs = ret_s[s];
                    const float f1 = r1_s[s];
                    const float f2 = READ2 ? r2_s[s] : 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float xn = fmaf(acc[i], ws, xv[i] * rs);
                        xn = __bfloat162float(__float2bfloat16_rn(xn));
                        xv[i] = xn;
                        mix1[i] = fmaf(f1, xn, mix1[i]);
                        if constexpr (READ2) {
                            mix2[i] = fmaf(f2, xn, mix2[i]);
                        }
                    }
                    st_global_v4_u32(
                        row_out + ((int64_t)s * kPacks + tidx) * kPackBytes,
                        pack_bf16x8(xv));
                }
            } else {
                const float* row_in = reinterpret_cast<const float*>(streams_base) + (int64_t)row * (kStreams * kHidden);
                float* row_out = reinterpret_cast<float*>(new_streams_base) + (int64_t)row * (kStreams * kHidden);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    float4 lo, hi;
                    if (row == bidx) {
                        lo = s0.lo[s];
                        hi = s0.hi[s];
                    } else {
                        const float* sp = row_in + (int64_t)s * kHidden + (int64_t)tidx * 8;
                        lo = *reinterpret_cast<const float4*>(sp);
                        hi = *reinterpret_cast<const float4*>(sp + 4);
                    }
                    float xv[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    const float ws = w_s[s];
                    const float rs = ret_s[s];
                    const float f1 = r1_s[s];
                    const float f2 = READ2 ? r2_s[s] : 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float xn = fmaf(acc[i], ws, xv[i] * rs);
                        xv[i] = xn;
                        mix1[i] = fmaf(f1, xn, mix1[i]);
                        if constexpr (READ2) {
                            mix2[i] = fmaf(f2, xn, mix2[i]);
                        }
                    }
                    float* dp = row_out + (int64_t)s * kHidden + (int64_t)tidx * 8;
                    *reinterpret_cast<float4*>(dp) = make_float4(xv[0], xv[1], xv[2], xv[3]);
                    *reinterpret_cast<float4*>(dp + 4) = make_float4(xv[4], xv[5], xv[6], xv[7]);
                }
            }

            // RMSNorm 1 (+ optional RMSNorm 2) sharing one block barrier.
            float ss1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = __bfloat162float(__float2bfloat16_rn(mix1[i]));
                mix1[i] = v;
                ss1 += v * v;
            }
            ss1 = warp_sum(ss1);
            if (lane == 0) {
                smem1[warp] = ss1;
            }

            if constexpr (READ2) {
                float ss2 = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = __bfloat162float(__float2bfloat16_rn(mix2[i]));
                    mix2[i] = v;
                    ss2 += v * v;
                }
                ss2 = warp_sum(ss2);
                if (lane == 0) {
                    smem2[warp] = ss2;
                }
            }
            __syncthreads();

            if (warp == 0) {
                float bsum1 = (lane < kWarps) ? smem1[lane] : 0.0f;
                bsum1 = warp_sum(bsum1);
                if (lane == 0) {
                    smem1[0] = rsqrtf(__fdiv_rn(bsum1, static_cast<float>(kHidden)) + eps1);
                }
                if constexpr (READ2) {
                    float bsum2 = (lane < kWarps) ? smem2[lane] : 0.0f;
                    bsum2 = warp_sum(bsum2);
                    if (lane == 0) {
                        smem2[0] = rsqrtf(__fdiv_rn(bsum2, static_cast<float>(kHidden)) + eps2);
                    }
                }
            }
            __syncthreads();

            {
                const float inv1 = smem1[0];
                float gamma1[8];
                unpack_bf16x8(g1_raw, gamma1);
                float out1_f[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out1_f[i] = __bfloat162float(__float2bfloat16_rn(mix1[i] * inv1 * gamma1[i]));
                }
                if constexpr (STORE_NORMED1) {
                    st_global_v4_u32(out1_base + byte_off, pack_bf16x8(out1_f));
                }
                if constexpr (QUANTIZE1) {
                    store_mxfp8_pack(out1_f, q1_ptr, scale1_ptr, row, tidx, lane);
                }
            }

            if constexpr (READ2) {
                const float inv2 = smem2[0];
                float gamma2[8];
                unpack_bf16x8(g2_raw, gamma2);
                float out2_f[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out2_f[i] = __bfloat162float(__float2bfloat16_rn(mix2[i] * inv2 * gamma2[i]));
                }
                if constexpr (STORE_NORMED2) {
                    st_global_v4_u32(out2_base + byte_off, pack_bf16x8(out2_f));
                }
                if constexpr (QUANTIZE2) {
                    store_mxfp8_pack(out2_f, q2_ptr, scale2_ptr, row, tidx, lane);
                }
            }
        }

        // Zero-fill MXFP8 scale padding rows [num_tokens, ceil(num_tokens/128)*128).
        if constexpr (QUANTIZE1 || QUANTIZE2) {
            const int padded_rows = ((num_tokens + 127) / 128) * 128;
            const int group = tidx >> 2;
            const int sub = tidx & 3;
            for (int row = num_tokens + (bidx << 2) + sub; row < padded_rows; row += (gdim << 2)) {
                int64_t sf_offs = (int64_t)(group & 3)
                    + (int64_t)(group >> 2) * 512
                    + (int64_t)(row & 31) * 16
                    + (int64_t)((row & 127) >> 5) * 4
                    + (int64_t)(row >> 7) * 128 * (kHidden / 32);
                if constexpr (QUANTIZE1) scale1_ptr[sf_offs] = 0;
                if constexpr (QUANTIZE2) scale2_ptr[sf_offs] = 0;
            }
        }
    }

    // 5. Last block to finish advances the device-resident epoch.
    fence_sc_gpu();
    __syncthreads();
    if (tidx == 0) {
        uint32_t prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, 1u);
        if (((prior + 1u) % static_cast<uint32_t>(gdim)) == 0u) {
            fence_sc_gpu();
            if (ld_relaxed_sys_u32(ctrl_base + 8) == 0u) {
                st_release_gpu_u32(epoch_ptr, seq);
            }
        }
    }
}

template <int WORLD, int RAILS, bool STREAMS_BF16>
int dispatch_flags(
    int flags,
    int grid_x,
    cudaStream_t stream,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t tail_counter_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t streams_base,
    uint64_t extra_update_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    const float* read_logit2,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t out2_base,
    uint8_t* q2_ptr,
    uint8_t* scale2_ptr) {

#define LAUNCH_CASE(EU, SN1, Q1, R2, SN2, Q2)                                                     \
    case (((EU) << 0) | ((SN1) << 1) | ((Q1) << 2) | ((R2) << 3) | ((SN2) << 4) | ((Q2) << 5)):  \
        roce_fused_wide_residual_kernel<WORLD, RAILS, STREAMS_BF16, EU, SN1, Q1, R2, SN2, Q2>     \
            <<<grid_x, kPacks, 0, stream>>>(                                                      \
                update_base, num_tokens, rank, recv_base, flag_base, send_base, ctrl_base,        \
                slot_bytes, flag_stride, epoch_ptr, stage_counter_ptr, tail_counter_ptr,          \
                poison_ptr, spin_limit, streams_base, extra_update_base, write_logit,             \
                retention_logit, max_forget, read_logit1, weight1_base, eps1, read_logit2,        \
                weight2_base, eps2, new_streams_base, out1_base, q1_ptr, scale1_ptr,              \
                out2_base, q2_ptr, scale2_ptr);                                                   \
        return 0

    switch (flags) {
        // BF16 variants
        LAUNCH_CASE(0, 1, 0, 0, 0, 0);
        LAUNCH_CASE(1, 1, 0, 0, 0, 0);
        LAUNCH_CASE(0, 1, 0, 1, 1, 0);
        LAUNCH_CASE(1, 1, 0, 1, 1, 0);
        // MXFP8 variants (compatible with online MXFP8 non-expert quantization!)
        LAUNCH_CASE(0, 0, 1, 0, 0, 0);
        LAUNCH_CASE(0, 1, 1, 0, 0, 0);
        LAUNCH_CASE(1, 0, 1, 0, 0, 0);
        LAUNCH_CASE(1, 1, 1, 0, 0, 0);
        LAUNCH_CASE(0, 0, 1, 1, 1, 0);
        LAUNCH_CASE(0, 1, 1, 1, 1, 0);
        LAUNCH_CASE(0, 0, 1, 1, 1, 1);
        LAUNCH_CASE(0, 1, 1, 1, 1, 1);
        LAUNCH_CASE(1, 0, 1, 1, 1, 0);
        LAUNCH_CASE(1, 1, 1, 1, 1, 0);
        LAUNCH_CASE(1, 0, 1, 1, 1, 1);
        LAUNCH_CASE(1, 1, 1, 1, 1, 1);
        default:
            return -1;
    }
#undef LAUNCH_CASE
}

template <int WORLD, int RAILS>
int dispatch_streams(
    int streams_is_bf16,
    int flags,
    int grid_x,
    cudaStream_t stream,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t tail_counter_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t streams_base,
    uint64_t extra_update_base,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    uint64_t weight1_base,
    float eps1,
    const float* read_logit2,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_base,
    uint64_t out1_base,
    uint8_t* q1_ptr,
    uint8_t* scale1_ptr,
    uint64_t out2_base,
    uint8_t* q2_ptr,
    uint8_t* scale2_ptr) {
    if (streams_is_bf16) {
        return dispatch_flags<WORLD, RAILS, true>(
            flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_base, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_base, out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr);
    }
    return dispatch_flags<WORLD, RAILS, false>(
        flags, grid_x, stream, update_base, num_tokens, rank,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
        epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
        streams_base, extra_update_base, write_logit, retention_logit, max_forget,
        read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
        new_streams_base, out1_base, q1_ptr, scale1_ptr, out2_base, q2_ptr, scale2_ptr);
}

}  // namespace

extern "C" int roce_launch_fused_wide_residual(
    int world_size,
    int rail_count,
    int streams_is_bf16,
    int flags,
    int grid_x,
    void* stream_ptr,
    uint64_t update_base,
    int num_tokens,
    int rank,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    int64_t slot_bytes,
    int flag_stride,
    uint64_t epoch_ptr,
    uint64_t stage_counter_ptr,
    uint64_t tail_counter_ptr,
    uint64_t poison_ptr,
    uint32_t spin_limit,
    uint64_t streams_ptr,
    uint64_t extra_update_base,
    uint64_t write_logit_ptr,
    uint64_t retention_logit_ptr,
    float max_forget,
    uint64_t read_logit1_ptr,
    uint64_t weight1_base,
    float eps1,
    uint64_t read_logit2_ptr,
    uint64_t weight2_base,
    float eps2,
    uint64_t new_streams_ptr,
    uint64_t out1_base,
    uint64_t q1_ptr,
    uint64_t scale1_ptr,
    uint64_t out2_base,
    uint64_t q2_ptr,
    uint64_t scale2_ptr) {

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* write_logit = reinterpret_cast<const float*>(write_logit_ptr);
    const float* retention_logit = reinterpret_cast<const float*>(retention_logit_ptr);
    const float* read_logit1 = reinterpret_cast<const float*>(read_logit1_ptr);
    const float* read_logit2 = reinterpret_cast<const float*>(read_logit2_ptr);
    uint8_t* q1 = reinterpret_cast<uint8_t*>(q1_ptr);
    uint8_t* s1 = reinterpret_cast<uint8_t*>(scale1_ptr);
    uint8_t* q2 = reinterpret_cast<uint8_t*>(q2_ptr);
    uint8_t* s2 = reinterpret_cast<uint8_t*>(scale2_ptr);

    if (world_size == 4 && rail_count == 2) {
        return dispatch_streams<4, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2);
    }
    if (world_size == 4 && rail_count == 1) {
        return dispatch_streams<4, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2);
    }
    if (world_size == 2 && rail_count == 2) {
        return dispatch_streams<2, 2>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2);
    }
    if (world_size == 2 && rail_count == 1) {
        return dispatch_streams<2, 1>(
            streams_is_bf16, flags, grid_x, stream, update_base, num_tokens, rank,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, flag_stride,
            epoch_ptr, stage_counter_ptr, tail_counter_ptr, poison_ptr, spin_limit,
            streams_ptr, extra_update_base, write_logit, retention_logit, max_forget,
            read_logit1, weight1_base, eps1, read_logit2, weight2_base, eps2,
            new_streams_ptr, out1_base, q1, s1, out2_base, q2, s2);
    }
    return -2;
}
