// Ampere GQA flash attention adapted from Strata's MIT-licensed glimmer_flash_attn_tc.cuh.
// Copyright (c) 2026 Niko1221 and the Strata contributors.
// The Basalt adapter below uses Basalt's KV cell layouts and gates the output.
#pragma once
#include "kv_fp4.cuh"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::models::museglimmer::ampere_fa {
namespace detail {
constexpr int kHeadDim = 128;
constexpr int kKvFp16 = 0;
constexpr int kKvI8 = 1;
constexpr int kKvF8 = 2;
constexpr int kKvNvFp4 = 3;
constexpr int kKvQ4_1 = 4;
#define GLIMMER_FATC_SM80 1

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__host__ __device__ __forceinline__ int sw_pow2_mask(int cap) {
    return cap > 0 && (cap & (cap - 1)) == 0 ? cap - 1 : 0;
}
__host__ __device__ __forceinline__ int sw_slot_fast(int pos, int cap, int mask) {
    return cap <= 0 ? pos : (mask ? (pos & mask) : pos % cap);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16_async(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_f16_f32_m16n8k16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Decode 16 Basalt KV values (a piece) into two groups of eight fp16 values.
template <int KV_FMT>
__device__ __forceinline__ void decode_kv_piece16_to_h16(const uint8_t* cache, int64_t cell_stride, int slot, int n_kv,
                                                         int kvh, int piece, uint4& lo8, uint4& hi8) {
    constexpr int D = kHeadDim;
    if constexpr (KV_FMT == kKvI8) {
        const uint8_t* cell = cache + (size_t)slot * (size_t)cell_stride;
        const uint4 raw = *reinterpret_cast<const uint4*>(cell + kvh * D + piece * 16);
        const __half sc = *reinterpret_cast<const __half*>(cell + n_kv * D + (kvh * (D / 64) + piece / 4) * 2);
        const float scale = __half2float(sc);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t b = w[i >> 1] >> ((i & 1) * 16);
            h[i] = pack_h2((float)(int8_t)(b & 255u) * scale, (float)(int8_t)((b >> 8) & 255u) * scale);
        }
        lo8 = make_uint4(h[0], h[1], h[2], h[3]);
        hi8 = make_uint4(h[4], h[5], h[6], h[7]);
    } else if constexpr (KV_FMT == kKvF8) {
        const uint8_t* cell = cache + (size_t)slot * (size_t)cell_stride;
        const uint8_t* p = cell + kvh * D + piece * 16;
        uint32_t h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t b = *reinterpret_cast<const uint16_t*>(p + i * 2);
            const __half2 v = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b, __NV_E4M3));
            h[i] = *reinterpret_cast<const uint32_t*>(&v);
        }
        lo8 = make_uint4(h[0], h[1], h[2], h[3]);
        hi8 = make_uint4(h[4], h[5], h[6], h[7]);
    } else if constexpr (KV_FMT == kKvNvFp4) {
        const uint8_t* cell = cache + (size_t)slot * (size_t)cell_stride;
        const uint8_t* codes = cell + kvh * (D / 2) + piece * 8;
        const uint8_t scale = cell[n_kv * D / 2 + kvh * (D / 16) + piece];
        lo8 = basalt::models::museglimmer::kv4_decode8(*reinterpret_cast<const uint32_t*>(codes), scale);
        hi8 = basalt::models::museglimmer::kv4_decode8(*reinterpret_cast<const uint32_t*>(codes + 4), scale);
    }
}

template <int KV_FMT, int BN>
__global__ void __launch_bounds__(128, (BN == 64 ? 2 : 3)) k_flash_prefill_gqa16_tc(
    const float* __restrict__ q_in,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const float* __restrict__ gate,
    int64_t ld_gate,
    int64_t k_cell_stride,
    int64_t v_cell_stride,
    int pos0,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, float scale) {
#if GLIMMER_FATC_SM80
    constexpr int BM = 64;
    constexpr int D = kHeadDim;
    constexpr int NK8 = BN / 8;
    constexpr int NK16 = BN / 16;

    const int h = static_cast<int>(blockIdx.x);
    // Reverse Q-tile scheduling: launch longest causal tiles first to eliminate wave-tail drain at 128K!
    const int q_base = (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y)) * BM;
    if (q_base >= T || h >= n_head) return;

    const int gqa = n_head / n_kv;
    const int kvh = h / gqa;
    const int kv_mask = sw_pow2_mask(kv_cap);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int qr0 = q_base + warp * 16 + g;
    const int qr1 = qr0 + 8;
    const bool vq0 = (qr0 < T);
    const bool vq1 = (qr1 < T);
    const int qp0 = pos0 + qr0;
    const int qp1 = pos0 + qr1;

    __shared__ alignas(16) uint16_t s_q[BM][D];
    __shared__ alignas(16) uint16_t s_k[BN][D];
    __shared__ alignas(16) uint16_t s_v[BN][D];

    auto swiz = [](int r, int c8) -> int { return (c8 ^ (r & 7)) * 8; };

    // Load Q[64, 128] pre-scaled by `scale_log2e` into XOR-swizzled FP16 s_q (enables direct exp2f MUFU.EX2!).
    const float scale_log2e = scale * 1.4426950408889634f;
    for (int r = 0; r < 16; ++r) {
        const int sr = warp * 16 + r;
        const int qr = q_base + sr;
        const int c8 = lane >> 1;
        const int sub4 = lane & 1;
        uint32_t* dst = reinterpret_cast<uint32_t*>(&s_q[sr][swiz(sr, c8) + sub4 * 4]);
        if (qr < T) {
            const float4 qv = __ldg(reinterpret_cast<const float4*>(
                q_in + (static_cast<size_t>(qr) * n_head + h) * D + lane * 4));
            dst[0] = pack_h2(qv.x * scale_log2e, qv.y * scale_log2e);
            dst[1] = pack_h2(qv.z * scale_log2e, qv.w * scale_log2e);
        } else {
            dst[0] = 0u;
            dst[1] = 0u;
        }
    }

    float m_row0 = -1e30f;
    float m_row1 = -1e30f;
    float l_row0 = 0.0f;
    float l_row1 = 0.0f;
    float acc_f[16][4];
#pragma unroll
    for (int jd = 0; jd < 16; ++jd) {
        acc_f[jd][0] = 0.0f; acc_f[jd][1] = 0.0f; acc_f[jd][2] = 0.0f; acc_f[jd][3] = 0.0f;
    }

    const int q_end = min(T, q_base + BM);
    const bool is_swa = (sw_win > 0);
    // Choose the same first key tile for a query whether it is prefilling in a
    // larger batch or issued alone.  The global query-tile origin is stable
    // across both launch shapes.
    const int global_q_base = ((pos0 + q_base) / BM) * BM;
    const int k_beg = is_swa ? max(0, global_q_base - sw_win + 1) : 0;
    const int k_end = pos0 + q_end;

    const int ld_r0 = tid >> 4; // 0..7
    const int ld_c8 = tid & 15; // 0..15

    auto load_kv_fp16_async = [&](uint16_t (&s_dst)[BN][D], const __half* g_ptr, int64_t cell_stride, int kt, int n_k) {
#pragma unroll
        for (int rep = 0; rep < NK8; ++rep) {
            const int ki = rep * 8 + ld_r0;
            uint16_t* dptr = &s_dst[ki][swiz(ki, ld_c8)];
            if (ki < n_k) {
                const int slot = sw_slot_fast(kt + ki, kv_cap, kv_mask);
                const __half* sp = reinterpret_cast<const __half*>(reinterpret_cast<const uint8_t*>(g_ptr) +
                    static_cast<size_t>(slot) * static_cast<size_t>(cell_stride)) + kvh * D + ld_c8 * 8;
                cp16_async(dptr, sp);
            } else {
                *reinterpret_cast<uint4*>(dptr) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_commit();
    };

    auto load_kv_quant = [&](uint16_t (&s_dst)[BN][D], const uint8_t* g_ptr, int64_t cell_stride, int kt, int n_k) {
        constexpr int kPasses = BN / 16;
        const int piece = tid & 7;
#pragma unroll
        for (int ps = 0; ps < kPasses; ++ps) {
            const int ki = ps * 16 + (tid >> 3);
            uint4 lo8 = make_uint4(0u, 0u, 0u, 0u);
            uint4 hi8 = make_uint4(0u, 0u, 0u, 0u);
            if (ki < n_k) {
                const int slot = sw_slot_fast(kt + ki, kv_cap, kv_mask);
                decode_kv_piece16_to_h16<KV_FMT>(g_ptr, cell_stride, slot, n_kv, kvh, piece, lo8, hi8);
            }
            *reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, 2 * piece)]) = lo8;
            *reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, 2 * piece + 1)]) = hi8;
        }
    };

    const __half* ck_h = static_cast<const __half*>(cache_k);
    const __half* cv_h = static_cast<const __half*>(cache_v);
    const uint8_t* ck_u8 = static_cast<const uint8_t*>(cache_k);
    const uint8_t* cv_u8 = static_cast<const uint8_t*>(cache_v);

    if (k_beg < k_end) {
        const int n_k0 = min(BN, k_end - k_beg);
        if constexpr (KV_FMT == kKvFp16) load_kv_fp16_async(s_k, ck_h, k_cell_stride, k_beg, n_k0);
        else                             load_kv_quant(s_k, ck_u8, k_cell_stride, k_beg, n_k0);
    }

    const int q_ld_r = warp * 16 + (lane & 15);
    const int q_ld_c = (lane >> 4) & 1;
    const int k_ld_r_in = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_c_in = (lane >> 3) & 1;
    const int v_ld_r_in = lane & 15;
    const int v_ld_c_in = (lane >> 4) & 1;

    for (int kt = k_beg; kt < k_end; kt += BN) {
        const int n_k = min(BN, k_end - kt);
        if constexpr (KV_FMT == kKvFp16) cp_wait0();
        __syncthreads();

        if constexpr (KV_FMT == kKvFp16) load_kv_fp16_async(s_v, cv_h, v_cell_stride, kt, n_k);

        // S[16, BN] = Q_scaled[16, 128] @ K[BN, 128]^T with FP32 accumulation.
        float s_f32[NK8][4];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) s_f32[kn][0] = s_f32[kn][1] = s_f32[kn][2] = s_f32[kn][3] = 0.0f;
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a[4];
            ldsm_x4(a, &s_q[q_ld_r][swiz(q_ld_r, kd * 2 + q_ld_c)]);
#pragma unroll
            for (int k2 = 0; k2 < NK16; ++k2) {
                uint32_t b[4];
                const int kr = k2 * 16 + k_ld_r_in;
                ldsm_x4(b, &s_k[kr][swiz(kr, kd * 2 + k_ld_c_in)]);
                mma_f16_f32_m16n8k16(s_f32[2 * k2 + 0], a, b[0], b[1]);
                mma_f16_f32_m16n8k16(s_f32[2 * k2 + 1], a, b[2], b[3]);
            }
        }

        float s_reg[NK8][4];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn)
            for (int i = 0; i < 4; ++i) s_reg[kn][i] = s_f32[kn][i];

        // Causal + sliding-window mask & online softmax max.
        const bool all_inside = (n_k == BN) &&
                                ((kt + BN - 1) <= (pos0 + q_base)) &&
                                (!is_swa || ((pos0 + q_end - 1) - kt) < sw_win);
        float tm0 = -1e30f, tm1 = -1e30f;
        if (all_inside) {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                if (vq0) {
                    tm0 = fmaxf(tm0, fmaxf(s_reg[kn][0], s_reg[kn][1]));
                } else {
                    s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f;
                }
                if (vq1) {
                    tm1 = fmaxf(tm1, fmaxf(s_reg[kn][2], s_reg[kn][3]));
                } else {
                    s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f;
                }
            }
        } else {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                const int ki0 = kn * 8 + 2 * tig;
                const int kp_a = kt + ki0;
                const int kp_b = kp_a + 1;
                const bool in_a = (ki0 < n_k);
                const bool in_b = (ki0 + 1 < n_k);
                if (vq0) {
                    const int da = qp0 - kp_a;
                    const int db = qp0 - kp_b;
                    const bool oka = in_a && (da >= 0) && (!is_swa || da < sw_win);
                    const bool okb = in_b && (db >= 0) && (!is_swa || db < sw_win);
                    s_reg[kn][0] = oka ? s_reg[kn][0] : -1e30f;
                    s_reg[kn][1] = okb ? s_reg[kn][1] : -1e30f;
                    tm0 = fmaxf(tm0, fmaxf(s_reg[kn][0], s_reg[kn][1]));
                } else {
                    s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f;
                }
                if (vq1) {
                    const int da = qp1 - kp_a;
                    const int db = qp1 - kp_b;
                    const bool oka = in_a && (da >= 0) && (!is_swa || da < sw_win);
                    const bool okb = in_b && (db >= 0) && (!is_swa || db < sw_win);
                    s_reg[kn][2] = oka ? s_reg[kn][2] : -1e30f;
                    s_reg[kn][3] = okb ? s_reg[kn][3] : -1e30f;
                    tm1 = fmaxf(tm1, fmaxf(s_reg[kn][2], s_reg[kn][3]));
                } else {
                    s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f;
                }
            }
        }

        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float mn0 = fmaxf(m_row0, tm0);
        const float mn1 = fmaxf(m_row1, tm1);
        const float al0 = (m_row0 > -1e29f && mn0 > -1e29f) ? exp2f(m_row0 - mn0) : 0.0f;
        const float al1 = (m_row1 > -1e29f && mn1 > -1e29f) ? exp2f(m_row1 - mn1) : 0.0f;
        l_row0 *= al0;
        l_row1 *= al1;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            acc_f[jd][0] *= al0; acc_f[jd][1] *= al0;
            acc_f[jd][2] *= al1; acc_f[jd][3] *= al1;
        }
        m_row0 = mn0;
        m_row1 = mn1;

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t rp[NK16][4];
        if (all_inside && vq0 && vq1) {
#pragma unroll
            for (int kk = 0; kk < NK16; ++kk) {
                const float p00 = exp2f(s_reg[2 * kk + 0][0] - mn0);
                const float p01 = exp2f(s_reg[2 * kk + 0][1] - mn0);
                const float p02 = exp2f(s_reg[2 * kk + 1][0] - mn0);
                const float p03 = exp2f(s_reg[2 * kk + 1][1] - mn0);
                tl0 += (p00 + p01) + (p02 + p03);

                const float p10 = exp2f(s_reg[2 * kk + 0][2] - mn1);
                const float p11 = exp2f(s_reg[2 * kk + 0][3] - mn1);
                const float p12 = exp2f(s_reg[2 * kk + 1][2] - mn1);
                const float p13 = exp2f(s_reg[2 * kk + 1][3] - mn1);
                tl1 += (p10 + p11) + (p12 + p13);

                rp[kk][0] = pack_h2(p00, p01);
                rp[kk][1] = pack_h2(p10, p11);
                rp[kk][2] = pack_h2(p02, p03);
                rp[kk][3] = pack_h2(p12, p13);
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < NK16; ++kk) {
                const float p00 = (s_reg[2 * kk + 0][0] > -1e29f) ? exp2f(s_reg[2 * kk + 0][0] - mn0) : 0.0f;
                const float p01 = (s_reg[2 * kk + 0][1] > -1e29f) ? exp2f(s_reg[2 * kk + 0][1] - mn0) : 0.0f;
                const float p02 = (s_reg[2 * kk + 1][0] > -1e29f) ? exp2f(s_reg[2 * kk + 1][0] - mn0) : 0.0f;
                const float p03 = (s_reg[2 * kk + 1][1] > -1e29f) ? exp2f(s_reg[2 * kk + 1][1] - mn0) : 0.0f;
                tl0 += (p00 + p01) + (p02 + p03);

                const float p10 = (s_reg[2 * kk + 0][2] > -1e29f) ? exp2f(s_reg[2 * kk + 0][2] - mn1) : 0.0f;
                const float p11 = (s_reg[2 * kk + 0][3] > -1e29f) ? exp2f(s_reg[2 * kk + 0][3] - mn1) : 0.0f;
                const float p12 = (s_reg[2 * kk + 1][2] > -1e29f) ? exp2f(s_reg[2 * kk + 1][2] - mn1) : 0.0f;
                const float p13 = (s_reg[2 * kk + 1][3] > -1e29f) ? exp2f(s_reg[2 * kk + 1][3] - mn1) : 0.0f;
                tl1 += (p10 + p11) + (p12 + p13);

                rp[kk][0] = pack_h2(p00, p01);
                rp[kk][1] = pack_h2(p10, p11);
                rp[kk][2] = pack_h2(p02, p03);
                rp[kk][3] = pack_h2(p12, p13);
            }
        }
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l_row0 += tl0;
        l_row1 += tl1;

        if constexpr (KV_FMT == kKvFp16) cp_wait0();
        else                             load_kv_quant(s_v, cv_u8, v_cell_stride, kt, n_k);
        __syncthreads();

        if (kt + BN < k_end) {
            const int n_kn = min(BN, k_end - (kt + BN));
            if constexpr (KV_FMT == kKvFp16) load_kv_fp16_async(s_k, ck_h, k_cell_stride, kt + BN, n_kn);
            else                             load_kv_quant(s_k, ck_u8, k_cell_stride, kt + BN, n_kn);
        }

        // O += P[16, BN] @ V[BN, 128] with FP32 accumulation.
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const uint32_t a0 = rp[kk][0], a1 = rp[kk][1], a2 = rp[kk][2], a3 = rp[kk][3];
            const int vr = kk * 16 + v_ld_r_in;
#pragma unroll
            for (int j2 = 0; j2 < 8; ++j2) {
                uint32_t v[4];
                ldsm_x4_t(v, &s_v[vr][swiz(vr, j2 * 2 + v_ld_c_in)]);
                mma_f16_f32_m16n8k16(acc_f[2 * j2 + 0], {a0, a1, a2, a3}, v[0], v[1]);
                mma_f16_f32_m16n8k16(acc_f[2 * j2 + 1], {a0, a1, a2, a3}, v[2], v[3]);
            }
        }
    }

    const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (vq0) {
        float* ob = out + (static_cast<size_t>(qr0) * n_head + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            float2 f;
            f = make_float2(acc_f[jd][0], acc_f[jd][1]);
            const float2 g2 = *reinterpret_cast<const float2*>(gate + (int64_t)qr0 * ld_gate + (int64_t)h * D + c0);
            *reinterpret_cast<float2*>(ob + c0) = make_float2((f.x * inv0) / (1.0f + expf(-g2.x)),
                                                               (f.y * inv0) / (1.0f + expf(-g2.y)));
        }
    }
    if (vq1) {
        float* ob = out + (static_cast<size_t>(qr1) * n_head + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            float2 f;
            f = make_float2(acc_f[jd][2], acc_f[jd][3]);
            const float2 g2 = *reinterpret_cast<const float2*>(gate + (int64_t)qr1 * ld_gate + (int64_t)h * D + c0);
            *reinterpret_cast<float2*>(ob + c0) = make_float2((f.x * inv1) / (1.0f + expf(-g2.x)),
                                                               (f.y * inv1) / (1.0f + expf(-g2.y)));
        }
    }
#else
    (void)q_in; (void)cache_k; (void)cache_v; (void)out; (void)gate; (void)ld_gate;
    (void)k_cell_stride; (void)v_cell_stride; (void)pos0;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)scale;
#endif
}
} // namespace detail
} // namespace basalt::models::museglimmer::ampere_fa
