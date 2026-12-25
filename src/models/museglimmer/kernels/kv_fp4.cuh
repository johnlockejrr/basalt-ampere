// src/models/museglimmer/kernels/kv_fp4.cuh - the NVFP4 KV cache's rows (KvType::N4), as Meta publishes it for the global
// layers: groups of 16 channels, each an E4M3 scale (the group's largest |value| / 6, rounded to nearest E4M3) and E2M1
// codes rounded to nearest (ties to even) against the decoded scale, no tensor scale. A code's value times its scale is
// exact in fp16, so decoding to fp16 rounds nothing. The format's layout is kernels.hpp's kv_cell_bytes. Device inlines.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace basalt::models::museglimmer {

__device__ __forceinline__ unsigned kv4_decode_pair(uint32_t c0, uint32_t c1, uint32_t s0, uint32_t s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const __half2 sc = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(s0 | (s1 << 8)), __NV_E4M3));
    unsigned out;
    asm("{ .reg .b8 b; .reg .b32 t; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 t, b; mul.rn.f16x2 %0, t, %2; }"
        : "=r"(out) : "r"(c0 | (c1 << 4)), "r"(*reinterpret_cast<const unsigned*>(&sc)));
    return out;
#else
    const float mag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float a = (c0 & 8u) ? -mag[c0 & 7u] : mag[c0 & 7u];
    const float b = (c1 & 8u) ? -mag[c1 & 7u] : mag[c1 & 7u];
    const float sa = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)s0, __NV_E4M3)));
    const float sb = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)s1, __NV_E4M3)));
    const __half2 h = __floats2half2_rn(a * sa, b * sb);
    return *reinterpret_cast<const unsigned*>(&h);
#endif
}

/// The E4M3 scale byte of a group of 16 whose largest magnitude is `amax`: amax / 6 to nearest, at least the smallest
/// positive E4M3 (2^-9, so an all-zero group's scale is a valid divisor).
__device__ __forceinline__ uint32_t kv4_scale_code(float amax) {
    return (uint32_t) __nv_cvt_float_to_fp8(fmaxf(amax, 6.0f * 0.001953125f) / 6.0f, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float kv4_scale_value(uint32_t code) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3)));
}

/// The E2M1 code (magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 as 0..7, bit 3 the sign) nearest `v`, ties to the even code; |v| is
/// at most 6.
__device__ __forceinline__ uint32_t kv4_code(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}

/// Eight channels from four code bytes (channel 2i in byte i's low nibble) and their group's scale byte, as four fp16 pairs.
__device__ __forceinline__ uint4 kv4_decode8(uint32_t codes, uint32_t scale_code) {
    const unsigned short sh = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) scale_code, __NV_E4M3).x;
    uint4 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const unsigned sc2 = (unsigned) sh | ((unsigned) sh << 16);
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 t3, b3;\n"
        "mul.rn.f16x2 %0, t0, %5;\n"
        "mul.rn.f16x2 %1, t1, %5;\n"
        "mul.rn.f16x2 %2, t2, %5;\n"
        "mul.rn.f16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "r"(codes), "r"(sc2));
#else
    const __half scale = __ushort_as_half(sh);
    const __half2 scale2 = __halves2half2(scale, scale);
    const float magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    __half2 pairs[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned byte = (codes >> (8 * i)) & 0xffu;
        const unsigned lo = byte & 0xfu, hi = byte >> 4;
        const float a = (lo & 8u) ? -magnitudes[lo & 7u] : magnitudes[lo & 7u];
        const float b = (hi & 8u) ? -magnitudes[hi & 7u] : magnitudes[hi & 7u];
        pairs[i] = __hmul2(__halves2half2(__float2half(a), __float2half(b)), scale2);
    }
    out = make_uint4(__half_as_ushort(__low2half(pairs[0])) | (unsigned(__half_as_ushort(__high2half(pairs[0]))) << 16),
                     __half_as_ushort(__low2half(pairs[1])) | (unsigned(__half_as_ushort(__high2half(pairs[1]))) << 16),
                     __half_as_ushort(__low2half(pairs[2])) | (unsigned(__half_as_ushort(__high2half(pairs[2]))) << 16),
                     __half_as_ushort(__low2half(pairs[3])) | (unsigned(__half_as_ushort(__high2half(pairs[3]))) << 16));
#endif
    return out;
}

}  // namespace basalt::models::museglimmer
