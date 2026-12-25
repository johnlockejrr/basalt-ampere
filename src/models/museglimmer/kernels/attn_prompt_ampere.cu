#include "basalt/models/museglimmer/kernels.hpp"
#include "attn_prompt_ampere_tc.cuh"
#include "kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {
constexpr int kHd = kHeadDim;

__device__ __forceinline__ float read_kv(const uint8_t* base, int64_t cell, int64_t stride, int nkv, int kh, int d,
                                         int hd, KvType type) {
    const uint8_t* p = base + cell * stride;
    if (type == KvType::F16) return __half2float(reinterpret_cast<const __half*>(p + (kh * hd + d) * 2)[0]);
    if (type == KvType::F8) return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)p[kh * hd + d], __NV_E4M3)));
    if (type == KvType::N4) {
        const int codes = nkv * hd / 2;
        const uint8_t code = (p[kh * hd / 2 + d / 2] >> ((d & 1) * 4)) & 15;
        const uint8_t scale = p[codes + kh * (hd / 16) + d / 16];
        const float mag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        const float m = (code & 8) ? -mag[code & 7] : mag[code & 7];
        return m * __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)scale, __NV_E4M3)));
    }
    const int codes = nkv * hd;
    const __half scale = reinterpret_cast<const __half*>(p + codes)[kh * (hd / kKvGroup) + d / kKvGroup];
    return (float)(int8_t)p[kh * hd + d] * __half2float(scale);
}

__global__ void prompt_ampere_kernel(const float* q, const float* gate, int64_t ld_gate, int64_t pos0,
                                     LayerShape sh, KvType type, SegKv kv, float* out, int rows) {
    const int rh = (int)blockIdx.x;
    const int row = rh / sh.n_head, head = rh - row * sh.n_head;
    const int d = (int)threadIdx.x;
    const int kh = head / (sh.n_head / sh.n_kv);
    const int64_t pos = pos0 + row;
    const int64_t first = sh.window > 0 ? ((pos - sh.window + 1) > 0 ? (pos - sh.window + 1) : 0) : 0;
    const int64_t count = pos - first + 1;
    const int64_t cb = kv.cs ? kv.cs : kv_cell_bytes(type, sh.n_kv, sh.hd);
    const int64_t vb = kv.vcs ? kv.vcs : kv_cell_bytes(type, sh.n_kv, sh.hd);
    __shared__ float sums[4], score_s;
    float m = -1.0e30f, l = 0.f, accum = 0.f;
    const float qv = __half2float(__float2half_rn(q[((int64_t)row * sh.n_head + head) * sh.hd + d]));
    for (int64_t j = 0; j < count; ++j) {
        const int64_t key = first + j;
        const int64_t cell = kv.cap ? key % kv.cap : key;
        const uint8_t* kp = (const uint8_t*)kv.k + cell * cb;
        const float kvv = read_kv(kp, 0, 0, sh.n_kv, kh, d, sh.hd, type);
        float s = qv * kvv;
        for (int off = 16; off; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if ((d & 31) == 0) sums[d >> 5] = s;
        __syncthreads();
        if (d == 0) score_s = sums[0] + sums[1] + sums[2] + sums[3];
        __syncthreads();
        const float score = score_s;
        const float nm = fmaxf(m, score), alpha = expf(m - nm), beta = expf(score - nm);
        const uint8_t* vp = (const uint8_t*)kv.v + cell * vb;
        accum = accum * alpha + beta * read_kv(vp, 0, 0, sh.n_kv, kh, d, sh.hd, type);
        l = l * alpha + beta;
        m = nm;
        __syncthreads();
    }
    const float g = gate[(int64_t)row * ld_gate + (int64_t)head * sh.hd + d];
    out[((int64_t)row * sh.n_head + head) * sh.hd + d] = (accum / l) / (1.f + expf(-g));
}
}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    if (p.sh.hd != kHd || p.sh.n_kv <= 0 || p.sh.n_head % p.sh.n_kv != 0 || p.kv.k == nullptr || p.kv.v == nullptr)
        throw std::invalid_argument("museglimmer Ampere prompt attention: unsupported shape or cache");
    const int64_t cell = kv_cell_bytes(p.kv_type, p.sh.n_kv, p.sh.hd);
    const int64_t k_stride = p.kv.cs ? p.kv.cs : cell;
    const int64_t v_stride = p.kv.vcs ? p.kv.vcs : cell;
    const bool direct_cache = !p.host_vmm && !p.prefetched && k_stride >= cell && v_stride >= cell &&
                              (k_stride & 15) == 0 && (v_stride & 15) == 0 && p.kv.cap <= INT32_MAX;
    if (direct_cache && p.kv_type != KvType::F8) {
        const dim3 grid((unsigned)p.sh.n_head, (unsigned)((rows + 63) / 64));
        const int pos0 = (int)p.pos0;
        const cudaStream_t st = (cudaStream_t)stream;
        const auto launch = [&]<int Fmt, int BN>() {
            ampere_fa::detail::k_flash_prefill_gqa16_tc<Fmt, BN><<<grid, 128, 0, st>>>(
                p.q, p.kv.k, p.kv.v, p.out, p.gate, p.ld_gate, k_stride, v_stride, pos0, rows, p.sh.n_head, p.sh.n_kv,
                p.sh.window, (int)p.kv.cap, 1.0f);
        };
        const bool wide = p.sh.window <= 0 || p.sh.window > 2048;
        if (p.kv_type == KvType::F16) {
            if (wide) launch.template operator()<ampere_fa::detail::kKvFp16, 64>();
            else launch.template operator()<ampere_fa::detail::kKvFp16, 32>();
        } else if (p.kv_type == KvType::I8) {
            if (wide) launch.template operator()<ampere_fa::detail::kKvI8, 64>();
            else launch.template operator()<ampere_fa::detail::kKvI8, 32>();
        } else {
            if (wide) launch.template operator()<ampere_fa::detail::kKvNvFp4, 64>();
            else launch.template operator()<ampere_fa::detail::kKvNvFp4, 32>();
        }
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
            throw std::runtime_error(std::string("museglimmer Ampere tiled prompt attention: ") + cudaGetErrorString(e));
        return;
    }
    prompt_ampere_kernel<<<(unsigned)(rows * p.sh.n_head), kHd, 0, (cudaStream_t)stream>>>(p.q, p.gate, p.ld_gate,
        p.pos0, p.sh, p.kv_type, p.kv, p.out, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer Ampere prompt attention: ") + cudaGetErrorString(e));
}
}  // namespace basalt::models::museglimmer
