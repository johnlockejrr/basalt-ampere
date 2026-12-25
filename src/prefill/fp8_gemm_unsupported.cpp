#include "basalt/prefill/fp8_gemm.hpp"

#include <stdexcept>

namespace basalt::prefill::fp8 {
namespace {
[[noreturn]] void unsupported() {
    throw std::runtime_error("FP8 W8A8 prompt GEMM requires an SM90+ GPU");
}
size_t scale_off(int64_t rows, int64_t cols) {
    return (static_cast<size_t>(rows) * static_cast<size_t>(cols) + 15u) & ~size_t(15u);
}
}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + static_cast<size_t>(rows) * sizeof(float) + 16;
}
float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<unsigned char*>(act) + scale_off(rows, cols));
}
void quantize(const float*, int64_t, int64_t, int64_t, void*, void*) { unsupported(); }
void rms_norm_quantize(const float*, const float*, float, int64_t, int64_t, void*, float*, void*) { unsupported(); }
void rms_norm_quantize(const uint16_t*, const float*, float, int64_t, int64_t, void*, uint16_t*, void*) { unsupported(); }
void gemm(const uint8_t*, int64_t, int64_t, const float*, const void*, int64_t, void*, int64_t, Epilogue, void*) {
    unsupported();
}
void gemm_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*) { unsupported(); }
}  // namespace basalt::prefill::fp8
