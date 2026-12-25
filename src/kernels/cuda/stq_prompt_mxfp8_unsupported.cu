#include "stq_prompt_internal.cuh"

#include <stdexcept>

namespace basalt::kernels::stq_detail {
namespace {
[[noreturn]] void unsupported() {
    throw std::runtime_error("STQ MXFP8 prompt mode requires an SM90+ GPU");
}
}  // namespace

void stq_prompt_mxfp8_prepare_device() {}

void stq_prompt_mxfp8_gemm(const StqDenseMat&, const void*, bool, float*, int64_t, int, const StqPromptScratch&,
                           cudaStream_t) { unsupported(); }

void stq_prompt_mxfp8_swiglu(const StqDenseMat&, const StqDenseMat&, const void*, bool, float*, uint16_t*, int,
                             const StqPromptScratch&, cudaStream_t) { unsupported(); }

void stq_prompt_mxfp8_mlp(const StqDenseMat&, const StqDenseMat&, const StqDenseMat&, const void*, bool,
                          const float*, float, float*, int64_t, int, const StqPromptScratch&, cudaStream_t) {
    unsupported();
}
}  // namespace basalt::kernels::stq_detail
