// Ampere INT8 Tensor Core products for Mistral MXFP4 routed experts.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp4_i8 {

struct Product {
    const void* const* w_ptrs = nullptr;
    const void* xq = nullptr;
    const int32_t* src_ids = nullptr;
    int64_t act_rows = 0;
    const int32_t* bounds = nullptr;
    const int32_t* ids = nullptr;
    const int32_t* dst_tok = nullptr; // weighted scatter: destination token for each sorted expert row
    const float* dst_weights = nullptr; // weighted scatter: weight indexed by ids
    int n = 0;
    int64_t total_rows = 0;
    int64_t max_rows = 0;
    int64_t w_rows = 0;
    int64_t w_cols = 0;
    float* dst = nullptr;
    int64_t ld_dst = 0;
    void* relu2_q8 = nullptr;
    float relu2_cap = 0.0f;
    bool colmajor_w4 = false;
};

bool fits(const Product& p);
void quantize_mxfp8(const void* src, int64_t rows, int64_t cols, void* q8, void* stream);
void load();
void run(const Product& p, void* stream);

}  // namespace basalt::prefill::mxfp4_i8
