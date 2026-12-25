# Ampere support

This fork brings selected Basalt model paths to Linux x64 Ampere GPUs. The validated hardware is an RTX 3090 (`sm_86`). The
build system accepts `sm_80`, but this fork has not been validated on A100. Model packs and GPU binaries are not included.

## Models supported now

| Model | Pack | Validated use |
|---|---|---|
| Qwen4-35B-A3B | NVFP4 | One RTX 3090; peer mode is available across two cards. |
| Muse Glimmer 1.5 30B | NVFP4 | One RTX 3090. |
| Mistral 5 Nano | MXFP4 | One RTX 3090; two-card tensor-mode prefill was benchmarked. |

More model ports may be added later. Other model adapters remain in the source tree, but are not listed as supported on Ampere.

## Build

Install CUDA 13.x, CMake 3.30 or newer, Ninja, GCC 13 or newer, and an NVIDIA R580 or newer driver. For an RTX 3090, configure
for compute capability 8.6. Build a separate directory for each CUDA architecture:

```sh
cmake -S . -B build-ampere -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBASALT_MODELS="qwen4exp;museglimmer;mistral5" \
  -DBUILD_TESTING=ON
cmake --build build-ampere --target basalt -j 4
```

`CMAKE_CUDA_ARCHITECTURES=80` selects sm_80, but that target is unverified. The pack files stay separate from the source
checkout. Use the model's existing NVFP4 or MXFP4 Basalt pack; no Ampere-specific repack is required for the three models above.

## What the Ampere paths do

Ampere has no native NVFP4 or block-scaled MXFP8 tensor-core instructions. Basalt retains the pack quantization and uses
software conversion plus Ampere BF16 or INT8 tensor-core kernels where needed. Muse Glimmer's prompt attention uses tiled FP16
tensor-core math and software-decodes its packed K/V values. Mistral 5 uses an Ampere INT8 Tensor Core path for MXFP4 expert
prefill, including weighted expert scatter. Its MTP drafter is separate from DFlash2.

## Multi-GPU notes

These two RTX 3090s cannot communicate through CUDA P2P. Peer-mode expert exchange therefore uses host memory. Mistral 5's
two-card tensor mode also runs its dense and expert work across both cards, but the tested 64 GiB host needed the RAM reserve
disabled for model startup. That mode is useful for benchmarking and needs a RAM-safe placement plan before regular serving.

The Mistral 5 tensor-mode prefill benchmark on two RTX 3090s reported 1,729 tok/s for a 3,737-token prompt and 1,804 tok/s
for a 14,856-token prompt. The benchmark reported a 350 W power limit. These are single-run results, not an ABBA comparison.
See [Mistral 5](models/mistral5.md) for model details.
