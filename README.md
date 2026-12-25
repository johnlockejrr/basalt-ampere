<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

# Basalt Ampere

This is a Linux x64 source fork of Basalt for NVIDIA Ampere GPUs. The validated architecture is `sm_86` on RTX 3090. The
`sm_80` target can be selected at build time but has not been validated. This fork includes Ampere paths for three models;
more ports may be added later. Model packs and built binaries are not included.

## Ampere model support

| Model | Pack | Validated use |
|---|---|---|
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | NVFP4 | One RTX 3090; peer mode is available across two cards. |
| [Muse Glimmer 1.5 30B](docs/models/museglimmer.md) | NVFP4 | One RTX 3090. |
| [Mistral 5 Nano](docs/models/mistral5.md) | MXFP4 | One RTX 3090; two-card tensor-mode prefill was benchmarked. |

## Requirements

- Linux x86-64 with AVX2 and an NVIDIA Ampere GPU. Use `86` (`sm_86`) for an RTX 3090.
- NVIDIA R580 or newer driver and CUDA 13.x with cuBLAS available at run time.
- CMake 3.30+, Ninja and GCC 13+.
- Enough system RAM for the experts that do not fit in VRAM.

## Build

```sh
git clone https://github.com/johnlockejrr/basalt-ampere.git
cd basalt-ampere
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBASALT_MODELS="qwen4exp;museglimmer;mistral5" \
  -DBUILD_TESTING=ON
cmake --build build --target basalt -j 4
```

See the [Ampere guide](docs/ampere.md) for model details, build options and GPU limitations. Use a separate build directory
for each CUDA architecture.

## Run

Keep model packs outside the checkout, then run a short check by replacing the pack path:

```sh
bin/basalt --model /path/to/model.basalt --gpu 0 --tokens 1 --max-new 1
```

For serving, configuration and API examples, see [running Basalt](docs/running.md) and
[configuration](docs/configuration/index.md).

The two RTX 3090s used for validation cannot communicate through CUDA P2P, so peer-mode expert exchange uses host memory.
Mistral 5's tensor mode runs work across both GPUs, but its tested 64 GiB host required disabling the RAM reserve for startup.
That benchmark setup is not a regular-serving recommendation; see [Ampere multi-GPU notes](docs/ampere.md#multi-gpu-notes).

## Documentation

- [Ampere support and build guide](docs/ampere.md)
- [Model details](docs/models/index.md)
- [Configuration](docs/configuration/index.md)
- [Build and test](docs/building.md)
- [Contributing](CONTRIBUTING.md)

## Credits and license

Basalt started from [Strata](https://github.com/Niko1221/Strata) (MIT). Adapted components retain their upstream license
notices; see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Basalt is MIT licensed; see [LICENSE](LICENSE).
