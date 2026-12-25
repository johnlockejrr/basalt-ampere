# Contributing

Basalt Ampere is a Linux x64 source fork focused on NVIDIA Ampere. The validated GPU target is `sm_86` on RTX 3090. The
`sm_80` target is present but not validated. The supported model paths are listed in [docs/ampere.md](docs/ampere.md).

## Changes

- Keep model-specific changes under `src/models/<model>` when they do not belong in shared engine code.
- A CUDA kernel change needs a parity check against the prior path and a CPU reference where available. Report tolerances and
  cover the real model geometry.
- A performance change needs a repeatable `basalt-bench` result with the model pack, GPU, CUDA architecture, power limit and
  expert placement recorded. Do not compare unrelated runs as an A/B result.
- Numerical changes need a quality check before claiming they preserve model quality.
- Source builds and checks should use a separate build directory per CUDA architecture. For the RTX 3090, use
  `-DCMAKE_CUDA_ARCHITECTURES=86`.
- Keep model weights, built executables, generated benchmark output, machine-specific configs and scratch files out of commits.
  Do not add shell wrappers for normal build or run workflows.
- Preserve third-party license headers and update documentation when supported hardware or models change.

## License

Basalt is MIT licensed. Adapted components retain their upstream license notices; see [LICENSE](LICENSE) and
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
