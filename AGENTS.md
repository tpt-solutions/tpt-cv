# AGENTS.md

Guidance for AI coding agents and humans working in this repository.

## Project principles

- **100% pure Rust, zero FFI.** Do not add C/C++ bindings or link external native
  libraries. Clean-room implementations only.
- **Zero GPL/LGPL/AGPL.** Core CV algorithms and dependencies must be MIT/Apache-2.0
  (BSD/Zlib family acceptable). Never introduce a GPL-tainted dependency.
- **Zero-copy by default.** Prefer in-place operations, streaming iterators, and
  caller-provided destination buffers over allocation-heavy APIs.
- **Modular.** Public APIs live in their owning crate. Do not create upward
  dependencies (`tpt-cv-filter` may not depend on `tpt-cv-dnn`, etc.).

## Conventions

- Edition 2021. Format with `cargo fmt`. Lint with `cargo clippy --all-targets`.
- `cargo doc --no-deps --workspace` must be warning-free. Document every public item;
  keep intra-doc links valid.
- Every source file starts with an SPDX header:
  `// SPDX-License-Identifier: MIT OR Apache-2.0`
- Feature-gate `std`/`alloc` in `tpt-cv-core`, `tpt-cv-filter`, and `tpt-cv-dnn`
  (`alloc,cpu` only, no `real-gpu`); `no_std` must build on `thumbv7em-none-eabihf`.
- The nightly-only `portable-simd` feature must always have a scalar fallback.
- `tpt-cv-dnn` GPU path is gated behind the `real-gpu` feature (links `wgpu` +
  `pollster`); do not make GPU the default path. CPU/SIMD is the default; the scalar
  fallback is always compiled.
- Do not add dependencies to the published crates unless required; peripheral
  dependencies (codecs, barcode libs) belong to `demos/` only. The `wgpu`/`pollster`
  GPU backend is an exception scoped to `tpt-cv-dnn` behind `real-gpu`.
- Keep the ONNX parser panic-free on malformed input; changes must pass the
  `fuzz/` targets (`cargo +nightly fuzz run onnx_parser`).

## Commands

```sh
cargo build --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo doc --no-deps --workspace   # rustdoc warnings are denied via RUSTDOCFLAGS="-D warnings" in CI
cargo build --target wasm32-unknown-unknown --workspace
cargo build -p tpt-cv-core --no-default-features --target thumbv7em-none-eabihf
cargo build -p tpt-cv-dnn --no-default-features --features alloc,cpu --target thumbv7em-none-eabihf
cargo deny check
cargo +nightly fuzz run onnx_parser   # keep the ONNX parser panic-free
```

## Status

All five core crates and four demos (including the shared `frame-source`
demo-layer crate) are implemented and pass the checks above; only
external/publishing tasks (crates.io release, `v1.0.0` tag, Pages deploys) remain.
See `todo.md` and `README.md` for the current state. `tpt-cv-dnn` loads real ONNX
models with numeric parity against an independent reference runtime, and its `wgpu`
GPU path matches the CPU path. Its operator coverage spans elementwise/activation
ops, normalization (`LayerNormalization`, `InstanceNormalization`,
`GroupNormalization`, `LRN`), reductions, shape/tensor ops, INT8 quantization,
control flow (`If`/`Loop`/`Scan`), recurrent ops (`RNN`/`GRU`/`LSTM`), plus an
`attention` module. `tpt-cv-feature` provides single- and pyramidal Lucas-Kanade
optical flow; the WASM demo builds with the nightly-only `simd128` target feature
(scalar fallback on stable).

## Scope decisions

See `docs/adr/0001-spec-clarifications.md` for the four spec.txt clarifications
(no `spark` dependency, clean-room ONNX, peripheral deps in demos only, simulated
camera feed for MVP2).
