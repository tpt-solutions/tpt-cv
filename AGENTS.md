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
- Every source file starts with an SPDX header:
  `// SPDX-License-Identifier: MIT OR Apache-2.0`
- Feature-gate `std`/`alloc` in `tpt-cv-core` and `tpt-cv-filter`; `no_std` must build.
- The nightly-only `portable-simd` feature must always have a scalar fallback.
- Do not add dependencies to the published crates unless required; peripheral
  dependencies (codecs, barcode libs) belong to `demos/` only.

## Commands

```sh
cargo build --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo build --target wasm32-unknown-unknown --workspace
cargo build -p tpt-cv-core --no-default-features --target thumbv7em-none-eabihf
cargo deny check
```

## Scope decisions

See `docs/adr/0001-spec-clarifications.md` for the four spec.txt clarifications
(no `spark` dependency, clean-room ONNX, peripheral deps in demos only, simulated
camera feed for MVP2).
