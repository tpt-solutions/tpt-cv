# Contributing to tpt-cv

tpt-cv is developed internally by TPT Solutions. External code contributions
(pull requests) are not currently accepted — this repository is **issues-only**.

## Filing an issue

If you find a bug, a documentation gap, or a missing operator/feature, please
open an issue. A good report includes:

- **What you did** — the minimised code, command, or model that triggered it.
- **What you expected** and **what happened** (full error / panic output).
- **Environment** — OS, target (`native` / `wasm32` / `thumbv7em-none-eabihf`),
  toolchain version (`rustc --version`), and relevant feature flags.

For the ONNX runtime specifically, include the model or a minimal repro: the
parser is hardened to never panic on malformed input, so a panic is a bug worth
filing.

## Engineering constraints (for maintainers)

These are the load-bearing rules every landed change must satisfy; they are also
useful context when triaging issues:

- **100% pure Rust, zero FFI.** No C/C++ bindings, no linking external native
  libraries. Algorithms are implemented clean-room.
- **Zero GPL/LGPL/AGPL.** Core CV deps are MIT/Apache-2.0 (BSD/Zlib family
  acceptable). Peripheral deps (`image`, …) are demo-only and must
  stay out of the five published crates. (Barcode decode was dropped from MVP1
  because `rxing` is Apache-2.0 ONLY; it may return only behind a clean-room
  internal `tpt-cv-barcode` crate.)
- **Zero-copy by default.** In-place ops, streaming iterators, and
  caller-provided destination buffers over allocation-heavy APIs.

## License

The repository is dual-licensed under **MIT OR Apache-2.0**. By opening an issue
you agree discussion and any attached reproductions are covered by these terms.
