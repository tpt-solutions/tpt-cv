# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Phase 0 — Foundations.** Cargo workspace (`tpt-cv-core`, `tpt-cv-filter`,
  `tpt-cv-feature`, `tpt-cv-geo`, `tpt-cv-dnn`) with dual MIT/Apache-2.0
  licensing, SPDX headers, `LICENSE-MIT`/`LICENSE-APACHE`, repo docs
  (`README`, `CLAUDE`, `AGENTS`, `ARCHITECTURE`, `CHANGELOG`), `.gitignore`,
  CI (build/test/fmt/clippy + `wasm32` and `thumbv7em-none-eabihf` checks),
  `deny.toml` (GPL-hardened), `rustfmt.toml`/`clippy.toml`, and an ADR capturing
  the four `spec.txt` clarifications.
- **Phase 1 — `tpt-cv-core` + `tpt-cv-filter` + MVP1.** `Image<T>`/stride views,
  color conversions (RGB↔BGR/Gray/HSV/YUV), pixel-wise ops (saturation/wrap
  variants), separable convolution, Gaussian blur, Sobel/Scharr, Canny,
  morphology (erode/dilate/open/close), `portable-simd` inner loop (nightly,
  scalar fallback). `tpt-cv-geo` perspective warp + homography. WASM
  document-scanner demo (`getUserMedia` → canny → quad → warp → barcode overlay)
  with an offline synthetic-pipeline test.
- **Phase 2 — `tpt-cv-feature` + full `tpt-cv-geo` + MVP2.** FAST + ORB
  (BRIEF + orientation), brute-force and LSH matchers; pinhole camera,
  lens distortion (radial+tangential), calibration, 8-point + RANSAC
  fundamental/essential. Defect-inspector demo over a simulated frame stream
  with throughput logging.
- **Phase 3 — `tpt-cv-dnn` + GPU.** Clean-room ONNX parser (no FFI), graph IR
  + Kahn topo sort, static shape inference, CPU/SIMD operator kernels
  (Conv/MatMul/Gemm/Activations/BN/Pools/Reshape/Transpose/Concat/Slice/Resize/
  NMS), `wgpu` GPU compute backend (gated `real-gpu`, ~2.1× speedup), and a
  real exported `tiny_cnn.onnx` validated against an independent `onnxruntime`
  reference to <1e-3.
- **Phase 4 — Hardening & compliance.** `cargo-deny` CI gate, `onnx_parser` +
  `onnx_session` fuzz targets, `no_std` build checks on `thumbv7em-none-eabihf`,
  warning-free `cargo doc`, `ARCHITECTURE.md` + OpenCV→tpt-cv migration guide.

### Changed
- `tpt-cv-geo::warp::warp_perspective_roi` now performs real ROI-restricted
  sampling: bilinear neighbor lookups are clamped to the ROI and destination
  points mapping outside it are zero-filled (previously delegated to the
  full-image warp, ignoring `_src_roi`).

### Added (tooling & API surface)
- `#![deny(missing_docs)]` enforced across all five published crates; every
  public item is now documented.
- Runnable `examples/` for `tpt-cv-core`, `-filter`, `-feature`, `-geo`,
  `-dnn`.
- New CLI tool `demos/tpt-cv-cli` (`blur`/`edges`/`morph`/`features`/`warp`/
  `infer`) over PNG/JPEG.
- `rust-toolchain.toml` pinning the verified stable toolchain; `rust-version`
  (MSRV) field added to `[workspace.package]`.
- `publish = false` on all demo crates.
- `CONTRIBUTING.md` (issues-only model) and root `.editorconfig`.
- CI `fuzz-smoke` job: bounded-time run of the `onnx_parser`/`onnx_session`
  targets as a continuous no-panic regression gate.
- `docs/security-audit-2026-08.md`: `unsafe`-block review, ONNX
  shape-inference panic/overflow gaps, the `wasm32` frame-size check, and wgpu
  buffer allocation exposure (report only).

### Pending (external / blocked)
- crates.io publish of the five crates, `v1.0.0` tag, and GitHub Pages demos
  require TPT Solutions credentials / live-browser verification.

