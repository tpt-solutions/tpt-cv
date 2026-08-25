# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-08-26

Initial release of all five published crates (`tpt-cv-core`, `tpt-cv-filter`,
`tpt-cv-feature`, `tpt-cv-geo`, `tpt-cv-dnn`) to crates.io. See
[`publish.md`](publish.md) for per-crate publish status.

### Added
- **Phase 8 — ONNX opset expansion (3-D conv, recurrency, control flow,
  integer quantization).** `tpt-cv-dnn` now supports:
  - 3-D convolution (`Conv` over rank-5 NCDHW tensors with 3-D
    kernels/strides/pads/dilations and groups);
  - recurrent operators `RNN`, `GRU`, and `LSTM`
    (`crates/tpt-cv-dnn/src/ops_recurrent.rs`) with forward/reverse/
    bidirectional traversal, LSTM peepholes + `input_forget`, and GRU
    `linear_before_reset`;
  - control flow `If`, `Loop`, and `Scan`
    (`crates/tpt-cv-dnn/src/ops_control.rs`) executed through nested
    sub-graphs with dynamic output allocation in the graph executor;
  - `MatMulInteger`, per-axis (channel-wise) scales/zero points for
    `QuantizeLinear`/`DequantizeLinear`, and grouped `QLinearConv` with
    per-axis output scales.
  The ONNX attribute parser now decodes nested graph attributes (`g`,
  field 6 / `graphs`, field 11) used by the control-flow operators.
- **Demo-layer `FrameSource` abstraction + WASM SIMD build.** New
  dependency-free, `no_std`-safe demo crate `demos/frame-source` with a
  pluggable streaming `FrameSource` trait (generic over the frame payload,
  plus iterator and callback adapters); both demos are wired through it
  (`defect-inspector`'s simulated generator implements it;
  `document-scanner-wasm` exposes `CameraFrameSource` and a pull-style
  `process_frames` batch driver). The WASM demo ships a `.cargo/config.toml`
  enabling the `wasm32` `simd128` target feature so `portable-simd` fast
  paths lower to WebAssembly SIMD instructions (nightly builds; scalar
  fallbacks keep stable working).

### Added
- **Phase 7 — ONNX coverage & pyramidal optical flow.** `tpt-cv-dnn` gained a
  transformer `attention` module (`scaled_dot_product_attention`,
  `multi_head_attention`) plus graph operators: `LayerNormalization`,
  `InstanceNormalization`, `GroupNormalization`, `LRN`, `Pow`, `Neg`, `Abs`,
  `Tanh`, `Elu`, `Selu`, `Celu`, `HardSigmoid`, `Softplus`, `Softsign`,
  `ThresholdedRelu`, `Gelu`, `PRelu`, `ReduceMax`/`ReduceMin`/`ReduceProd`,
  `Tile`, `Expand`, `ConstantOfShape`, `Range`, and `ScatterElements`
  (alias `Scatter`). `tpt-cv-feature` gained pyramidal coarse-to-fine
  Lucas–Kanade tracking (`track_points_pyramidal`) and a corrected LK kernel
  (per-iteration target-image gradients, scale-invariant texture test,
  partial-window handling).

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
  document-scanner demo (`getUserMedia` → canny → quad → warp)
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

### Added (Phase 6 — capability expansion)
- **`tpt-cv-dnn` operator coverage.** Standalone elementwise ops
  (`Add`/`Sub`/`Mul`/`Div`/`Clip`/`Min`/`Max` with multidirectional
  broadcasting), `ConvTranspose` (strides/pads/dilations/groups/output_padding),
  reduction ops (`ReduceMean`/`ReduceSum`/`GlobalAveragePool`), shape ops
  (`Gather`/`Squeeze`/`Unsqueeze`/`Flatten`/`Split`/`Cast`/`Shape`), and INT8
  quantization (`QLinearConv`, `DequantizeLinear`/`QuantizeLinear`). The ONNX
  parser now decodes `raw_data` per declared dtype, and `docs/onnx-opset-gaps.md`
  documents the expanded supported-operator subset.
- **`tpt-cv-geo`.** PnP solver (`solvePnP` equivalent: DLT + Hartley
  normalization + Gauss-Newton refinement).
- **`tpt-cv-filter`.** Bilateral filter, median filter, Hough transform
  (line + circle), and public adaptive thresholding.
- **`tpt-cv-feature`.** Sparse Lucas-Kanade optical flow (`track_points`) and a
  `recover_pose_from_matches` convenience wrapper over the epipolar code.
- **`tpt-cv-core`.** YCbCr (BT.601) and CIE L\*a\*b\* (D65) color conversions.
- **Pipeline abstraction.** Declarative zero-copy `filter::pipeline`
  (`Pipeline`/`Stage`/`PipelineRunner`) with allocation-free ping-pong buffer
  reuse across repeated frames.
- **Model zoo.** Quantized INT8 ONNX fixtures catalogued in `docs/model-zoo.md`
  with executable known-answer graphs in `tests/model_zoo.rs`.

### Added (tooling & CI)
- `cargo doc --no-deps --workspace` CI job (warning-free docs enforced).
- CI pinned to MSRV (`1.85.0`) alongside `stable`; `wasm-demo` CI job runs
  `trunk build` for `document-scanner-wasm`; `publish-dry-run` CI job over the
  five published crates.
- `CODE_OF_CONDUCT.md`, `.github/ISSUE_TEMPLATE/`, `demos/defect-inspector`
  README, README comparison table vs. `image`/`imageproc`, and `docs/`
  starter-template + migration updates.

### Pending (external / blocked)
- `v1.0.0` tag and GitHub Pages demos require live-browser verification.

