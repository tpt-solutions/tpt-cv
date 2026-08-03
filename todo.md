# tpt-cv — Project Todo

A Pure Rust, Modular, Zero-Copy Computer Vision Framework. TPT Solutions. Dual-licensed **MIT OR Apache-2.0**.

## Decisions — spec.txt clarifications

`spec.txt` left a few things ambiguous or aspirational. Resolved up front so contributors don't re-litigate them:

- **No `spark` dependency.** Spec says `tpt-cv-dnn` routes batch inference to a "spark/GPU engine." No `spark`/`tpt-spark` repo exists anywhere in the `tpt-*` ecosystem yet. `tpt-cv-dnn` talks directly to `wgpu` for GPU compute, with a `portable-simd` CPU fallback. Revisit only if/when a real `tpt-spark` repo exists.
- **ONNX runtime is clean-room, not a wrapper.** Despite spec's "wrapper" wording, `tpt-cv-dnn` implements its own ONNX graph parser and operator kernels from scratch, per the project's own no-FFI/rewrite philosophy. Scoped to a pragmatic operator subset (enough for common detection/segmentation model parity), not the full ONNX opset.
- **Peripheral dependencies are allowed outside the 5 published crates.** The "clean-room, zero-GPL" rule targets core CV algorithms (filters, features, geometry, DNN math). Demo apps may depend on vetted pure-Rust MIT/Apache crates for peripheral concerns: `image` (PNG/JPEG codec for test fixtures/demo I/O), `rxing`/`rqrr` (barcode symbology decode for MVP1). These stay demo-only dependencies, never added to `tpt-cv-core`/`-filter`/`-feature`/`-geo`/`-dnn`.
- **MVP2 uses a simulated camera feed.** Real industrial camera interfaces (GenICam/GigE Vision) are proprietary C SDKs, which conflicts with the zero-FFI principle. The MVP2 milestone runs against recorded high-res image sequences fed at target FPS. Real vendor/hardware SDK integration is out of scope for now.

---

## Phase 0 — Foundations (Repo, Licensing, Scaffolding)

- [ ] Create `tpt-cv` monorepo, `git init`
- [ ] Cargo workspace root (`Cargo.toml`, `resolver = "2"`, `crates/` members: `tpt-cv-core`, `tpt-cv-filter`, `tpt-cv-feature`, `tpt-cv-geo`, `tpt-cv-dnn`)
- [ ] Set `workspace.package`: `license = "MIT OR Apache-2.0"`, `authors = ["TPT Solutions"]`, `repository = "https://github.com/tpt-solutions/tpt-cv"`
- [ ] Add `LICENSE-MIT` and `LICENSE-APACHE` (dual license, copyright TPT Solutions), SPDX headers on all source files
- [ ] Add `README.md`, `CLAUDE.md`, `AGENTS.md`, `ARCHITECTURE.md`, `CHANGELOG.md`
- [ ] Add `.gitignore` (target/, Cargo.lock policy for lib crates, wasm build artifacts)
- [ ] Add `.github/` CI workflow: `cargo build`/`test`/`fmt --check`/`clippy`, plus a `wasm32-unknown-unknown` target check and a `no_std` build check for `tpt-cv-core`/`tpt-cv-filter`
- [ ] Add `deny.toml` (cargo-deny): license allowlist MIT/Apache-2.0/BSD-family only, hard-block GPL/LGPL/AGPL
- [ ] Add `rustfmt.toml`, `clippy.toml`
- [ ] Write an ADR/decisions doc capturing the four spec.txt clarifications above
- [ ] **Milestone:** `cargo build` succeeds on the empty workspace skeleton on native, `cargo build --target wasm32-unknown-unknown` succeeds, and `cargo build --no-default-features` (no_std path) succeeds for `tpt-cv-core`

## Phase 1 — `tpt-cv-core` + `tpt-cv-filter` + MVP1: Web-Native Document & Barcode Scanner (Months 1-3)

### `tpt-cv-core`
- [ ] `Image<T>` struct: contiguous zero-copy buffer over `&[T]`/`&mut [T]`, generic over 8-bit/16-bit/32-bit-float samples, multi-channel (1/3/4 channel) layouts
- [ ] Stride/row-pitch handling for sub-image views without copying
- [ ] Color space conversions: RGB↔BGR, RGB↔Grayscale, RGB↔HSV, RGB↔YUV — in-place where element sizes allow
- [ ] Pixel-wise arithmetic: add/sub/mul/blend/clamp, saturating vs wrapping variants
- [ ] `no_std` feature gate (core math has zero `alloc` dependency in the `no_std` path)
- [ ] Unit tests + round-trip property tests for every color conversion (RGB→X→RGB within tolerance)
- [ ] `#[no_std]` build check wired into CI (from Phase 0)

### `tpt-cv-filter`
- [ ] Separable 2D convolution engine (horizontal/vertical pass split)
- [ ] Gaussian blur (arbitrary sigma/kernel size)
- [ ] Sobel and Scharr gradient filters
- [ ] Canny edge detector (gradient + non-max suppression + hysteresis thresholding)
- [ ] Morphological ops: dilate, erode, open, close (arbitrary structuring element)
- [ ] `portable-simd` vectorized inner loop for convolution, gated behind a nightly feature with a scalar fallback for stable
- [ ] Benchmarks: SIMD vs scalar convolution throughput on representative image sizes
- [ ] Unit tests against known-good reference outputs (e.g. hand-computed small-kernel cases)

### `tpt-cv-geo` (partial — perspective warp only, full module in Phase 2)
- [ ] Homography estimation from 4 point correspondences (document quad → rectangle)
- [ ] Perspective transform application (warp an `Image<T>` through a homography, bilinear sampling)
- [ ] Unit tests: warp a known synthetic quad and verify output rectangle pixel-for-pixel within tolerance

### MVP1 — `demos/document-scanner-wasm`
- [ ] `wasm-bindgen` bindings exposing `Image<T>` buffers and the filter/geo pipeline to JS with zero-copy memory (shared `ArrayBuffer`/`Uint8ClampedArray` views into wasm linear memory)
- [ ] Thin HTML/Canvas/JS capture harness: `getUserMedia` → `<video>` → `<canvas>` frame grab → wasm memory (no framework required)
- [ ] Real-time document pipeline: grayscale → Gaussian blur → Canny → largest-quadrilateral contour approximation → perspective warp
- [ ] Barcode decode integration: `rxing` (1D symbologies + QR fallback) and/or `rqrr` (QR-focused), wired as a demo-only dependency, not in `tpt-cv-core`/`-filter`/`-geo`
- [ ] Live overlay: draw detected document edges and decoded barcode payload over the video feed
- [ ] **Milestone:** MVP1 runs live in a real browser (Chrome/Firefox) against an actual camera — detects and highlights document edges in real time, flattens on tap, decodes a printed barcode, with no dropped frames / no GC-pause stutter at target resolution

### Checkpoint
- [ ] `cargo build --target wasm32-unknown-unknown` succeeds for `tpt-cv-core`, `tpt-cv-filter`, `tpt-cv-geo`
- [ ] MVP1 demo published/runnable end-to-end (README instructions verified from a clean checkout)

## Phase 2 — `tpt-cv-feature` + `tpt-cv-geo` (full) + MVP2: High-Throughput Edge Defect Inspector (Months 4-6)

### `tpt-cv-feature`
- [ ] FAST corner detector (configurable threshold, non-max suppression)
- [ ] ORB descriptor: BRIEF binary descriptor + orientation (intensity centroid) compensation
- [ ] Brute-force matcher (Hamming distance) with ratio test
- [ ] (Stretch) approximate/FLANN-equivalent matcher for larger descriptor sets
- [ ] Unit tests: detect+describe+match on a synthetic image pair with a known transform (rotation/translation), verify match count/accuracy

### `tpt-cv-geo` (full)
- [ ] Pinhole camera model: intrinsic matrix, extrinsic pose representation
- [ ] Lens distortion correction: radial (k1/k2/k3) + tangential (p1/p2) models, forward and inverse mapping
- [ ] Camera calibration from a set of correspondences (e.g. checkerboard-style point sets)
- [ ] Fundamental/essential matrix estimation (8-point algorithm + RANSAC-based robust variant)
- [ ] Unit tests against synthetic camera geometry with known ground-truth parameters

### MVP2 — `demos/defect-inspector`
- [ ] Simulated high-res image-stream ingestion: recorded frame-sequence loader feeding frames at a configurable target FPS (explicitly no real camera/vendor SDK — see Decisions)
- [ ] Defect-detection pipeline built on `tpt-cv-filter` morphological ops (micro-scratch / missing-component style detection via thresholding + morphology)
- [ ] Defect logging: structured CSV/JSON output (bounding box, frame index/timestamp, defect classification)
- [ ] Sustained-throughput benchmark: measure FPS and dropped-frame count at target resolution under continuous load
- [ ] **Milestone:** MVP2 sustains target throughput against the simulated high-res stream with zero dropped frames, correctly flags injected synthetic defects, and logs them

### Checkpoint
- [ ] `tpt-cv-feature` round-trips FAST+ORB+match on an image-stitching/tracking test fixture
- [ ] MVP2 demo runnable end-to-end from a clean checkout against the bundled simulated stream

## Phase 3 — `tpt-cv-dnn` + GPU Acceleration (Months 7-12)

### GPU / SIMD compute backend
- [ ] `wgpu`-based compute backend integrated directly into `tpt-cv-dnn` (no `spark` — see Decisions)
- [ ] `portable-simd` CPU fallback path used automatically when no GPU adapter is available
- [ ] Backend selection/benchmarking harness (CPU vs GPU path, same model/input, compare outputs + timing)

### `tpt-cv-dnn`: clean-room ONNX runtime
- [ ] ONNX protobuf model parser (clean-room; no `onnxruntime` FFI, no wrapping a C library)
- [ ] Graph IR representation + topological execution ordering
- [ ] Static shape inference across the supported operator subset
- [ ] Operator kernels (CPU/SIMD first): `Conv`, `MatMul`/`Gemm`, `Relu`/`LeakyRelu`/`Sigmoid`, `BatchNormalization`, `MaxPool`/`AveragePool`, `Reshape`/`Transpose`/`Concat`/`Slice`, `Softmax`, `Resize`, `NonMaxSuppression`
- [ ] `wgpu` compute-shader implementations of the above operator subset (GPU path)
- [ ] Tensor bridge: `Image<T>` (from `tpt-cv-core`) ↔ NCHW/NHWC tensor layouts, zero-copy where layout permits
- [ ] Unit tests per operator against hand-computed or reference-tool-generated expected outputs

### Parity validation
- [ ] Export/obtain a small standard ONNX object-detection model (e.g. a YOLO-tiny or MobileNet-SSD variant)
- [ ] Run it end-to-end through `tpt-cv-dnn` on a fixed test image set
- [ ] Compare outputs against a reference implementation (e.g. OpenCV's DNN module or a Python `onnxruntime` run) on the same model/images
- [ ] Document known operator/opset gaps vs. full ONNX, with rationale

### Checkpoint / Milestone
- [ ] `tpt-cv-dnn` loads the real ONNX model and produces correct detections on the CPU/SIMD path
- [ ] `wgpu` GPU path produces matching detections with a measured speedup over the CPU/SIMD path
- [ ] **Milestone:** side-by-side parity demo (input image → `tpt-cv-dnn` detections) vs. a basic OpenCV Python DNN workflow on the same model/image, achieving comparable results

## Phase 4 — Hardening, Compliance & v1.0 Launch

- [ ] `cargo-deny` CI gate enforced across every crate (fails on GPL/LGPL/AGPL or unlisted licenses)
- [ ] Fuzz targets: ONNX model parser (malformed input must never panic/UB), WASM-facing decode boundary (MVP1 camera-frame ingestion)
- [ ] `no_std` compliance verified with a real build check against an embedded target (ARM Cortex-M or RISC-V) for `tpt-cv-core`/`tpt-cv-filter`
- [ ] Full public API documentation pass (`cargo doc`) across all 5 crates
- [ ] `ARCHITECTURE.md` finalized; write an OpenCV→tpt-cv migration cheat sheet (common function mappings)
- [ ] Publish all 5 crates to crates.io under TPT Solutions
- [ ] Tag `v1.0.0`
- [ ] Publish MVP1 (WASM document/barcode scanner) to GitHub Pages
- [ ] Publish MVP2 (defect inspector) demo binary/source alongside release notes
