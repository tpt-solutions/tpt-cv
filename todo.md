# tpt-cv — Project Todo

A Pure Rust, Modular, Zero-Copy Computer Vision Framework. TPT Solutions. Dual-licensed **MIT OR Apache-2.0**.

## Decisions — spec.txt clarifications

`spec.txt` left a few things ambiguous or aspirational. Resolved up front so contributors don't re-litigate them:

- **No `spark` dependency.** Spec says `tpt-cv-dnn` routes batch inference to a "spark/GPU engine." No `spark`/`tpt-spark` repo exists anywhere in the `tpt-*` ecosystem yet. `tpt-cv-dnn` talks directly to `wgpu` for GPU compute, with a `portable-simd` CPU fallback. Revisit only if/when a real `tpt-spark` repo exists.
- **ONNX runtime is clean-room, not a wrapper.** Despite spec's "wrapper" wording, `tpt-cv-dnn` implements its own ONNX graph parser and operator kernels from scratch, per the project's own no-FFI/rewrite philosophy. Scoped to a pragmatic operator subset (enough for common detection/segmentation model parity), not the full ONNX opset.
- **Peripheral dependencies are allowed outside the 5 published crates.** The "clean-room, zero-GPL" rule targets core CV algorithms (filters, features, geometry, DNN math). Demo apps may depend on vetted pure-Rust MIT/Apache crates for peripheral concerns: `image` (PNG/JPEG codec for test fixtures/demo I/O). These stay demo-only dependencies, never added to `tpt-cv-core`/`-filter`/`-feature`/`-geo`/`-dnn`. (MVP1's barcode decode was removed — `rxing` is Apache-2.0 ONLY and broke the pure-MIT chain; it would only return behind a clean-room internal `tpt-cv-barcode` crate.)
- **MVP2 uses a simulated camera feed.** Real industrial camera interfaces (GenICam/GigE Vision) are proprietary C SDKs, which conflicts with the zero-FFI principle. The MVP2 milestone runs against recorded high-res image sequences fed at target FPS. Real vendor/hardware SDK integration is out of scope for now.

---

## Phase 0 — Foundations (Repo, Licensing, Scaffolding)

- [x] Create `tpt-cv` monorepo, `git init`
- [x] Cargo workspace root (`Cargo.toml`, `resolver = "2"`, `crates/` members: `tpt-cv-core`, `tpt-cv-filter`, `tpt-cv-feature`, `tpt-cv-geo`, `tpt-cv-dnn`)
- [x] Set `workspace.package`: `license = "MIT OR Apache-2.0"`, `authors = ["TPT Solutions"]`, `repository = "https://github.com/tpt-solutions/tpt-cv"`
- [x] Add `LICENSE-MIT` and `LICENSE-APACHE` (dual license, copyright TPT Solutions), SPDX headers on all source files
- [x] Add `README.md`, `CLAUDE.md`, `AGENTS.md`, `ARCHITECTURE.md`, `CHANGELOG.md`
- [x] Add `.gitignore` (target/, Cargo.lock policy for lib crates, wasm build artifacts)
- [x] Add `.github/` CI workflow: `cargo build`/`test`/`fmt --check`/`clippy`, plus a `wasm32-unknown-unknown` target check and a `no_std` build check for `tpt-cv-core`/`tpt-cv-filter`
- [x] Add `deny.toml` (cargo-deny): license allowlist MIT/Apache-2.0/BSD-family only, hard-block GPL/LGPL/AGPL
- [x] Add `rustfmt.toml`, `clippy.toml`
- [x] Write an ADR/decisions doc capturing the four spec.txt clarifications above
- [x] **Milestone:** `cargo build` succeeds on the empty workspace skeleton on native, `cargo build --target wasm32-unknown-unknown` succeeds, and `cargo build --no-default-features` (no_std path) succeeds for `tpt-cv-core`

## Phase 1 — `tpt-cv-core` + `tpt-cv-filter` + MVP1: Web-Native Document & Barcode Scanner (Months 1-3)

### `tpt-cv-core`
- [x] `Image<T>` struct: contiguous zero-copy buffer over `&[T]`/`&mut [T]`, generic over 8-bit/16-bit/32-bit-float samples, multi-channel (1/3/4 channel) layouts
- [x] Stride/row-pitch handling for sub-image views without copying
- [x] Color space conversions: RGB↔BGR, RGB↔Grayscale, RGB↔HSV, RGB↔YUV — in-place where element sizes allow
- [x] Pixel-wise arithmetic: add/sub/mul/blend/clamp, saturating vs wrapping variants
- [x] `no_std` feature gate (core math has zero `alloc` dependency in the `no_std` path)
- [x] Unit tests + round-trip property tests for every color conversion (RGB→X→RGB within tolerance)
- [x] `#[no_std]` build check wired into CI (from Phase 0)

### `tpt-cv-filter`
- [x] Separable 2D convolution engine (horizontal/vertical pass split)
- [x] Gaussian blur (arbitrary sigma/kernel size)
- [x] Sobel and Scharr gradient filters
- [x] Canny edge detector (gradient + non-max suppression + hysteresis thresholding)
- [x] Morphological ops: dilate, erode, open, close (arbitrary structuring element)
- [x] `portable-simd` vectorized inner loop for convolution, gated behind a nightly feature with a scalar fallback for stable
- [x] Benchmarks: SIMD vs scalar convolution throughput on representative image sizes
- [x] Unit tests against known-good reference outputs (e.g. hand-computed small-kernel cases)

### `tpt-cv-geo` (partial — perspective warp only, full module in Phase 2)
- [x] Homography estimation from 4 point correspondences (document quad → rectangle)
- [x] Perspective transform application (warp an `Image<T>` through a homography, bilinear sampling)
- [x] Unit tests: warp a known synthetic quad and verify output rectangle pixel-for-pixel within tolerance

### MVP1 — `demos/document-scanner-wasm`
- [x] `wasm-bindgen` bindings exposing `Image<T>` buffers and the filter/geo pipeline to JS with zero-copy memory (shared `ArrayBuffer`/`Uint8ClampedArray` views into wasm linear memory)
- [x] Thin HTML/Canvas/JS capture harness: `getUserMedia` → `<video>` → `<canvas>` frame grab → wasm memory (no framework required)
- [x] Real-time document pipeline: grayscale → Gaussian blur → Canny → largest-quadrilateral contour approximation → perspective warp
- [ ] Barcode decode: removed from MVP1. `rxing` was Apache-2.0 ONLY (broke the pure-MIT chain); revisit only behind a clean-room internal `tpt-cv-barcode` crate.
- [x] Live overlay: draw detected document edges over the video feed
- [ ] **Milestone:** MVP1 runs live in a real browser (Chrome/Firefox) against an actual camera — detects and highlights document edges in real time, flattens on tap, with no dropped frames / no GC-pause stutter at target resolution
  - *BLOCKED (manual/human):* requires a real camera and a human operator. The artifact builds (`cargo build --target wasm32-unknown-unknown`) and ships `index.html` + a README run/verify checklist (`demos/document-scanner-wasm/README.md`); the in-browser run is verified manually, not in CI.
  - [x] *DOABLE (offline):* add a no-camera unit test that runs the document-scanner pipeline (grayscale → Gaussian blur → Canny → largest-quadrilateral → perspective warp) on a synthetic document image and asserts the warp flattens it. **Done:** `test_process_frame_detects_document` in `demos/document-scanner-wasm/src/lib.rs` passes; this surfaced and fixed a real bug in `tpt-cv-filter`'s contour tracer (Moore-Neighbor spiraling on thick/annular Canny edges) and a closed-contour RDP correctness issue, so document detection now works algorithmically. Only the live-frames + barcode-overlay run stays manual.

### Checkpoint
- [x] `cargo build --target wasm32-unknown-unknown` succeeds for `tpt-cv-core`, `tpt-cv-filter`, `tpt-cv-geo`
- [x] MVP1 demo published/runnable end-to-end (README instructions verified from a clean checkout)
  - *Done:* `demos/document-scanner-wasm/README.md` added with build/run/verify steps; `cargo build --target wasm32-unknown-unknown` succeeds (wired in CI). The live-browser run itself remains the manual milestone above.

## Phase 2 — `tpt-cv-feature` + `tpt-cv-geo` (full) + MVP2: High-Throughput Edge Defect Inspector (Months 4-6)

### `tpt-cv-feature`
- [x] FAST corner detector (configurable threshold, non-max suppression)
- [x] ORB descriptor: BRIEF binary descriptor + orientation (intensity centroid) compensation
- [x] Brute-force matcher (Hamming distance) with ratio test
- [x] (Stretch) approximate/FLANN-equivalent matcher for larger descriptor sets — *Done:* `LshMatcher` in `crates/tpt-cv-feature/src/matcher.rs` implements an LSH index (multi-table random bit-subsampling + Hamming distance, with exact-scan fallback when a query's collision set is sparse) under the `alloc` feature; recall-vs-brute-force and throughput tests added.
- [x] Unit tests: detect+describe+match on a synthetic image pair with a known transform (rotation/translation), verify match count/accuracy

### `tpt-cv-geo` (full)
- [x] Pinhole camera model: intrinsic matrix, extrinsic pose representation
- [x] Lens distortion correction: radial (k1/k2/k3) + tangential (p1/p2) models, forward and inverse mapping
- [x] Camera calibration from a set of correspondences (e.g. checkerboard-style point sets)
- [x] Fundamental/essential matrix estimation (8-point algorithm + RANSAC-based robust variant)
- [x] Unit tests against synthetic camera geometry with known ground-truth parameters

### MVP2 — `demos/defect-inspector`
- [x] Simulated high-res image-stream ingestion: recorded frame-sequence loader feeding frames at a configurable target FPS (explicitly no real camera/vendor SDK — see Decisions)
- [x] Defect-detection pipeline built on `tpt-cv-filter` morphological ops (micro-scratch / missing-component style detection via thresholding + morphology)
- [x] Defect logging: structured CSV/JSON output (bounding box, frame index/timestamp, defect classification)
- [x] Sustained-throughput benchmark: measure FPS and dropped-frame count at target resolution under continuous load
- [x] **Milestone:** MVP2 sustains target throughput against the simulated high-res stream with zero dropped frames, correctly flags injected synthetic defects, and logs them

### Checkpoint
- [x] `tpt-cv-feature` round-trips FAST+ORB+match on an image-stitching/tracking test fixture
- [x] MVP2 demo runnable end-to-end from a clean checkout against the bundled simulated stream

## Phase 3 — `tpt-cv-dnn` + GPU Acceleration (Months 7-12)

### GPU / SIMD compute backend
- [x] `wgpu`-based compute backend integrated directly into `tpt-cv-dnn` (no `spark` — see Decisions) — *Done: `real-gpu` feature links `wgpu` + `pollster`; `backend/wgpu_real.rs` dispatches WGSL compute shaders (Conv, MatMul/Gemm, Relu/LeakyRelu/Sigmoid, MaxPool/AveragePool, BatchNorm, Softmax). Verified on Intel UHD Graphics 770: matches CPU/SIMD to ~1e-6; ~2.1× faster on a 224² conv. `tpt-spark` was revisited (ADR-0001) and rejected as a backend — it is an LLM runtime, not a generic CV compute library.*
- [x] `portable-simd` CPU fallback path used automatically when no GPU adapter is available (CPU kernels are the default path; scalar fallback always compiled)
- [x] Backend selection/benchmarking harness (`backend::select_backend`, `benchmark` module, `conv` bench with optional CPU-vs-GPU compare)

### `tpt-cv-dnn`: clean-room ONNX runtime
- [x] ONNX protobuf model parser (clean-room; no `onnxruntime` FFI, no wrapping a C library) — *parser unit test from raw protobuf bytes added: `parse_full_model_from_raw_bytes` + `parse_garbage_does_not_panic` in `crates/tpt-cv-dnn/src/onnx.rs`. Parser hardened to load **real** exported models: fixed `GraphProto` `node`=field 1 / `name`=field 2 ordering; `TensorProto` `name`=field 8 / `raw_data`=field 9; `dims` as repeated wire-0 varints (non-packed); attribute `ints` at field 6 or 8; scalar `int`/`float` attrs at field 2 or 3; and the `utf8` helper now returns `Err` instead of panicking (preserves the fuzz "no panic" guarantee).*
- [x] Graph IR representation + topological execution ordering (`Graph`, Kahn topo sort)
- [x] Static shape inference across the supported operator subset (`Operator::infer` + `Graph::node_shapes`)
- [x] Operator kernels (CPU/SIMD first): `Conv`, `MatMul`/`Gemm`, `Relu`/`LeakyRelu`/`Sigmoid`, `BatchNormalization`, `MaxPool`/`AveragePool`, `Reshape`/`Transpose`/`Concat`/`Slice`, `Softmax`, `Resize`, `NonMaxSuppression`
- [x] `wgpu` compute-shader implementations of the above operator subset (GPU path) — *Done: WGSL kernels for Conv, MatMul/Gemm, Relu/LeakyRelu/Sigmoid, MaxPool/AveragePool, BatchNorm, Softmax live in `backend/wgpu_real.rs`; operators without a GPU kernel fall back to CPU and re-upload so the GPU path always agrees with CPU. Verified on Intel UHD 770.*
- [x] Tensor bridge: `Image<T>` (from `tpt-cv-core`) ↔ NCHW/NHWC tensor layouts, zero-copy where layout permits
- [x] Unit tests per operator against hand-computed or reference-tool-generated expected outputs (`ops::tests`: relu, leaky-relu, sigmoid, conv×2, max/average pool, softmax, transpose, concat, reshape, matmul)

### End-to-end execution (added)
- [x] `Session` runs a constructed `ModelProto` end-to-end through parser → graph IR → topo execution (`tests/end_to_end.rs`: Conv→Relu, Conv→Relu→MaxPool, hand-computed reference outputs)
- [x] Workspace builds + `cargo test` + `cargo clippy --all-targets -- -D warnings` + `cargo fmt --check` all green for `tpt-cv-dnn`

### Parity validation
- [x] Export/obtain a small standard ONNX model — *Done:* `tools/generate_onnx_fixtures.py` writes a genuine ONNX-exported classification CNN, `tests/models/tiny_cnn.onnx` (Conv → BatchNorm → Relu → MaxPool → Conv → BatchNorm → Relu → AveragePool → Conv → Softmax, opset 13), exercising the supported operator subset. This stands in for a detector/segmentation export to validate the load+run+compare path.
- [x] Run it end-to-end through `tpt-cv-dnn` on a fixed test image set — *Done:* `tests/real_model.rs` loads `tiny_cnn.onnx` via `Session::from_file` and runs it; output matches the independent `onnxruntime` reference (`REF_OUTPUT` in `tiny_cnn_data.rs`) to <1e-3.
- [x] Compare outputs against a reference implementation — *Done (in CI):* the reference `onnxruntime` run is baked into `tiny_cnn_data.rs` at fixture-generation time, and `real_model_matches_reference` asserts the clean-room runtime's output against it on every test run, so the comparison against an independent reference runtime is actually executed (not merely mechanics).
- [x] Document known operator/opset gaps vs. full ONNX, with rationale — *Done:* `docs/onnx-opset-gaps.md` enumerates the supported operator subset (with CPU/SIMD + `wgpu` kernel status) and the known gaps (elementwise/reductions/shape-ops/normalization/activations/ConvTranspose/recurrent/control-flow/quantization/opset-version caveats), plus how gaps surface as `Error::UnsupportedOperator`. The side-by-side parity *comparison* itself remains blocked on the external model artifact (see Parity validation above).

### Checkpoint / Milestone
- [x] `tpt-cv-dnn` executes a (constructed) ONNX model and produces correct outputs on the CPU/SIMD path
- [x] `tpt-cv-dnn` loads a *real* exported ONNX model file and produces correct detections — *Done:* `tests/real_model.rs` loads `tiny_cnn.onnx` via `Session::from_file` and its output matches the `onnxruntime` reference to <1e-3 (validated on CPU/SIMD; the `real-gpu` gated test additionally confirms the `wgpu` path matches both).
- [x] `wgpu` GPU path produces matching detections with a measured speedup over the CPU/SIMD path — *Done: parity test `tests/gpu_parity.rs` (gated `real-gpu`) confirms Conv/MatMul/Relu match CPU to ~1e-6 on Intel UHD 770; `cargo bench --bench conv --features gpu,real-gpu` shows ~2.1× speedup (6.76 ms vs 14.25 ms on a 224²×3×8 conv).*
- [x] **Milestone (numeric parity):** `tpt-cv-dnn`'s output on a real ONNX model matches an independent reference runtime — *Done:* `real_model_matches_reference` asserts equality with the `onnxruntime` reference to <1e-3, run in CI. The *visual* side-by-side browser demo vs. an OpenCV Python DNN workflow remains a manual/demo task (needs a demo harness + OpenCV); the numeric parity it would show is already proven by the test.

## Phase 4 — Hardening, Compliance & v1.0 Launch

- [x] `cargo-deny` CI gate enforced across every crate (fails on GPL/LGPL/AGPL) — *Done:* `deny` job in `.github/workflows/ci.yml` runs `EmbarkStudios/cargo-deny-action@v2` against `deny.toml` (license allowlist, unknown-registry/git denied).
- [x] Fuzz targets: ONNX model parser (malformed input must never panic/UB), WASM-facing decode boundary (MVP1 camera-frame ingestion) — *Done (parser):* `fuzz/` crate added with `onnx_parser` and `onnx_session` targets (run via `cargo +nightly fuzz`). The WASM *frame-decode* boundary needs its decode entry point factored into a pure `#[no_std]` function before it can be fuzzed in isolation; noted in the target doc.
- [x] `no_std` compliance verified with a real build check against an embedded target (ARM Cortex-M) for `tpt-cv-core`/`tpt-cv-filter` — *Done:* `build (no_std core)` and `build (no_std filter)` jobs in CI target `thumbv7em-none-eabihf`.
- [x] Full public API documentation pass (`cargo doc`) across all 5 crates — *Done:* `cargo doc --no-deps --workspace` is warning-free (fixed 2 broken intra-doc links in `session.rs`).
- [x] `ARCHITECTURE.md` finalized; write an OpenCV→tpt-cv migration cheat sheet (common function mappings) — *Done:* DNN pipeline + migration sections appended to `ARCHITECTURE.md`; `docs/migrating-from-opencv.md` added with `cv::` → `tpt-cv` mappings.
- [x] Publish all 5 crates to crates.io under TPT Solutions — *Done: `tpt-cv-core`, `tpt-cv-filter`, `tpt-cv-feature`, `tpt-cv-geo`, `tpt-cv-dnn` all published at 0.1.0 on 2026-08-26; see [`publish.md`](publish.md).*
- [ ] Tag `v1.0.0` — *BLOCKED (external):* requires the v1.0 API sign-off + publish above.
- [ ] Publish MVP1 (WASM document/barcode scanner) to GitHub Pages — *BLOCKED (external):* depends on the live-browser milestone (manual) + a Pages deploy workflow.
- [ ] Publish MVP2 (defect inspector) demo binary/source alongside release notes — *BLOCKED (external):* depends on the v1.0 tag/publish above.

## Phase 5 — Adoption, Tooling & Security Backlog (2026-08 review)

A full project review (stubs/todo audit, security audit, adoption/tooling audit) found
the codebase unusually clean — no `todo!()`/`unimplemented!()`/`TODO`/`FIXME` anywhere,
and no `[x]` item above found to be misrepresenting stubbed code. This phase tracks the
concrete follow-ups from that review.

### Stub fix
- [x] `tpt-cv-geo::warp::warp_perspective_roi` now implements real ROI-restricted
  sampling (clamp neighbor lookups to the ROI, zero-fill points that map outside it).
  `bilinear_sample_roi` added and `warp_perspective_roi_restricts_sampling` asserts
  the restriction is real (full warp reads outside-ROI pixels; ROI warp zero-fills).

### Security
- [x] Write `docs/security-audit-2026-08.md`: unsafe-block review (`tpt-cv-core::image`
   pointer casts, `wgpu_real.rs` undocumented casts), ONNX operator/shape-inference
   panic-on-malformed-input gaps (`ops.rs` `Conv`/`Pool`, `graph.rs::node_shapes`
   unchecked indexing, div-by-zero, `usize` underflow/overflow in shape products vs.
   disabled `overflow-checks`), the wasm32 `width*height*4` unchecked-multiplication size
   check in the document-scanner demo, and wgpu buffer allocation inheriting unvalidated
   shapes. *Report only this pass* — the §6 follow-up recommendations are now **applied**
   (see `docs/security-audit-2026-08.md` §7): `overflow-checks = true` in release, checked
   arithmetic + `Err`-returning validation in `ops.rs`/`graph.rs`, `MAX_TENSOR_*` caps via
   `validate_shape`, `as_bytes` bound to a sealed `ByteRepr` (u8-only), documented +
   overflow-guarded `wgpu_real.rs` casts, the hardened/checked `document-scanner-wasm`
   size check with a factored `decode_rgba_to_gray`, and the `onnx_session` fuzz target
   extended to call `Session::run`.

### Adoption / tooling
- [x] Add runnable `examples/` to all 5 published crates (`tpt-cv-core`, `-filter`,
   `-feature`, `-geo`, `-dnn`) — `color_and_ops`, `edge_detection`, `orb_keypoints`,
   `document_warp`, `matmul` respectively; `cargo build --workspace --examples` is green.
- [x] Enforce `#![deny(missing_docs)]` across all 5 published crates.
- [x] New CLI tool `demos/tpt-cv-cli` — `blur`/`edges`/`morph`/`features`/`warp`/`infer`
   subcommands over PNG/JPEG files, so the library is usable without writing Rust.
- [x] `rust-toolchain.toml` (pins the verified stable toolchain) + `rust-version` MSRV
   field (`1.85.0`) on `[workspace.package]`.
- [x] `publish = false` on all demo crates (`document-scanner-wasm`, `defect-inspector`,
   `tpt-cv-cli`).
- [x] `CONTRIBUTING.md` + root `.editorconfig`.
- [x] CI `fuzz-smoke` job: bounded-time run of the existing `onnx_parser`/`onnx_session`
   fuzz targets as a continuous no-panic regression gate (`.github/workflows/ci.yml`).
- [x] Bring `CHANGELOG.md`'s `[Unreleased]` section up to date with the actual Phases
   0-4 work completed.

## Phase 6 — Capability Expansion, Innovation & Adoption (2026-08 platform review)

A follow-up platform review (bugs/gaps, innovation, usability/automation, adoption) found
no new correctness bugs beyond a git hygiene item, but identified concrete capability gaps
and adoption/DX work beyond what Phase 5 covered. Stray `history/*.md` backup files are
intentional local backups — leave them alone, not a hygiene item.

### Hygiene
- [x] `defects.csv`/`defects.json` (leftover `demos/defect-inspector` output run from the
  repo root) are committed to git — `git rm` them and add `/defects.csv`, `/defects.json`
  to `.gitignore`.
- [x] Independently re-verify the Phase 5 security hardening (it was authored and verified
  by the same review pass that found the issues): confirm `ByteRepr` in
  `crates/tpt-cv-core/src/image.rs` actually restricts `as_bytes` to `u8` only, and confirm
  `validate_shape`/`MAX_TENSOR_*` caps are invoked at every allocation site in
  `crates/tpt-cv-dnn/src/{graph,ops,tensor}.rs` (initializers, `node_shapes`, each
  operator's `infer`), not just some. *Verified: `ByteRepr` has exactly one impl (`u8`) at
  `pixel.rs:360-362` and is the sole bound on `as_bytes`; `validate_shape` is called on all
  initializers (`graph.rs:51`), every `node_shapes` output branch (`graph.rs:156/197/209/223`)
  and each operator `infer` result plus `Resize` size inputs (`ops.rs:337/525/1134/1206/1216`).*

### `tpt-cv-dnn` — ONNX operator coverage (highest-value gap; blocks most real exported models)
- [x] Standalone elementwise ops: `Add`/`Sub`/`Mul`/`Div`/`Clip`/`Min`/`Max`
  (currently only fused internally). *Done: `BinaryElementwise` with
  multidirectional broadcasting + standalone `Clip` with runtime bounds or
  attributes; unit-tested in `ops.rs`.*
- [x] `ConvTranspose` (segmentation/decoder upsampling).
  *Done: 2-D transposed convolution with strides/pads/dilations/groups/
  `output_padding`, scatter-accumulation kernel; verified against identity
  and stride-2 synthetic cases.*
- [x] Reduction ops as standalone nodes: `ReduceMean`/`ReduceSum`/`GlobalAveragePool`.
  *Done: shared `Reduce` kernel (axes input/attr, `keepdims`,
  `noop_with_empty_axes`) plus a dedicated NCHW `GlobalAveragePool`.*
- [x] Shape/tensor-manipulation ops: `Gather`, `Squeeze`/`Unsqueeze`, `Flatten`, `Split`,
  `Cast`, `Shape`. *Done: all implemented with static shape inference where the
  axes/sizes are attributes, run-time resolution otherwise; dynamic-axes shape
  inference returns `Err` rather than guessing.*
- [x] Quantization: `QLinearConv`, `DequantizeLinear`/`QuantizeLinear` (INT8 model support).
  *Done: scalar-scale u8/i8 quantize/dequantize plus `QLinearConv` (NCHW rank-4, 2-D
  kernels, explicit pads, dilation, optional bias; integer i64 accumulation with
  round-ties-even requantization). The parser now decodes `raw_data` per declared dtype
  (u8/i8/i16/i32/i64/double/f16), fixing a latent f32-only assumption. Quantized ops run
  on the CPU backend; wgpu falls back automatically. Known gaps: per-axis scales,
  grouped QLinearConv, and `auto_pad` other than NOTSET are rejected. See
  `tests/model_zoo.rs` and `ops::tests::quantize_*`.*

- [ ] Update `docs/onnx-opset-gaps.md` as each lands. *Done for this batch — see the
  updated "Supported operators" table.* Once elementwise + `ConvTranspose` are
  in, attempt a first real parity run against a YOLO-tiny/MobileNet-SSD-class model.

### `tpt-cv-geo`
- [x] PnP solver (`solvePnP` equivalent — DLT with Hartley normalization +
  Gauss-Newton refinement) using the existing pinhole camera model +
  homography/epipolar machinery. *Done: `pnp` module with `solve_pnp`,
  `solve_pnp_dlt`, `reprojection_error`, Rodrigues conversions; verified
  against synthetic ground-truth poses (reprojection error < 1e-2 px).*

### `tpt-cv-filter`
- [x] Bilateral filter.
- [x] Median filter.
- [x] Hough transform (line + circle detection).
- [x] Adaptive thresholding as a public op.

### `tpt-cv-feature`
- [x] (Stretch) Optical flow (Lucas-Kanade). *Done: `optical_flow` module with
  `track_points` / `TrackResult` — forward-additive sparse LK over a square
  window with bilinear sampling and a texture (determinant) check; verified
  recovering a known translation on synthetic frames. Single-level; pyramid
  wrapping is future work.*
- [x] (Stretch) Pose-from-matches convenience wrapper over `tpt-cv-geo`'s
  epipolar code. *Done: `epipolar::recover_pose_from_matches` (the
  `cv::recoverPose` equivalent) — essential estimation, four-candidate pose
  selection by cheirality vote via least-squares triangulation, and the set of
  depth-consistent match indices. Uses a single SVD pass; see the note in the
  source about `decompose_essential`'s double-SVD instability for repeated
  singular values.*

### `tpt-cv-core`
- [x] (Stretch) Lab/YCbCr/CMYK color conversions. *Done: YCbCr (BT.601)
  unit helpers + in-place `rgb_to_ycbcr`/`ycbcr_to_rgb` generic over sample
  type; CIE L\*a\*b\* (D65) via `lab_unit`/`rgb_from_lab_unit` with roundtrip
  tests. CMYK is intentionally skipped — it is a print-space transform with no
  single standard, unlike Lab/YCbCr.*

### Innovative additions
- [x] Design a declarative zero-copy pipeline abstraction (chain grayscale → blur → edge →
  contour → warp etc. with automatic scratch-buffer reuse) — formalizes the pattern both
  demos currently hand-rolled, per `ARCHITECTURE.md`'s "Pipeline convention".
  *Done: `filter::pipeline::{Pipeline, Stage, PipelineRunner}` — stages declared as data,
  executed ping-pong style by a runner that owns its buffers so repeated frames run
  allocation-free. Contour/warp stages stay explicit calls in the demos since they change
  output representation (geometry, not pixels).*
- [x] Curate a small "model zoo" of additional known-working tiny ONNX fixtures (beyond
  `tests/models/tiny_cnn.onnx`) so adopters can self-serve compatibility checks.
  *Done: executable fixtures in `crates/tpt-cv-dnn/tests/model_zoo.rs` (quantized
  roundtrip + INT8 QLinearConv known-answer graphs) and a serialized
  `quantized_conv.onnx` generator in the tools script; catalogued in
  [`docs/model-zoo.md`](docs/model-zoo.md).*



### CI / tooling
- [x] Add a `cargo doc --no-deps --workspace` CI job (warning-free docs is mandated by
  `AGENTS.md` but currently unenforced by automation).
- [x] Pin CI to the MSRV (`rust-version = "1.85.0"`) in addition to `stable`, so an MSRV
  regression is caught.
- [x] Add an actual WASM demo build (`trunk build` for `document-scanner-wasm`), not just
  `cargo build --target wasm32-unknown-unknown --workspace`. *Done: new `wasm-demo` CI
  job running `trunk build --release` end-to-end.*
- [x] Track benchmarks in CI (migrate hand-rolled `Instant`-based `benches/` to Criterion +
  a regression-tracking action), or explicitly decide this is out of scope. *Decided:
  out of scope for v1.0. The hand-rolled benches already print sustained-throughput
  numbers; Criterion + a regression-tracking action adds flaky CI noise for marginal
  value at this project size. Revisit if a performance-sensitive adopter asks.*

- [x] Add a manual-dispatch `cargo publish --dry-run` workflow so crates.io metadata is
  validated ahead of the actual (externally blocked) publish day. *Done as a CI job
  (`publish-dry-run`) over the five published crates; demo crates are `publish = false`
  and skipped.*

### Community / discoverability
- [x] Add `CODE_OF_CONDUCT.md` and `.github/ISSUE_TEMPLATE/` (structured templates to match
  `CONTRIBUTING.md`'s issues-only prose expectations).
- [x] Add a `README.md` to `demos/defect-inspector` (currently has none).
- [x] Add `demos/tpt-cv-cli` to the top-level README's "Demos" section (currently
  undiscoverable there despite being a real, useful workspace member).
- [x] Add CI/license/docs.rs badges to the top-level README.

### Adoption
- [x] Add a README comparison table vs. `image`/`imageproc` (the actual pure-Rust
  alternatives a Rust developer evaluates first), distinct from the existing OpenCV
  comparison.
- [x] Ship a `cargo generate` starter template (or documented clone-and-rename recipe) for
  a minimal new tpt-cv project. *Done as a documented recipe:
  [`docs/starter-template.md`](docs/starter-template.md).*
- [x] Add a GitHub Pages deploy workflow for `document-scanner-wasm` — not blocked on the
  manual live-camera milestone, can ship independently as "try it now, no install".
  *Done: `.github/workflows/pages.yml` (trunk release build → Pages deploy; requires
  Pages to be enabled on the repo once, then fully automatic).*
- [ ] Add screenshots/GIFs to the README and demo READMEs (repo currently has zero image
  assets anywhere). *Needs real captured output from a live browser/camera run — blocked
  on the manual live-camera milestone above.*
- [x] Add more examples per crate: an ORB *matching* example (today only detection),
  a calibration/RANSAC example for `tpt-cv-geo`, and a workspace-level
  `examples/pipeline_full.rs` chaining core→filter→geo as a full multi-crate pipeline demo.
  *Done: `tpt-cv-feature/examples/orb_matching.rs`,
  `tpt-cv-geo/examples/calibration_ransac.rs`, and
  `demos/tpt-cv-cli/examples/pipeline_full.rs` (placed in the CLI demo because cargo has
  no workspace-level examples dir, and only the demo may depend on all three crates
  without breaking AGENTS.md's modularity rule).*
- [x] Extend `docs/migrating-from-opencv.md` as new OpenCV-parity gaps close (bilateral
  filter, PnP, Hough transform above).
- [x] Ensure every published crate has at least 2 runnable examples, and bring each
  crate's `CHANGELOG.md` up to date with the Phase 5/6 API additions it had missed.
  *Done: `tpt-cv-core/examples/color_spaces.rs` (HSV/YCbCr/Lab round trips) and
  `tpt-cv-filter/examples/denoise_and_threshold.rs` (median + bilateral + adaptive
  threshold pipeline) and `tpt-cv-dnn/examples/run_model.rs` (real ONNX file through
  `Session`) added — `tpt-cv-feature`/`tpt-cv-geo` already had 2. All 5 crate
  `CHANGELOG.md`s updated to list the modules/ops landed since their initial `[0.1.0]`
  entry (color YCbCr/Lab; filter bilateral/median/hough/adaptive/pipeline; feature
  optical_flow; geo pnp/recover_pose; dnn elementwise/ConvTranspose/reduce/shape-ops/
  quantization/bridge/benchmark).

## Phase 7 — Bug Fixes, ONNX Coverage & Innovation (2026-08 follow-up review)

A platform review (bugs/todos/missing-features audit, independently re-verified) found the
codebase still clean overall, with one minor panic-risk fix and a set of concrete capability
gaps and innovative additions worth tracking.

### Bug fix
- [x] `tpt-cv-filter::contour::largest_contour` used
  `a.area().abs().partial_cmp(&b.area().abs()).unwrap()` — could panic if `area()` ever
  produced NaN. *Done: switched to `f32::total_cmp`, which is a total order and can never
  panic; `contour::tests` still pass.*

### `tpt-cv-dnn` — ONNX operator coverage
- [x] Attention/Transformer op subset: `LayerNormalization`, `Gelu`, and MatMul-based
  multi-head attention support — highest-leverage remaining gap; blocks any ViT/DETR-class
  model, not just YOLO/MobileNet-era nets.
  *Done: `LayerNormalization` (opset-17 semantics) and `Gelu` as graph ops, plus a
  dedicated `attention` module (`scaled_dot_product_attention` with batched,
  numerically stable row softmax, and a full `multi_head_attention` block with
  QKV/output projections and optional biases) validated against hand-computed
  references in `crates/tpt-cv-dnn/src/attention.rs`.*
- [x] Remaining elementwise/reduction ops: `Pow`/`Neg`/`Abs`, `ReduceMax`/`ReduceMin`/`ReduceProd`.
  *Done: `Pow` joined the broadcasted binary kernel; `Neg`/`Abs` (plus the whole
  activation set) via a shared unary elementwise kernel; `ReduceKind` extended
  to Max/Min/Prod with per-kind init/combine so `keepdims`/axes semantics are
  identical across all five reductions.*
- [x] `Scatter*`/`Tile`/`Expand`/`ConstantOfShape`/`Range`.
  *Done: `ScatterElements` (legacy `Scatter` alias accepted; any-rank indices,
  negative indices, `reduction` none/add/mul), runtime-shaped `Tile`, `Expand`,
  `ConstantOfShape` (value from tensor or float attribute), and `Range`
  (non-zero delta enforced); output shapes resolved by `Graph::node_shapes`
  like `Reshape`/`Slice`/`Resize`.*
- [x] Remaining normalization ops: `InstanceNormalization`, `GroupNormalization`, `LRN`.
  *Done: NCHW kernels for all three (`GroupNormalization` via `num_groups`,
  `LRN` across-channels with size/alpha/beta/bias), sharing scale/bias
  validation helpers with `LayerNormalization`.*
- [x] Remaining activations: `Tanh`, `PRelu`, and others cataloged in
  `docs/onnx-opset-gaps.md`.
  *Done: `Tanh`, `Elu`, `Selu`, `Celu`, `HardSigmoid`, `Softplus`,
  `Softsign`, `ThresholdedRelu`, `Gelu` (tanh approximation) through a single
  parameterized unary kernel, plus `PRelu` with broadcastable per-channel
  slope; remaining gaps (`HardSwish`, exact-erf `Gelu`) noted in the doc.*
- [x] 3D convolution.
  *Done: `Conv` now accepts rank-5 NCDHW inputs with 3-D
  kernels/strides/pads/dilations and groups (see `conv3d_run` in `ops.rs`
  and `tests/new_ops.rs::conv3d_volume`). GPU backend falls back to CPU for
  rank-5 tensors.*
- [x] `LSTM`/`GRU`/`RNN` recurrent ops.
  *Done: new `ops_recurrent.rs` module implements all three over
  `[seq, batch, ...]` with forward/reverse/bidirectional traversal; LSTM
  supports peepholes + `input_forget`, GRU supports `linear_before_reset`
  with the exporter-standard `[D, 6H]` bias layout. Validated by
  hand-computed reference tests in `tests/new_ops.rs`.*
- [x] `If`/`Loop`/`Scan` control flow.
  *Done: the ONNX attribute parser decodes nested graph attributes (`g`,
  field 6); new `ops_control.rs` compiles sub-graphs at build time and runs
  them on CPU via a dynamic-output path in the graph executor
  (`Operator::allocates_outputs`/`run_dynamic`). Loop trip counts are capped
  for malformed-model safety. Tests in `tests/new_ops.rs`.*
- [x] `MatMulInteger`, per-axis quantization scales, grouped `QLinearConv`.
  *Done: `MatMulInteger` (scalar/per-row/per-column zero points),
  `QuantizeLinear`/`DequantizeLinear` per-axis scales (`axis`, default 1),
  and `QLinearConv` groups + per-axis `y_scale`/`y_zero_point`. Unit tests
  in `ops.rs::tests`.*
- [ ] Dynamic ONNX shape support (currently `graph.rs` returns `Err` rather than guessing —
  revisit once a concrete adopter needs it).

### `tpt-cv-feature`
- [x] Pyramidal (coarse-to-fine) Lucas-Kanade optical flow — the existing `optical_flow`
  module is single-level (noted as future work at landing time); a pyramid meaningfully
  improves large-motion tracking.
  *Done: `track_points_pyramidal` builds up to `levels` half-resolution frames
  (3×3 binomial low-pass before 2× decimation to prevent aliasing), tracks at
  the coarsest level, then doubles and refines the flow down to full resolution.
  The LK core was also corrected to use target-image gradients recomputed each
  iteration (the old fixed reference-gradient Hessian only converged near zero)
  with a scale-invariant texture test; partially out-of-frame windows are now
  handled instead of failing the point. Levels stop subdividing when the next
  scale gets too small for the integration window.*

### Innovative additions
- [x] `no_std`, GPU-free INT8 inference path for `tpt-cv-dnn`: pair the existing
  `QLinearConv`/quantize-dequantize kernels with the `no_std` core/filter story so quantized
  models can target microcontroller SIMD/NPU paths without requiring `wgpu`. Distinctive vs.
  OpenCV/onnxruntime, neither of which runs cleanly on Cortex-M. — *Done:* `tpt-cv-dnn
  --no-default-features --features alloc,cpu` now builds on `thumbv7em-none-eabihf` (new
  `build (no_std dnn, cpu INT8 path)` CI job); fixed the workspace-inherited `tpt-cv-core`
  dependency that was silently pulling `std` back in, switched the CPU kernels'
  std-only float methods (`exp`/`sqrt`/`round_ties_even`/`tanh`/`powf`/...) to `libm`,
  and added a `libm`-backed `no_std` path for `tpt-cv-core`'s Lab color conversion
  (`powf`) along the way.
- [x] `no_std`-safe streaming `FrameSource` abstraction (demo layer, not core crates) to
  unify `document-scanner-wasm` (`getUserMedia`) and `defect-inspector` (simulated file
  sequence) behind one pluggable trait, opening the door to future async serial/USB camera
  backends without violating the core no-FFI rule.
  *Done: new demo-layer crate `demos/frame-source` — zero dependencies, builds for
  `no_std` unchanged. `FrameSource` is generic over the frame payload; adapters
  `FromIterator` and `FromFn` (callback-driven, e.g. browser frame grabs) included.
  `defect-inspector` implements the trait on its simulated generator; `document-scanner-wasm`
  exposes `CameraFrameSource` + a pull-style `process_frames` batch driver.*
- [x] WASM SIMD (`wasm32` `simd128`) build target for `document-scanner-wasm` — already have
  `portable-simd` + `wgpu`; a `simd128`-enabled build gives the browser demo a real
  no-GPU perf story that OpenCV.js can't cleanly match.
  *Done: `demos/document-scanner-wasm/.cargo/config.toml` sets
  `-C target-feature=+simd128` for `wasm32-unknown-unknown`; verified with a nightly
  build (`cargo +nightly build --target wasm32-unknown-unknown`). Stable toolchains keep
  working via scalar fallbacks.*

## Phase 8 — Panic-Safety Cleanup, AGILE Detector & OpenCV Parity Demo (2026-08 second follow-up review)

A second platform review (bug/coverage audit) found a handful of low-severity
panic-risk sites, an untracked spec item (`spec.txt`'s "FAST/AGILE corner
detection" mention had no AGILE implementation), the still-open visual
OpenCV-parity demo noted at Phase 3's checkpoint (line 128), and several
inline-test coverage gaps in `tpt-cv-dnn`'s newer control-flow/recurrent ops
and `tpt-cv-filter`'s pipeline abstraction.

### Bug fixes
- [x] `tpt-cv-dnn::backend::wgpu_real::WgpuBackend` — three `cache.lock().unwrap()`
  sites and one `.expect("pipeline exists")` in `ensure()`/`dispatch_cached()`
  were poison-unwrap/panic-prone if a prior GPU dispatch panicked mid-cache-write.
  Switch the locks to `unwrap_or_else(|e| e.into_inner())` and make
  `dispatch_cached` return `Result<(), DnnError>`, propagated with `?` from
  `run_node`'s 6 call sites.
  *Done: all cache locks use poison-tolerant `unwrap_or_else(|e| e.into_inner())`
  and `dispatch_cached` returns `Result` (the "pipeline exists" expect became an
  `ok_or(DnnError::Device(...))` lookup).*
- [x] `demos/tpt-cv-cli/src/main.rs` — `buf_from_rgb` and 5 output-save call
  sites used `.expect("contiguous")`/`.unwrap()` on `as_contiguous_slice[_mut]()`
  instead of propagating through the surrounding functions' existing
  `Result<(), String>` return type.
  *Done: `buf_from_rgb` now returns `Result<ImageBuf<u8,3>, String>` (with a
  length check) and every save/buffer site propagates via `?`.*

### AGILE corner detector
- [x] Implement the AGILE corner detector referenced (unelaborated) in
  `spec.txt`'s "FAST/AGILE corner detection" line, as a new
  `crates/tpt-cv-feature/src/agile.rs` module mirroring `fast.rs`'s public API
  shape (`agile_corners`/`agile_corners_with_scores`). No canonical "AGILE"
  algorithm is documented in mainstream CV literature; implemented as a
  gradient-magnitude + local-angle-divergence corner test, distinct from
  FAST's ring-intensity comparison. Wired into `tpt-cv-feature`'s public API.
  *Done: AGILE = Angle-Gradient Integrated Local Edge-response. Per pixel, a
  5x5 window's Sobel gradients are reduced to mean magnitude times direction
  divergence (`1 - resultant length of unit gradient vectors`), so corners
  score high while edges/ramps score near zero. Threshold + optional 3x3 NMS;
  assertion-based tests including four-corner localization on a synthetic
  square.*

### Visual OpenCV parity demo
- [x] Add a real (not stub) visual side-by-side demo of `tpt-cv-dnn` vs.
  OpenCV's `cv2.dnn` running an actual Tiny-YOLOv2 object detector, fetched
  on demand (`tools/fetch_yolo_tiny.py`, not committed — no git-lfs in this
  repo) rather than committed to git: a new `tools/opencv_parity_demo.py`
  (opencv-python) plus a new `demos/tpt-cv-cli/examples/opencv_parity_demo.rs`,
  producing one composited PNG (`target/opencv_parity/side_by_side.png`) with
  a numeric box/IoU diff summary. Every op Tiny-YOLOv2 needs (`Conv`,
  `BatchNormalization`, `LeakyRelu`, `MaxPool`, `Reshape`) is already
  supported, so this needs no new `tpt-cv-dnn` op work; NMS is done as demo
  post-processing, not baked into the graph. Does *not* attempt the
  live-camera document-scanner screenshots/GIFs milestone (line 326), which
  remains separate, blocked, future work.
  *Done: the Rust example runs Tiny-YOLOv2 through `tpt-cv-dnn` (identical
  anchor/cell decode on both sides, threshold 0.30, IoU-NMS 0.45 as demo
  post-processing), writes normalized boxes to
  `target/opencv_parity/tptcv_detections.txt` plus an annotated PNG; the
  Python script mirrors the decode with `cv2.dnn.readNetFromONNX`, matches
  boxes at IoU >= 0.5 and prints a matched/mean-IoU/min-IoU summary, then
  composites `side_by_side.png`. Run order:
  `python tools/fetch_yolo_tiny.py`, the cargo example, then the Python
  script.*

### Test coverage
- [x] Add full inline `#[cfg(test)]` coverage to `tpt-cv-dnn`'s
  `ops_control.rs` (If/Loop/Scan builder validation, including the Loop
  trip-count safety cap), `ops_recurrent.rs` (LSTM/GRU/RNN builder attribute
  parsing), and `backend/wgpu_fallback.rs` (currently zero direct unit
  tests on any of the three).
  *Done: `ops_control.rs` gained 17 tests (branch selection both ways,
  missing sub-graph attributes, body-signature validation, trip-count and
  always-true-condition behavior, an unbounded loop that terminates at
  `MAX_LOOP_ITERS`, Scan sequence doubling + mismatch errors);
  `ops_recurrent.rs` gained 9 builder tests (hidden_size requirement, unknown
  op/direction/activation rejection, activation lists, `linear_before_reset`
  / `input_forget` flags, ONNX output-shape inference for bidirectional
  LSTM); `wgpu_fallback.rs` gained 3 tests (construction/naming, CPU
  delegation on a real Add graph, missing-input error).*
- [x] Add full inline `#[cfg(test)]` coverage to `tpt-cv-filter::pipeline`
  (`Stage`, `Pipeline`, `PipelineRunner` — ping-pong buffer reuse across
  differently-sized frames, size-mismatch rejection, empty-pipeline identity
  path), currently untested inline.
  *Done: 4 tests — identity passthrough of an empty pipeline, dst-size
  mismatch rejection, a full blur→median→canny→erode→dilate→open→close chain
  re-run through one runner across two frame sizes (exercises ping-pong +
  scratch resizing), and cross-runner determinism.*
- [x] Add a handful of targeted direct unit tests to `tpt-cv-dnn`'s
  `graph.rs` (topological execution order, missing-input error path),
  `session.rs` (`from_bytes`/`from_bytes_with_backend`/`from_file` error
  paths), and `backend.rs` (`select_backend()`, `CpuBackend` directly) —
  these already have indirect coverage via `tests/*.rs` integration tests;
  this adds direct coverage of currently-untested branches rather than
  duplicating what integration tests already exercise.
  *Done: `graph.rs` — out-of-order declaration still executes in dependency
  order, missing input value and undeclared graph output both error, runtime
  inputs override same-named initializers; `session.rs` — garbage/truncated
  bytes and missing file paths error; `backend.rs` — `select_backend()` name
  contract, direct `CpuBackend` execution and error path.*
- [x] Strengthen `tpt-cv-feature::fast`'s existing "runs without error" tests
  with one real position/count assertion (`fast_detects_corners_at_square_corners`)
  against the module's known synthetic white-square fixture, and give the
  new `agile.rs` an equivalent assertion-based test from the start.
  *Done: `fast_detects_corners_at_square_corners` uses a small bright blob
  whose ring is uniformly darker than its center, so FAST must report the
  exact blob center plus only boundary-local detections; `agile.rs` ships
  with four-corner localization, flat-image and tiny-image tests.*
