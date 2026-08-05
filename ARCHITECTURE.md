# tpt-cv Architecture

This document describes the overall architecture of `tpt-cv`, the crate layout, and
the data-flow conventions that keep the framework zero-copy and modular.

## Crate layout

```
tpt-cv/
├── crates/
│   ├── tpt-cv-core       # Zero-copy image buffers, color spaces, pixel math (no_std)
│   ├── tpt-cv-filter     # Convolutions, blurs, edge detection, morphological ops
│   ├── tpt-cv-feature    # Keypoint detection (FAST, ORB), descriptors, matching
│   ├── tpt-cv-geo        # Camera calibration, homography, epipolar geometry
│   └── tpt-cv-dnn        # Clean-room ONNX inference, CPU SIMD + wgpu GPU
├── demos/
│   ├── document-scanner-wasm  # MVP1: web-native doc & barcode scanner
│   └── defect-inspector       # MVP2: high-throughput edge defect inspector
└── docs/adr/            # Architecture Decision Records
```

### Dependency direction

Each crate depends only on `tpt-cv-core` (and crates to its left). There are no
upward or cyclic dependencies. `tpt-cv-dnn` integrates with `wgpu` directly and does
**not** depend on `spark` (see `docs/adr/0001-spec-clarifications.md`).

```
tpt-cv-core
    ├── tpt-cv-filter
    │       └── tpt-cv-feature
    ├── tpt-cv-geo
    └── tpt-cv-dnn
```

## Core abstractions

### `Image<T>` (tpt-cv-core)

The fundamental buffer type. It is a contiguous slice of sample values with explicit
width/height and a sample stride, so sub-image views (ROIs, non-contiguous regions)
are represented without copying. Multi-channel layouts (1/3/4 channels) are expressed
by `Pixel<T, C>` with the samples stored interleaved.

### Pipeline convention

Operations take an `&Image` / `&mut Image` and write results into a caller-provided
destination buffer. This keeps the pipeline allocation-free: a demo reuses a fixed set
of scratch buffers for the whole frame loop, so there are no per-frame allocations and
no GC pauses in the WASM demo.

## Feature gating

- `no_std` is the default compilation surface for `tpt-cv-core` and `tpt-cv-filter`;
  `std` (and `alloc`) is feature-gated and enabled by default for desktop convenience.
- `portable-simd` is a nightly-only feature; all SIMD code has a scalar fallback that
  is used on stable.

## License compliance

Every source file carries an SPDX header. Dependencies are restricted to the
MIT/Apache-2.0/BSD/Zlib family by `deny.toml`; GPL/LGPL/AGPL is hard-blocked.

## Data tensors and the DNN pipeline

`tpt-cv-dnn` keeps activations in a dense, C-contiguous `Tensor` of `f32`
(`crate::tensor::Tensor`). `Image<T>` from `tpt-cv-core` is bridged to NCHW/NHWC
tensors via `crate::bridge` with zero-copy when the layout permits.

The inference path is:

```
ONNX bytes ──▶ onnx::parse_model ──▶ Graph (static shape inference + Kahn topo sort)
                                        │
                                        ▼
                            Session::run(inputs) ──▶ operator kernels (CPU/SIMD, GPU via wgpu)
```

The ONNX decoder is hand-written (`onnx.rs`, no `protobuf`/`onnx` FFI) and is the
untrusted-input boundary — malformed bytes must return `DnnError`, never panic.
Backend selection is via `backend::select_backend`, defaulting to `CpuBackend`
with a scalar fallback, and `WgpuBackend` when the `gpu` feature is enabled.

## OpenCV migration

For teams porting existing OpenCV pipelines, see
[`docs/migrating-from-opencv.md`](docs/migrating-from-opencv.md) for a
function-by-function mapping and the key convention differences (RGB vs BGR,
destination-out buffers, generic sample types).

## Document history

See `CHANGELOG.md` for version history and `docs/adr/` for decision records.
