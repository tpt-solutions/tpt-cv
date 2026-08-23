# ADR 0001 — spec.txt Clarifications

- **Status:** Accepted
- **Date:** 2026-08-04
- **Related:** `todo.md` (Decisions section)

## Context

`spec.txt` left several points ambiguous or aspirational. Without resolution,
contributors would re-litigate them. This ADR records the four clarifications.

## Decision 1: No `spark` dependency

`spec.txt` routes batch inference in `tpt-cv-dnn` to a "spark/GPU engine." No
`spark`/`tpt-spark` repo existed in the `tpt-*` ecosystem at the time. `tpt-cv-dnn`
therefore talks directly to `wgpu` for GPU compute, with a `portable-simd` CPU
fallback. Revisit only if/when a real `tpt-spark` repo exists.

### Revisit (2026-08-06)

A `tpt-solutions/tpt-spark` repo now exists. On inspection it is a **local LLM
chat runtime** (GGUF + wgpu/WGSL compute shaders, Tauri v2 frontend), not a
generic GPU compute library — it exposes no API to run arbitrary CV/ONNX compute
kernels. It is therefore **not** a suitable backend for `tpt-cv-dnn`'s operator
subset, and the original decision is upheld: `tpt-cv-dnn` continues to integrate
`wgpu` directly. The `wgpu` GPU backend (`backend/wgpu_real.rs`) is now wired
behind the `real-gpu` feature (links `wgpu` + `pollster`) and is verified working
on an Intel UHD Graphics 770 adapter, matching the CPU/SIMD path to ~1e-6 with a
measured speedup.

## Decision 2: ONNX runtime is clean-room, not a wrapper

Despite spec.txt's "wrapper" wording, `tpt-cv-dnn` implements its own ONNX graph
parser and operator kernels from scratch, consistent with the project's no-FFI /
rewrite philosophy. Scoped to a pragmatic operator subset sufficient for common
detection/segmentation model parity, not the full ONNX opset.

## Decision 3: Peripheral dependencies allowed outside the 5 published crates

The clean-room, zero-GPL rule targets core CV algorithms (filters, features,
geometry, DNN math). Demo apps may depend on vetted pure-Rust MIT/Apache crates for
peripheral concerns: `image` (PNG/JPEG codec for fixtures/demo I/O). These stay
demo-only dependencies and are never added to `tpt-cv-core`/`-filter`/`-feature`/`-geo`/`-dnn`.
(MVP1's barcode decode was removed — `rxing` is Apache-2.0 ONLY and broke the pure-MIT
chain; it would only return behind a clean-room internal `tpt-cv-barcode` crate.)

## Decision 4: MVP2 uses a simulated camera feed

Real industrial camera interfaces (GenICam/GigE Vision) are proprietary C SDKs,
conflicting with the zero-FFI principle. MVP2 runs against recorded high-resolution
image sequences fed at a target FPS. Real vendor/hardware SDK integration is out of
scope.

## Consequences

- `tpt-cv-dnn` owns a `wgpu` integration layer; dependency graph is cleaner.
- ONNX support is a pragmatic subset; parity is validated against a reference
  implementation and gaps are documented.
- Demo crates may add peripheral dependencies without touching published crates.
- MVP2 hardware integration can be added later behind a trait without breaking the
  demo pipeline.
