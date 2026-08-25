# MVP1 — Web-Native Document Scanner (WASM)

Real-time document-edge detection + perspective flatten, running
entirely in the browser via WebAssembly. No server, no camera SDK — the page
captures frames from `getUserMedia` and runs the `tpt-cv` pipeline over wasm
linear memory with zero-copy.

## Build & run

Requires the Rust `wasm32-unknown-unknown` target and [`trunk`](https://trunkrs.dev/):

```sh
rustup target add wasm32-unknown-unknown
cargo install trunk
cd demos/document-scanner-wasm
trunk serve
```

### WASM SIMD (`simd128`)

This demo ships a `.cargo/config.toml` that enables the `simd128`
target feature, so the `portable-simd` fast paths in `tpt-cv-core` /
`tpt-cv-filter` compile down to WebAssembly 128-bit SIMD instructions — a
real no-GPU performance story that OpenCV.js can't cleanly match.
`portable-simd` is nightly-only, so build with:

```sh
cargo +nightly build --target wasm32-unknown-unknown
```

Stable toolchains still work via the always-present scalar fallbacks
(the config's `target-feature` is simply ignored there).

### Frame ingestion

Frames enter the pipeline through the shared demo-layer
[`frame-source`](../frame-source) crate (`CameraFrameSource`, a pull-style
adapter over the JS frame-grab callback). See `frame_source::FrameSource`
for plugging in other backends (recorded sequences, future serial/USB
transports).


Open the printed `http://127.0.0.1:8080` URL. Allow camera access when prompted.

## What it does

1. `getUserMedia` → `<video>` → per-frame `<canvas>` grab into a shared wasm buffer.
2. Pipeline: grayscale → Gaussian blur → Canny → largest-quadrilateral contour →
   perspective warp (`tpt-cv-filter` + `tpt-cv-geo`).
3. Live overlay of detected document edges.

## Manual verification checklist

The automated CI only builds the wasm artifact. The following require a human with
a real camera and a printed document, and are verified manually:

- [ ] Detects and highlights document edges in real time (no dropped frames).
- [ ] Flattens the document on tap via perspective warp.
- [ ] No GC-pause stutter at target resolution.

> Per `docs/adr/0001-spec-clarifications.md`, real industrial camera SDKs are out
> of scope; this demo uses the browser `getUserMedia` feed only.
