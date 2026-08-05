# MVP1 — Web-Native Document & Barcode Scanner (WASM)

Real-time document-edge detection + perspective flatten + barcode decode, running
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

Open the printed `http://127.0.0.1:8080` URL. Allow camera access when prompted.

## What it does

1. `getUserMedia` → `<video>` → per-frame `<canvas>` grab into a shared wasm buffer.
2. Pipeline: grayscale → Gaussian blur → Canny → largest-quadrilateral contour →
   perspective warp (`tpt-cv-filter` + `tpt-cv-geo`).
3. Barcode decode (`rxing`/`rqrr`, demo-only dependency).
4. Live overlay of detected document edges and decoded payload.

## Manual verification checklist

The automated CI only builds the wasm artifact. The following require a human with
a real camera and a printed document/barcode, and are verified manually:

- [ ] Detects and highlights document edges in real time (no dropped frames).
- [ ] Flattens the document on tap via perspective warp.
- [ ] Decodes a printed barcode (1D or QR).
- [ ] No GC-pause stutter at target resolution.

> Per `docs/adr/0001-spec-clarifications.md`, real industrial camera SDKs are out
> of scope; this demo uses the browser `getUserMedia` feed only.
