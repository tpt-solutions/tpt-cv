# tpt-cv

A pure-Rust, modular, zero-copy computer vision framework.

`tpt-cv` is a ground-up rewrite of core computer vision paradigms. It is a modular,
dependency-light alternative to OpenCV that runs on desktop, embedded/no_std targets,
WebAssembly, and GPUs (via `wgpu`).

## Why

OpenCV is a 3-million-line C++ monolith: CMake hell, system dependency conflicts,
a sprawling API, and practically impossible to deploy to the web or bare-metal edge
devices. `tpt-cv` is memory-safe, permissively licensed, and universally deployable.

## Core design principles

- **100% pure Rust & no_std capable** — zero C/C++ FFI. Core math runs on bare-metal
  microcontrollers and in WebAssembly.
- **Zero-copy & data-oriented** — images are contiguous, cache-friendly slices of
  memory; operations run in-place or via streaming iterators.
- **Modular over monolithic** — compile only what you need. Edge detection doesn't
  require the 3D or DNN modules.
- **SIMD & GPU accelerated** — `portable-simd` on CPU with a `wgpu` GPU compute path.
- **Strict MIT/Apache-2.0** — clean-room implementations of standard algorithms;
  zero GPL/LGPL/AGPL code or dependencies.

## Crates

| Crate | Description |
|-------|-------------|
| [`tpt-cv-core`](crates/tpt-cv-core) | Zero-copy image buffers, color spaces, pixel math (`no_std`) |
| [`tpt-cv-filter`](crates/tpt-cv-filter) | Convolutions, blurs, edge detection, morphological ops |
| [`tpt-cv-feature`](crates/tpt-cv-feature) | Keypoint detection (FAST, ORB), descriptors, matching |
| [`tpt-cv-geo`](crates/tpt-cv-geo) | Camera calibration, homography, epipolar geometry |
| [`tpt-cv-dnn`](crates/tpt-cv-dnn) | Clean-room ONNX inference runtime, CPU SIMD + `wgpu` GPU |

## Demos

- [`document-scanner-wasm`](demos/document-scanner-wasm) — web-native real-time
  document & barcode scanner (WASM).
- [`defect-inspector`](demos/defect-inspector) — high-throughput edge defect
  inspector over a simulated industrial image stream.

## Quick start

```sh
cargo build --release
cargo test --workspace
```

WASM demo (requires [`wasm-pack`](https://rustwasm.github.io/wasm-pack/) and
[`trunk`](https://trunkrs.dev/)):

```sh
cd demos/document-scanner-wasm
trunk serve
```

## Roadmap / status

See [`todo.md`](todo.md) and [`CHANGELOG.md`](CHANGELOG.md).

## License

Dual-licensed under MIT OR Apache-2.0. Copyright (c) 2026 TPT Solutions.
See [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE).
