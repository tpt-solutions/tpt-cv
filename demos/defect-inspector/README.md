# defect-inspector demo

High-throughput edge-defect inspection over a **simulated industrial camera
stream**: recorded high-resolution frames are fed at target FPS through the
same pipeline a real inspector cell would run (grayscale → Gaussian blur →
adaptive threshold → morphology → contour extraction → defect classification),
with structured CSV/JSON logging of every defect found and a
sustained-throughput benchmark mode.

> Per [`docs/adr/0001-spec-clarifications.md`](../../docs/adr/0001-spec-clarifications.md),
> MVP2 uses a simulated feed; real GenICam/GigE Vision SDKs are proprietary C,
> which conflicts with this repo's zero-FFI principle.

## Run

```sh
# Synthetic-stream inspection: [frames] [target_fps] [width] [height]
cargo run --release -p defect-inspector -- 120 30.0 640 480
```

The demo generates a synthetic high-resolution frame stream (simulating the
recorded camera feed), runs the inspection pipeline at the target frame rate,
and writes structured per-frame results to `defects.csv` / `defects.json` in
the working directory; both are git-ignored.

## Notes

- Demo-only dependency: uses `image` for PNG/JPEG decoding. The underlying
  pipeline is pure `tpt-cv-core` + `tpt-cv-filter` — no codec code leaks into
  the published crates.
- This crate is `publish = false`; it exists to exercise the workspace crates
  end-to-end at production frame sizes.
