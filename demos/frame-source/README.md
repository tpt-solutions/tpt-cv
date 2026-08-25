# frame-source

Demo-layer streaming `FrameSource` abstraction shared by the `tpt-cv` demos.
Dual-licensed MIT OR Apache-2.0.

This crate is deliberately **dependency-free** (not even `tpt-cv-core`) and
`no_std`-safe: the [`FrameSource`] trait is generic over the per-frame
payload, so each demo feeds its native representation through it:

| Demo | Backend | Frame type |
| --- | --- | --- |
| `document-scanner-wasm` | browser `getUserMedia` → canvas grab (via a callback) | raw RGBA bytes |
| `defect-inspector` | procedural simulated camera feed | grayscale `ImageBuf<f32, 1>` |
| future backends | recorded sequences, async serial/USB cameras | anything |

## Usage

```rust
use frame_source::{FrameSource, FromFn};

let mut frames_seen = 0u32;
let mut src = FromFn::new(move || {
    frames_seen += 1;
    if frames_seen <= 3 { Some(frames_seen) } else { None }
});
while src.next_frame().is_some() {}
```

Adapters provided:
- [`FromIterator`] — wrap any iterator;
- [`FromFn`] — wrap a callback (`FnMut() -> Option<Frame>`) for
  platform-driven sources such as browser animation frames.

[`FrameSource`]: src/lib.rs
