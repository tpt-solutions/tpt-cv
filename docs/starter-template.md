# Starting a new project with `tpt-cv`

There is no `cargo generate` template published yet; until one ships, use this
documented clone-and-rename recipe to bootstrap a minimal, idiomatic `tpt-cv`
project in under a minute.

## Option A — plain `cargo new` (recommended)

```sh
cargo new my-vision-app
cd my-vision-app
cargo add tpt-cv-core tpt-cv-filter
```

Then wire the destination-buffer convention into `src/main.rs`:

```rust
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Minimal tpt-cv pipeline: blur + Canny over a synthetic frame.

use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;
use tpt_cv_filter::conv::gaussian_blur;
use tpt_cv_filter::conv::Border;
use tpt_cv_filter::edge::canny;

fn main() {
    // In a real app, decode a file with the `image` crate and view its
    // samples zero-copy via `Image::from_slice`.
    let mut src = ImageBuf::<u8, 1>::new(320, 240);
    for y in 0..240 {
        for x in 0..320 {
            let v = if (x / 20 + y / 20) % 2 == 0 { 220 } else { 30 };
            src.as_image_mut().set_pixel(x, y, Pixel::new([v]));
        }
    }

    // Reuse these buffers across frames — the pipeline is allocation-free.
    let mut blurred = ImageBuf::<u8, 1>::new(320, 240);
    let mut edges = ImageBuf::<u8, 1>::new(320, 240);

    gaussian_blur(&src.as_image(), 1.2, 3, &mut blurred.as_image_mut(), Border::Replicate);
    canny(&blurred.as_image(), 40.0, 120.0, 1.2, &mut edges.as_image_mut());
    let edge_pixels: usize = (0..240usize)
        .map(|y| edges.as_image().row(y).iter().filter(|&&v| v == 255).count())
        .sum();
    println!("edge pixels: {edge_pixels}");
}
```

Run it: `cargo run`.

## Option B — clone-and-rename a demo

The demos are small, complete applications and make better skeletons if you
want file I/O or a CLI from day one:

```sh
git clone https://github.com/tpt-solutions/tpt-cv
cp -r tpt-cv/demos/tpt-cv-cli my-vision-app
cd my-vision-app
# Edit Cargo.toml: change `name`, drop `publish = false` and the
# `version.workspace = true` / `*.workspace = true` lines (they only resolve
# inside the tpt-cv workspace), and point `tpt-cv-*` dependencies at crates.io
# versions instead of `{ workspace = true }`.
```

## Picking crates

| You need… | Add… |
|---|---|
| Buffers, color conversion, pixel math | `tpt-cv-core` |
| Blur/edges/morphology/contours/Hough | `tpt-cv-filter` |
| FAST corners, ORB, matching | `tpt-cv-feature` |
| Warp, calibration, PnP, epipolar | `tpt-cv-geo` |
| ONNX model inference | `tpt-cv-dnn` |

For `no_std` targets use `default-features = false` and enable `alloc` if you
need heap-backed buffers:

```toml
[dependencies]
tpt-cv-core = { version = "0.1", default-features = false }
tpt-cv-filter = { version = "0.1", default-features = false, features = ["alloc"] }
```
