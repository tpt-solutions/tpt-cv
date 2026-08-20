# tpt-cv-filter

Convolutions, blurs, edge detection, gradients, morphology, contours, and
SIMD acceleration for the
[`tpt-cv`](https://github.com/tpt-solutions/tpt-cv) computer-vision framework.

`100% pure Rust`, `no_std`-capable, zero FFI, MIT **or** Apache-2.0. Built on
[`tpt-cv-core`](../tpt-cv-core).

## Why

Filtering is the workhorse of nearly every CV pipeline, but it is usually where
allocations and copies sneak in. Every kernel here takes a caller-provided
destination buffer (and scratch where needed) so a streaming pipeline never
allocates per frame. The `alloc`-gated convenience wrappers (Gaussian blur,
Canny) allocate their scratch internally so they "just work" when `alloc` is
available.

## Features

| Feature         | Default | Description                                                        |
|-----------------|---------|--------------------------------------------------------------------|
| `std`           | yes     | Enables `std` plumbing in convenience paths.                       |
| `alloc`         | yes     | Owned buffers + Canny / Gaussian blur / contour utilities.         |
| `portable-simd` | no      | Nightly-only SIMD fast path for convolution. Scalar fallback always present. |

## Quick start

```rust
use tpt_cv_core::image::ImageBuf;
use tpt_cv_filter::conv::{convolve_separable, Border};

// A flat 3×3 image of 7s. An identity (center-tap) kernel passes it through.
let src = ImageBuf::<u8, 1>::with_value(3, 3, 7);
let mut dst = ImageBuf::<u8, 1>::new(3, 3);
let mut scratch = ImageBuf::<f32, 1>::new(3, 3);

let ok = convolve_separable(
    &src.as_image(),
    &[0.0, 1.0, 0.0],           // 1D kernel
    &mut dst.as_image_mut(),
    &mut scratch.as_image_mut(),
    Border::Replicate,
);
assert!(ok);
assert_eq!(dst.as_image().pixel(1, 1).scalar(), 7);
```

## What's inside

### `conv` — separable convolution & Gaussian blur

A 2D convolution is split into a horizontal + vertical pass, costing
`O(2N)` multiply-adds per pixel instead of `O(N²)` for an `N`-tap kernel.
`convolve_separable` needs an intermediate `f32` scratch buffer sized like the
image. `gaussian_blur` / `gaussian_kernel` allocate internally (require
`alloc`). `Border` controls out-of-bounds handling: `Replicate`, `Reflect`,
`Zero`.

### `gradient` — Sobel / Scharr

`sobel_x`, `sobel_y`, `sobel`, `scharr`, and `gradient_magnitude` produce
signed `f32` gradients so orientation information is preserved. Operate on
grayscale (`C = 1`) images and never allocate.

### `edge` — Canny *(alloc)*

`canny` runs the full pipeline: Gaussian blur → Sobel magnitude/angle →
non-maximum suppression → double-threshold hysteresis. `low`/`high` are the
hysteresis thresholds on the 0–255 gradient scale; `sigma` drives the blur
radius. Output is a 0/255 binary edge map.

```rust
use tpt_cv_core::image::ImageBuf;
use tpt_cv_filter::edge::canny;

// A sharp left/right step should produce a vertical edge line.
let mut src = ImageBuf::<u8, 1>::new(8, 8);
for y in 0..8 {
    for x in 0..8 {
        let v = if x < 4 { 0 } else { 255 };
        src.as_image_mut().set_pixel(x, y, tpt_cv_core::pixel::Pixel::new([v]));
    }
}
let mut dst = ImageBuf::<u8, 1>::new(8, 8);
assert!(canny(&src.as_image(), 50.0, 150.0, 1.0, &mut dst.as_image_mut()));

// The column of the step (x = 3 or 4) lights up; far columns stay 0.
assert_eq!(dst.as_image().pixel(0, 0).scalar(), 0);
assert!(dst.as_image().pixel(3, 4).scalar() == 255);
```

### `morphology` — erode / dilate / open / close

Binary flat structuring elements (`Kernel::Cross`, `Kernel::Square`) over
grayscale (`C = 1`) images with caller-provided scratch — zero allocation.

### `contour` — contours & polygon approximation *(alloc)*

`find_contours` (Suzuki–Abe border following), `approx_poly_dp` (Ramer–Douglas–
Peucker), `largest_contour`, `is_quadrilateral`, and `order_quad_points` — the
building blocks for document-quadrilateral detection.

### `simd` — SIMD-accelerated convolution

`convolve_x_f32_valid` exposes the vectorized horizontal convolution inner loop
(`portable-simd`, nightly). The scalar path is used automatically when the
width is not a multiple of the SIMD lane count, so the two implementations
agree exactly. `uses_simd()` reports which path is active.

## `no_std` / WASM

`conv`, `gradient`, `morphology`, and `simd` are `no_std`-friendly (they only
need `alloc` for the scratch-free callers). `edge` and `contour` require
`alloc`. The whole crate compiles to `wasm32-unknown-unknown`.

## License

Dual-licensed under MIT OR Apache-2.0. Copyright (c) 2026 TPT Solutions.
See [LICENSE-MIT](../LICENSE-MIT) and [LICENSE-APACHE](../LICENSE-APACHE).
