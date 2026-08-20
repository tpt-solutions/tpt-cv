# tpt-cv-geo

Camera calibration, homography, epipolar geometry, and perspective warping for
the [`tpt-cv`](https://github.com/tpt-solutions/tpt-cv) computer-vision
framework.

`100% pure Rust`, `no_std`-capable, zero FFI, MIT **or** Apache-2.0. Built on
[`tpt-cv-core`](../tpt-cv-core). Ships its own tiny dense linear-algebra
helpers (`linalg`) so it pulls in **no** external matrix dependency.

## Why

Geometric vision is what turns 2D pixels into 3D understanding: stitching a
scanned document flat, reconstructing a camera's pose, or triangulating a scene
from two views. `tpt-cv-geo` provides the standard, well-tested algebraic tools
— homography (DLT), pinhole camera + lens distortion, Zhang camera calibration,
and the fundamental/essential matrix pipeline — all implemented from first
principles in pure Rust.

## Features

| Feature | Default | Description                              |
|---------|---------|------------------------------------------|
| `std`   | yes     | Standard-library support.               |
| `alloc` | yes     | Vector/box-based geometry utilities.     |

## Quick start

```rust
use tpt_cv_geo::homography::{estimate_homography, apply_homography};

// Four points mapped to themselves => identity homography.
let src = [[0.0f32, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
let dst = src;
let h = estimate_homography(&src, &dst).unwrap();
assert!((h[0] - 1.0).abs() < 1e-4 && (h[8] - 1.0).abs() < 1e-4);

// Apply it: a pure translation of (+5, +3) maps (2, 2) -> (7, 5).
let src = [[0.0f32, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
let dst = [[5.0, 3.0], [15.0, 3.0], [15.0, 13.0], [5.0, 13.0]];
let h = estimate_homography(&src, &dst).unwrap();
let p = apply_homography(&h, 2.0, 2.0);
assert!((p.0 - 7.0).abs() < 1e-3 && (p.1 - 5.0).abs() < 1e-3);
```

## What's inside

### `homography` — DLT estimation & application

`estimate_homography` / `estimate_homography_from_points` use the *normalized*
Direct Linear Transform (point sets are conditioned so the constraint matrix
is well scaled). Includes `apply_homography`, `compose_homography`,
`invert_homography`, and a degeneracy guard that rejects collinear/coincident
points.

### `camera` — pinhole model + lens distortion

`PinholeCamera` maps world points to pixels (`project` / `project_undistorted`)
with Brown–Conrady radial + tangential distortion. `unproject` recovers a world
ray. `Intrinsics` / `Distortion` / `look_at` round out a complete, dependency-
free camera model.

```rust
use tpt_cv_geo::camera::{PinholeCamera, Intrinsics};

let cam = PinholeCamera::new(Intrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0));
// A point straight ahead at z = 2 lands on the principal point.
let (u, v, vis) = cam.project(&[0.0, 0.0, 2.0]);
assert!(vis);
assert!((u - 320.0).abs() < 1e-3 && (v - 240.0).abs() < 1e-3);
```

### `calibrate` — Zhang camera calibration *(alloc)*

`calibrate` recovers intrinsics + a per-view rigid pose from a set of planar
pattern views (≥ 3). It uses the closed-form algebraic solution followed by a
metric-scale pin from the unit-norm rotation constraint. Returns a
`Calibration` with `rms_error` in pixels.

### `warp` — perspective warp & document rectification

`warp_perspective` maps a destination image back to the source via a
homography with bilinear sampling. `homography_quad_to_rect` /
`homography_rect_to_quad` compute the transform that flattens a detected
document quadrilateral into an axis-aligned rectangle — the core of a mobile
document scanner.

```rust
use tpt_cv_core::image::ImageBuf;
use tpt_cv_geo::warp::{warp_perspective, homography_quad_to_rect};

let mut src = ImageBuf::<u8, 1>::new(20, 20);
for y in 5..15 {
    for x in 5..15 {
        src.as_image_mut().set_pixel(x, y, tpt_cv_core::pixel::Pixel::new([255]));
    }
}
let quad = [[5.0f32, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0]];
let h = homography_quad_to_rect(&quad, 10.0, 10.0).unwrap();
let mut dst = ImageBuf::<u8, 1>::new(10, 10);
assert!(warp_perspective(&src.as_image(), &h, &mut dst.as_image_mut()));
assert_eq!(dst.as_image().pixel(5, 5).scalar(), 255);
```

### `epipolar` — fundamental & essential geometry

`estimate_fundamental_8point`, a RANSAC wrapper (`estimate_fundamental_ransac`)
with Sampson-distance inlier testing, `fundamental_to_essential`, and
`decompose_essential` (the four candidate `R,t` solutions). Calibration
operates in `f64` internally to preserve the ~12 orders of magnitude spanned by
the stacked constraint matrix.

### `linalg` — small dense linear algebra

`Mat3` / `Vec3` helpers: multiply, transpose, invert, one-sided-Jacobi
`svd_3x3`, shifted-inverse-iteration eigenvector extraction, least-squares, and
`AᵀA`. Just enough to support the geometry modules without an external crate.

## License

Dual-licensed under MIT OR Apache-2.0. Copyright (c) 2026 TPT Solutions.
See [LICENSE-MIT](../LICENSE-MIT) and [LICENSE-APACHE](../LICENSE-APACHE).
