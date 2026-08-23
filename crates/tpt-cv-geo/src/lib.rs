// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-cv-geo` — camera calibration, homography, and epipolar geometry.
//!
//! # Example
//!
//! ```
//! use tpt_cv_geo::homography::{estimate_homography, apply_homography};
//!
//! let src = [[0.0f32, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
//! let dst = [[5.0, 3.0], [15.0, 3.0], [15.0, 13.0], [5.0, 13.0]];
//! let h = estimate_homography(&src, &dst).unwrap();
//! let p = apply_homography(&h, 2.0, 2.0);
//! assert!((p.0 - 7.0).abs() < 1e-3 && (p.1 - 5.0).abs() < 1e-3);
//! ```

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(missing_docs)]
// Dense linear-algebra helpers in this crate index fixed-size matrices with
// explicit `i * 3 + j` loops; `needless_range_loop`/`manual_memcpy` fire on that
// idiomatic style, so they are allowed crate-wide.
#![allow(clippy::needless_range_loop)]
#![allow(clippy::manual_memcpy)]

extern crate alloc;

pub mod calibrate;
pub mod camera;
pub mod epipolar;
pub mod homography;
pub mod linalg;
pub mod pnp;
pub mod warp;

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;
    use tpt_cv_core::pixel::Pixel;

    #[test]
    fn homography_identity() {
        // Identity homography should map points to themselves
        let src = [[0.0f32, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let dst = src;
        let h = homography::estimate_homography(&src, &dst).unwrap();

        // Check it's close to identity
        assert!((h[0] - 1.0).abs() < 1e-5);
        assert!((h[4] - 1.0).abs() < 1e-5);
        assert!((h[8] - 1.0).abs() < 1e-5);
        for i in [1, 2, 3, 5, 6, 7] {
            assert!(h[i].abs() < 1e-5);
        }
    }

    #[test]
    fn homography_translation() {
        // Pure translation
        let src = [[0.0f32, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let dst = [[5.0f32, 3.0], [15.0, 3.0], [15.0, 13.0], [5.0, 13.0]];
        let h = homography::estimate_homography(&src, &dst).unwrap();

        // Apply to a test point
        let p = homography::apply_homography(&h, 2.0, 2.0);
        assert!((p.0 - 7.0).abs() < 1e-4);
        assert!((p.1 - 5.0).abs() < 1e-4);
    }

    #[test]
    fn warp_bilinear_identity() {
        let mut src = ImageBuf::<u8, 3>::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                src.as_image_mut()
                    .set_pixel(x, y, Pixel::new([x as u8 * 10, y as u8 * 10, 128]));
            }
        }

        let h = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut dst = ImageBuf::<u8, 3>::new(4, 4);
        assert!(warp::warp_perspective(
            &src.as_image(),
            &h,
            &mut dst.as_image_mut()
        ));

        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(
                    dst.as_image().pixel(x, y).channels,
                    src.as_image().pixel(x, y).channels
                );
            }
        }
    }

    #[test]
    fn warp_translation() {
        let mut src = ImageBuf::<u8, 1>::new(5, 5);
        src.as_image_mut().set_pixel(2, 2, Pixel::new([255]));

        // Translate by (1, 1) - maps dst (x,y) to src (x+1, y+1)
        // So src(2,2) appears at dst(1,1)
        let h = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let mut dst = ImageBuf::<u8, 1>::new(5, 5);
        assert!(warp::warp_perspective(
            &src.as_image(),
            &h,
            &mut dst.as_image_mut()
        ));

        // The pixel at src(2,2) should appear at dst(1,1)
        assert_eq!(dst.as_image().pixel(1, 1).scalar(), 255);
        assert_eq!(dst.as_image().pixel(2, 2).scalar(), 0);
    }
}
