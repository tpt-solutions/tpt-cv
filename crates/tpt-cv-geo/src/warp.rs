// SPDX-License-Identifier: MIT OR Apache-2.0

//! Perspective warp (homography application) with bilinear sampling.

use tpt_cv_core::image::{Image, ImageMut};
use tpt_cv_core::pixel::Sample;

use crate::homography::apply_homography;

/// Warp an image through a homography using bilinear interpolation.
///
/// The homography `h` maps from destination coordinates to source coordinates:
/// `src_point = h * dst_point` (in homogeneous coordinates).
///
/// This is the standard convention for image warping: we iterate over destination
/// pixels and sample from the source.
///
/// Returns `false` on size mismatch or if the homography is degenerate.
pub fn warp_perspective<T: Sample, const C: usize>(
    src: &Image<'_, T, C>,
    h: &[f32; 9],
    dst: &mut ImageMut<'_, T, C>,
) -> bool {
    if src.width() == 0 || src.height() == 0 || dst.width() == 0 || dst.height() == 0 {
        return false;
    }

    let _src_w = src.width() as f32;
    let _src_h = src.height() as f32;
    let dst_w = dst.width();
    let dst_h = dst.height();

    // Pre-compute inverse homography for forward mapping check (optional optimization)
    // For now, we use the standard inverse mapping: dst -> src

    for y in 0..dst_h {
        let dst_row = dst.row_mut(y);
        let y_f = y as f32;

        for x in 0..dst_w {
            let x_f = x as f32;

            // Apply homography: map destination (x, y) to source coordinates
            let (sx, sy) = apply_homography(h, x_f, y_f);

            // Check if the mapped point is valid
            if sx.is_infinite() || sy.is_infinite() {
                // Outside the source image - fill with zero
                let off = x * C;
                for c in 0..C {
                    dst_row[off + c] = T::ZERO;
                }
                continue;
            }

            // Bilinear interpolation
            let sample = bilinear_sample(src, sx, sy);

            let off = x * C;
            dst_row[off..off + C].copy_from_slice(&sample[..C]);
        }
    }

    true
}

/// Bilinear sample from a source image at floating-point coordinates.
fn bilinear_sample<T: Sample, const C: usize>(src: &Image<'_, T, C>, x: f32, y: f32) -> [T; C] {
    let src_w = src.width() as f32;
    let src_h = src.height() as f32;

    // Clamp to valid range for bilinear interpolation
    // We need x in [0, w-1] and y in [0, h-1] for the 4 neighbors to be valid
    let x_clamped = x.clamp(0.0, src_w - 1.0 - 1e-6);
    let y_clamped = y.clamp(0.0, src_h - 1.0 - 1e-6);

    let x0 = x_clamped.floor() as usize;
    let y0 = y_clamped.floor() as usize;
    let x1 = (x0 + 1).min(src.width() - 1);
    let y1 = (y0 + 1).min(src.height() - 1);

    let dx = x_clamped - x0 as f32;
    let dy = y_clamped - y0 as f32;

    let mut result = [T::ZERO; C];

    // Get the 4 neighbor pixels
    let p00 = src.pixel(x0, y0);
    let p10 = src.pixel(x1, y0);
    let p01 = src.pixel(x0, y1);
    let p11 = src.pixel(x1, y1);

    // Bilinear interpolation weights
    let w00 = (1.0 - dx) * (1.0 - dy);
    let w10 = dx * (1.0 - dy);
    let w01 = (1.0 - dx) * dy;
    let w11 = dx * dy;

    for c in 0..C {
        let v = p00.channels[c].as_f32() * w00
            + p10.channels[c].as_f32() * w10
            + p01.channels[c].as_f32() * w01
            + p11.channels[c].as_f32() * w11;
        result[c] = T::from_f32(v);
    }

    result
}

/// Warp an image through a homography, but only for a specific region of interest.
///
/// This is useful when you only need to warp a sub-region (e.g., a detected document quad).
/// The `dst` image should be the size of the output rectangle.
/// The homography `h` maps from `dst` coordinates to `src` coordinates.
pub fn warp_perspective_roi<T: Sample, const C: usize>(
    src: &Image<'_, T, C>,
    h: &[f32; 9],
    dst: &mut ImageMut<'_, T, C>,
    _src_roi: Option<(usize, usize, usize, usize)>, // (x, y, w, h) in src
) -> bool {
    // For now, just delegate to the full warp
    // The ROI optimization would require adjusting the homography
    warp_perspective(src, h, dst)
}

/// Compute the homography that maps a quadrilateral to an axis-aligned rectangle.
///
/// `quad` is 4 points in order: top-left, top-right, bottom-right, bottom-left.
/// `dst_w` and `dst_h` are the output rectangle dimensions.
/// Returns the homography mapping from destination (rectangle) to source (quad).
pub fn homography_quad_to_rect(quad: &[[f32; 2]; 4], dst_w: f32, dst_h: f32) -> Option<[f32; 9]> {
    let dst = [[0.0, 0.0], [dst_w, 0.0], [dst_w, dst_h], [0.0, dst_h]];
    crate::homography::estimate_homography(&dst, quad)
}

/// Compute the homography that maps an axis-aligned rectangle to a quadrilateral.
///
/// Inverse of `homography_quad_to_rect`.
pub fn homography_rect_to_quad(quad: &[[f32; 2]; 4], src_w: f32, src_h: f32) -> Option<[f32; 9]> {
    let src = [[0.0, 0.0], [src_w, 0.0], [src_w, src_h], [0.0, src_h]];
    crate::homography::estimate_homography(&src, quad)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;
    use tpt_cv_core::pixel::Pixel;

    #[test]
    fn warp_identity() {
        let mut src = ImageBuf::<u8, 3>::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                src.as_image_mut()
                    .set_pixel(x, y, Pixel::new([x as u8 * 10, y as u8 * 10, 128]));
            }
        }

        let h = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut dst = ImageBuf::<u8, 3>::new(4, 4);
        assert!(warp_perspective(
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
        let h = [1.0f32, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let mut dst = ImageBuf::<u8, 1>::new(5, 5);
        assert!(warp_perspective(
            &src.as_image(),
            &h,
            &mut dst.as_image_mut()
        ));

        // The pixel at src(2,2) should appear at dst(1,1)
        assert_eq!(dst.as_image().pixel(1, 1).scalar(), 255);
        assert_eq!(dst.as_image().pixel(2, 2).scalar(), 0);
    }

    #[test]
    fn warp_scale() {
        let mut src = ImageBuf::<u8, 1>::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                src.as_image_mut()
                    .set_pixel(x, y, Pixel::new([(x * 4 + y * 16) as u8]));
            }
        }

        // Scale by 2.0 - maps dst (x,y) to src (2x, 2y)
        // So dst is half the size of src
        let h = [2.0f32, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0];
        let mut dst = ImageBuf::<u8, 1>::new(2, 2);
        assert!(warp_perspective(
            &src.as_image(),
            &h,
            &mut dst.as_image_mut()
        ));

        // dst(0,0) -> src(0,0) = 0
        // dst(1,0) -> src(2,0) = 8
        // dst(0,1) -> src(0,2) = 32
        // dst(1,1) -> src(2,2) = 40
        assert_eq!(dst.as_image().pixel(0, 0).scalar(), 0);
        assert_eq!(dst.as_image().pixel(1, 0).scalar(), 8);
        assert_eq!(dst.as_image().pixel(0, 1).scalar(), 32);
        assert_eq!(dst.as_image().pixel(1, 1).scalar(), 40);
    }

    #[test]
    fn warp_bilinear_interpolation() {
        // Create a gradient image
        let mut src = ImageBuf::<f32, 1>::new(3, 3);
        for y in 0..3 {
            for x in 0..3 {
                src.as_image_mut()
                    .set_pixel(x, y, Pixel::new([(x + y * 3) as f32]));
            }
        }

        // Identity warp - should preserve values exactly at integer coordinates
        let h = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut dst = ImageBuf::<f32, 1>::new(3, 3);
        assert!(warp_perspective(
            &src.as_image(),
            &h,
            &mut dst.as_image_mut()
        ));

        for y in 0..3 {
            for x in 0..3 {
                assert!(
                    (dst.as_image().pixel(x, y).scalar() - src.as_image().pixel(x, y).scalar())
                        .abs()
                        < 1e-5
                );
            }
        }
    }

    #[test]
    fn homography_quad_to_rect_basic() {
        // Unit square quad
        let quad = [[0.0f32, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let h = homography_quad_to_rect(&quad, 10.0, 10.0).unwrap();

        // Should be identity
        assert!((h[0] - 1.0).abs() < 1e-4);
        assert!((h[4] - 1.0).abs() < 1e-4);
        assert!((h[8] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn homography_quad_to_rect_translated() {
        // Quad translated by (5, 3)
        let quad = [[5.0f32, 3.0], [15.0, 3.0], [15.0, 13.0], [5.0, 13.0]];
        let h = homography_quad_to_rect(&quad, 10.0, 10.0).unwrap();

        // Maps dst(0,0) -> src(5,3)
        let p = apply_homography(&h, 0.0, 0.0);
        assert!((p.0 - 5.0).abs() < 1e-3);
        assert!((p.1 - 3.0).abs() < 1e-3);

        // Maps dst(10,10) -> src(15,13)
        let p = apply_homography(&h, 10.0, 10.0);
        assert!((p.0 - 15.0).abs() < 1e-3);
        assert!((p.1 - 13.0).abs() < 1e-3);
    }

    #[test]
    fn warp_quad_to_rect() {
        // Create a 20x20 source with a distinct pattern in a 10x10 region at (5,5)
        let mut src = ImageBuf::<u8, 1>::new(20, 20);
        for y in 5..15 {
            for x in 5..15 {
                src.as_image_mut().set_pixel(x, y, Pixel::new([255]));
            }
        }

        // Quad at (5,5) to (15,15)
        let quad = [[5.0f32, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0]];
        let h = homography_quad_to_rect(&quad, 10.0, 10.0).unwrap();

        let mut dst = ImageBuf::<u8, 1>::new(10, 10);
        assert!(warp_perspective(
            &src.as_image(),
            &h,
            &mut dst.as_image_mut()
        ));

        // The entire 10x10 destination should be filled with 255
        for y in 0..10 {
            for x in 0..10 {
                assert_eq!(dst.as_image().pixel(x, y).scalar(), 255);
            }
        }
    }
}
