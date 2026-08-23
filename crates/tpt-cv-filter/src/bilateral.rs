// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bilateral (edge-preserving) smoothing filter.
//!
//! Unlike a Gaussian blur, the bilateral filter weights each neighbor both by
//! spatial distance *and* by intensity difference, so strong edges survive
//! while flat regions are smoothed. All arithmetic runs in `f32` with
//! caller-provided destination buffers — no allocation, `no_std` compatible.
//!
//! # Example
//!
//! ```
//! use tpt_cv_core::image::ImageBuf;
//! use tpt_cv_filter::bilateral::bilateral_filter;
//!
//! let src = ImageBuf::<u8, 1>::with_value(5, 5, 128);
//! let mut dst = ImageBuf::<u8, 1>::new(5, 5);
//! let ok = bilateral_filter(&src.as_image(), 2, 3.0, 30.0, &mut dst.as_image_mut());
//! assert!(ok);
//! assert_eq!(dst.as_image().pixel(2, 2).scalar(), 128);
//! ```

use tpt_cv_core::image::{Image, ImageMut};
use tpt_cv_core::pixel::Sample;

/// Maximum supported window radius (window side `2 * MAX_RADIUS + 1 == 11`).
pub const MAX_RADIUS: usize = 5;

const MAX_WINDOW: usize = (2 * MAX_RADIUS + 1) * (2 * MAX_RADIUS + 1);

/// Bilateral-filter `src` into `dst` with a square window of radius `radius`.
///
/// * `spatial_sigma` — geometric falloff σ in pixels.
/// * `range_sigma` — intensity falloff σ in sample units; smaller values
///   preserve edges more aggressively.
///
/// Returns `false` on size mismatch or invalid parameters (`radius == 0`,
/// `radius > [`MAX_RADIUS`]`, or non-positive sigmas).
pub fn bilateral_filter<T: Sample>(
    src: &Image<'_, T, 1>,
    radius: usize,
    spatial_sigma: f32,
    range_sigma: f32,
    dst: &mut ImageMut<'_, T, 1>,
) -> bool {
    if src.width() != dst.width()
        || src.height() != dst.height()
        || radius == 0
        || radius > MAX_RADIUS
        || spatial_sigma.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater)
        || range_sigma.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater)
    {
        return false;
    }
    let two_spatial_sq_inv = 1.0 / (2.0 * spatial_sigma * spatial_sigma);
    let two_range_sq_inv = 1.0 / (2.0 * range_sigma * range_sigma);

    // Precompute the spatial part of the weight kernel; it does not depend on
    // the pixel being filtered.
    let mut spatial = [0.0f32; MAX_WINDOW];
    for dy in -(radius as isize)..=(radius as isize) {
        for dx in -(radius as isize)..=(radius as isize) {
            let d2 = (dx * dx + dy * dy) as f32;
            spatial[((dy + radius as isize) * side(radius) + dx + radius as isize) as usize] =
                (-d2 * two_spatial_sq_inv).exp();
        }
    }

    let w = src.width();
    let h = src.height();
    for y in 0..h {
        for (x, cell) in dst.row_mut(y).iter_mut().enumerate() {
            let center = src.pixel(x, y).scalar().as_f32();
            let mut acc = 0.0f32;
            let mut wsum = 0.0f32;
            for dy in -(radius as isize)..=(radius as isize) {
                for dx in -(radius as isize)..=(radius as isize) {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let sw = spatial
                        [((dy + radius as isize) * side(radius) + dx + radius as isize) as usize];
                    let v = src.pixel(nx as usize, ny as usize).scalar().as_f32();
                    let diff = v - center;
                    let rw = (-diff * diff * two_range_sq_inv).exp();
                    let wgt = sw * rw;
                    acc += wgt * v;
                    wsum += wgt;
                }
            }
            *cell = T::from_f32(acc / wsum);
        }
    }
    true
}

fn side(radius: usize) -> isize {
    2 * radius as isize + 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;
    use tpt_cv_core::pixel::Pixel;

    #[test]
    fn constant_image_is_unchanged() {
        let src = ImageBuf::<u8, 1>::with_value(6, 6, 90);
        let mut dst = ImageBuf::<u8, 1>::new(6, 6);
        assert!(bilateral_filter(
            &src.as_image(),
            2,
            2.0,
            25.0,
            &mut dst.as_image_mut()
        ));
        for y in 0..6 {
            for x in 0..6 {
                assert_eq!(dst.as_image().pixel(x, y).scalar(), 90);
            }
        }
    }

    #[test]
    fn smooths_noise_but_keeps_step_edge() {
        // Left half 60, right half 180 with +/-5 noise.
        let w = 12;
        let h = 6;
        let mut src = ImageBuf::<u8, 1>::new(w, h);
        let noise = [3i32, -4, 5, -2, 4, -5, 2, -3, 5, -4, 3, -1];
        for y in 0..h {
            for x in 0..w {
                let base = if x < 6 { 60 } else { 180 };
                let v = (base + noise[(x + y) % noise.len()]).clamp(0, 255) as u8;
                src.as_image_mut().set_pixel(x, y, Pixel::new([v]));
            }
        }
        let mut dst = ImageBuf::<u8, 1>::new(w, h);
        assert!(bilateral_filter(
            &src.as_image(),
            2,
            2.0,
            10.0,
            &mut dst.as_image_mut()
        ));
        // The edge must not bleed more than a couple of levels across x = 5|6.
        let l = dst.as_image().pixel(4, 3).scalar() as i32;
        let r = dst.as_image().pixel(7, 3).scalar() as i32;
        assert!((l - 60).abs() <= 8, "left smoothed to {l}");
        assert!((r - 180).abs() <= 8, "right smoothed to {r}");
    }

    #[test]
    fn rejects_invalid_parameters() {
        let src = ImageBuf::<u8, 1>::new(4, 4);
        let mut dst = ImageBuf::<u8, 1>::new(4, 4);
        assert!(!bilateral_filter(
            &src.as_image(),
            0,
            2.0,
            20.0,
            &mut dst.as_image_mut()
        ));
        assert!(!bilateral_filter(
            &src.as_image(),
            MAX_RADIUS + 1,
            2.0,
            20.0,
            &mut dst.as_image_mut()
        ));
        assert!(!bilateral_filter(
            &src.as_image(),
            1,
            0.0,
            20.0,
            &mut dst.as_image_mut()
        ));
        assert!(!bilateral_filter(
            &src.as_image(),
            1,
            2.0,
            -1.0,
            &mut dst.as_image_mut()
        ));
        let mut other = ImageBuf::<u8, 1>::new(3, 3);
        assert!(!bilateral_filter(
            &src.as_image(),
            1,
            2.0,
            20.0,
            &mut other.as_image_mut()
        ));
    }
}
