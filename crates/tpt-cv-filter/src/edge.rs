// SPDX-License-Identifier: MIT OR Apache-2.0

//! Canny edge detection. Compiled only with the `alloc` feature (enabled by
//! default), which the internal scratch buffers require.
//!
//! The pipeline is: Gaussian blur → Sobel gradient magnitude/angle →
//! non-maximum suppression → double-threshold hysteresis.

use tpt_cv_core::image::{Image, ImageBuf, ImageMut};
use tpt_cv_core::pixel::Sample;

use crate::conv::{gaussian_blur, Border};
use crate::gradient::gradient_magnitude;

/// Detect edges with the Canny algorithm.
///
/// `low`/`high` are hysteresis thresholds on the gradient magnitude
/// (0–255 scale). `sigma` is the Gaussian blur sigma; the kernel radius is
/// derived as `ceil(3*sigma)`. `dst` receives 0 or 255 per pixel.
///
/// Allocates internal scratch buffers. Requires the `alloc` feature.
pub fn canny<T: Sample>(
    src: &Image<'_, T, 1>,
    low: f32,
    high: f32,
    sigma: f32,
    dst: &mut ImageMut<'_, u8, 1>,
) -> bool {
    if src.width() != dst.width() || src.height() != dst.height() {
        return false;
    }
    let w = src.width();
    let h = src.height();
    let radius = (sigma * 3.0).ceil() as usize;

    let mut smooth = ImageBuf::<T, 1>::new(w, h);
    let mut mag = ImageBuf::<f32, 1>::new(w, h);
    let mut ang = ImageBuf::<f32, 1>::new(w, h);
    let mut gx = ImageBuf::<f32, 1>::new(w, h);
    let mut gy = ImageBuf::<f32, 1>::new(w, h);
    let mut nms = ImageBuf::<f32, 1>::new(w, h);

    if !gaussian_blur(
        src,
        sigma,
        radius,
        &mut smooth.as_image_mut(),
        Border::Replicate,
    ) {
        return false;
    }
    gradient_magnitude(
        &smooth.as_image(),
        &mut gx.as_image_mut(),
        &mut gy.as_image_mut(),
        &mut mag.as_image_mut(),
        Some(&mut ang.as_image_mut()),
        Border::Replicate,
    );

    // Non-maximum suppression along the gradient direction (4 bins).
    let mut nms_img = nms.as_image_mut();
    for y in 0..h {
        let mr = mag.as_image().row(y);
        let ar = ang.as_image().row(y);
        let nr = nms_img.row_mut(y);
        for x in 0..w {
            let a = ar[x];
            let m = mr[x];
            // Quantize angle to nearest of 0°, 45°, 90°, 135°.
            let deg = a * 180.0 / core::f32::consts::PI;
            let (n1, n2) = if !(22.5..157.5).contains(&deg) {
                (
                    neighbor(mag.as_image(), x, y, 1, 0),
                    neighbor(mag.as_image(), x, y, -1, 0),
                )
            } else if deg < 67.5 {
                (
                    neighbor(mag.as_image(), x, y, 1, 1),
                    neighbor(mag.as_image(), x, y, -1, -1),
                )
            } else if deg < 112.5 {
                (
                    neighbor(mag.as_image(), x, y, 0, 1),
                    neighbor(mag.as_image(), x, y, 0, -1),
                )
            } else {
                (
                    neighbor(mag.as_image(), x, y, -1, 1),
                    neighbor(mag.as_image(), x, y, 1, -1),
                )
            };
            if m >= n1 && m >= n2 {
                nr[x] = m;
            } else {
                nr[x] = 0.0;
            }
        }
    }

    // Hysteresis: strong edges >= high, weak >= low, only if connected.
    let mut stack = alloc::vec::Vec::new();
    for y in 0..h {
        for x in 0..w {
            if nms.as_image().pixel(x, y).scalar() >= high {
                dst.set_pixel(x, y, tpt_cv_core::pixel::Pixel::new([255]));
                stack.push((x, y));
            }
        }
    }
    while let Some((x, y)) = stack.pop() {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let (nx, ny) = (nx as usize, ny as usize);
                if dst.pixel(nx, ny).scalar() == 255 {
                    continue;
                }
                if nms.as_image().pixel(nx, ny).scalar() >= low {
                    dst.set_pixel(nx, ny, tpt_cv_core::pixel::Pixel::new([255]));
                    stack.push((nx, ny));
                }
            }
        }
    }
    true
}

#[inline]
fn neighbor(img: Image<'_, f32, 1>, x: usize, y: usize, dx: isize, dy: isize) -> f32 {
    let w = img.width() as isize;
    let h = img.height() as isize;
    let nx = x as isize + dx;
    let ny = y as isize + dy;
    if nx < 0 || ny < 0 || nx >= w || ny >= h {
        0.0
    } else {
        img.pixel(nx as usize, ny as usize).scalar()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;

    #[test]
    fn canny_detects_clean_edge() {
        // Sharp vertical step; should yield a strong vertical edge line.
        let w = 8;
        let h = 8;
        let mut src = ImageBuf::<u8, 1>::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = if x < 4 { 0 } else { 255 };
                src.as_image_mut()
                    .set_pixel(x, y, tpt_cv_core::pixel::Pixel::new([v]));
            }
        }
        let mut dst = ImageBuf::<u8, 1>::new(w, h);
        assert!(canny(
            &src.as_image(),
            50.0,
            150.0,
            1.0,
            &mut dst.as_image_mut()
        ));
        let edge_cols: usize = (0..h)
            .map(|y| {
                (0..w)
                    .filter(|&x| dst.as_image().pixel(x, y).scalar() == 255)
                    .count()
            })
            .sum();
        assert!(
            edge_cols >= 6,
            "expected a near-full vertical edge, got {edge_cols}"
        );
        // Column 0 and 7 (far from edge) should be mostly non-edge.
        for y in 0..h {
            assert_eq!(dst.as_image().pixel(0, y).scalar(), 0);
            assert_eq!(dst.as_image().pixel(7, y).scalar(), 0);
        }
    }

    #[test]
    fn canny_flat_image_no_edges() {
        let src = ImageBuf::with_value(8, 8, 128u8);
        let mut dst = ImageBuf::<u8, 1>::new(8, 8);
        assert!(canny(
            &src.as_image(),
            50.0,
            150.0,
            1.0,
            &mut dst.as_image_mut()
        ));
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(dst.as_image().pixel(x, y).scalar(), 0);
            }
        }
    }

    #[test]
    fn canny_size_mismatch() {
        let src = ImageBuf::<u8, 1>::new(4, 4);
        let mut dst = ImageBuf::<u8, 1>::new(3, 3);
        assert!(!canny(
            &src.as_image(),
            50.0,
            150.0,
            1.0,
            &mut dst.as_image_mut()
        ));
    }
}
