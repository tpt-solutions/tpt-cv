// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sobel / Scharr gradient filters. Operate on grayscale (`C = 1`) images and
//! produce signed `f32` gradients so orientation information is preserved.
//!
//! All functions take caller-provided destination/scratch buffers and never
//! allocate, keeping the filters usable on `no_std` targets.

use tpt_cv_core::image::{Image, ImageMut};
use tpt_cv_core::pixel::Sample;

use crate::conv::Border;

#[inline]
fn border_index(x: isize, len: usize, border: Border) -> Option<usize> {
    if x >= 0 && (x as usize) < len {
        Some(x as usize)
    } else {
        match border {
            Border::Replicate => Some(x.clamp(0, len as isize - 1) as usize),
            Border::Reflect => {
                if len <= 1 {
                    Some(0)
                } else {
                    let period = (2 * len - 2) as isize;
                    let r = if x < 0 { -x } else { 2 * len as isize - 2 - x };
                    Some(r.rem_euclid(period) as usize)
                }
            }
            Border::Zero => None,
        }
    }
}

const SOBEL_X: [f32; 9] = [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
const SOBEL_Y: [f32; 9] = [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
const SCHARR_X: [f32; 9] = [-3.0, 0.0, 3.0, -10.0, 0.0, 10.0, -3.0, 0.0, 3.0];
const SCHARR_Y: [f32; 9] = [-3.0, -10.0, -3.0, 0.0, 0.0, 0.0, 3.0, 10.0, 3.0];

/// Apply a 3×3 gradient kernel pair (row-major, center-tapped) directly.
///
/// Either output may be `None` to skip that axis. Returns `false` if any
/// provided destination has a size mismatch with `src`.
#[inline]
fn gradient3<T: Sample>(
    src: &Image<'_, T, 1>,
    mut dst_x: Option<&mut ImageMut<'_, f32, 1>>,
    mut dst_y: Option<&mut ImageMut<'_, f32, 1>>,
    kx: [f32; 9],
    ky: [f32; 9],
    border: Border,
) -> bool {
    let w = src.width();
    let h = src.height();
    if let Some(d) = dst_x.as_deref() {
        if d.width() != w || d.height() != h {
            return false;
        }
    }
    if let Some(d) = dst_y.as_deref() {
        if d.width() != w || d.height() != h {
            return false;
        }
    }
    for y in 0..h {
        let mut dx = dst_x.as_deref_mut().map(|d| d.row_mut(y));
        let mut dy = dst_y.as_deref_mut().map(|d| d.row_mut(y));
        for x in 0..w {
            let mut gx = 0.0f32;
            let mut gy = 0.0f32;
            for (k, (&wxy, &wyy)) in kx.iter().zip(ky.iter()).enumerate() {
                let ox = k as isize % 3 - 1;
                let oy = k as isize / 3 - 1;
                let (Some(sx), Some(sy)) = (
                    border_index(x as isize + ox, w, border),
                    border_index(y as isize + oy, h, border),
                ) else {
                    continue;
                };
                let v = src.row(sy)[sx].as_f32();
                gx += wxy * v;
                gy += wyy * v;
            }
            if let Some(r) = dx.as_deref_mut() {
                r[x] = gx;
            }
            if let Some(r) = dy.as_deref_mut() {
                r[x] = gy;
            }
        }
    }
    true
}

/// Sobel horizontal derivative `∂/∂x` into `dst_x`.
pub fn sobel_x<T: Sample>(
    src: &Image<'_, T, 1>,
    dst_x: &mut ImageMut<'_, f32, 1>,
    border: Border,
) -> bool {
    gradient3(src, Some(dst_x), None, SOBEL_X, SOBEL_Y, border)
}

/// Sobel vertical derivative `∂/∂y` into `dst_y`.
pub fn sobel_y<T: Sample>(
    src: &Image<'_, T, 1>,
    dst_y: &mut ImageMut<'_, f32, 1>,
    border: Border,
) -> bool {
    gradient3(src, None, Some(dst_y), SOBEL_X, SOBEL_Y, border)
}

/// Sobel both axes. Returns `false` on size mismatch.
pub fn sobel<T: Sample>(
    src: &Image<'_, T, 1>,
    dst_x: &mut ImageMut<'_, f32, 1>,
    dst_y: &mut ImageMut<'_, f32, 1>,
    border: Border,
) -> bool {
    gradient3(src, Some(dst_x), Some(dst_y), SOBEL_X, SOBEL_Y, border)
}

/// Scharr both axes (more rotation-invariant than Sobel).
pub fn scharr<T: Sample>(
    src: &Image<'_, T, 1>,
    dst_x: &mut ImageMut<'_, f32, 1>,
    dst_y: &mut ImageMut<'_, f32, 1>,
    border: Border,
) -> bool {
    gradient3(src, Some(dst_x), Some(dst_y), SCHARR_X, SCHARR_Y, border)
}

/// Gradient magnitude and (optionally) direction in radians `[0, π)`.
///
/// `gx_scratch` and `gy_scratch` are caller-provided buffers for the
/// intermediate Sobel results. `angle` is only written when `Some`.
/// Returns `false` on size mismatch.
pub fn gradient_magnitude<T: Sample>(
    src: &Image<'_, T, 1>,
    gx_scratch: &mut ImageMut<'_, f32, 1>,
    gy_scratch: &mut ImageMut<'_, f32, 1>,
    mag: &mut ImageMut<'_, f32, 1>,
    mut angle: Option<&mut ImageMut<'_, f32, 1>>,
    border: Border,
) -> bool {
    if src.width() != mag.width() || src.height() != mag.height() {
        return false;
    }
    if let Some(a) = angle.as_deref() {
        if a.width() != src.width() || a.height() != src.height() {
            return false;
        }
    }
    if !sobel(src, gx_scratch, gy_scratch, border) {
        return false;
    }
    let w = src.width();
    let h = src.height();
    for y in 0..h {
        let gxr = gx_scratch.row(y);
        let gyr = gy_scratch.row(y);
        let mr = mag.row_mut(y);
        if let Some(a) = angle.as_deref_mut() {
            let ar = a.row_mut(y);
            for x in 0..w {
                let (dx, dy) = (gxr[x], gyr[x]);
                mr[x] = libm::sqrtf(dx * dx + dy * dy);
                let a = libm::atan2f(dy, dx);
                let pi = core::f32::consts::PI;
                // `rem_euclid` is unavailable in `no_std`; emulate it with
                // `floor` (which `core` provides) to keep the angle in [0, PI).
                ar[x] = a - libm::floorf(a / pi) * pi;
            }
        } else {
            for x in 0..w {
                let (dx, dy) = (gxr[x], gyr[x]);
                mr[x] = libm::sqrtf(dx * dx + dy * dy);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;

    fn gray(data: &[u8], w: usize, h: usize) -> ImageBuf<u8, 1> {
        let mut buf = ImageBuf::new(w, h);
        buf.as_image_mut()
            .as_contiguous_slice_mut()
            .unwrap()
            .copy_from_slice(data);
        buf
    }

    #[test]
    fn sobel_x_horizontal_step() {
        // Left half dark, right half bright: strong positive Gx, zero Gy.
        let mut src = ImageBuf::<u8, 1>::new(4, 3);
        for y in 0..3 {
            src.as_image_mut().row_mut(y)[0] = 0;
            src.as_image_mut().row_mut(y)[1] = 0;
            src.as_image_mut().row_mut(y)[2] = 255;
            src.as_image_mut().row_mut(y)[3] = 255;
        }
        let mut gx = ImageBuf::<f32, 1>::new(4, 3);
        let mut gy = ImageBuf::<f32, 1>::new(4, 3);
        assert!(sobel(
            &src.as_image(),
            &mut gx.as_image_mut(),
            &mut gy.as_image_mut(),
            Border::Zero
        ));
        // Interior edge between col1 and col2: Gx at x=1 = 255*2 (central weights).
        let v = gx.as_image().pixel(1, 1).scalar();
        assert!((v - 1020.0).abs() < 1e-3, "Gx at edge {v}");
        assert!(gy.as_image().pixel(1, 1).scalar().abs() < 1e-3);
    }

    #[test]
    fn sobel_y_vertical_step() {
        let mut src = ImageBuf::<u8, 1>::new(3, 4);
        for y in 0..4 {
            for x in 0..3 {
                let v = if y < 2 { 0 } else { 255 };
                src.as_image_mut()
                    .set_pixel(x, y, tpt_cv_core::pixel::Pixel::new([v]));
            }
        }
        let mut gx = ImageBuf::<f32, 1>::new(3, 4);
        let mut gy = ImageBuf::<f32, 1>::new(3, 4);
        sobel(
            &src.as_image(),
            &mut gx.as_image_mut(),
            &mut gy.as_image_mut(),
            Border::Zero,
        );
        let v = gy.as_image().pixel(1, 2).scalar();
        assert!((v - 1020.0).abs() < 1e-3, "Gy at edge {v}");
        assert!(gx.as_image().pixel(1, 2).scalar().abs() < 1e-3);
    }

    #[test]
    fn flat_region_zero_gradient() {
        let src = gray(&[50; 16], 4, 4);
        let mut gx = ImageBuf::<f32, 1>::new(4, 4);
        let mut gy = ImageBuf::<f32, 1>::new(4, 4);
        sobel(
            &src.as_image(),
            &mut gx.as_image_mut(),
            &mut gy.as_image_mut(),
            Border::Replicate,
        );
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(gx.as_image().pixel(x, y).scalar(), 0.0);
                assert_eq!(gy.as_image().pixel(x, y).scalar(), 0.0);
            }
        }
    }

    #[test]
    fn magnitude_diagonal_edge() {
        // Diagonal ramp: both Gx and Gy non-zero, magnitude = sqrt(2)*base.
        let mut src = ImageBuf::<u8, 1>::new(3, 3);
        for y in 0..3 {
            for x in 0..3 {
                let v = ((x + y) as u8) * 40;
                src.as_image_mut()
                    .set_pixel(x, y, tpt_cv_core::pixel::Pixel::new([v]));
            }
        }
        let mut gx = ImageBuf::<f32, 1>::new(3, 3);
        let mut gy = ImageBuf::<f32, 1>::new(3, 3);
        let mut mag = ImageBuf::<f32, 1>::new(3, 3);
        let mut ang = ImageBuf::<f32, 1>::new(3, 3);
        gradient_magnitude(
            &src.as_image(),
            &mut gx.as_image_mut(),
            &mut gy.as_image_mut(),
            &mut mag.as_image_mut(),
            Some(&mut ang.as_image_mut()),
            Border::Replicate,
        );
        // Interior pixel has gradient (320, 320) → magnitude = sqrt(2)*320.
        let m = mag.as_image().pixel(1, 1).scalar();
        assert!((m - 452.5).abs() < 2.0, "mag {m}");
        let a = ang.as_image().pixel(1, 1).scalar();
        assert!((a - core::f32::consts::FRAC_PI_4).abs() < 0.1, "angle {a}");
    }
}
