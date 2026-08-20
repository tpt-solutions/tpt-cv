// SPDX-License-Identifier: MIT OR Apache-2.0

//! Separable convolution engine and Gaussian blur.
//!
//! Convolution is split into a horizontal and a vertical pass so a 2D kernel
//! costs `O(2N)` multiply-adds per pixel instead of `O(N²)`. Intermediate
//! results are accumulated in `f32` and written to a caller-provided float
//! buffer; output samples are produced by a second pass.

use tpt_cv_core::image::{Image, ImageMut};
use tpt_cv_core::pixel::Sample;

/// How to synthesize samples outside the image border.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Border {
    /// Clamp to the nearest edge sample (edge replication).
    #[default]
    Replicate,
    /// Reflect across the edge (no edge sample repeated).
    Reflect,
    /// Pad with zeros.
    Zero,
}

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
                    // Reflect without repeating the edge (BORDER_REFLECT_101).
                    let period = (2 * len - 2) as isize;
                    let r = if x < 0 { -x } else { 2 * len as isize - 2 - x };
                    Some(r.rem_euclid(period) as usize)
                }
            }
            Border::Zero => None,
        }
    }
}

/// Horizontal convolution pass: `dst[x] = Σ_k kernel[k] * src[x - r + k]`,
/// where `r = kernel.len() / 2`. Writes into a float destination.
///
/// Returns `false` on size mismatch.
pub fn convolve_x<T: Sample, const C: usize>(
    src: &Image<'_, T, C>,
    kernel: &[f32],
    dst: &mut ImageMut<'_, f32, C>,
    border: Border,
) -> bool {
    if src.width() != dst.width() || src.height() != dst.height() {
        return false;
    }
    let h = src.height();
    let w = src.width();
    let radius = kernel.len() / 2;
    for y in 0..h {
        let srow = src.row(y);
        let drow = dst.row_mut(y);
        for x in 0..w {
            for c in 0..C {
                let mut acc = 0.0f32;
                for (k, &kw) in kernel.iter().enumerate() {
                    let sx = x as isize - radius as isize + k as isize;
                    if let Some(sx) = border_index(sx, w, border) {
                        acc += kw * srow[sx * C + c].as_f32();
                    }
                }
                drow[x * C + c] = acc;
            }
        }
    }
    true
}

/// Vertical convolution pass: accumulates `f32` rows into sample-typed output.
///
/// Returns `false` on size mismatch.
pub fn convolve_y<T: Sample, const C: usize>(
    src: &Image<'_, f32, C>,
    kernel: &[f32],
    dst: &mut ImageMut<'_, T, C>,
    border: Border,
) -> bool {
    if src.width() != dst.width() || src.height() != dst.height() {
        return false;
    }
    let h = src.height();
    let w = src.width();
    let radius = kernel.len() / 2;
    for y in 0..h {
        let drow = dst.row_mut(y);
        for x in 0..w {
            for c in 0..C {
                let mut acc = 0.0f32;
                for (k, &kw) in kernel.iter().enumerate() {
                    let sy = y as isize - radius as isize + k as isize;
                    if let Some(sy) = border_index(sy, h, border) {
                        acc += kw * src.row(sy)[x * C + c];
                    }
                }
                drow[x * C + c] = T::from_f32(acc);
            }
        }
    }
    true
}

/// Two-pass separable convolution with the same kernel on both axes.
///
/// `scratch` must be the same size as `src`/`dst`; it holds the horizontal
/// pass result between the two passes. Returns `false` on size mismatch.
pub fn convolve_separable<T: Sample, const C: usize>(
    src: &Image<'_, T, C>,
    kernel: &[f32],
    dst: &mut ImageMut<'_, T, C>,
    scratch: &mut ImageMut<'_, f32, C>,
    border: Border,
) -> bool {
    if src.width() != dst.width()
        || src.height() != dst.height()
        || src.width() != scratch.width()
        || src.height() != scratch.height()
    {
        return false;
    }
    if !convolve_x(src, kernel, scratch, border) {
        return false;
    }
    convolve_y(scratch, kernel, dst, border)
}

/// Build a normalized 1D Gaussian kernel of `2*radius + 1` taps for `sigma`.
///
/// Requires the `alloc` feature.
#[cfg(feature = "alloc")]
pub fn gaussian_kernel(sigma: f32, radius: usize) -> alloc::vec::Vec<f32> {
    let len = 2 * radius + 1;
    let mut k = alloc::vec![0.0f32; len];
    let sigma2 = sigma * sigma;
    let mut sum = 0.0f32;
    for (i, v) in k.iter_mut().enumerate() {
        let d = i as f32 - radius as f32;
        let e = if sigma2 == 0.0 {
            if d == 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            libm::expf(-(d * d) / (2.0 * sigma2))
        };
        *v = e;
        sum += e;
    }
    for v in k.iter_mut() {
        *v /= sum;
    }
    k
}

/// Gaussian blur (separable, `2*radius + 1` taps). Allocates a kernel and a
/// float scratch buffer internally.
///
/// Requires the `alloc` feature.
#[cfg(feature = "alloc")]
pub fn gaussian_blur<T: Sample, const C: usize>(
    src: &Image<'_, T, C>,
    sigma: f32,
    radius: usize,
    dst: &mut ImageMut<'_, T, C>,
    border: Border,
) -> bool {
    let kernel = gaussian_kernel(sigma, radius);
    let mut scratch = tpt_cv_core::image::ImageBuf::<f32, C>::new(src.width(), src.height());
    convolve_separable(src, &kernel, dst, &mut scratch.as_image_mut(), border)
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

    fn fscratch(w: usize, h: usize) -> ImageBuf<f32, 1> {
        ImageBuf::new(w, h)
    }

    #[test]
    fn identity_kernel_passthrough() {
        let src = gray(&[1, 2, 3, 4, 5, 6, 7, 8, 9], 3, 3);
        let mut dst = ImageBuf::<u8, 1>::new(3, 3);
        let mut scr = fscratch(3, 3);
        assert!(convolve_separable(
            &src.as_image(),
            &[0.0, 1.0, 0.0],
            &mut dst.as_image_mut(),
            &mut scr.as_image_mut(),
            Border::Replicate
        ));
        assert_eq!(
            dst.as_image().as_contiguous_slice().unwrap(),
            &[1, 2, 3, 4, 5, 6, 7, 8, 9]
        );
    }

    #[test]
    fn uniform_kernel_averages() {
        let src = gray(&[9, 9, 9, 9], 2, 2);
        let mut dst = ImageBuf::<u8, 1>::new(2, 2);
        let mut scr = fscratch(2, 2);
        // 3-tap uniform kernel: 1/3,1/3,1/3. Replicate border keeps edges 9.
        let k = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
        assert!(convolve_separable(
            &src.as_image(),
            &k,
            &mut dst.as_image_mut(),
            &mut scr.as_image_mut(),
            Border::Replicate
        ));
        assert_eq!(dst.as_image().as_contiguous_slice().unwrap(), &[9, 9, 9, 9]);
    }

    #[test]
    fn box_blur_known_value() {
        // 1/3 uniform kernel, two passes. Horizontal on row 0 of
        // [0,255,0] with replicate border gives [85,85,85]; vertical over
        // rows [85,85,85],[10,10,10] with replicate gives 60.
        let src = gray(&[0, 255, 0, 10, 10, 10, 200, 50, 200], 3, 3);
        let mut dst = ImageBuf::<u8, 1>::new(3, 3);
        let mut scr = fscratch(3, 3);
        let k = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
        convolve_separable(
            &src.as_image(),
            &k,
            &mut dst.as_image_mut(),
            &mut scr.as_image_mut(),
            Border::Replicate,
        );
        let out = dst.as_image();
        assert_eq!(out.pixel(1, 0).scalar(), 60); // (85 + 85 + 10)/3
        assert_eq!(out.pixel(0, 0).scalar(), 60);
    }

    #[test]
    fn zero_border_respects_edge() {
        // Horizontal pass gives 100/3 = 33; the vertical pass (zero border)
        // then gives (0 + 33 + 0)/3 = 11.
        let src = gray(&[0, 100], 2, 1);
        let mut dst = ImageBuf::<u8, 1>::new(2, 1);
        let mut scr = fscratch(2, 1);
        let k = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
        convolve_separable(
            &src.as_image(),
            &k,
            &mut dst.as_image_mut(),
            &mut scr.as_image_mut(),
            Border::Zero,
        );
        let out = dst.as_image();
        assert_eq!(out.pixel(0, 0).scalar(), 11);
        assert_eq!(out.pixel(1, 0).scalar(), 11);
    }

    #[test]
    fn gaussian_symmetric_and_normalized() {
        let k = gaussian_kernel(1.0, 2);
        assert_eq!(k.len(), 5);
        assert!((k.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!((k[0] - k[4]).abs() < 1e-6);
        assert!(k[2] > k[1] && k[1] > k[0]);
    }

    #[test]
    fn gaussian_blur_flattens_impulse() {
        let src = gray(&[0, 0, 0, 0, 255, 0, 0, 0, 0], 3, 3);
        let mut dst = ImageBuf::<u8, 1>::new(3, 3);
        assert!(gaussian_blur(
            &src.as_image(),
            1.0,
            2,
            &mut dst.as_image_mut(),
            Border::Replicate
        ));
        let out = dst.as_image();
        // Peak decays; center stays largest, neighbors non-zero.
        assert!(out.pixel(1, 1).scalar() > out.pixel(0, 1).scalar());
        assert!(out.pixel(0, 0).scalar() > 0);
        assert!(out.pixel(1, 1).scalar() < 255);
    }

    #[test]
    fn size_mismatch() {
        let src = gray(&[1, 2, 3], 3, 1);
        let mut dst = ImageBuf::<u8, 1>::new(2, 1);
        let mut scr = fscratch(2, 1);
        assert!(!convolve_separable(
            &src.as_image(),
            &[0.0, 1.0, 0.0],
            &mut dst.as_image_mut(),
            &mut scr.as_image_mut(),
            Border::Replicate
        ));
    }

    #[test]
    fn channel_convolution() {
        // 3-channel; identity kernel passes through all channels.
        let mut src = ImageBuf::<u8, 3>::new(2, 2);
        src.as_image_mut()
            .fill(tpt_cv_core::pixel::Pixel::new([1, 2, 3]));
        let mut dst = ImageBuf::<u8, 3>::new(2, 2);
        let mut scr = ImageBuf::<f32, 3>::new(2, 2);
        convolve_separable(
            &src.as_image(),
            &[0.0, 1.0, 0.0],
            &mut dst.as_image_mut(),
            &mut scr.as_image_mut(),
            Border::Replicate,
        );
        assert_eq!(dst.as_image().pixel(1, 1).channels, [1, 2, 3]);
    }
}
