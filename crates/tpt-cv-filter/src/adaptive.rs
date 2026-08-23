// SPDX-License-Identifier: MIT OR Apache-2.0

//! Adaptive thresholding — binarize using a *locally* computed mean so
//! unevenly lit scenes (shadows, gradients) still segment cleanly. This is
//! the public standalone op for the pattern the document-scanner demo
//! previously hand-rolled.
//!
//! Allocation-free and `no_std` compatible: local means are computed directly
//! from a clipped square window (Gaussian weighting uses a fixed stack
//! kernel, capped at [`MAX_RADIUS`]).

use tpt_cv_core::image::{Image, ImageMut};
use tpt_cv_core::pixel::Sample;

/// Maximum supported window radius (window side `2 * MAX_RADIUS + 1 == 15`).
pub const MAX_RADIUS: usize = 7;

/// Local-mean estimator used by [`adaptive_threshold`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Method {
    /// Unweighted box average over the window.
    #[default]
    Mean,
    /// Gaussian-weighted mean over the window (sigma = `radius / 2`).
    Gaussian,
}

/// Thresholding polarity for [`adaptive_threshold`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Polarity {
    /// Output `255` where `src > local_mean - c` (foreground bright).
    #[default]
    Binary,
    /// Output `255` where `src <= local_mean - c` (foreground dark).
    BinaryInv,
}

const MAX_WINDOW: usize = (2 * MAX_RADIUS + 1) * (2 * MAX_RADIUS + 1);

#[inline]
fn side(radius: usize) -> isize {
    2 * radius as isize + 1
}

/// Adaptively threshold `src` into the binary `dst` (`u8`, values 0/255).
///
/// For each pixel a local mean is computed with `method` over a clipped
/// square window of radius `radius`; the pixel is compared against
/// `local_mean - c` per `polarity`. Border handling clips the window at the
/// image boundary. Returns `false` on size mismatch or invalid parameters.
pub fn adaptive_threshold<T: Sample>(
    src: &Image<'_, T, 1>,
    radius: usize,
    c: f32,
    method: Method,
    polarity: Polarity,
    dst: &mut ImageMut<'_, u8, 1>,
) -> bool {
    if src.width() != dst.width()
        || src.height() != dst.height()
        || radius == 0
        || radius > MAX_RADIUS
    {
        return false;
    }
    let w = src.width();
    let h = src.height();

    // Optional Gaussian weights (fixed stack buffer, row-major over window),
    // normalized once so the weighted sum is a true mean.
    let mut weights = [0.0f32; MAX_WINDOW];
    if method == Method::Gaussian {
        let sigma = (radius as f32 / 2.0).max(0.5);
        let inv2s2 = 1.0 / (2.0 * sigma * sigma);
        let mut wsum = 0.0f32;
        for dy in -(radius as isize)..=(radius as isize) {
            for dx in -(radius as isize)..=(radius as isize) {
                let d2 = (dx * dx + dy * dy) as f32;
                let wgt = (-d2 * inv2s2).exp();
                wsum += wgt;
                weights[((dy + radius as isize) * side(radius) + dx + radius as isize) as usize] =
                    wgt;
            }
        }
        for wgt in weights.iter_mut() {
            *wgt /= wsum;
        }
    }

    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        for (x, cell) in dst.row_mut(y).iter_mut().enumerate() {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            let mut mean = 0.0f32;
            match method {
                Method::Mean => {
                    let mut n = 0u64;
                    for ny in y0..y1 {
                        for nx in x0..x1 {
                            mean += src.pixel(nx, ny).scalar().as_f32();
                            n += 1;
                        }
                    }
                    mean /= n as f32;
                }
                Method::Gaussian => {
                    for ny in y0..y1 {
                        for nx in x0..x1 {
                            let wgt = weights[((ny as isize - y as isize + radius as isize)
                                * side(radius)
                                + (nx as isize - x as isize + radius as isize))
                                as usize];
                            mean += wgt * src.pixel(nx, ny).scalar().as_f32();
                        }

                        #[cfg(test)]
                        mod tests {
                            use super::*;
                            use tpt_cv_core::image::ImageBuf;
                            use tpt_cv_core::pixel::Pixel;

                            /// A gradient-lit surface (100 at left rising to 175 at right) with a dark
                            /// glyph; global thresholding cannot separate it, adaptive can.
                            fn gradient_scene() -> ImageBuf<u8, 1> {
                                let w = 16;
                                let h = 4;
                                let mut img = ImageBuf::<u8, 1>::new(w, h);
                                for y in 0..h {
                                    for x in 0..w {
                                        let bg = 100 + x * 5;
                                        let v = if x >= 6 && x <= 9 { bg - 60 } else { bg };
                                        img.as_image_mut().set_pixel(x, y, Pixel::new([v as u8]));
                                    }
                                }
                                img
                            }

                            #[test]
                            fn segments_glyph_on_gradient() {
                                let src = gradient_scene();
                                let mut dst = ImageBuf::<u8, 1>::new(16, 4);
                                assert!(adaptive_threshold(
                                    &src.as_image(),
                                    3,
                                    10.0,
                                    Method::Mean,
                                    Polarity::Binary,
                                    &mut dst.as_image_mut()
                                ));
                                // Glyph pixels are dark relative to their neighborhood -> white out.
                                assert_eq!(dst.as_image().pixel(7, 1).scalar(), 255);
                                assert_eq!(dst.as_image().pixel(8, 2).scalar(), 255);
                                // Background pixels stay black even on the bright side.
                                assert_eq!(dst.as_image().pixel(14, 1).scalar(), 0);
                                assert_eq!(dst.as_image().pixel(1, 1).scalar(), 0);
                            }

                            #[test]
                            fn inverted_polarity_flips_output() {
                                let src = ImageBuf::<u8, 1>::with_value(8, 8, 128);
                                let mut bin = ImageBuf::<u8, 1>::new(8, 8);
                                let mut inv = ImageBuf::<u8, 1>::new(8, 8);
                                assert!(adaptive_threshold(
                                    &src.as_image(),
                                    2,
                                    5.0,
                                    Method::Mean,
                                    Polarity::Binary,
                                    &mut bin.as_image_mut()
                                ));
                                assert!(adaptive_threshold(
                                    &src.as_image(),
                                    2,
                                    5.0,
                                    Method::Mean,
                                    Polarity::BinaryInv,
                                    &mut inv.as_image_mut()
                                ));
                                // Flat image: v == mean > mean - c -> Binary gives 255 everywhere.
                                assert_eq!(bin.as_image().pixel(3, 3).scalar(), 255);
                                assert_eq!(inv.as_image().pixel(3, 3).scalar(), 0);
                            }

                            #[test]
                            fn gaussian_method_runs() {
                                let src = gradient_scene();
                                let mut dst = ImageBuf::<u8, 1>::new(16, 4);
                                assert!(adaptive_threshold(
                                    &src.as_image(),
                                    4,
                                    10.0,
                                    Method::Gaussian,
                                    Polarity::Binary,
                                    &mut dst.as_image_mut()
                                ));
                                assert_eq!(dst.as_image().pixel(7, 2).scalar(), 255);
                                assert_eq!(dst.as_image().pixel(13, 2).scalar(), 0);
                            }

                            #[test]
                            fn rejects_invalid_parameters() {
                                let src = ImageBuf::<u8, 1>::new(4, 4);
                                let mut dst = ImageBuf::<u8, 1>::new(4, 4);
                                for bad in [0usize, MAX_RADIUS + 1] {
                                    assert!(!adaptive_threshold(
                                        &src.as_image(),
                                        bad,
                                        5.0,
                                        Method::Mean,
                                        Polarity::Binary,
                                        &mut dst.as_image_mut()
                                    ));
                                }
                                let mut other = ImageBuf::<u8, 1>::new(3, 3);
                                assert!(!adaptive_threshold(
                                    &src.as_image(),
                                    1,
                                    5.0,
                                    Method::Mean,
                                    Polarity::Binary,
                                    &mut other.as_image_mut()
                                ));
                            }
                        }
                    }
                }
            }
            let v = src.pixel(x, y).scalar().as_f32();
            let on = if v > mean - c { 255u8 } else { 0 };
            *cell = match polarity {
                Polarity::Binary => on,
                Polarity::BinaryInv => 255 - on,
            };
        }
    }
    true
}
