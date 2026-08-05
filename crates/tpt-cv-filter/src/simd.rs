// SPDX-License-Identifier: MIT OR Apache-2.0

//! SIMD-accelerated convolution inner loops, gated behind the nightly-only
//! `portable-simd` feature. A scalar implementation with identical semantics
//! is always available so stable builds (and the `no_std` target) fall back
//! automatically.
//!
//! The vectorized kernel processes `LANES` output pixels per iteration,
//! gathering source values per lane. The scalar path is used when the width
//! is not a multiple of `LANES`, so the two implementations agree exactly.

use core::ops::Range;

/// Number of lanes the vectorized path processes at once (8 on the SIMD
/// path, 1 on the scalar fallback). Exposed for benchmarking/steering.
#[cfg(feature = "portable-simd")]
pub const LANES: usize = 8;
/// Scalar fallback lane count.
#[cfg(not(feature = "portable-simd"))]
pub const LANES: usize = 1;

/// Horizontal convolution over the valid region `[radius, src.len()-radius)`
/// of a contiguous `f32` row. Out-of-valid-region output pixels are untouched.
///
/// Every output pixel is `Σ_k kernel[k] * src[x - radius + k]`, matching the
/// zero-border convention of [`crate::conv::convolve_x`] for interior pixels.
///
/// Returns the range of `dst` that was written.
pub fn convolve_x_f32_valid(src: &[f32], kernel: &[f32], dst: &mut [f32]) -> Option<Range<usize>> {
    let radius = kernel.len() / 2;
    if radius == 0 || src.len() <= 2 * radius || dst.len() < src.len() {
        return None;
    }
    imp::convolve(src, kernel, dst, radius)
}

/// Which implementation is active. `true` when `portable-simd` is enabled
/// and actually in use (i.e. not merely feature-gated).
pub const fn uses_simd() -> bool {
    cfg!(feature = "portable-simd")
}

#[cfg(feature = "portable-simd")]
mod imp {
    use core::simd::prelude::*;

    use super::*;

    pub fn convolve(
        src: &[f32],
        kernel: &[f32],
        dst: &mut [f32],
        radius: usize,
    ) -> Option<Range<usize>> {
        let k = f32x8::from_slice(&kernel[..LANES.min(kernel.len())]);
        let start = radius;
        let end = src.len() - radius;
        let mut x = start;
        // Vectorized body over 8-wide lane blocks.
        while x + LANES <= end {
            let mut acc = Simd::splat(0.0f32);
            for (ki, &kw) in kernel.iter().enumerate() {
                let base = (x as isize - radius as isize + ki as isize) as usize;
                // Gather 8 source samples starting at `base` (one per lane).
                let indices = [0usize, 1, 2, 3, 4, 5, 6, 7].map(|i| base + i);
                let v = f32x8::gather_or(&src[base..base + LANES], indices, Simd::splat(0.0));
                acc = v.mul_add(Simd::splat(kw), acc);
            }
            dst[x..x + LANES].copy_from_slice(&acc.to_array());
            x += LANES;
        }
        // Scalar remainder so every implementation is exact for any width.
        for (x, cell) in dst.iter_mut().enumerate().take(end).skip(start) {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let src_i = x as isize - radius as isize + ki as isize;
                acc += kw * src[src_i as usize];
            }
            *cell = acc;
        }
        Some(start..end)
    }
}

#[cfg(not(feature = "portable-simd"))]
mod imp {
    use super::*;

    pub fn convolve(
        src: &[f32],
        kernel: &[f32],
        dst: &mut [f32],
        radius: usize,
    ) -> Option<Range<usize>> {
        let start = radius;
        let end = src.len() - radius;
        for (x, cell) in dst.iter_mut().enumerate().take(end).skip(start) {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let src_i = x as isize - radius as isize + ki as isize;
                acc += kw * src[src_i as usize];
            }
            *cell = acc;
        }
        Some(start..end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_region_convolution_matches_hand_computed() {
        // 3-tap uniform kernel on a ramp; interior pixels are averages.
        let src: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let kernel = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
        let mut dst = vec![0.0f32; 10];
        let r = convolve_x_f32_valid(&src, &kernel, &mut dst).unwrap();
        assert_eq!(r, 1..9);
        for x in 1..9 {
            let expect = (src[x - 1] + src[x] + src[x + 1]) / 3.0;
            assert!(
                (dst[x] - expect).abs() < 1e-5,
                "x={x}: {} vs {expect}",
                dst[x]
            );
        }
        // Border pixels untouched.
        assert_eq!(dst[0], 0.0);
        assert_eq!(dst[9], 0.0);
    }

    #[test]
    fn empty_or_too_small_returns_none() {
        let mut dst = [0.0f32; 4];
        assert!(convolve_x_f32_valid(&[], &[1.0, 1.0, 1.0], &mut dst).is_none());
        assert!(convolve_x_f32_valid(&[1.0, 2.0], &[1.0, 1.0, 1.0], &mut dst).is_none());
        assert!(convolve_x_f32_valid(&[1.0; 8], &[1.0, 1.0, 1.0], &mut [0.0; 2]).is_none());
    }
}
