// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lucas–Kanade optical flow for sparse point tracking.
//!
//! Tracks a set of points from a reference image to a target image by
//! iteratively refining per-point translations that minimize the squared
//! intensity residual over a square window, using image gradients of the
//! reference frame (the standard forward-additive formulation). Single-level;
//! for large motions wrap this in an image pyramid.

use tpt_cv_core::image::Image;
use tpt_cv_core::pixel::Sample;

/// Outcome for one tracked point.
#[derive(Clone, Debug)]
pub enum TrackResult {
    /// Point tracked successfully to the given offset `(dx, dy)` in pixels.
    Tracked(f32, f32),
    /// Tracking failed for this point (too close to the border, or a
    /// degenerate gradient window).
    Failed,
}

/// Track `points` from `src` into `dst`.
///
/// * `window` — odd side length of the integration window (e.g. 15).
/// * `iters` — refinement iterations per point (e.g. 20).
/// * `epsilon` — convergence threshold on the update norm (e.g. 0.01).
///
/// Returns one result per input point, in order.
pub fn track_points<T: Sample>(
    src: &Image<'_, T, 1>,
    dst: &Image<'_, T, 1>,
    points: &[(f32, f32)],
    window: usize,
    iters: usize,
    epsilon: f32,
) -> alloc::vec::Vec<TrackResult> {
    let mut results = alloc::vec![TrackResult::Failed; points.len()];
    let half = (window / 2) as i32;

    // Central-difference gradients of the reference frame.
    let grad = |x: usize, y: usize| -> (f32, f32) {
        let at = |xx: usize, yy: usize| src.pixel(xx, yy).scalar().as_f32();
        let xm = x.saturating_sub(1);
        let xp = (x + 1).min(src.width() - 1);
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(src.height() - 1);
        ((at(xp, y) - at(xm, y)) * 0.5, (at(x, yp) - at(x, ym)) * 0.5)
    };

    // Bilinear sampler; returns NaN outside the interior.
    let sample = |img: &Image<'_, T, 1>, x: f32, y: f32| -> f32 {
        let xi = x.floor() as isize;
        let yi = y.floor() as isize;
        if xi < 0 || yi < 0 || xi + 1 >= img.width() as isize || yi + 1 >= img.height() as isize {
            return f32::NAN;
        }
        let (fx, fy) = (x - xi as f32, y - yi as f32);
        let p = |xx: usize, yy: usize| img.pixel(xx, yy).scalar().as_f32();
        let (x0, y0, x1, y1) = (xi as usize, yi as usize, xi as usize + 1, yi as usize + 1);
        let top = p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx;
        let bot = p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx;
        top * (1.0 - fy) + bot * fy
    };

    for (i, &(px, py)) in points.iter().enumerate() {
        let cx = px.round() as i32;
        let cy = py.round() as i32;
        if cx - half < 1 || cy - half < 1 {
            continue;
        }
        if cx + half >= src.width() as i32 - 1 || cy + half >= src.height() as i32 - 1 {
            continue;
        }

        // Window gradients, structure tensor, and reference template.
        let mut ata00 = 0.0f32;
        let mut ata01 = 0.0f32;
        let mut ata11 = 0.0f32;
        let mut template = alloc::vec::Vec::with_capacity(window * window);
        let mut grads = alloc::vec::Vec::with_capacity(window * window);
        for wy in -half..=half {
            for wx in -half..=half {
                let g = grad((cx + wx) as usize, (cy + wy) as usize);
                ata00 += g.0 * g.0;
                ata01 += g.0 * g.1;
                ata11 += g.1 * g.1;
                grads.push(g);
                template.push(
                    src.pixel((cx + wx) as usize, (cy + wy) as usize)
                        .scalar()
                        .as_f32(),
                );
            }
        }
        // 2×2 determinant must be well-conditioned (texture requirement).
        let det = ata00 * ata11 - ata01 * ata01;
        if det < 1e-6 || !det.is_finite() {
            continue;
        }
        let inv_det = 1.0 / det;

        let mut dx = 0.0f32;
        let mut dy = 0.0f32;
        for _ in 0..iters.max(1) {
            let mut atb0 = 0.0f32;
            let mut atb1 = 0.0f32;
            let mut idx = 0usize;
            for wy in -half..=half {
                for wx in -half..=half {
                    let target =
                        sample(dst, cx as f32 + wx as f32 + dx, cy as f32 + wy as f32 + dy);
                    if !target.is_nan() {
                        let residual = target - template[idx];
                        atb0 -= residual * grads[idx].0;
                        atb1 -= residual * grads[idx].1;
                    }
                    idx += 1;
                }
            }
            // Solve the 2×2 normal system and accumulate the update.
            let step_x = inv_det * (ata11 * atb0 - ata01 * atb1);
            let step_y = inv_det * (ata00 * atb1 - ata01 * atb0);
            dx += step_x;
            dy += step_y;
            if (step_x * step_x + step_y * step_y).sqrt() < epsilon {
                break;
            }
        }
        results[i] = TrackResult::Tracked(dx, dy);
    }
    results
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;
    use tpt_cv_core::pixel::Pixel;

    fn checkerboard(size: usize, cell: usize) -> ImageBuf<u8, 1> {
        let mut img = ImageBuf::<u8, 1>::new(size, size);
        for y in 0..size {
            for x in 0..size {
                let v = if ((x / cell) + (y / cell)).is_multiple_of(2) {
                    220
                } else {
                    35
                };
                img.as_image_mut().set_pixel(x, y, Pixel::new([v]));
            }
        }
        img
    }

    #[test]
    fn tracks_pure_translation() {
        const S: usize = 96;
        let src = checkerboard(S, 6);
        let (ox, oy) = (3i32, 2i32);
        let mut dst = ImageBuf::<u8, 1>::new(S, S);
        for y in 0..S {
            for x in 0..S {
                let sx = (x as i32 - ox).clamp(0, S as i32 - 1) as usize;
                let sy = (y as i32 - oy).clamp(0, S as i32 - 1) as usize;
                dst.as_image_mut()
                    .set_pixel(x, y, src.as_image().pixel(sx, sy));
            }
        }

        let pts: alloc::vec::Vec<(f32, f32)> =
            alloc::vec![(40.0, 40.0), (60.0, 30.0), (30.0, 70.0)];
        let res = track_points(&src.as_image(), &dst.as_image(), &pts, 15, 20, 0.01);
        assert_eq!(res.len(), 3);
        for r in &res {
            match r {
                TrackResult::Tracked(dx, dy) => {
                    assert!((*dx - ox as f32).abs() < 0.25, "dx={dx}");
                    assert!((*dy - oy as f32).abs() < 0.25, "dy={dy}");
                }
                TrackResult::Failed => panic!("tracking failed"),
            }
        }
    }

    #[test]
    fn fails_on_flat_regions() {
        const S: usize = 48;
        let mut src = ImageBuf::<u8, 1>::new(S, S);
        let mut dst = ImageBuf::<u8, 1>::new(S, S);
        for y in 0..S {
            for x in 0..S {
                src.as_image_mut().set_pixel(x, y, Pixel::new([100]));
                dst.as_image_mut().set_pixel(x, y, Pixel::new([100]));
            }
        }
        let res = track_points(
            &src.as_image(),
            &dst.as_image(),
            &[(24.0, 24.0)],
            9,
            10,
            0.01,
        );
        assert!(matches!(res[0], TrackResult::Failed));
    }
}
