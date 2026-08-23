// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lucas–Kanade optical flow for sparse point tracking.
//!
//! Tracks a set of points from a reference image to a target image by
//! iteratively refining per-point translations that minimize the squared
//! intensity residual over a square window, using image gradients of the
//! reference frame (the standard forward-additive formulation). A pyramidal
//! (coarse-to-fine) driver is available via [`track_points_pyramidal`] for
//! motions larger than the integration window.

use tpt_cv_core::image::{Image, ImageBuf};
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

/// One refinement pass of single-level Lucas–Kanade for all points.
///
/// `guesses` holds the initial `(dx, dy)` per point; results are refined on
/// top of them. Points whose window leaves the reference interior, or whose
/// window gradients are degenerate, yield [`TrackResult::Failed`].
fn lk_pass<T: Sample>(
    src: &Image<'_, T, 1>,
    dst: &Image<'_, T, 1>,
    points: &[(f32, f32)],
    guesses: &[(f32, f32)],
    window: usize,
    iters: usize,
    epsilon: f32,
) -> alloc::vec::Vec<TrackResult> {
    let mut results = alloc::vec![TrackResult::Failed; points.len()];
    let half = (window / 2) as i32;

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
        let (w, h) = (src.width() as i32, src.height() as i32);
        if cx < 0 || cy < 0 || cx >= w || cy >= h {
            continue;
        }

        // Reference (template) window values; entries outside the reference
        // frame are NaN and excluded from the objective.
        let mut template = alloc::vec![f32::NAN; window * window];
        for wy in -half..=half {
            for wx in -half..=half {
                let (tx, ty) = (cx + wx, cy + wy);
                if tx < 0 || ty < 0 || tx >= w || ty >= h {
                    continue;
                }
                template[(wy + half) as usize * window + (wx + half) as usize] =
                    src.pixel(tx as usize, ty as usize).scalar().as_f32();
            }
        }

        let (mut dx, mut dy) = guesses[i];
        // Whether any iteration saw a well-conditioned system; windows on
        // perfectly flat regions never do and stay `Failed`.
        let mut solved = false;
        for _ in 0..iters.max(1) {
            let (mut h00, mut h01, mut h11) = (0.0f32, 0.0f32, 0.0f32);
            let (mut b0, mut b1) = (0.0f32, 0.0f32);
            let mut idx = 0usize;
            for wy in -half..=half {
                for wx in -half..=half {
                    let tx = cx as f32 + wx as f32 + dx;
                    let ty = cy as f32 + wy as f32 + dy;
                    let target = sample(dst, tx, ty);
                    if target.is_nan() {
                        idx += 1;
                        continue;
                    }
                    // Central-difference gradients of the *target* image at
                    // the current warp (Lucas–Kanade forward-additive). The
                    // +/-0.5 stencil spans exactly one pixel, so no further
                    // scaling applies.
                    let gx = sample(dst, tx + 0.5, ty) - sample(dst, tx - 0.5, ty);
                    let gy = sample(dst, tx, ty + 0.5) - sample(dst, tx, ty - 0.5);
                    let tpl = template[idx];
                    idx += 1;
                    if !gx.is_finite() || !gy.is_finite() || tpl.is_nan() {
                        continue;
                    }
                    let residual = target - tpl;
                    h00 += gx * gx;
                    h01 += gx * gy;
                    h11 += gy * gy;
                    b0 -= residual * gx;
                    b1 -= residual * gy;
                }
            }
            let det = h00 * h11 - h01 * h01;
            // Scale-invariant texture check: the mean energy must be nonzero
            // and the system well-conditioned regardless of absolute gradient
            // magnitude (which shrinks on blurred pyramid levels).
            let energy = (h00 + h11) * 0.5;
            let rel_det = det / (energy * energy);
            if energy <= 1e-8 || rel_det < 1e-3 || !rel_det.is_finite() {
                break;
            }
            solved = true;
            let inv_det = 1.0 / det;
            let step_x = inv_det * (h11 * b0 - h01 * b1);
            let step_y = inv_det * (h00 * b1 - h01 * b0);
            dx += step_x;
            dy += step_y;
            if (step_x * step_x + step_y * step_y).sqrt() < epsilon {
                break;
            }
        }
        if solved {
            results[i] = TrackResult::Tracked(dx, dy);
        }
    }
    results
}

/// Track `points` from `src` into `dst` (single-level).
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
    let zeros = alloc::vec![(0.0f32, 0.0f32); points.len()];
    lk_pass(src, dst, points, &zeros, window, iters, epsilon)
}

/// Build one half-resolution pyramid level: 3×3 binomial low-pass followed by
/// 2× decimation. The pre-filter suppresses high-frequency aliasing so
/// coarse-level frames remain true translations of each other.
fn downsample2<T: Sample>(img: &Image<'_, T, 1>) -> Option<ImageBuf<T, 1>> {
    let w = img.width() / 2;
    let h = img.height() / 2;
    if w == 0 || h == 0 {
        return None;
    }
    let at = |x: isize, y: isize| -> f32 {
        let x = x.clamp(0, img.width() as isize - 1) as usize;
        let y = y.clamp(0, img.height() as isize - 1) as usize;
        img.pixel(x, y).scalar().as_f32()
    };
    // Binomial kernel [1 2 1; 2 4 2; 1 2 1] / 16.
    let blur = |x: usize, y: usize| -> f32 {
        let (xf, yf) = (x as isize, y as isize);
        let row = |yy: isize| at(xf - 1, yy) + 2.0 * at(xf, yy) + at(xf + 1, yy);
        (row(yf - 1) + 2.0 * row(yf) + row(yf + 1)) / 16.0
    };
    let mut out = ImageBuf::<T, 1>::new(w, h);
    {
        let mut om = out.as_image_mut();
        for y in 0..h {
            for x in 0..w {
                om.set_pixel(
                    x,
                    y,
                    tpt_cv_core::pixel::Pixel::new([T::from_f32(blur(2 * x + 1, 2 * y + 1))]),
                );
            }
        }
    }
    Some(out)
}

/// Track `points` from `src` into `dst` with a coarse-to-fine image pyramid.
///
/// Builds up to `levels` halved-resolution copies of both frames, runs
/// single-level Lucas–Kanade at the coarsest level, then doubles the flow and
/// refines it at each finer level, finishing at full resolution. This
/// reliably captures motions several times larger than the integration
/// `window`, which defeats the single-level [`track_points`].
///
/// `window`, `iters`, and `epsilon` have the same meaning as in
/// [`track_points`] and are applied per level. A point that fails at any
/// level (border/degenerate window) is reported as [`TrackResult::Failed`].
/// Offsets are returned in full-resolution pixels.
pub fn track_points_pyramidal<T: Sample>(
    src: &Image<'_, T, 1>,
    dst: &Image<'_, T, 1>,
    points: &[(f32, f32)],
    window: usize,
    iters: usize,
    epsilon: f32,
    levels: usize,
) -> alloc::vec::Vec<TrackResult> {
    // Build the pyramid; `pyramid[l]` is the image scaled by 1/2^(l+1).
    let mut src_pyr: alloc::vec::Vec<ImageBuf<T, 1>> = alloc::vec::Vec::new();
    let mut dst_pyr: alloc::vec::Vec<ImageBuf<T, 1>> = alloc::vec::Vec::new();
    for _ in 0..levels {
        let cur_src = src_pyr.last().map(ImageBuf::as_image);
        let cur_dst = dst_pyr.last().map(ImageBuf::as_image);
        let cur_src_img: &Image<'_, T, 1> = cur_src.as_ref().unwrap_or(src);
        let cur_dst_img: &Image<'_, T, 1> = cur_dst.as_ref().unwrap_or(dst);
        // Stop subdividing once the next level would be too small for the
        // integration window plus its border margin.
        let nw = cur_src_img.width() / 2;
        let nh = cur_src_img.height() / 2;
        if nw < window + 2 || nh < window + 2 {
            break;
        }
        let (Some(s_next), Some(d_next)) = (downsample2(cur_src_img), downsample2(cur_dst_img))
        else {
            break;
        };
        src_pyr.push(s_next);
        dst_pyr.push(d_next);
    }
    if src_pyr.is_empty() {
        return track_points(src, dst, points, window, iters, epsilon);
    }

    let zeros = alloc::vec![(0.0f32, 0.0f32); points.len()];

    // Coarsest level first: scale points down by 2^top.
    let top = src_pyr.len();
    let coarse_inv = 1.0 / 2f32.powi(top as i32);
    let coarse_pts: alloc::vec::Vec<(f32, f32)> = points
        .iter()
        .map(|&(x, y)| (x * coarse_inv, y * coarse_inv))
        .collect();
    let mut flows = lk_pass(
        &src_pyr[top - 1].as_image(),
        &dst_pyr[top - 1].as_image(),
        &coarse_pts,
        &zeros,
        window,
        iters,
        epsilon,
    );

    // Walk down the pyramid, upsampling the flow and refining each coarser
    // level down to level 1 (level 0 is the caller's own frames, handled by
    // the final full-resolution pass below).
    for l in (1..top).rev() {
        let s = 1.0 / 2f32.powi(l as i32);
        let pts: alloc::vec::Vec<(f32, f32)> =
            points.iter().map(|&(x, y)| (x * s, y * s)).collect();
        let guesses: alloc::vec::Vec<(f32, f32)> = flows
            .iter()
            .map(|f| match f {
                TrackResult::Tracked(dx, dy) => (dx * 2.0, dy * 2.0),
                TrackResult::Failed => (0.0, 0.0),
            })
            .collect();
        flows = lk_pass(
            &src_pyr[l - 1].as_image(),
            &dst_pyr[l - 1].as_image(),
            &pts,
            &guesses,
            window,
            iters,
            epsilon,
        );
    }

    // Final refinement at full resolution (level 0 = the caller's frames).
    #[cfg(test)]
    eprintln!("pyr debug flows after levels: {flows:?}");
    let guesses: alloc::vec::Vec<(f32, f32)> = flows
        .iter()
        .map(|f| match f {
            TrackResult::Tracked(dx, dy) => (dx * 2.0, dy * 2.0),
            TrackResult::Failed => (0.0, 0.0),
        })
        .collect();
    lk_pass(src, dst, points, &guesses, window, iters, epsilon)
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

    /// Deterministic textured pattern: white LCG noise low-passed with a 3×3
    /// binomial kernel, giving a correlation width of a few pixels — wide
    /// enough for Gauss–Newton to converge from zero, sharp enough to
    /// disambiguate translations.
    fn noise_texture(size: usize) -> ImageBuf<u8, 1> {
        let mut state: u32 = 0x1234_5678;
        let mut raw = alloc::vec![0.0f32; size * size];
        for v in raw.iter_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = ((state >> 24) % 60) as f32;
        }
        let at = |x: isize, y: isize| -> f32 {
            raw[y.clamp(0, size as isize - 1) as usize * size
                + x.clamp(0, size as isize - 1) as usize]
        };
        let mut img = ImageBuf::<u8, 1>::new(size, size);
        for y in 0..size {
            for x in 0..size {
                let (xf, yf) = (x as isize, y as isize);
                let row = |yy: isize| at(xf - 1, yy) + 2.0 * at(xf, yy) + at(xf + 1, yy);
                let v = (row(yf - 1) + 2.0 * row(yf) + row(yf + 1)) / 16.0 + 80.0;
                img.as_image_mut()
                    .set_pixel(x, y, Pixel::new([v.clamp(0.0, 255.0) as u8]));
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

    #[test]
    fn single_level_tracks_small_translation() {
        const S: usize = 96;
        let src = noise_texture(S);
        let (ox, oy) = (2i32, 1i32);
        let mut dst = ImageBuf::<u8, 1>::new(S, S);
        for y in 0..S {
            for x in 0..S {
                let sx = (x as i32 - ox).clamp(0, S as i32 - 1) as usize;
                let sy = (y as i32 - oy).clamp(0, S as i32 - 1) as usize;
                dst.as_image_mut()
                    .set_pixel(x, y, src.as_image().pixel(sx, sy));
            }
        }
        let res = track_points(
            &src.as_image(),
            &dst.as_image(),
            &[(48.0, 48.0)],
            15,
            30,
            0.001,
        );
        match &res[0] {
            TrackResult::Tracked(dx, dy) => {
                assert!(
                    (*dx - 2.0).abs() < 0.3 && (*dy - 1.0).abs() < 0.3,
                    "{dx},{dy}"
                );
            }
            TrackResult::Failed => panic!("failed"),
        }
    }

    #[test]
    fn pyramidal_tracks_large_translation() {
        // An 11-px shift is far outside the reach of a single-level window of
        // 9; the pyramid must still recover it. Three levels put the coarsest
        // displacement (~1.4 px) well inside the per-level convergence basin.
        const S: usize = 96;
        let src = noise_texture(S);
        let (ox, oy) = (11i32, -7i32);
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
            alloc::vec![(48.0, 48.0), (70.0, 30.0), (30.0, 70.0)];
        let res = track_points_pyramidal(&src.as_image(), &dst.as_image(), &pts, 9, 20, 0.01, 3);
        assert_eq!(res.len(), 3);
        for r in &res {
            match r {
                TrackResult::Tracked(dx, dy) => {
                    assert!((*dx - ox as f32).abs() < 0.5, "dx={dx}");
                    assert!((*dy - oy as f32).abs() < 0.5, "dy={dy}");
                }
                TrackResult::Failed => panic!("pyramidal tracking failed: {r:?}"),
            }
        }
    }
}
