// SPDX-License-Identifier: MIT OR Apache-2.0

//! Hough transform — line and circle detection over a binary edge image.
//!
//! The accumulator lives in an `alloc::vec::Vec` (its size scales with image
//! diameter), so this module is gated behind the `alloc` feature like
//! [`crate::contour`] and [`crate::edge`].

use alloc::vec::Vec;
use core::cmp::Reverse;
use tpt_cv_core::image::Image;

/// A line detected by [`hough_lines`] in normal (rho/theta) form:
/// `x * cos(theta) + y * sin(theta) = rho`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Line {
    /// Perpendicular distance from the origin to the line, in pixels.
    pub rho: f32,
    /// Angle of the line normal, in radians (`0..PI`).
    pub theta: f32,
    /// Accumulator votes supporting the line.
    pub votes: u32,
}

/// A circle detected by [`hough_circles`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Circle {
    /// Center X, in pixels.
    pub x: f32,
    /// Center Y, in pixels.
    pub y: f32,
    /// Radius, in pixels.
    pub r: f32,
    /// Accumulator votes supporting the circle.
    pub votes: u32,
}

fn edge_points(src: &Image<'_, u8, 1>) -> Vec<(usize, usize)> {
    let w = src.width();
    let h = src.height();
    let mut pts = Vec::new();
    if let Some(slice) = src.as_contiguous_slice() {
        pts.extend(
            slice
                .iter()
                .enumerate()
                .filter(|(_, &v)| v != 0)
                .map(|(i, _)| (i % w, i / w)),
        );
    } else {
        for y in 0..h {
            for x in 0..w {
                if src.pixel(x, y).scalar() != 0 {
                    pts.push((x, y));
                }
            }
        }
    }
    pts
}

/// Detect lines in a binary edge image with the Hough transform.
///
/// * `theta_res_deg` — angular accumulator resolution in degrees (e.g. `1.0`).
/// * `min_votes` — minimum accumulator count for a peak to be reported.
///
/// Returns detections sorted by descending votes; peaks are non-maximum
/// suppressed within a ±2 accumulator cell neighborhood on both axes.
pub fn hough_lines(src: &Image<'_, u8, 1>, theta_res_deg: f32, min_votes: u32) -> Vec<Line> {
    let w = src.width();
    let h = src.height();
    if !(theta_res_deg > 0.0 && theta_res_deg <= 90.0) || w == 0 || h == 0 {
        return Vec::new();
    }
    let n_theta = (180.0 / theta_res_deg).ceil() as usize;
    let diag = ((w * w + h * h) as f32).sqrt();
    let n_rho = (2.0 * diag).ceil() as usize + 1;

    let mut acc = vec![0u32; n_theta * n_rho];
    for (x, y) in edge_points(src) {
        let xf = x as f32;
        let yf = y as f32;
        for t in 0..n_theta {
            let theta = t as f32 * theta_res_deg.to_radians();
            let rho = xf * theta.cos() + yf * theta.sin();
            let ri = ((rho + diag) as isize).clamp(0, n_rho as isize - 1) as usize;
            acc[ri * n_theta + t] += 1;
        }
    }

    // Non-maximum suppression + threshold.
    let mut out = Vec::new();
    for t in 0..n_theta {
        for r in 0..n_rho {
            let v = acc[r * n_theta + t];
            if v < min_votes {
                continue;
            }
            let mut is_max = true;
            for dr in -2isize..=2 {
                for dt in -2isize..=2 {
                    let (nr, nt) = (r as isize + dr, t as isize + dt);
                    if nr < 0 || nt < 0 || nr >= n_rho as isize || nt >= n_theta as isize {
                        continue;
                    }
                    let nv = acc[nr as usize * n_theta + nt as usize];
                    // Tie-break toward the smaller index so exactly one peak wins.
                    if nv > v || (nv == v && (nr as usize, nt as usize) < (r, t)) {
                        is_max = false;
                    }
                }
            }
            if is_max {
                out.push(Line {
                    rho: r as f32 - diag,
                    theta: t as f32 * theta_res_deg.to_radians(),
                    votes: v,
                });
            }
        }
    }
    out.sort_by_key(|l| Reverse(l.votes));
    out
}

/// Detect circles in a binary edge image with the Hough transform.
///
/// Votes are cast along the full circumference of each candidate radius at
/// every edge pixel; centers are found by 3D (x, y, r) accumulation with
/// non-maximum suppression. For small images / radius ranges only —
/// complexity is O(edges × radii × circumference).
pub fn hough_circles(
    src: &Image<'_, u8, 1>,
    r_min: u32,
    r_max: u32,
    min_votes: u32,
) -> Vec<Circle> {
    let w = src.width();
    let h = src.height();
    if r_min == 0 || r_max < r_min || w == 0 || h == 0 {
        return Vec::new();
    }
    let radii: Vec<u32> = (r_min..=r_max).collect();
    let mut acc = vec![0u32; w * h * radii.len()];
    let idx = |x: usize, y: usize, ri: usize| (y * w + x) * radii.len() + ri;

    for &(ex, ey) in &edge_points(src) {
        for (ri, &r) in radii.iter().enumerate() {
            let rf = r as f32;
            // Sample the full circle at ~1px arc spacing.
            let steps = (2.0 * core::f32::consts::PI * rf).ceil() as usize;
            for s in 0..steps {
                let phi = s as f32 / steps as f32 * 2.0 * core::f32::consts::PI;
                let cx = ex as f32 + rf * phi.cos();
                let cy = ey as f32 + rf * phi.sin();
                let cxi = cx.round() as isize;
                let cyi = cy.round() as isize;
                if cxi < 0 || cyi < 0 || cxi >= w as isize || cyi >= h as isize {
                    continue;
                }
                acc[idx(cxi as usize, cyi as usize, ri)] += 1;
            }
        }
    }

    // Non-maximum suppression in (x, y, r), tie-broken toward smaller indices.
    let mut out = Vec::new();
    for (i, &v) in acc.iter().enumerate() {
        if v < min_votes {
            continue;
        }
        let ri = i % radii.len();
        let xy = i / radii.len();
        let (cx, cy) = (xy % w, xy / w);
        let mut is_max = true;
        'nb: for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                for dri in [-1isize, 0, 1] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    let nri = ri as isize + dri;
                    if nx < 0
                        || ny < 0
                        || nx >= w as isize
                        || ny >= h as isize
                        || nri < 0
                        || nri >= radii.len() as isize
                    {
                        continue;
                    }
                    let nv = acc[idx(nx as usize, ny as usize, nri as usize)];
                    if nv > v
                        || (nv == v && (ny as usize * w + nx as usize, nri as usize) < (xy, ri))
                    {
                        is_max = false;
                        break 'nb;
                    }
                }
            }
        }
        if is_max {
            out.push(Circle {
                x: cx as f32,
                y: cy as f32,
                r: radii[ri] as f32,
                votes: v,
            });
        }
    }
    out.sort_by_key(|l| Reverse(l.votes));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;
    use tpt_cv_core::pixel::Pixel;

    fn set(img: &mut ImageBuf<u8, 1>, x: usize, y: usize) {
        img.as_image_mut().set_pixel(x, y, Pixel::new([255]));
    }

    #[test]
    fn detects_horizontal_line() {
        // Horizontal line at y = 10 across a 40x24 image.
        let mut src = ImageBuf::<u8, 1>::new(40, 24);
        for x in 0..40 {
            set(&mut src, x, 10);
        }
        let lines = hough_lines(&src.as_image(), 1.0, 30);
        assert!(
            lines
                .iter()
                .any(|l| l.votes >= 35 && (l.theta - core::f32::consts::FRAC_PI_2).abs() < 0.05),
            "expected near-horizontal normal (theta ~ pi/2), got {lines:?}"
        );
    }

    #[test]
    fn no_edges_no_lines() {
        let src = ImageBuf::<u8, 1>::new(20, 20);
        assert!(hough_lines(&src.as_image(), 1.0, 5).is_empty());
    }

    #[test]
    fn invalid_parameters_return_empty() {
        let src = ImageBuf::<u8, 1>::new(10, 10);
        assert!(hough_lines(&src.as_image(), 0.0, 5).is_empty());
        assert!(hough_lines(&src.as_image(), 120.0, 5).is_empty());
        assert!(hough_circles(&src.as_image(), 0, 3, 5).is_empty());
        assert!(hough_circles(&src.as_image(), 4, 2, 5).is_empty());
    }

    #[test]
    fn detects_circle_center_and_radius() {
        // Circle radius 5 centered at (15, 15) in a 32x32 image.
        let mut src = ImageBuf::<u8, 1>::new(32, 32);
        let (cx, cy, r) = (15.0f32, 15.0f32, 5.0f32);
        let steps = 64;
        for s in 0..steps {
            let phi = s as f32 / steps as f32 * 2.0 * core::f32::consts::PI;
            let x = (cx + r * phi.cos()).round() as usize;
            let y = (cy + r * phi.sin()).round() as usize;
            set(&mut src, x.min(31), y.min(31));
        }
        let circles = hough_circles(&src.as_image(), 4, 7, 12);
        assert!(
            circles.iter().any(|c| (c.x - cx).abs() <= 1.5
                && (c.y - cy).abs() <= 1.5
                && (c.r - r).abs() <= 1.5),
            "expected circle near (15,15,r=5), got {circles:?}"
        );
    }
}
