// SPDX-License-Identifier: MIT OR Apache-2.0

//! Homography estimation and application.
//!
//! A homography is a 3×3 matrix (8 DOF) mapping points from one plane to another:
//! `x' = H * x` in homogeneous coordinates.

use crate::linalg::{ata_9, smallest_eigenvector_9x9};

/// Estimate a homography from 4 point correspondences using DLT (Direct Linear Transform).
///
/// `src` and `dst` are arrays of 4 points each, as `[[x, y], ...]`.
/// Returns the 3×3 homography matrix in row-major order `[h00, h01, h02, h10, h11, h12, h20, h21, h22]`,
/// or `None` if the points are degenerate (collinear or coincident).
pub fn estimate_homography(src: &[[f32; 2]; 4], dst: &[[f32; 2]; 4]) -> Option<[f32; 9]> {
    estimate_homography_from_points(src, dst)
}

/// Normalize a set of 2D points by translating the centroid to the origin and
/// scaling so the mean distance to the centroid is `sqrt(2)`.
///
/// Returns the normalized points and the (3×3) similarity transform `T` that
/// maps original → normalized coordinates. This conditioning step is what makes
/// the Direct Linear Transform numerically stable for coordinates with large
/// absolute magnitude (e.g. pixel values in the hundreds).
fn normalize_points_2d(pts: &[[f32; 2]]) -> (Vec<[f32; 2]>, [f32; 9]) {
    let n = pts.len() as f32;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in pts {
        cx += p[0];
        cy += p[1];
    }
    cx /= n;
    cy /= n;
    let mut mean_dist = 0.0;
    for p in pts {
        mean_dist += ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt();
    }
    mean_dist /= n;
    let s = if mean_dist > 1e-12 {
        (2.0f32).sqrt() / mean_dist
    } else {
        1.0
    };
    let norm: Vec<[f32; 2]> = pts
        .iter()
        .map(|p| [(p[0] - cx) * s, (p[1] - cy) * s])
        .collect();
    let t = [s, 0.0, -s * cx, 0.0, s, -s * cy, 0.0, 0.0, 1.0];
    (norm, t)
}

/// Estimate a homography from an arbitrary number (>= 4) of point
/// correspondences using the normalized Direct Linear Transform.
///
/// `src` and `dst` must have equal length and at least 4 entries. Returns the
/// 3×3 homography in row-major order, or `None` if the points are degenerate
/// (too few, collinear, or coincident).
pub fn estimate_homography_from_points(src: &[[f32; 2]], dst: &[[f32; 2]]) -> Option<[f32; 9]> {
    if src.len() != dst.len() || src.len() < 4 {
        return None;
    }

    // A homography is undefined when either point set is degenerate (all points
    // collinear or coincident), so reject those up front.
    if all_collinear(src) || all_collinear(dst) {
        return None;
    }

    // Condition both point sets so the DLT constraint matrix is well scaled.
    let (ns, ts) = normalize_points_2d(src);
    let (nd, td) = normalize_points_2d(dst);

    // Each correspondence yields 2 rows of a `2n × 9` constraint matrix A (A h = 0):
    // [x, y, 1, 0, 0, 0, -x'*x, -x'*y, -x']
    // [0, 0, 0, x, y, 1, -y'*x, -y'*y, -y']
    let n = ns.len();
    let mut a = vec![[0.0f32; 9]; 2 * n];
    for (i, (src_pt, dst_pt)) in ns.iter().zip(nd.iter()).enumerate() {
        let (x, y) = (src_pt[0], src_pt[1]);
        let (xp, yp) = (dst_pt[0], dst_pt[1]);

        let r1 = &mut a[2 * i];
        r1[0] = x;
        r1[1] = y;
        r1[2] = 1.0;
        r1[6] = -xp * x;
        r1[7] = -xp * y;
        r1[8] = -xp;

        let r2 = &mut a[2 * i + 1];
        r2[3] = x;
        r2[4] = y;
        r2[5] = 1.0;
        r2[6] = -yp * x;
        r2[7] = -yp * y;
        r2[8] = -yp;
    }

    let ata = ata_9(2 * n, &a);
    let mut v = [0.0f32; 9];
    if !smallest_eigenvector_9x9(&ata, &mut v) {
        return None;
    }

    // Normalize so the (1,1) or last element is non-zero / h[8] == 1.
    let scale = if v[8].abs() > 1e-8 { v[8] } else { 1.0 };
    let mut h_norm = [0.0f32; 9];
    for i in 0..9 {
        h_norm[i] = v[i] / scale;
    }

    // Denormalize: H = T_dst^{-1} H_norm T_src.
    let tdt_inv = crate::linalg::mat3_inverse(&td)?;
    let tmp = crate::linalg::mat3_mul(&tdt_inv, &h_norm);
    let result = crate::linalg::mat3_mul(&tmp, &ts);

    // Verify the solution against the correspondences (reject degenerate fits).
    let mut max_err = 0.0f32;
    for i in 0..n {
        let (x, y) = (src[i][0], src[i][1]);
        let (xp, yp) = (dst[i][0], dst[i][1]);
        let (proj_x, proj_y) = apply_homography(&result, x, y);
        max_err = max_err.max((proj_x - xp).abs());
        max_err = max_err.max((proj_y - yp).abs());
    }
    if max_err > 1e-1 {
        return None;
    }

    Some(result)
}

/// Return `true` if the given 2D point set is degenerate for homography
/// estimation — i.e. all points lie on a single line (or are coincident).
fn all_collinear(pts: &[[f32; 2]]) -> bool {
    let n = pts.len();
    if n < 3 {
        return true;
    }
    // Find two distinct points to define a reference line.
    let mut a = None;
    for i in 1..n {
        if (pts[i][0] - pts[0][0]).abs() > 1e-6 || (pts[i][1] - pts[0][1]).abs() > 1e-6 {
            a = Some(i);
            break;
        }
    }
    let a = match a {
        Some(a) => a,
        None => return true, // all coincident
    };
    let mut b = None;
    for i in (a + 1)..n {
        if (pts[i][0] - pts[a][0]).abs() > 1e-6 || (pts[i][1] - pts[a][1]).abs() > 1e-6 {
            b = Some(i);
            break;
        }
    }
    let b = match b {
        Some(b) => b,
        None => return true, // fewer than two distinct points
    };
    let (x0, y0) = (pts[a][0], pts[a][1]);
    let (dx, dy) = (pts[b][0] - x0, pts[b][1] - y0);
    for i in 0..n {
        if i == a || i == b {
            continue;
        }
        let cross = (pts[i][0] - x0) * dy - (pts[i][1] - y0) * dx;
        if cross.abs() > 1e-3 {
            return false;
        }
    }
    true
}

/// Apply a homography to a point (x, y), returning (x', y').
#[inline]
pub fn apply_homography(h: &[f32; 9], x: f32, y: f32) -> (f32, f32) {
    let w = h[6] * x + h[7] * y + h[8];
    if w.abs() < 1e-8 {
        return (f32::INFINITY, f32::INFINITY);
    }
    let xp = (h[0] * x + h[1] * y + h[2]) / w;
    let yp = (h[3] * x + h[4] * y + h[5]) / w;
    (xp, yp)
}

/// Compose two homographies: h2 * h1 (apply h1 first, then h2).
pub fn compose_homography(h2: &[f32; 9], h1: &[f32; 9]) -> [f32; 9] {
    let mut result = [0.0f32; 9];
    for (i, result_row) in result.chunks_exact_mut(3).enumerate() {
        for j in 0..3 {
            let mut sum = 0.0;
            for k in 0..3 {
                sum += h2[i * 3 + k] * h1[k * 3 + j];
            }
            result_row[j] = sum;
        }
    }
    result
}

/// Invert a homography matrix.
pub fn invert_homography(h: &[f32; 9]) -> Option<[f32; 9]> {
    // 3x3 matrix inverse using adjugate/determinant
    let det = h[0] * (h[4] * h[8] - h[5] * h[7]) - h[1] * (h[3] * h[8] - h[5] * h[6])
        + h[2] * (h[3] * h[7] - h[4] * h[6]);

    if det.abs() < 1e-8 {
        return None;
    }

    let inv_det = 1.0 / det;
    let mut result = [0.0f32; 9];

    result[0] = (h[4] * h[8] - h[5] * h[7]) * inv_det;
    result[1] = (h[2] * h[7] - h[1] * h[8]) * inv_det;
    result[2] = (h[1] * h[5] - h[2] * h[4]) * inv_det;
    result[3] = (h[5] * h[6] - h[3] * h[8]) * inv_det;
    result[4] = (h[0] * h[8] - h[2] * h[6]) * inv_det;
    result[5] = (h[2] * h[3] - h[0] * h[5]) * inv_det;
    result[6] = (h[3] * h[7] - h[4] * h[6]) * inv_det;
    result[7] = (h[1] * h[6] - h[0] * h[7]) * inv_det;
    result[8] = (h[0] * h[4] - h[1] * h[3]) * inv_det;

    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_estimate_homography_identity() {
        let src = [[0.0f32, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let dst = src;
        let h = estimate_homography(&src, &dst).unwrap();

        assert!((h[0] - 1.0).abs() < 1e-4);
        assert!((h[4] - 1.0).abs() < 1e-4);
        assert!((h[8] - 1.0).abs() < 1e-4);
        for i in [1, 2, 3, 5, 6, 7] {
            assert!(h[i].abs() < 1e-4, "h[{}] = {}", i, h[i]);
        }
    }

    #[test]
    fn test_estimate_homography_translation() {
        let src = [[0.0f32, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let dst = [[5.0f32, 3.0], [15.0, 3.0], [15.0, 13.0], [5.0, 13.0]];
        let h = estimate_homography(&src, &dst).unwrap();

        let p = apply_homography(&h, 2.0, 2.0);
        assert!((p.0 - 7.0).abs() < 1e-3);
        assert!((p.1 - 5.0).abs() < 1e-3);
    }

    #[test]
    fn test_estimate_homography_scale() {
        let src = [[0.0f32, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let dst = [[0.0f32, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]];
        let h = estimate_homography(&src, &dst).unwrap();

        let p = apply_homography(&h, 5.0, 5.0);
        assert!((p.0 - 10.0).abs() < 1e-3);
        assert!((p.1 - 10.0).abs() < 1e-3);
    }

    #[test]
    fn test_apply_homography() {
        let h = [2.0f32, 0.0, 10.0, 0.0, 2.0, 5.0, 0.0, 0.0, 1.0];
        let p = apply_homography(&h, 1.0, 2.0);
        assert!((p.0 - 12.0).abs() < 1e-5);
        assert!((p.1 - 9.0).abs() < 1e-5);
    }

    #[test]
    fn test_compose_homography() {
        let h1 = [1.0f32, 0.0, 5.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0]; // translate (5, 3)
        let h2 = [2.0f32, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]; // scale 2
        let h = compose_homography(&h2, &h1);

        // h2 * h1: first translate, then scale
        // (x+5, y+3) -> (2x+10, 2y+6)
        let p = apply_homography(&h, 1.0, 1.0);
        assert!((p.0 - 12.0).abs() < 1e-5);
        assert!((p.1 - 8.0).abs() < 1e-5);
    }

    #[test]
    fn test_invert_homography() {
        let h = [2.0f32, 0.0, 10.0, 0.0, 2.0, 5.0, 0.0, 0.0, 1.0];
        let h_inv = invert_homography(&h).unwrap();

        // h * h_inv should be identity
        let composed = compose_homography(&h, &h_inv);
        for i in 0..9 {
            let expected = if i % 4 == 0 { 1.0 } else { 0.0 };
            assert!(
                (composed[i] - expected).abs() < 1e-4,
                "composed[{}] = {}",
                i,
                composed[i]
            );
        }
    }

    #[test]
    fn test_degenerate_points() {
        // Collinear points should fail
        let src = [[0.0f32, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
        let dst = src;
        assert!(estimate_homography(&src, &dst).is_none());
    }
}
