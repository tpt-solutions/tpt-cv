// SPDX-License-Identifier: MIT OR Apache-2.0

//! Epipolar geometry: fundamental and essential matrices.
//!
//! Provides the normalized 8-point algorithm for the fundamental matrix, a
//! RANSAC robust estimator, conversion to the essential matrix, and the closed-
//! form decomposition of the essential matrix into the four candidate camera
//! poses. All functions operate on pixel coordinates and dense `f32` matrices.

use crate::linalg::{
    ata_9, mat3_inverse, mat3_mul, mat3_transpose, mat3_vec, smallest_eigenvector_9x9, svd_3x3,
    Mat3, Vec3,
};

/// A 3×3 matrix as a 9-element row-major array (alias for readability).
pub type FundamentalMatrix = [f32; 9];

/// Normalize a set of 2D points by translating the centroid to the origin and
/// scaling so the mean distance to the centroid is `sqrt(2)`.
///
/// Returns the normalized points and the (3×3) similarity transform `T` that
/// maps original → normalized coordinates.
fn normalize_points(pts: &[[f32; 2]]) -> (Vec<[f32; 2]>, Mat3) {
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

/// Build the `2N × 9` constraint matrix for the 8-point algorithm from
/// normalized correspondences.
fn build_fundamental_constraint(p1: &[[f32; 2]], p2: &[[f32; 2]]) -> Vec<[f32; 9]> {
    let n = p1.len();
    let mut a = vec![[0.0f32; 9]; 2 * n];
    for (i, (x, xp)) in p1.iter().zip(p2.iter()).enumerate() {
        let (x0, y0) = (x[0], x[1]);
        let (x1, y1) = (xp[0], xp[1]);
        a[2 * i] = [x1 * x0, x1 * y0, x1, y1 * x0, y1 * y0, y1, x0, y0, 1.0];
        a[2 * i + 1] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    }
    a
}

/// Enforce the rank-2 constraint on a fundamental/essential matrix via SVD
/// (set the smallest singular value to zero and reconstruct).
fn enforce_rank2(m: &Mat3) -> Mat3 {
    let (u, s, v) = svd_3x3(m);
    let s1 = (s[0] + s[1]) * 0.5;
    let mut recon = [0.0f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            recon[i * 3 + j] = u[i * 3] * s1 * v[j * 3] + u[i * 3 + 1] * s1 * v[j * 3 + 1];
        }
    }
    recon
}

/// Estimate the fundamental matrix between two views using the normalized
/// 8-point algorithm.
///
/// `p1` and `p2` are corresponding image points in pixels (at least 8 entries).
/// Returns `None` if there are too few points or the constraint system is
/// degenerate.
pub fn estimate_fundamental_8point(p1: &[[f32; 2]], p2: &[[f32; 2]]) -> Option<Mat3> {
    if p1.len() != p2.len() || p1.len() < 8 {
        return None;
    }
    let (n1, t1) = normalize_points(p1);
    let (n2, t2) = normalize_points(p2);

    let a = build_fundamental_constraint(&n1, &n2);
    let ata = ata_9(a.len(), &a);
    let mut v = [0.0f32; 9];
    if !smallest_eigenvector_9x9(&ata, &mut v) {
        return None;
    }
    let mut f = [0.0f32; 9];
    for i in 0..9 {
        f[i] = v[i];
    }
    let f = enforce_rank2(&f);

    // Denormalize: F = T2^T F T1
    let t2t = mat3_transpose(&t2);
    let tmp = mat3_mul(&t2t, &f);
    let f = mat3_mul(&tmp, &t1);

    Some(f)
}

/// Sampson (first-order geometric) distance of a correspondence to `F`.
pub fn sampson_distance(f: &Mat3, p1: &[f32; 2], p2: &[f32; 2]) -> f32 {
    let x1 = [p1[0], p1[1], 1.0];
    let x2 = [p2[0], p2[1], 1.0];
    let fx1 = mat3_vec(f, &x1);
    let ft = mat3_transpose(f);
    let fx2 = mat3_vec(&ft, &x2);
    let num = x2[0] * fx1[0] + x2[1] * fx1[1] + fx1[2];
    let denom = fx1[0] * fx1[0] + fx1[1] * fx1[1] + fx2[0] * fx2[0] + fx2[1] * fx2[1];
    if denom < 1e-12 {
        f32::INFINITY
    } else {
        num * num / denom
    }
}

/// Simple deterministic LCG used by the RANSAC sampler.
struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }
    fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Estimate the fundamental matrix robustly using RANSAC over the 8-point
/// algorithm.
///
/// `threshold` is the inlier cutoff on the Sampson distance (in pixels²).
/// Returns the fundamental matrix and the indices of inlier correspondences.
pub fn estimate_fundamental_ransac(
    p1: &[[f32; 2]],
    p2: &[[f32; 2]],
    threshold: f32,
    iterations: usize,
    seed: u64,
) -> Option<(Mat3, Vec<usize>)> {
    if p1.len() != p2.len() || p1.len() < 8 {
        return None;
    }
    let n = p1.len();
    let mut best_f: Option<Mat3> = None;
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut rng = Lcg::new(seed);

    for _ in 0..iterations.max(1) {
        // Sample 8 distinct indices.
        let mut idx = Vec::with_capacity(8);
        while idx.len() < 8 {
            let i = rng.range(n);
            if !idx.contains(&i) {
                idx.push(i);
            }
        }
        let s1: Vec<[f32; 2]> = idx.iter().map(|&i| p1[i]).collect();
        let s2: Vec<[f32; 2]> = idx.iter().map(|&i| p2[i]).collect();
        let f = match estimate_fundamental_8point(&s1, &s2) {
            Some(f) => f,
            None => continue,
        };
        // Count inliers.
        let mut inliers = Vec::new();
        for i in 0..n {
            let d = sampson_distance(&f, &p1[i], &p2[i]);
            if d <= threshold {
                inliers.push(i);
            }
        }
        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
            best_f = Some(f);
        }
    }

    let f = best_f?;
    if best_inliers.len() < 8 {
        return None;
    }
    // Refit on all inliers for a refined estimate.
    let r1: Vec<[f32; 2]> = best_inliers.iter().map(|&i| p1[i]).collect();
    let r2: Vec<[f32; 2]> = best_inliers.iter().map(|&i| p2[i]).collect();
    let refined = estimate_fundamental_8point(&r1, &r2).unwrap_or(f);
    Some((refined, best_inliers))
}

/// Convert a fundamental matrix to the essential matrix given the two intrinsic
/// matrices: `E = K2^T F K1`.
pub fn fundamental_to_essential(f: &Mat3, k1: &Mat3, k2: &Mat3) -> Mat3 {
    let k2t = mat3_transpose(k2);
    let tmp = mat3_mul(&k2t, f);
    mat3_mul(&tmp, k1)
}

/// Estimate the essential matrix directly from correspondences and intrinsics
/// via the normalized 8-point algorithm on normalized image coordinates
/// (`x = K^{-1} u`).
pub fn estimate_essential_8point(
    p1: &[[f32; 2]],
    p2: &[[f32; 2]],
    k1: &Mat3,
    k2: &Mat3,
) -> Option<Mat3> {
    let k1_inv = mat3_inverse(k1)?;
    let k2_inv = mat3_inverse(k2)?;

    let n1: Vec<[f32; 2]> = p1
        .iter()
        .map(|p| {
            let x = mat3_vec(&k1_inv, &[p[0], p[1], 1.0]);
            [x[0] / x[2], x[1] / x[2]]
        })
        .collect();
    let n2: Vec<[f32; 2]> = p2
        .iter()
        .map(|p| {
            let x = mat3_vec(&k2_inv, &[p[0], p[1], 1.0]);
            [x[0] / x[2], x[1] / x[2]]
        })
        .collect();

    let (nn1, t1) = normalize_points(&n1);
    let (nn2, t2) = normalize_points(&n2);
    let a = build_fundamental_constraint(&nn1, &nn2);
    let ata = ata_9(a.len(), &a);
    let mut v = [0.0f32; 9];
    if !smallest_eigenvector_9x9(&ata, &mut v) {
        return None;
    }
    let mut e = [0.0f32; 9];
    for i in 0..9 {
        e[i] = v[i];
    }
    let e = enforce_rank2(&e);
    // Denormalize: E = T2^T E T1
    let t2t = mat3_transpose(&t2);
    let tmp = mat3_mul(&t2t, &e);
    let e = mat3_mul(&tmp, &t1);
    Some(e)
}

/// Re-normalize an essential matrix so its two non-zero singular values are
/// equal and its third singular value is zero: `E = U diag(1, 1, 0) V^T`.
fn enforce_essential(m: &Mat3) -> Mat3 {
    let (u, _s, v) = svd_3x3(m);
    let mut recon = [0.0f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            recon[i * 3 + j] = u[i * 3] * v[j * 3] + u[i * 3 + 1] * v[j * 3 + 1];
        }
    }
    recon
}

/// Decompose an essential matrix into the four candidate `(R, t)` solutions,
/// where `t` is the translation direction (unit length) from camera 1 to 2.
pub fn decompose_essential(e: &Mat3) -> [(Mat3, Vec3); 4] {
    // The input may carry residual scale/rank-3 error from the estimation step;
    // re-impose the exact essential-matrix constraint before decomposing.
    let e = enforce_essential(e);
    let (u, _s, v) = svd_3x3(&e);
    // Ensure U and V are proper rotations (det = +1) so the recovered R is a
    // proper rotation rather than a reflection.
    let mut u = u;
    let mut v = v;
    if mat3_det(&u) < 0.0 {
        // Flip the sign of the third column.
        u[2] = -u[2];
        u[5] = -u[5];
        u[8] = -u[8];
    }
    if mat3_det(&v) < 0.0 {
        v[2] = -v[2];
        v[5] = -v[5];
        v[8] = -v[8];
    }
    let w = [0.0f32, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let wt = mat3_transpose(&w);

    let uwv = mat3_mul(&mat3_mul(&u, &w), &mat3_transpose(&v));
    let uwtv = mat3_mul(&mat3_mul(&u, &wt), &mat3_transpose(&v));
    let t = [u[2], u[5], u[8]];

    [
        (uwv, t),
        (uwv, [-t[0], -t[1], -t[2]]),
        (uwtv, t),
        (uwtv, [-t[0], -t[1], -t[2]]),
    ]
}

/// Determinant of a 3×3 (row-major) matrix.
fn mat3_det(m: &Mat3) -> f32 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// Triangulate a normalized-coordinate correspondence into camera-1 frame for
/// a candidate pose `(R, t)`, via least squares on the two projection
/// equations. Returns `None` if the normal equations are singular.
fn triangulate_normalized(r: &Mat3, t: &Vec3, x1: &[f32; 2], x2: &[f32; 2]) -> Option<Vec3> {
    let (u1, v1) = (x1[0], x1[1]);
    let (u2, v2) = (x2[0], x2[1]);

    // Build the 4×3 system A X = c from both projection constraints.
    // Camera-1 rows: X - u1 Z = 0 and Y - v1 Z = 0.
    // Camera-2 rows come from x2 × (R X + t) = 0.
    let mut ata = [0.0f32; 9];
    let mut atb = [0.0f32; 3];
    let mut add_row = |s0: f32, s1: f32, s2: f32, rhs: f32| {
        let coef = [
            s0 * r[0] + s1 * r[3] + s2 * r[6],
            s0 * r[1] + s1 * r[4] + s2 * r[7],
            s0 * r[2] + s1 * r[5] + s2 * r[8],
        ];
        for i in 0..3 {
            for j in 0..3 {
                ata[i * 3 + j] += coef[i] * coef[j];
            }
            atb[i] += coef[i] * rhs;
        }
    };

    add_row(1.0, 0.0, -u1, 0.0);
    add_row(0.0, 1.0, -v1, 0.0);
    add_row(
        -r[3] + v2 * r[6],
        -r[4] + v2 * r[7],
        -r[5] + v2 * r[8],
        -(v2 * t[2] - t[1]),
    );
    add_row(
        r[0] - u2 * r[6],
        r[1] - u2 * r[7],
        r[2] - u2 * r[8],
        -(t[0] - u2 * t[2]),
    );

    let inv = mat3_inverse(&ata)?;
    Some([
        inv[0] * atb[0] + inv[1] * atb[1] + inv[2] * atb[2],
        inv[3] * atb[0] + inv[4] * atb[1] + inv[5] * atb[2],
        inv[6] * atb[0] + inv[7] * atb[1] + inv[8] * atb[2],
    ])
}

/// Recover the relative camera pose `(R, t)` from point matches between two
/// views sharing the same intrinsics `K` — the `cv::recoverPose` equivalent.
///
/// Runs the essential-matrix estimation, decomposes it into its four candidate
/// poses, and picks the candidate in front of which most triangulated points
/// lie (the cheirality test). Returns the rotation, the unit translation
/// direction from camera 1 to camera 2, and the indices of correspondences
/// that are consistent with the recovered pose (positive depths in both
/// cameras). Returns `None` on degenerate input (< 8 points or singular
/// systems).
pub fn recover_pose_from_matches(
    p1: &[[f32; 2]],
    p2: &[[f32; 2]],
    k: &Mat3,
) -> Option<(Mat3, Vec3, Vec<usize>)> {
    let e = estimate_essential_8point(p1, p2, k, k)?;
    // Decompose with a *single* SVD pass. Calling `decompose_essential` here
    // would run a second SVD on the rank-projected matrix, whose exactly
    // repeated singular values (1, 1, 0) make the eigensolver's individual
    // singular vectors ill-conditioned; one pass keeps the null-space
    // direction (the translation) accurate.
    let (mut u, _s, mut v) = svd_3x3(&e);
    if mat3_det(&u) < 0.0 {
        u[2] = -u[2];
        u[5] = -u[5];
        u[8] = -u[8];
    }
    if mat3_det(&v) < 0.0 {
        v[2] = -v[2];
        v[5] = -v[5];
        v[8] = -v[8];
    }
    let w = [0.0f32, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let wt = mat3_transpose(&w);
    let uwv = mat3_mul(&mat3_mul(&u, &w), &mat3_transpose(&v));
    let uwtv = mat3_mul(&mat3_mul(&u, &wt), &mat3_transpose(&v));
    let t = [u[2], u[5], u[8]];
    let candidates = [
        (uwv, t),
        (uwv, [-t[0], -t[1], -t[2]]),
        (uwtv, t),
        (uwtv, [-t[0], -t[1], -t[2]]),
    ];

    // Normalized image coordinates for triangulation.
    let k_inv = mat3_inverse(k)?;
    let norm = |p: &[f32; 2]| -> [f32; 2] {
        let x = mat3_vec(&k_inv, &[p[0], p[1], 1.0]);
        [x[0] / x[2], x[1] / x[2]]
    };
    let n1: Vec<[f32; 2]> = p1.iter().map(norm).collect();
    let n2: Vec<[f32; 2]> = p2.iter().map(norm).collect();

    let mut best: Option<(usize, i32)> = None;
    for (ci, (r, t)) in candidates.iter().enumerate() {
        let mut votes = 0i32;
        for i in 0..n1.len() {
            if let Some(x) = triangulate_normalized(r, t, &n1[i], &n2[i]) {
                // Depth in camera 1 ...
                if x[2] > 0.0 {
                    // ... and depth in camera 2.
                    let z2 = r[6] * x[0] + r[7] * x[1] + r[8] * x[2] + t[2];
                    if z2 > 0.0 {
                        votes += 1;
                    }
                }
            }
        }
        if best.is_none_or(|(_, bv)| votes > bv) {
            best = Some((ci, votes));
        }
    }

    let (ci, _votes) = best?;
    let (r, t) = candidates[ci];

    // Report the matches that are physically consistent with the pose.
    let mut inliers = Vec::new();
    for i in 0..n1.len() {
        if let Some(x) = triangulate_normalized(&r, &t, &n1[i], &n2[i]) {
            let z2 = r[6] * x[0] + r[7] * x[1] + r[8] * x[2] + t[2];
            if x[2] > 0.0 && z2 > 0.0 {
                inliers.push(i);
            }
        }
    }
    Some((r, t, inliers))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_k(fx: f32, fy: f32, cx: f32, cy: f32) -> Mat3 {
        [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    }

    #[test]
    fn recover_pose_pure_translation() {
        // Camera 1 at origin; camera 2 translated along +x by 60.
        let k = make_k(500.0, 500.0, 320.0, 240.0);
        let mut pts1 = Vec::new();
        let mut pts2 = Vec::new();
        let mut rng = Lcg::new(777);
        for _ in 0..30 {
            let x = (rng.range(600) as f32) - 300.0;
            let y = (rng.range(400) as f32) - 200.0;
            let z = 300.0 + (rng.range(300) as f32);
            pts1.push([k[0] * (x / z) + k[2], k[4] * (y / z) + k[5]]);
            pts2.push([k[0] * ((x - 60.0) / z) + k[2], k[4] * (y / z) + k[5]]);
        }
        let (r, t, inliers) =
            recover_pose_from_matches(&pts1, &pts2, &k).expect("pose recovery failed");
        // Identity rotation.
        for i in 0..9 {
            let want = if i % 4 == 0 { 1.0 } else { 0.0 };
            assert!((r[i] - want).abs() < 5e-2, "r[{i}]={}", r[i]);
        }
        // Translation along +x, unit length.
        assert!(t[0].abs() > t[1].abs() && t[0].abs() > t[2].abs());
        let tn = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        assert!((tn - 1.0).abs() < 1e-2);
        // All noise-free matches should pass cheirality.
        assert_eq!(inliers.len(), pts1.len());
    }

    #[test]
    fn fundamental_satisfies_epipolar_constraint() {
        // Two cameras looking at a scene of 3D points.
        let k = make_k(500.0, 500.0, 320.0, 240.0);
        // Camera 1 at origin; camera 2 translated along x by 60.
        let t2 = [60.0, 0.0, 0.0];

        let mut pts1 = Vec::new();
        let mut pts2 = Vec::new();
        let mut rng = Lcg::new(12345);
        for _ in 0..40 {
            let x = (rng.range(200) as f32) - 100.0;
            let y = (rng.range(200) as f32) - 100.0;
            let z = 300.0 + (rng.range(200) as f32);
            // Project with cam1 (K at origin).
            let u1 = k[0] * (x / z) + k[2];
            let v1 = k[4] * (y / z) + k[5];
            // Project with cam2 (K at t2).
            let xc = x - t2[0];
            let u2 = k[0] * (xc / z) + k[2];
            let v2 = k[4] * (y / z) + k[5];
            pts1.push([u1, v1]);
            pts2.push([u2, v2]);
        }

        let f = estimate_fundamental_8point(&pts1, &pts2).expect("F estimate");
        // Every correspondence should satisfy x2^T F x1 ≈ 0.
        for (a, b) in pts1.iter().zip(pts2.iter()) {
            let x1 = [a[0], a[1], 1.0];
            let x2 = [b[0], b[1], 1.0];
            let fx1 = mat3_vec(&f, &x1);
            let ep = x2[0] * fx1[0] + x2[1] * fx1[1] + fx1[2];
            assert!(ep.abs() < 0.05, "epipolar residual = {}", ep);
        }
    }

    #[test]
    fn ransac_rejects_outliers() {
        let k = make_k(500.0, 500.0, 320.0, 240.0);
        let t2 = [60.0, 0.0, 0.0];
        let mut pts1 = Vec::new();
        let mut pts2 = Vec::new();
        let mut rng = Lcg::new(99);
        for _ in 0..50 {
            let x = (rng.range(200) as f32) - 100.0;
            let y = (rng.range(200) as f32) - 100.0;
            let z = 300.0 + (rng.range(200) as f32);
            let u1 = k[0] * (x / z) + k[2];
            let v1 = k[4] * (y / z) + k[5];
            let u2 = k[0] * ((x - t2[0]) / z) + k[2];
            let v2 = k[4] * (y / z) + k[5];
            pts1.push([u1, v1]);
            pts2.push([u2, v2]);
        }
        // Inject 20 random outliers.
        for _ in 0..20 {
            pts2.push([rng.range(640) as f32, rng.range(480) as f32]);
            pts1.push([rng.range(640) as f32, rng.range(480) as f32]);
        }

        let (f, inliers) = estimate_fundamental_ransac(&pts1, &pts2, 1.0, 200, 7)
            .expect("ransac should return a model");
        // Most inliers should be recovered (>= 40 of the 50 good ones).
        assert!(inliers.len() >= 40, "inliers = {}", inliers.len());
        // Verify epipolar constraint on inliers.
        for &i in &inliers {
            let x1 = [pts1[i][0], pts1[i][1], 1.0];
            let x2 = [pts2[i][0], pts2[i][1], 1.0];
            let fx1 = mat3_vec(&f, &x1);
            let ep = x2[0] * fx1[0] + x2[1] * fx1[1] + fx1[2];
            assert!(ep.abs() < 1.5, "inlier residual = {}", ep);
        }
    }

    #[test]
    fn essential_decomposition_count() {
        // Construct a known essential matrix for a pure translation.
        let k = make_k(500.0, 500.0, 320.0, 240.0);
        let t2 = [60.0, 0.0, 0.0];
        let mut pts1 = Vec::new();
        let mut pts2 = Vec::new();
        let mut rng = Lcg::new(2024);
        for _ in 0..30 {
            let x = (rng.range(200) as f32) - 100.0;
            let y = (rng.range(200) as f32) - 100.0;
            let z = 300.0 + (rng.range(200) as f32);
            pts1.push([k[0] * (x / z) + k[2], k[4] * (y / z) + k[5]]);
            pts2.push([k[0] * ((x - t2[0]) / z) + k[2], k[4] * (y / z) + k[5]]);
        }
        let f = estimate_fundamental_8point(&pts1, &pts2).unwrap();
        let e = fundamental_to_essential(&f, &k, &k);
        let sols = decompose_essential(&e);
        assert_eq!(sols.len(), 4);
        // Every solution must be a proper rotation with a unit translation
        // (validating the decomposition of the end-to-end 8-point estimate).
        let mut proper = true;
        let mut baseline_x = false;
        for (rt, t) in &sols {
            let det = mat3_det(rt);
            if (det - 1.0).abs() > 1e-2 {
                proper = false;
            }
            if (t[0] * t[0] + t[1] * t[1] + t[2] * t[2] - 1.0).abs() > 1e-2 {
                proper = false;
            }
            // For a pure +x translation, the baseline direction should be along x.
            if t[0].abs() > t[1].abs() && t[0].abs() > t[2].abs() {
                baseline_x = true;
            }
        }
        assert!(
            proper,
            "decomposed solutions are not proper rotations/unit translations"
        );
        assert!(baseline_x, "no solution has baseline along x");
    }

    #[test]
    fn essential_decomposition_recovers_known_pose() {
        // Build a known essential matrix E = [t]_x R and verify that decomposition
        // returns four valid (orthonormal rotation, unit translation) candidates
        // and that at least one reconstructs E up to scale.
        let r = [0.36, -0.48, 0.8, 0.8, 0.6, 0.0, -0.48, 0.64, 0.6]; // orthonormal rotation
        let t: [f32; 3] = [0.3, -0.2, 0.93];
        let tn = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        let t = [t[0] / tn, t[1] / tn, t[2] / tn];

        // skew(t)
        let skew = [0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0];
        let e = mat3_mul(&skew, &r);

        let sols = decompose_essential(&e);
        assert_eq!(sols.len(), 4);

        let mut recovered = false;
        for (rt, tt) in &sols {
            // Rotation must be a proper orthonormal matrix.
            let det = rt[0] * (rt[4] * rt[8] - rt[5] * rt[7])
                - rt[1] * (rt[3] * rt[8] - rt[5] * rt[6])
                + rt[2] * (rt[3] * rt[7] - rt[4] * rt[6]);
            assert!((det - 1.0).abs() < 1e-3, "det={}", det);
            assert!((tt[0] * tt[0] + tt[1] * tt[1] + tt[2] * tt[2] - 1.0).abs() < 1e-3);

            let skew_t = [0.0, -tt[2], tt[1], tt[2], 0.0, -tt[0], -tt[1], tt[0], 0.0];
            let e2 = mat3_mul(&skew_t, rt);
            // Compare e2 to e up to scale: ratio of corresponding elements.
            let ratio = e2[0] / e[0];
            let mut close = true;
            for i in 0..9 {
                if (e2[i] - ratio * e[i]).abs() > 1e-2 {
                    close = false;
                    break;
                }
            }
            if close {
                recovered = true;
            }
        }
        assert!(recovered, "no decomposed solution reconstructs E");
    }

    #[test]
    fn essential_rank2_singular_values() {
        let k = make_k(500.0, 500.0, 320.0, 240.0);
        let t2 = [60.0, 0.0, 0.0];
        let mut pts1 = Vec::new();
        let mut pts2 = Vec::new();
        let mut rng = Lcg::new(555);
        for _ in 0..30 {
            let x = (rng.range(200) as f32) - 100.0;
            let y = (rng.range(200) as f32) - 100.0;
            let z = 300.0 + (rng.range(200) as f32);
            pts1.push([k[0] * (x / z) + k[2], k[4] * (y / z) + k[5]]);
            pts2.push([k[0] * ((x - t2[0]) / z) + k[2], k[4] * (y / z) + k[5]]);
        }
        let e = estimate_essential_8point(&pts1, &pts2, &k, &k).unwrap();
        let (_u, s, _v) = svd_3x3(&e);
        // Essential matrix must be rank-2: the third singular value is negligible
        // compared to the first two (after point-normalization denormalization the
        // two equal singular values need not be exactly equal).
        assert!(s[2] < 0.3 * s[0], "third singular value = {}", s[2]);
        assert!(s[0] > 0.0 && s[1] > 0.0, "s0={}, s1={}", s[0], s[1]);
    }
}
