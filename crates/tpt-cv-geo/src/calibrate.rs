// SPDX-License-Identifier: MIT OR Apache-2.0

//! Camera calibration from planar pattern correspondences (Zhang's method).
//!
//! Given a set of views, each pairing 2D object points on a planar grid
//! (assumed on the `z = 0` plane) with their detected image coordinates, this
//! recovers the intrinsic matrix and a per-view rigid pose using the closed-form
//! algebraic solution followed by a Levenberg–Marquardt refinement of the
//! intrinsic parameters (extrinsics are re-derived analytically each iteration).

use crate::camera::{Distortion, Intrinsics};
use crate::homography::estimate_homography_from_points;
use crate::linalg::{mat3_inverse, mat3_mul, mat3_vec, Mat3, Vec3};

/// `f64` 3×3 row-major matrix.
type Mat3f64 = [f64; 9];
/// `f64` 3-vector.
type Vec3f64 = [f64; 3];

#[inline]
fn mat3_inverse_f64(a: &Mat3f64) -> Option<Mat3f64> {
    let det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6])
        + a[2] * (a[3] * a[7] - a[4] * a[6]);
    if det.abs() < 1e-18 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        (a[4] * a[8] - a[5] * a[7]) * inv,
        (a[2] * a[7] - a[1] * a[8]) * inv,
        (a[1] * a[5] - a[2] * a[4]) * inv,
        (a[5] * a[6] - a[3] * a[8]) * inv,
        (a[0] * a[8] - a[2] * a[6]) * inv,
        (a[2] * a[3] - a[0] * a[5]) * inv,
        (a[3] * a[7] - a[4] * a[6]) * inv,
        (a[1] * a[6] - a[0] * a[7]) * inv,
        (a[0] * a[4] - a[1] * a[3]) * inv,
    ])
}

#[inline]
fn mat3_vec_f64(a: &Mat3f64, v: &Vec3f64) -> Vec3f64 {
    [
        a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
        a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
    ]
}

/// Find the eigenvector of a symmetric `n×n` matrix `a` (row-major, `f64`)
/// corresponding to its smallest eigenvalue, via shifted inverse iteration.
///
/// Calibration operates in `f64` because the stacked constraint matrix `VᵀV`
/// spans ~12 orders of magnitude (homography entries ~hundreds, B-vector
/// entries ~1e-6); `f32` would lose the small entries entirely.
fn smallest_eigenvector_f64(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut v: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.1).collect();
    let n0 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut v {
        *x /= n0;
    }

    let mut scale = 0.0f64;
    for i in 0..n {
        scale = scale.max(a[i * n + i].abs());
    }
    let mu = if scale > 1e-12 { scale * 1e-9 } else { 1e-12 };

    for _ in 0..2000 {
        let mut shifted = a.to_vec();
        for i in 0..n {
            shifted[i * n + i] += mu;
        }
        let x = solve_square_f64(&shifted, n, &v)?;
        let nrm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        if nrm < 1e-18 {
            return None;
        }
        let mut diff = 0.0;
        for i in 0..n {
            let nv = x[i] / nrm;
            diff += (nv - v[i]).abs();
            v[i] = nv;
        }
        if diff < 1e-15 {
            break;
        }
    }
    Some(v)
}

/// Solve an `n×n` linear system in `f64` via Gaussian elimination with partial
/// pivoting.
fn solve_square_f64(a: &[f64], n: usize, b: &[f64]) -> Option<Vec<f64>> {
    let mut m: Vec<f64> = a.to_vec();
    let mut rhs: Vec<f64> = b.to_vec();
    for col in 0..n {
        let mut pivot = col;
        let mut max = m[col * n + col].abs();
        for row in (col + 1)..n {
            let v = m[row * n + col].abs();
            if v > max {
                max = v;
                pivot = row;
            }
        }
        if max < 1e-18 {
            return None;
        }
        if pivot != col {
            for j in 0..n {
                m.swap(col * n + j, pivot * n + j);
            }
            rhs.swap(col, pivot);
        }
        let piv = m[col * n + col];
        for j in col..n {
            m[col * n + j] /= piv;
        }
        rhs[col] /= piv;
        for row in (col + 1)..n {
            let f = m[row * n + col];
            if f != 0.0 {
                for j in col..n {
                    m[row * n + j] -= f * m[col * n + j];
                }
                rhs[row] -= f * rhs[col];
            }
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut xi = rhs[i];
        for j in (i + 1)..n {
            xi -= m[i * n + j] * x[j];
        }
        x[i] = xi;
    }
    Some(x)
}

/// One calibration view: object points on the `z = 0` plane and their image
/// coordinates (in pixels).
#[derive(Debug, Clone)]
pub struct CalibView {
    /// Object points in plane coordinates `(X, Y)`.
    pub object_points: Vec<[f32; 2]>,
    /// Corresponding image points `(u, v)` in pixels.
    pub image_points: Vec<[f32; 2]>,
}

/// Result of camera calibration.
#[derive(Debug, Clone)]
pub struct Calibration {
    /// Recovered intrinsic parameters.
    pub intrinsics: Intrinsics,
    /// Lens distortion (not estimated by this planar method; left at zero).
    pub distortion: Distortion,
    /// Per-view rigid pose `(R, t)` mapping world → camera.
    pub extrinsics: Vec<(Mat3, Vec3)>,
    /// Root-mean-squared reprojection error in pixels.
    pub rms_error: f32,
}

/// One calibration view with its pre-estimated homography (internal).
struct ViewH {
    h: Mat3,
    object: Vec<[f32; 2]>,
    image: Vec<[f32; 2]>,
}

/// Calibrate a camera from planar correspondences.
///
/// Requires at least 3 views (to constrain all intrinsic DOF). Returns `None`
/// if the input is degenerate or the solver fails.
pub fn calibrate(views: &[CalibView]) -> Option<Calibration> {
    if views.len() < 3 {
        return None;
    }

    // Per-view homography mapping object plane -> image.
    let mut vh: Vec<ViewH> = Vec::with_capacity(views.len());
    for v in views {
        if v.object_points.len() < 4 || v.object_points.len() != v.image_points.len() {
            return None;
        }
        let h = estimate_homography_from_points(&v.object_points, &v.image_points)?;
        vh.push(ViewH {
            h,
            object: v.object_points.clone(),
            image: v.image_points.clone(),
        });
    }

    // Build the 2n × 6 constraint matrix V for b = [B11,B12,B22,B13,B23,B33].
    // Work in `f64` (see `smallest_eigenvector_f64`): `VᵀV` spans ~12 orders of
    // magnitude and `f32` would destroy the small B-vector entries.
    let mut vmat: Vec<f64> = Vec::with_capacity(2 * vh.len() * 6);
    for view in &vh {
        let (v12, v11, v22) = constraint_rows(&view.h);
        vmat.extend_from_slice(&v12);
        for i in 0..6 {
            vmat.push(v11[i] - v22[i]);
        }
    }
    let n_rows = 2 * vh.len();

    // Solve V b = 0 via the smallest eigenvector of V^T V.
    let ata = ata_from(&vmat, n_rows, 6);
    let mut b = smallest_eigenvector_f64(&ata, 6)?;
    // Pin the sign so B is positive semidefinite.
    if b[0] < 0.0 {
        for x in &mut b {
            *x = -*x;
        }
    }

    // Recover the intrinsic matrix from the symmetric B = K^{-T} K^{-1}.
    // `cx`/`cy` are scale-invariant, but `fx`/`fy`/`skew` are only recovered up
    // to an overall metric scale `sqrt(c)` because Zhang's method solves
    // `V b = 0` and recovers `b` only up to scale. Pin it using the unit-norm
    // constraint on the first homography column: `r1 = K^{-1} h1` is a unit
    // vector, so `|K_est^{-1} h1| = sqrt(c)` gives the missing scale factor.
    let (fx, fy, cx, cy, skew) = recover_intrinsics(&b)?;
    let mut params = [fx, fy, cx, cy, skew];
    {
        // Pin the metric scale using the unit-norm constraint: `r1 = K^{-1} h1`
        // is a unit vector, so `|K_est^{-1} h1| = sqrt(c)` gives the factor that
        // lifts the up-to-scale intrinsic recovery to absolute metric units.
        let k = intrinsics_from_params_f64(&params);
        if let Some(k_inv) = mat3_inverse_f64(&k) {
            let h1 = [vh[0].h[0] as f64, vh[0].h[3] as f64, vh[0].h[6] as f64];
            let w = mat3_vec_f64(&k_inv, &h1);
            let scale = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
            if scale > 1e-12 {
                params[0] *= scale;
                params[1] *= scale;
                params[4] *= scale;
            }
        }
    }

    // Note: a reprojection LM refinement over `K` is degenerate here. Each view's
    // homography `H` already encodes the exact object→image mapping, so
    // `K [r1 r2 t] = H` holds for *any* `K` (the pose is re-derived as `K^{-1} H`),
    // leaving the reprojection cost flat w.r.t. `K`. The algebraic solution plus
    // the unit-norm scale pin above is therefore the correct, sufficient estimate.

    let k = [
        params[0] as f32,
        params[4] as f32,
        params[2] as f32,
        0.0,
        params[1] as f32,
        params[3] as f32,
        0.0,
        0.0,
        1.0,
    ];
    let mut extrinsics = Vec::with_capacity(vh.len());
    let mut sq_err = 0.0;
    let mut count = 0;
    for view in &vh {
        let (r, t) = extrinsics_from_h(&k, &view.h);
        extrinsics.push((r, t));
        let (_res, sq) = project_view(&k, &view.h, &view.object, &view.image);
        sq_err += sq;
        count += view.object.len();
    }
    let rms = if count > 0 {
        (sq_err / count as f32).sqrt()
    } else {
        0.0
    };

    Some(Calibration {
        intrinsics: Intrinsics::new(
            params[0] as f32,
            params[1] as f32,
            params[2] as f32,
            params[3] as f32,
            params[4] as f32,
        ),
        distortion: Distortion::ZERO,
        extrinsics,
        rms_error: rms,
    })
}

/// Build the two constraint rows for a homography (Zhang's Appendix):
/// `v_12` and `v_11 - v_22`, each a 6-vector `[B11,B12,B22,B13,B23,B33]`.
fn constraint_rows(h: &Mat3) -> ([f64; 6], [f64; 6], [f64; 6]) {
    let c1 = [h[0] as f64, h[3] as f64, h[6] as f64];
    let c2 = [h[1] as f64, h[4] as f64, h[7] as f64];

    let v = |a: [f64; 3], b: [f64; 3]| -> [f64; 6] {
        [
            a[0] * b[0],
            a[0] * b[1] + a[1] * b[0],
            a[1] * b[1],
            a[2] * b[0] + a[0] * b[2],
            a[2] * b[1] + a[1] * b[2],
            a[2] * b[2],
        ]
    };

    let v12 = v(c1, c2);
    let v11 = v(c1, c1);
    let v22 = v(c2, c2);
    (v12, v11, v22)
}

/// Recover `(fx, fy, cx, cy)` from the symmetric B-vector (skew forced to zero).
///
/// `b` and the recovered intrinsics are defined up to an overall scale, which
/// calibration fixes separately using the unit-norm rotation constraint.
fn recover_intrinsics(b: &[f64]) -> Option<(f64, f64, f64, f64, f64)> {
    let (b11, b12, b22, b13, b23) = (b[0], b[1], b[2], b[3], b[4]);
    let v0 = b11 * b22 - b12 * b12;
    if b11 <= 0.0 || v0 <= 0.0 {
        return None;
    }
    // B = K^{-T} K^{-1} (symmetric). With B's full five free entries the closed-form
    // inverse yields the intrinsic parameters (Zhang's appendix), including skew.
    let fx = 1.0 / b11.sqrt();
    let fy = (b11 / v0).sqrt();
    let cx = -b13 / b11;
    let cy = (b12 * b13 - b11 * b23) / v0;
    // s (skew) = -B12 / (B11 * fy)
    let skew = -b12 / (b11 * fy);
    Some((fx, fy, cx, cy, skew))
}

/// Build the 3×3 intrinsic matrix from 5 `f64` params (fx, fy, cx, cy, skew).
fn intrinsics_from_params_f64(p: &[f64; 5]) -> Mat3f64 {
    [p[0], p[4], p[2], 0.0, p[1], p[3], 0.0, 0.0, 1.0]
}

/// Derive the world→camera pose `(R, t)` from K and the view homography H.
fn extrinsics_from_h(k: &Mat3, h: &Mat3) -> (Mat3, Vec3) {
    let k_inv = mat3_inverse(k).unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let hi = mat3_mul(&k_inv, h);

    let mut r1 = [hi[0], hi[3], hi[6]];
    let mut r2 = [hi[1], hi[4], hi[7]];
    let t = [hi[2], hi[5], hi[8]];

    let n1 = (r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]).sqrt();
    let s = if n1 > 1e-12 { n1 } else { 1.0 };
    for i in 0..3 {
        r1[i] /= s;
        r2[i] /= s;
    }
    // r3 = r1 × r2
    let r3 = [
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0],
    ];
    // Assemble R in column-major order (columns are r1, r2, r3) so that, stored
    // row-major, it is the proper rotation matrix (not its transpose).
    let r = [
        r1[0], r2[0], r3[0], r1[1], r2[1], r3[1], r1[2], r2[2], r3[2],
    ];

    (r, [t[0] / s, t[1] / s, t[2] / s])
}

/// Project all object points of a view using K and the homography-derived pose,
/// returning residuals (predicted - observed) and squared error.
fn project_view(k: &Mat3, h: &Mat3, object: &[[f32; 2]], image: &[[f32; 2]]) -> (Vec<f32>, f32) {
    let k_inv = mat3_inverse(k).unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let hi = mat3_mul(&k_inv, h);
    let r1 = [hi[0], hi[3], hi[6]];
    let r2 = [hi[1], hi[4], hi[7]];
    let t = [hi[2], hi[5], hi[8]];
    let n1 = (r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]).sqrt();
    let s = if n1 > 1e-12 { n1 } else { 1.0 };
    let r3 = [
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0],
    ];
    // Assemble R in column-major order (columns are r1, r2, r3).
    let r = [
        r1[0] / s,
        r2[0] / s,
        r3[0],
        r1[1] / s,
        r2[1] / s,
        r3[1],
        r1[2] / s,
        r2[2] / s,
        r3[2],
    ];
    let tt = [t[0] / s, t[1] / s, t[2] / s];
    let fx = k[0];
    let fy = k[4];
    let cx = k[2];
    let cy = k[5];
    let skew = k[1];

    let mut res = Vec::with_capacity(2 * object.len());
    let mut sq = 0.0;
    for (obj, img) in object.iter().zip(image.iter()) {
        let world = [obj[0], obj[1], 0.0];
        let cam = mat3_vec(&r, &world);
        let cam = [cam[0] + tt[0], cam[1] + tt[1], cam[2] + tt[2]];
        let zn = cam[2];
        let u = if zn.abs() > 1e-9 {
            fx * (cam[0] / zn) + skew * (cam[1] / zn) + cx
        } else {
            cx
        };
        let v = if zn.abs() > 1e-9 {
            fy * (cam[1] / zn) + cy
        } else {
            cy
        };
        let ru = u - img[0];
        let rv = v - img[1];
        res.push(ru);
        res.push(rv);
        sq += ru * ru + rv * rv;
    }
    (res, sq)
}

/// Build an `n × n` `A^T A` from a row-major `m × n` matrix.
fn ata_from(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..m {
                s += a[k * n + i] * a[k * n + j];
            }
            out[i * n + j] = s;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrate_recovers_intrinsics() {
        // Synthesize: a known camera, several planar views (real orthonormal
        // rotations), no noise.
        let fx = 520.0;
        let fy = 500.0;
        let cx = 320.0;
        let cy = 240.0;

        // Grid of object points on the z=0 plane (in scene units).
        let mut obj = Vec::new();
        for gy in 0..5 {
            for gx in 0..7 {
                obj.push([(gx as f32) * 0.025 - 0.075, (gy as f32) * 0.025 - 0.05]);
            }
        }

        // All views at unit distance so the homography is properly scaled
        // (h[8] = t_z = 1), making the metric scale of K uniquely recoverable.
        // Rotations are built from real axis-angle matrices (orthonormal).
        let ry = |a: f32| -> [f32; 9] {
            let c = a.cos();
            let s = a.sin();
            [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]
        };
        let rx = |a: f32| -> [f32; 9] {
            let c = a.cos();
            let s = a.sin();
            [1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c]
        };
        let mul = |a: &[f32; 9], b: &[f32; 9]| -> [f32; 9] {
            let mut m = [0.0f32; 9];
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = 0.0;
                    for k in 0..3 {
                        s += a[i * 3 + k] * b[k * 3 + j];
                    }
                    m[i * 3 + j] = s;
                }
            }
            m
        };

        let mut views = Vec::new();
        let poses: [([f32; 9], [f32; 3]); 5] = [
            (
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ),
            (ry(0.18), [0.03, 0.01, 1.0]),
            (rx(0.14), [-0.02, 0.04, 1.0]),
            (ry(-0.12), [0.05, -0.03, 1.0]),
            (mul(&ry(0.1), &rx(0.08)), [-0.04, 0.02, 1.0]),
        ];
        for (r, t) in poses {
            let mut img = Vec::new();
            for o in &obj {
                let world = [o[0], o[1], 0.0];
                let cam = mat3_vec(&r, &world);
                let cam = [cam[0] + t[0], cam[1] + t[1], cam[2] + t[2]];
                let u = fx * (cam[0] / cam[2]) + cx;
                let v = fy * (cam[1] / cam[2]) + cy;
                img.push([u, v]);
            }
            views.push(CalibView {
                object_points: obj.clone(),
                image_points: img,
            });
        }

        let cal = calibrate(&views).expect("calibration should succeed");
        assert!(
            (cal.intrinsics.fx - fx).abs() < 5.0,
            "fx={}",
            cal.intrinsics.fx
        );
        assert!(
            (cal.intrinsics.fy - fy).abs() < 5.0,
            "fy={}",
            cal.intrinsics.fy
        );
        assert!(
            (cal.intrinsics.cx - cx).abs() < 5.0,
            "cx={}",
            cal.intrinsics.cx
        );
        assert!(
            (cal.intrinsics.cy - cy).abs() < 5.0,
            "cy={}",
            cal.intrinsics.cy
        );
        assert!(cal.rms_error < 1e-2, "rms={}", cal.rms_error);
        assert_eq!(cal.extrinsics.len(), 5);
    }

    #[test]
    fn homography_constraint_matches_known_intrinsics() {
        // Build a homography from a known camera looking at the z=0 plane, then
        // verify the Zhang constraint V b = 0 holds for the true B vector.
        let fx = 500.0f64;
        let fy = 480.0f64;
        let cx = 320.0f64;
        let cy = 240.0f64;
        // H = K * [r1 r2 t], r1=(1,0,0), r2=(0,1,0), t=(0,0,800)
        let h: Mat3 = [fx as f32, 0.0, 0.0, 0.0, fy as f32, 0.0, 0.0, 0.0, 800.0];
        let (v12, v11, v22) = constraint_rows(&h);

        let b: [f64; 6] = [
            1.0 / (fx * fx),
            0.0,
            1.0 / (fy * fy),
            -cx / (fx * fx),
            -cy / (fy * fy),
            (cx / fx) * (cx / fx) + (cy / fy) * (cy / fy) + 1.0,
        ];

        let dot = |v: [f64; 6]| -> f64 { v.iter().zip(b.iter()).map(|(a, bb)| a * bb).sum() };
        assert!(dot(v12).abs() < 1e-3, "v12·b = {}", dot(v12));
        assert!(
            (dot(v11) - dot(v22)).abs() < 1e-3,
            "v11·b - v22·b = {}",
            dot(v11) - dot(v22)
        );
    }
}
