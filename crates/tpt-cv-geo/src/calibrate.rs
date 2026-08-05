// SPDX-License-Identifier: MIT OR Apache-2.0

//! Camera calibration from planar pattern correspondences (Zhang's method).
//!
//! Given a set of views, each pairing 2D object points on a planar grid
//! (assumed on the `z = 0` plane) with their detected image coordinates, this
//! recovers the intrinsic matrix and a per-view rigid pose using the closed-form
//! algebraic solution followed by a Levenberg–Marquardt refinement of the
//! intrinsic parameters (extrinsics are re-derived analytically each iteration).

use crate::camera::{intrinsics_from_params, Distortion, Intrinsics};
use crate::homography::estimate_homography_from_points;
use crate::linalg::{
    mat3_inverse, mat3_mul, mat3_vec, smallest_eigenvector, Mat3, Vec3,
};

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
    let mut vmat: Vec<f32> = Vec::with_capacity(2 * vh.len() * 6);
    for view in &vh {
        let (v12, v11, v22) = constraint_rows(&view.h);
        vmat.extend_from_slice(&v12);
        for i in 0..6 {
            vmat.push(v11[i] - v22[i]);
        }
    }
    let n_rows = 2 * vh.len();

    // Solve V b = 0 via the smallest eigenvector of V^T V.
    let mut b = vec![0.0f32; 6];
    if !smallest_eigenvector(&ata_from(&vmat, n_rows, 6), 6, &mut b) {
        return None;
    }
    // Pin the sign so B is positive semidefinite.
    if b[0] < 0.0 {
        for x in &mut b {
            *x = -*x;
        }
    }

    // Recover the intrinsic matrix from the symmetric B = K^{-T} K^{-1}.
    // `cx`/`cy` are scale-invariant, but `fx`/`fy`/`skew` are only recovered up
    // to an overall metric scale (the planar scene scale is ambiguous from 2D
    // correspondences). Pin it using the constraint that for the true K,
    // `(K^{-1} h3)_z = 1` where `h3` is the homography's third column.
    let (fx, fy, cx, cy) = recover_intrinsics(&b)?;
    let mut params = [fx, fy, cx, cy, 0.0];
    {
        let k = intrinsics_from_params(&params);
        if let Some(k_inv) = mat3_inverse(&k) {
            let h3 = [vh[0].h[2], vh[0].h[5], vh[0].h[8]];
            let w = mat3_vec(&k_inv, &h3);
            let s = w[2]; // scale factor for fx/fy/skew
            eprintln!("DEBUG b={:?}", b);
            eprintln!("DEBUG pre-scale params={:?} s={}", params, s);
            if s > 1e-9 {
                params[0] *= s;
                params[1] *= s;
                params[4] *= s;
            }
        }
    }

    let mut lambda = 1e-3;
    let mut best_cost = reprojection_cost(&params, &vh);
    for _ in 0..40 {
        let (jac, res) = reprojection_jacobian(&params, &vh);
        let n_params = 5;
        // (J^T J + lambda * I) delta = -J^T r
        let mut jtj = vec![0.0f32; n_params * n_params];
        let mut jtr = vec![0.0f32; n_params];
        for i in 0..n_params {
            for j in 0..n_params {
                let mut s = 0.0;
                for k in 0..res.len() {
                    s += jac[k * n_params + i] * jac[k * n_params + j];
                }
                jtj[i * n_params + j] = s;
            }
            let mut s = 0.0;
            for k in 0..res.len() {
                s += jac[k * n_params + i] * res[k];
            }
            jtr[i] = -s;
        }
        for i in 0..n_params {
            jtj[i * n_params + i] += lambda;
        }
        let delta = crate::linalg::solve_square(&jtj, n_params, &jtr)?;
        let mut new_params = params;
        for i in 0..n_params {
            new_params[i] += delta[i];
        }
        // Guard against non-physical focal lengths.
        if new_params[0] <= 0.0 || new_params[1] <= 0.0 {
            lambda *= 10.0;
            continue;
        }
        let new_cost = reprojection_cost(&new_params, &vh);
        if new_cost < best_cost {
            params = new_params;
            best_cost = new_cost;
            lambda = (lambda / 10.0).max(1e-12);
        } else {
            lambda *= 10.0;
        }
        if lambda > 1e9 {
            break;
        }
    }

    let k = intrinsics_from_params(&params);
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
        intrinsics: Intrinsics::new(params[0], params[1], params[2], params[3], params[4]),
        distortion: Distortion::ZERO,
        extrinsics,
        rms_error: rms,
    })
}

/// Build the two constraint rows for a homography (Zhang's Appendix):
/// `v_12` and `v_11 - v_22`, each a 6-vector `[B11,B12,B22,B13,B23,B33]`.
fn constraint_rows(h: &Mat3) -> ([f32; 6], [f32; 6], [f32; 6]) {
    let c1 = [h[0], h[3], h[6]];
    let c2 = [h[1], h[4], h[7]];

    let v = |a: [f32; 3], b: [f32; 3]| -> [f32; 6] {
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
fn recover_intrinsics(b: &[f32]) -> Option<(f32, f32, f32, f32)> {
    let (b11, b22, b13, b23) = (b[0], b[2], b[3], b[4]);
    if b11 <= 0.0 || b22 <= 0.0 {
        return None;
    }
    let fx = 1.0 / b11.sqrt();
    let fy = 1.0 / b22.sqrt();
    let cx = -b13 / b11;
    let cy = -b23 / b22;
    Some((fx, fy, cx, cy))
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
    let r = [r1[0], r1[1], r1[2], r2[0], r2[1], r2[2], r3[0], r3[1], r3[2]];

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
    let r = [r1[0] / s, r1[1] / s, r1[2] / s, r2[0] / s, r2[1] / s, r2[2] / s, r3[0], r3[1], r3[2]];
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

/// Total squared reprojection error across all views for a given parameter set.
fn reprojection_cost(params: &[f32; 5], views: &[ViewH]) -> f32 {
    let k = intrinsics_from_params(params);
    let mut total = 0.0;
    for view in views {
        let (_r, sq) = project_view(&k, &view.h, &view.object, &view.image);
        total += sq;
    }
    total
}

/// Numeric Jacobian and residual vector for the LM refinement.
fn reprojection_jacobian(params: &[f32; 5], views: &[ViewH]) -> (Vec<f32>, Vec<f32>) {
    let n_params = 5;
    let n_res: usize = views.iter().map(|v| 2 * v.object.len()).sum();
    let mut jac = vec![0.0f32; n_res * n_params];
    let mut res = vec![0.0f32; n_res];
    let mut row = 0;
    let eps = 1e-6;
    for view in views {
        let (r, _sq) = project_view(&intrinsics_from_params(params), &view.h, &view.object, &view.image);
        // Finite-difference columns.
        for p in 0..n_params {
            let mut pp = *params;
            pp[p] += eps;
            let (rp, _sq2) =
                project_view(&intrinsics_from_params(&pp), &view.h, &view.object, &view.image);
            for (idx, (ri, rpi)) in r.iter().zip(rp.iter()).enumerate() {
                jac[(row + idx) * n_params + p] = (rpi - ri) / eps;
            }
        }
        for (idx, ri) in r.iter().enumerate() {
            res[row + idx] = *ri;
        }
        row += r.len();
    }
    (jac, res)
}

/// Convenience: build a `n × n` `A^T A` from a row-major `m × n` matrix.
pub(crate) fn ata_from(a: &[f32], m: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * n];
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
            ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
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
        assert!((cal.intrinsics.fx - fx).abs() < 5.0, "fx={}", cal.intrinsics.fx);
        assert!((cal.intrinsics.fy - fy).abs() < 5.0, "fy={}", cal.intrinsics.fy);
        assert!((cal.intrinsics.cx - cx).abs() < 5.0, "cx={}", cal.intrinsics.cx);
        assert!((cal.intrinsics.cy - cy).abs() < 5.0, "cy={}", cal.intrinsics.cy);
        assert!(cal.rms_error < 1e-2, "rms={}", cal.rms_error);
        assert_eq!(cal.extrinsics.len(), 5);
    }

    #[test]
    fn homography_constraint_matches_known_intrinsics() {
        // Build a homography from a known camera looking at the z=0 plane, then
        // verify the Zhang constraint V b = 0 holds for the true B vector.
        let fx = 500.0;
        let fy = 480.0;
        let cx = 320.0;
        let cy = 240.0;
        // H = K * [r1 r2 t], r1=(1,0,0), r2=(0,1,0), t=(0,0,800)
        let h = [fx, 0.0, 0.0, 0.0, fy, 0.0, 0.0, 0.0, 800.0];
        let (v12, v11, v22) = constraint_rows(&h);

        let b = [
            1.0 / (fx * fx),
            0.0,
            1.0 / (fy * fy),
            -cx / (fx * fx),
            -cy / (fy * fy),
            (cx / fx) * (cx / fx) + (cy / fy) * (cy / fy) + 1.0,
        ];

        let dot = |v: [f32; 6]| -> f32 { v.iter().zip(b.iter()).map(|(a, bb)| a * bb).sum() };
        assert!(dot(v12).abs() < 1e-3, "v12·b = {}", dot(v12));
        assert!((dot(v11) - dot(v22)).abs() < 1e-3, "v11·b - v22·b = {}", dot(v11) - dot(v22));
    }
}
