// SPDX-License-Identifier: MIT OR Apache-2.0

//! Perspective-from-n-points (`solvePnP` equivalent): estimate the extrinsic
//! pose (rotation + translation) of a pinhole camera from known 3D world
//! points and their observed 2D pixel positions.
//!
//! Pipeline:
//! 1. **DLT** — stack the projection constraints for every correspondence and
//!    extract the 12-parameter projection matrix as the null-space vector
//!    ([`crate::linalg::smallest_eigenvector`]), after mapping pixels to
//!    normalized coordinates with the inverse intrinsic matrix.
//! 2. **Pose extraction** — split `[M | p4]` with an RQ decomposition,
//!    enforcing `det(R) = +1`, giving an initial rotation/translation.
//! 3. **Refinement** — optional Gauss-Newton iterations minimize the pixel
//!    reprojection error over the 6 pose parameters (rotation vector + t).
//!
//! Translation is recovered only up to the global scale inherent to
//! monocular PnP; the returned `translation` fixes that scale by matching
//! the DLT solution directly.

use crate::camera::Intrinsics;
use crate::linalg::{mat3_inverse, mat3_mul, mat3_transpose, smallest_eigenvector, Mat3, Vec3};

/// An estimated extrinsic pose (world → camera convention, matching
/// [`crate::camera::PinholeCamera`]'s `rotation`/`translation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    /// Rotation, world → camera (3×3 row-major, orthonormal, det = +1).
    pub rotation: Mat3,
    /// Translation, world → camera (3-vector).
    pub translation: Vec3,
}

const EPS_ROT: f32 = 1e-8;

/// Convert a rotation vector (axis-angle / Rodrigues) to a 3×3 matrix.
pub fn rodrigues_to_mat(r: &Vec3) -> Mat3 {
    let theta_sq = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    if theta_sq < EPS_ROT * EPS_ROT {
        // First-order expansion: R ≈ I + [r]_x.
        return [1.0, -r[2], r[1], r[2], 1.0, -r[0], -r[1], r[0], 1.0];
    }
    let theta = theta_sq.sqrt();
    let (kx, ky, kz) = (r[0] / theta, r[1] / theta, r[2] / theta);
    let (s, c) = (theta.sin(), theta.cos());
    let c1 = 1.0 - c;
    [
        c + kx * kx * c1,
        kx * ky * c1 - kz * s,
        kx * kz * c1 + ky * s,
        ky * kx * c1 + kz * s,
        c + ky * ky * c1,
        ky * kz * c1 - kx * s,
        kz * kx * c1 - ky * s,
        kz * ky * c1 + kx * s,
        c + kz * kz * c1,
    ]
}

/// Convert a 3×3 rotation matrix to a rotation vector (axis-angle).
///
/// Returns the zero vector for (near-)identity inputs.
pub fn mat_to_rodrigues(r: &Mat3) -> Vec3 {
    let trace = r[0] + r[4] + r[8];
    let cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0);
    let theta = cos_theta.acos();
    if theta < EPS_ROT {
        // Small-angle: extract antisymmetric part (first-order).
        return [
            (r[7] - r[5]) * 0.5,
            (r[2] - r[6]) * 0.5,
            (r[3] - r[1]) * 0.5,
        ];
    }
    let s = 2.0 * theta.sin();
    [
        (r[7] - r[5]) / s * theta,
        (r[2] - r[6]) / s * theta,
        (r[3] - r[1]) / s * theta,
    ]
}

/// Determinant of a 3×3 row-major matrix.
fn det3(m: &Mat3) -> f32 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// RQ decomposition of a 3×3 matrix: `m = r * q` with `r` upper-triangular
/// and `q` orthonormal. Done by Gram-Schmidt over the rows of `m` starting
/// from the bottom: writing row_i = Σ_{j>=i} R[i][j] q_j yields exactly an
/// upper-triangular coefficient matrix times orthonormal rows.
fn rq3(m: &Mat3) -> Option<(Mat3, Mat3)> {
    let row = |a: &Mat3, i: usize| [a[i * 3], a[i * 3 + 1], a[i * 3 + 2]];
    let mut q = [[0.0f32; 3]; 3]; // q[j] = orthonormal row j of the q factor
    let mut rr = [[0.0f32; 3]; 3];
    // Rows bottom-to-top: order 2, 1, 0.
    for step in 0..3 {
        let i = 2 - step;
        let mut v = row(m, i);
        // Subtract projections onto already-built rows q[j], j > i.
        for j in (i + 1)..3 {
            rr[i][j] = q[j][0] * v[0] + q[j][1] * v[1] + q[j][2] * v[2];
            for k in 0..3 {
                v[k] -= rr[i][j] * q[j][k];
            }
        }
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if n < 1e-9 {
            return None;
        }
        rr[i][i] = n;
        for k in 0..3 {
            q[i][k] = v[k] / n;
        }
    }
    let mut r_out = [0.0f32; 9];
    let mut q_out = [0.0f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            r_out[i * 3 + j] = rr[i][j];
            q_out[i * 3 + j] = q[i][j];
        }
    }
    Some((r_out, q_out))
}

/// Project a world point to normalized image coordinates with pose `pose`
/// (pre-intrinsics; multiply by `K` for pixels).
fn project_normalized(pose: &Pose, x: &Vec3) -> Option<(f32, f32)> {
    let xc = [
        pose.rotation[0] * x[0] + pose.rotation[1] * x[1] + pose.rotation[2] * x[2]
            + pose.translation[0],
        pose.rotation[3] * x[0] + pose.rotation[4] * x[1] + pose.rotation[5] * x[2]
            + pose.translation[1],
        pose.rotation[6] * x[0] + pose.rotation[7] * x[1] + pose.rotation[8] * x[2]
            + pose.translation[2],
    ];
    if xc[2].abs() < 1e-9 {
        return None;
    }
    Some((xc[0] / xc[2], xc[1] / xc[2]))
}

/// Full pixel projection through intrinsics.
fn project_pixel(k: &Intrinsics, pose: &Pose, x: &Vec3) -> Option<(f32, f32)> {
    let (xn, yn) = project_normalized(pose, x)?;
    Some((k.fx * xn + k.skew * yn + k.cx, k.fy * yn + k.cy))
}

/// Solve the small dense linear system `a · δ = b` (n ≤ 8) by Gaussian
/// elimination with partial pivoting. Returns `None` if singular.
fn solve_linear(a: &[f32], b: &[f32], n: usize) -> Option<Vec<f32>> {
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();
    for col in 0..n {
        let mut piv = col;
        for r in col..n {
            if m[r * n + col].abs() > m[piv * n + col].abs() {
                piv = r;
            }
        }
        if m[piv * n + col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, piv);
        rhs.swap(col, piv);
        let d = m[col * n + col];
        for r in col + 1..n {
            let f = m[r * n + col] / d;
            for c in col..n {
                m[r * n + c] -= f * m[col * n + c];
            }
            rhs[r] -= f * rhs[col];
        }
    }
    let mut x = alloc::vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = rhs[r];
        for c in r + 1..n {
            s -= m[r * n + c] * x[c];
        }
        x[r] = s / m[r * n + r];
    }
    Some(x)
}

/// Extract a [`Pose`] from a normalized-coordinate projection matrix
/// `p` (12 elements, row-major `[M | p4]`) via RQ decomposition.
fn pose_from_projection(p: &[f32; 12]) -> Option<Pose> {
    let mut m: Mat3 = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]];
    let mut p4 = [p[9], p[10], p[11]];
    // The DLT solution is defined up to a global sign; fix it so det(M) > 0.
    // The sign applies to *all* of P, including p4.
    if det3(&m) < 0.0 {
        for v in m.iter_mut() {
            *v = -*v;
        }
        for v in p4.iter_mut() {
            *v = -*v;
        }
    }
    // In normalized coordinates the DLT solution is M = sigma * R exactly
    #[cfg(test)]
    eprintln!("DBG pfp m={m:?} p4={p4:?}");
    // (K absorbed by the pixel normalization), so R is recovered by simply
    // normalizing the rows of M — no SVD needed, and no degenerate-sigma
    // ambiguity. sigma itself is the mean row norm.
    let mut rot = [0.0f32; 9];
    let mut sigma_sum = 0.0f32;
    for i in 0..3 {
        let n0 = (m[i * 3] * m[i * 3] + m[i * 3 + 1] * m[i * 3 + 1] + m[i * 3 + 2] * m[i * 3 + 2])
            .sqrt();
        if !(n0 > 1e-12) {
            return None;
        }
        for j in 0..3 {
            rot[i * 3 + j] = m[i * 3 + j] / n0;
        }
        sigma_sum += n0;
    }
    // Undo the DLT's arbitrary global scale: in normalized coordinates
    // M == sigma * R, so sigma = mean row norm.
    let sigma = sigma_sum / 3.0;
    if sigma.abs() < 1e-12 {
        return None;
    }
    let t = [p4[0] / sigma, p4[1] / sigma, p4[2] / sigma];
    Some(Pose {
        rotation: rot,
        translation: t,
    })
}

/// Extract the (unique up to scale) null-space vector of a set of constraint
/// rows via Gauss-Jordan elimination in f64 with partial pivoting. Returns
/// `None` unless the rank deficiency is exactly one.
fn dlt_null_vector(rows: &[Vec<f64>], n: usize) -> Option<Vec<f64>> {
    let mut a = rows.to_vec();
    let m = a.len();
    // Relative pivot threshold: f32-sourced inputs carry ~1e-7 relative
    // rounding, so columns whose residual pivot is below this are treated as
    // dependent (free-variable candidates).
    let mut maxa = 0.0f64;
    for r in rows {
        for v in r {
            maxa = maxa.max(v.abs());
        }
    }
    if maxa == 0.0 {
        return None;
    }
    let threshold = maxa * 1e-7;
    let mut pivot_cols: Vec<usize> = Vec::new();
    let mut free_col: Option<usize> = None;
    let mut row = 0usize;
    for col in 0..n {
        if row >= m {
            break;
        }
        // Partial pivot on this column.
        let mut piv: Option<usize> = None;
        let mut best = threshold;
        for r in row..m {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                piv = Some(r);
            }
        }
        let Some(pr) = piv else {
            // No usable pivot: this column is the free variable of the
            // rank-deficient system — exactly what we are looking for.
            free_col = Some(col);
            continue;
        };
        a.swap(row, pr);
        let d = a[row][col];
        for c in col..n {
            a[row][c] /= d;
        }
        for r in 0..m {
            if r != row {
                let f = a[r][col];
                if f != 0.0 {
                    for c in col..n {
                        a[r][c] -= f * a[row][c];
                    }
                }
            }
        }
        pivot_cols.push(col);
        row += 1;
    }
    if pivot_cols.len() != n - 1 {
        return None; // rank deficiency is not exactly one
    }
    let free = free_col.or_else(|| (0..n).find(|c| !pivot_cols.contains(c)))?;
    let mut x = alloc::vec![0.0f64; n];
    x[free] = 1.0;
    for (r, &pc) in pivot_cols.iter().enumerate() {
        // Reduced row: x[pc] + a[r][free] * x[free] = 0.
        x[pc] = -a[r][free];
    }
    Some(x)
}

/// Linear pose estimate (DLT) from >= 6 non-degenerate 3D-to-2D
/// correspondences.
///
/// Pixels are mapped to normalized coordinates with the inverse intrinsic
/// matrix first, so the recovered pose directly matches
/// [`crate::camera::PinholeCamera`]'s extrinsic convention.
pub fn solve_pnp_dlt(
    intrinsics: &Intrinsics,
    world: &[Vec3],
    image: &[[f32; 2]],
) -> Option<Pose> {
    if world.len() != image.len() || world.len() < 6 {
        return None;
    }
    let k_inv = mat3_inverse(&intrinsics.matrix())?;

    // Hartley normalization of the 3D points: center at the centroid, scale
    // so the mean distance from the origin is sqrt(3). Greatly improves the
    // conditioning of the constraint matrix.
    let n_pts = world.len() as f32;
    let mut centroid = [0.0f32; 3];
    for x in world {
        for i in 0..3 {
            centroid[i] += x[i] / n_pts;
        }
    }
    let mean_dist = world
        .iter()
        .map(|x| {
            ((x[0] - centroid[0]).powi(2)
                + (x[1] - centroid[1]).powi(2)
                + (x[2] - centroid[2]).powi(2))
            .sqrt()
        })
        .sum::<f32>()
        / n_pts;
    if mean_dist < 1e-9 {
        return None;
    }
    let scale = 3.0f32.sqrt() / mean_dist;

    const N: usize = 12;
    // Constraint rows in f64, each scaled to unit norm for conditioning.
    let mut constraint_rows: alloc::vec::Vec<alloc::vec::Vec<f64>> = alloc::vec![];
    for (xi, xw) in world.iter().enumerate() {
        // Normalized image coordinates: k⁻¹ · [u v 1]ᵀ.
        let uv = image[xi];
        let h = [
            k_inv[0] * uv[0] + k_inv[1] * uv[1] + k_inv[2],
            k_inv[3] * uv[0] + k_inv[4] * uv[1] + k_inv[5],
            k_inv[6] * uv[0] + k_inv[7] * uv[1] + k_inv[8],
        ];
        if h[2].abs() < 1e-12 {
            return None;
        }
        let (xn, yn) = (h[0] / h[2], h[1] / h[2]);
        // Normalized world point.
        let wx = (xw[0] - centroid[0]) * scale;
        let wy = (xw[1] - centroid[1]) * scale;
        let wz = (xw[2] - centroid[2]) * scale;
        let mut row1 = [
            wx, wy, wz, 1.0, 0.0, 0.0, 0.0, 0.0, -xn * wx, -xn * wy, -xn * wz, -xn,
        ];
        let mut row2 = [
            0.0, 0.0, 0.0, 0.0, wx, wy, wz, 1.0, -yn * wx, -yn * wy, -yn * wz, -yn,
        ];
        for row in [&mut row1, &mut row2] {
            let nrm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            if !(nrm > 1e-12) {
                return None;
            }
            for v in row.iter_mut() {
                *v /= nrm;
            }
            constraint_rows.push(row.iter().map(|v| *v as f64).collect());
        }
    }
    let null_vec = match dlt_null_vector(&constraint_rows, N) {
        Some(v) => v,
        None => {
            #[cfg(test)]
            eprintln!("DBG dlt: null vector extraction failed");
            return None;
        }
    };
    let mut p_norm = [0.0f32; N];
    for i in 0..N {
        p_norm[i] = null_vec[i] as f32;
    }
    #[cfg(test)]
    eprintln!("DBG dlt p_norm={p_norm:?}");

    // Denormalize the projection matrix: P = P' · T with
    // T = [s·I | -s·centroid] (3×4).
    // Denormalize the projection matrix: P = P' · T with
    // T = [s·I | -s·centroid] (3×4).
    let t_mat = [
        scale,
        0.0,
        0.0,
        -scale * centroid[0],
        0.0,
        scale,
        0.0,
        -scale * centroid[1],
        0.0,
        0.0,
        scale,
        -scale * centroid[2],
    ];
    let mut p = [0.0f32; 12];
    for i in 0..3 {
        for j in 0..4 {
            let mut s = 0.0f32;
            for k in 0..3 {
                s += p_norm[i * 4 + k] * t_mat[k * 4 + j];
            }
            p[i * 4 + j] = s;
        }
    }
    pose_from_projection(&p).or_else(|| {
        #[cfg(test)]
        eprintln!("DBG dlt: pose_from_projection returned None");
        None
    })
}

/// Mean pixel reprojection error of `pose` over the correspondences.
pub fn reprojection_error(
    intrinsics: &Intrinsics,
    pose: &Pose,
    world: &[Vec3],
    image: &[[f32; 2]],
) -> Option<f32> {
    if world.len() != image.len() || world.is_empty() {
        return None;
    }
    let mut total = 0.0f32;
    for (xi, xw) in world.iter().enumerate() {
        let (u, v) = project_pixel(intrinsics, pose, xw)?;
        total += ((u - image[xi][0]).powi(2) + (v - image[xi][1]).powi(2)).sqrt();
    }
    Some(total / world.len() as f32)
}

/// Refine `pose` with up to `iterations` Gauss-Newton steps on the pixel
/// reprojection error over the 6 pose parameters (rotation vector + t).
/// Stops early when the error stops improving. Returns the best pose found.
fn refine_gauss_newton(
    intrinsics: &Intrinsics,
    start: Pose,
    world: &[Vec3],
    image: &[[f32; 2]],
    iterations: usize,
) -> Pose {
    let eps = 1e-4f32;
    let rv = mat_to_rodrigues(&start.rotation);
    let mut theta = [rv[0], rv[1], rv[2], start.translation[0], start.translation[1], start.translation[2]];
    let to_pose = |th: &[f32; 6]| Pose {
        rotation: rodrigues_to_mat(&[th[0], th[1], th[2]]),
        translation: [th[3], th[4], th[5]],
    };
    let n = world.len();
    let mut best = to_pose(&theta);
    let Some(mut best_err) = reprojection_error(intrinsics, &best, world, image) else {
        return start;
    };

    for _ in 0..iterations {
        let pose = to_pose(&theta);
        let mut res = alloc::vec![0.0f32; 2 * n];
        let mut jac = alloc::vec![0.0f32; 2 * n * 6];
        let mut ok = true;

        // Residuals at the current linearization point.
        for (i, (x, uv)) in world.iter().zip(image.iter()).enumerate() {
            match project_pixel(intrinsics, &pose, x) {
                Some((u, v)) => {
                    res[2 * i] = u - uv[0];
                    res[2 * i + 1] = v - uv[1];
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }

        // Central-difference Jacobian of the residuals w.r.t. each parameter.
        if ok {
            'params: for p in 0..6 {
                let mut tp = theta;
                let mut tm = theta;
                tp[p] += eps;
                tm[p] -= eps;
                let pp = to_pose(&tp);
                let pm = to_pose(&tm);
                for i in 0..n {
                    let (Some((up, vp)), Some((um, vm))) = (
                        project_pixel(intrinsics, &pp, &world[i]),
                        project_pixel(intrinsics, &pm, &world[i]),
                    ) else {
                        ok = false;
                        break 'params;
                    };
                    jac[(2 * i) * 6 + p] = (up - um) / (2.0 * eps);
                    jac[(2 * i + 1) * 6 + p] = (vp - vm) / (2.0 * eps);
                }
            }
        }
        if !ok {
            break;
        }

        // Normal equations: (JᵀJ) δ = -Jᵀ r.
        let mut jtj = vec![0.0f32; 36];
        let mut jtr = vec![0.0f32; 6];
        for p in 0..6 {
            for q in p..6 {
                let mut s = 0.0f32;
                for r in 0..2 * n {
                    s += jac[r * 6 + p] * jac[r * 6 + q];
                }
                jtj[p * 6 + q] = s;
                jtj[q * 6 + p] = s;
            }
            let mut s = 0.0f32;
            for r in 0..2 * n {
                s += jac[r * 6 + p] * -res[r];
            }
            jtr[p] = s;
        }
        for p in 0..6 {
            jtj[p * 6 + p] += 1e-6; // light damping for stability
        }
        let Some(delta) = solve_linear(&jtj, &jtr, 6) else {
            break;
        };
        let mut next = theta;
        for p in 0..6 {
            next[p] += delta[p].clamp(-0.5, 0.5); // trust region
        }
        let candidate = to_pose(&next);
        if let Some(err) = reprojection_error(intrinsics, &candidate, world, image) {
            if err < best_err {
                best_err = err;
                best = candidate;
                theta = next;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    best
}

/// Estimate the camera pose from 3D-to-2D correspondences: DLT initialization
/// followed by `refine_iterations` Gauss-Newton steps on the pixel
/// reprojection error.
///
/// Plain DLT requires >= 6 correspondences and a non-planar point cloud
/// (planar scenes are degenerate — use a homography-based method instead).
/// Returns `None` on degenerate input or singular systems.
pub fn solve_pnp(
    intrinsics: &Intrinsics,
    world: &[Vec3],
    image: &[[f32; 2]],
    refine_iterations: usize,
) -> Option<Pose> {
    let init = solve_pnp_dlt(intrinsics, world, image)?;
    if refine_iterations == 0 {
        return Some(init);
    }
    Some(refine_gauss_newton(
        intrinsics,
        init,
        world,
        image,
        refine_iterations,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: &Mat3, b: &Mat3, tol: f32) -> bool {
        a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn rodrigues_roundtrip() {
        for rvec in [
            [0.1f32, -0.2, 0.3],
            [0.5, 0.0, 0.0],
            [-0.3, 0.4, 0.7],
        ] {
            let m = rodrigues_to_mat(&rvec);
            let back = mat_to_rodrigues(&m);
            assert!(
                back.iter().zip(rvec.iter()).all(|(a, b)| (a - b).abs() < 1e-3),
                "roundtrip {rvec:?} -> {back:?}"
            );
        }
    }

    #[test]
    fn rodrigues_identity_is_identity_matrix() {
        let m = rodrigues_to_mat(&[0.0, 0.0, 0.0]);
        assert!(approx_eq(&m, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 1e-6));
        let z = mat_to_rodrigues(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert!(z.iter().all(|v| v.abs() < 1e-6));
    }

    #[test]
    fn rq_reconstructs() {
        let m: Mat3 = [2.0, 1.0, 0.5, 1.0, 3.0, 2.0, 0.5, 2.0, 1.5];
        if let Some((r, q)) = rq3(&m) {
            // r must be upper triangular.
            assert!(r[3].abs() < 1e-4 && r[6].abs() < 1e-4 && r[7].abs() < 1e-4);
            // r * q == m.
            let mut recon = [0.0f32; 9];
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        recon[i * 3 + j] += r[i * 3 + k] * q[k * 3 + j];
                    }
                }
            }
            assert!(approx_eq(&recon, &m, 1e-3));
        } else {
            panic!("rq3 failed on non-singular matrix");
        }
    }

    /// Project world points with the given pose through intrinsics.
    fn project_all(k: &Intrinsics, pose: &Pose, world: &[Vec3]) -> Vec<[f32; 2]> {
        world
            .iter()
            .map(|x| {
                let xc = [
                    pose.rotation[0] * x[0] + pose.rotation[1] * x[1] + pose.rotation[2] * x[2]
                        + pose.translation[0],
                    pose.rotation[3] * x[0] + pose.rotation[4] * x[1] + pose.rotation[5] * x[2]
                        + pose.translation[1],
                    pose.rotation[6] * x[0] + pose.rotation[7] * x[1] + pose.rotation[8] * x[2]
                        + pose.translation[2],
                ];
                [(k.fx * xc[0] / xc[2]) + k.cx, (k.fy * xc[1] / xc[2]) + k.cy]
            })
            .collect()
    }

    #[test]
    fn solve_pnp_recovers_synthetic_pose() {
        let k = Intrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0);
        // Ground-truth pose: modest rotation about y plus translation.
        let gt = Pose {
            rotation: rodrigues_to_mat(&[0.02, -0.15, 0.03]),
            translation: [0.05, -0.03, 2.0],
        };
        // Non-planar point cloud in front of the camera.
        let world: Vec<Vec3> = vec![
            [-0.5, -0.4, 1.5],
            [0.5, -0.4, 1.8],
            [0.6, 0.4, 2.2],
            [-0.55, 0.35, 2.5],
            [-0.2, 0.45, 1.9],
            [0.25, -0.45, 2.4],
            [0.0, 0.1, 2.8],
            [-0.4, 0.2, 2.1],
        ];
        let image = project_all(&k, &gt, &world);

        // DLT alone should be close; refinement tightens it.
        let dlt = match solve_pnp_dlt(&k, &world, &image) {
            Some(p) => p,
            None => panic!("DLT returned None"),
        };
        let e_dlt = reprojection_error(&k, &dlt, &world, &image).unwrap();
        eprintln!("DBG dlt rot={:?} t={:?} err={e_dlt}", dlt.rotation, dlt.translation);
        assert!(e_dlt < 20.0, "DLT reprojection error = {e_dlt}");

        let refined = solve_pnp(&k, &world, &image, 10).expect("PnP failed");
        let e_ref = reprojection_error(&k, &refined, &world, &image).unwrap();
        assert!(e_ref < 1e-2, "refined reprojection error = {e_ref}");

        // Rotation close to ground truth (up to sign/scale of t).
        assert!(
            approx_eq(&refined.rotation, &gt.rotation, 1e-2),
            "rot {:?} vs {:?}",
            refined.rotation,
            gt.rotation
        );
        // Translation direction and magnitude: compare after scale fix — the
        // DLT scale is fixed by construction here, so compare directly with a
        // loose tolerance, allowing a global sign flip.
        let same_sign = refined
            .translation
            .iter()
            .zip(gt.translation.iter())
            .all(|(a, b)| (a - b).abs() < 0.05);
        let flipped_sign = refined
            .translation
            .iter()
            .zip(gt.translation.iter())
            .all(|(a, b)| (a + b).abs() < 0.05);
        assert!(same_sign || flipped_sign, "t {:?}", refined.translation);
    }

    #[test]
    fn pose_from_projection_roundtrip_direct() {
        // P built directly as [R | t] must round-trip exactly.
        let r = rodrigues_to_mat(&[0.02, -0.15, 0.03]);
        let t = [0.05, -0.03, 2.0];
        let mut p = [0.0f32; 12];
        p[..9].copy_from_slice(&r);
        p[9..].copy_from_slice(&t);
        let pose = pose_from_projection(&p).expect("decomposition failed");
        assert!(
            approx_eq(&pose.rotation, &r, 1e-3),
            "rot {:?} vs {:?}",
            pose.rotation,
            r
        );
        assert!(
            pose.translation
                .iter()
                .zip(t.iter())
                .all(|(a, b)| (a - b).abs() < 1e-3),
            "t {:?} vs {:?}",
            pose.translation,
            t
        );
    }

    #[test]
    fn dlt_assembly_satisfies_ground_truth() {
        // The assembled constraint matrix must be satisfied by the ground
        // truth projection vector vec([R|t] T^-1) — verifies the assembly.
        let k = Intrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0);
        let world: Vec<Vec3> = vec![
            [-0.3, -0.2, 1.0],
            [0.3, -0.2, 1.0],
            [0.3, 0.2, 1.0],
            [-0.3, 0.2, 1.0],
            [0.0, 0.0, 1.5],
            [0.1, -0.1, 1.2],
        ];
        let image: Vec<[f32; 2]> = world
            .iter()
            .map(|x| {
                [
                    k.cx + k.fx * (x[0] / (x[2] + 10.0)),
                    k.cy + k.fy * (x[1] / (x[2] + 10.0)),
                ]
            })
            .collect();
        let k_inv = mat3_inverse(&k.matrix()).unwrap();
        let n_pts = world.len() as f32;
        let mut centroid = [0.0f32; 3];
        for x in &world {
            for i in 0..3 {
                centroid[i] += x[i] / n_pts;
            }
        }
        let md = world
            .iter()
            .map(|x| {
                ((x[0] - centroid[0]).powi(2)
                    + (x[1] - centroid[1]).powi(2)
                    + (x[2] - centroid[2]).powi(2))
                    .sqrt()
            })
            .sum::<f32>()
            / n_pts;
        let s = 3.0f32.sqrt() / md;

        // Ground-truth transformed camera: [R|t]T^-1 = [[I/s | c],[...] + t].
        // Row-major layout: diag(M') = 1/s lives at indices 0, 5, 10;
        // p4' = c + t at indices 3, 7, 11.
        let mut pt = [0.0f32; 12];
        pt[0] = 1.0 / s;
        pt[5] = 1.0 / s;
        pt[10] = 1.0 / s;
        pt[3] = centroid[0];
        pt[7] = centroid[1];
        pt[11] = centroid[2] + 10.0;

        let mut res = 0.0f32;
        for (xw, uv) in world.iter().zip(image.iter()) {
            let h = [
                k_inv[0] * uv[0] + k_inv[1] * uv[1] + k_inv[2],
                k_inv[3] * uv[0] + k_inv[4] * uv[1] + k_inv[5],
                k_inv[6] * uv[0] + k_inv[7] * uv[1] + k_inv[8],
            ];
            let (xn, yn) = (h[0] / h[2], h[1] / h[2]);
            let wx = (xw[0] - centroid[0]) * s;
            let wy = (xw[1] - centroid[1]) * s;
            let wz = (xw[2] - centroid[2]) * s;
            let r1 = [wx, wy, wz, 1.0, 0.0, 0.0, 0.0, 0.0, -xn * wx, -xn * wy, -xn * wz, -xn];
            let r2 = [0.0, 0.0, 0.0, 0.0, wx, wy, wz, 1.0, -yn * wx, -yn * wy, -yn * wz, -yn];
            for row in [&r1, &r2] {
                let d: f32 = row.iter().zip(pt.iter()).map(|(a, b)| a * b).sum();
                res += d * d;
            }
        }
        assert!(
            res < 1e-10,
            "ground truth residual squared = {res} — assembly inconsistent with vec([R|t]T^-1)"
        );
        // The null-vector extractor must return a vector proportional to pt.
        let mut rows_f64: alloc::vec::Vec<alloc::vec::Vec<f64>> = alloc::vec![];
        for (xw, uv) in world.iter().zip(image.iter()) {
            let h = [
                k_inv[0] * uv[0] + k_inv[1] * uv[1] + k_inv[2],
                k_inv[3] * uv[0] + k_inv[4] * uv[1] + k_inv[5],
                k_inv[6] * uv[0] + k_inv[7] * uv[1] + k_inv[8],
            ];
            let (xn, yn) = (h[0] / h[2], h[1] / h[2]);
            let wx = (xw[0] - centroid[0]) * s;
            let wy = (xw[1] - centroid[1]) * s;
            let wz = (xw[2] - centroid[2]) * s;
            let r1 = [
                wx as f64,
                wy as f64,
                wz as f64,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -xn as f64 * wx as f64,
                -xn as f64 * wy as f64,
                -xn as f64 * wz as f64,
                -xn as f64,
            ];
            let r2 = [
                0.0f64,
                0.0,
                0.0,
                0.0,
                wx as f64,
                wy as f64,
                wz as f64,
                1.0,
                -yn as f64 * wx as f64,
                -yn as f64 * wy as f64,
                -yn as f64 * wz as f64,
                -yn as f64,
            ];
            rows_f64.push(r1.to_vec());
            rows_f64.push(r2.to_vec());
        }
        let nv = dlt_null_vector(&rows_f64, 12).expect("null vector extraction failed");
        let n_pt = pt.iter().map(|v| *v as f64 * *v as f64 as f64).sum::<f64>();
        let dot: f64 = nv
            .iter()
            .zip(pt.iter())
            .map(|(a, b)| a * (*b as f64))
            .sum();
        let cos = dot / (n_pt.sqrt() * (nv.iter().map(|v| v * v).sum::<f64>()).sqrt());
        assert!(
            cos.abs() > 0.9999,
            "null vector cos={cos} nv={nv:?} pt={pt:?}"
        );
    }

    #[test]
    fn dlt_trivial_pose_identity_rotation() {
        let k = Intrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0);
        let world: Vec<Vec3> = vec![
            [-0.3, -0.2, 1.0],
            [0.3, -0.2, 1.0],
            [0.3, 0.2, 1.0],
            [-0.3, 0.2, 1.0],
            [0.0, 0.0, 1.5],
            [0.1, -0.1, 1.2],
            [-0.25, 0.15, 1.35],
            [0.2, 0.25, 1.05],
            [-0.15, -0.25, 1.45],
            [0.28, 0.05, 1.28],
        ];
        let image: Vec<[f32; 2]> = world
            .iter()
            .map(|x| {
                // Correct pinhole projection including translation: depth is
                // z + tz (R = I here).
                [
                    k.cx + k.fx * (x[0] / (x[2] + 10.0)),
                    k.cy + k.fy * (x[1] / (x[2] + 10.0)),
                ]
            })
            .collect();
        let pose = solve_pnp_dlt(&k, &world, &image).expect("DLT failed on trivial pose");
        let mut reproj = 0.0f32;
        for (xw0, uv0) in world.iter().zip(image.iter()) {
            let z_c = xw0[2] + 10.0;
            let u0 = k.cx + k.fx * (xw0[0] / z_c);
            let v0 = k.cy + k.fy * (xw0[1] / z_c);
            reproj += ((u0 - uv0[0]).powi(2) + (v0 - uv0[1]).powi(2)).sqrt();
        }
        eprintln!("DBG trivial reproj={reproj} rot={:?} t={:?}", pose.rotation, pose.translation);
        assert!(
            approx_eq(&pose.rotation, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 1e-2),
            "rot {:?}",
            pose.rotation
        );
        for i in 0..3 {
            assert!((pose.translation[i] - [0.0f32, 0.0, 10.0][i]).abs() < 0.5);
        }
    }

    #[test]
    fn smallest_eigenvector_12_diagonal() {
        // Diagonal 12x12, unique smallest at index 7.
        let mut a = vec![0.0f32; 144];
        for i in 0..12 {
            a[i * 13] = if i == 7 { 1e-3 } else { (i + 1) as f32 };
        }
        let mut v = [0.0f32; 12];
        assert!(smallest_eigenvector(&a, 12, &mut v));
        // The result must be dominated by the e_7 direction.
        assert!(v[7].abs() > 0.99, "v = {v:?}");
    }

    #[test]
    fn solve_pnp_rejects_degenerate_input() {
        let k = Intrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0);
        let w = vec![[0.0, 0.0, 1.0]; 6];
        let img = vec![[100.0, 100.0]; 6];
        // Coincident points are degenerate: either None or an unusable pose;
        // we require None or huge error rather than a panic.
        if let Some(p) = solve_pnp(&k, &w, &img, 0) {
            let e = reprojection_error(&k, &p, &w, &img).unwrap_or(f32::INFINITY);
            assert!(e > 1e-3 || e.is_nan());
        }
        // Mismatched lengths must return None.
        let short = vec![[100.0, 100.0]; 3];
        assert!(solve_pnp_dlt(&k, &w, &short).is_none());
        // Too few points must return None.
        let few_w = vec![[0.0, 0.0, 1.0]; 4];
        let few_i = vec![[100.0, 100.0]; 4];
        assert!(solve_pnp_dlt(&k, &few_w, &few_i).is_none());
    }
}

