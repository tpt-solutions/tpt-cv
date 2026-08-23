// SPDX-License-Identifier: MIT OR Apache-2.0

//! Perspective-from-n-points (`solvePnP` equivalent): estimate the extrinsic
//! pose (rotation + translation) of a pinhole camera from known 3D world
//! points and their observed 2D pixel positions.
//!
//! Pipeline:
//! 1. **DLT** — stack the projection constraints for every correspondence and
//!    extract the 12-parameter projection matrix as the null-space vector of
//!    the constraint system, solved in f64 after mapping pixels to normalized
//!    coordinates with the inverse intrinsic matrix.
//! 2. **Pose extraction** — the left 3×3 block of the recovered matrix is
//!    proportional to the rotation: normalizing its rows recovers `R`, and
//!    the scale factor converts the translation column to `t`.
//! 3. **Refinement** — optional Gauss-Newton iterations minimize the pixel
//!    reprojection error over the 6 pose parameters (rotation vector + t).

use crate::camera::Intrinsics;
use crate::linalg::mat3_inverse;
use crate::linalg::Mat3;
use crate::linalg::Vec3;

/// An estimated extrinsic pose (world to camera convention, matching
/// [`crate::camera::PinholeCamera`] rotation/translation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    /// Rotation, world to camera (3×3 row-major, orthonormal, det = +1).
    pub rotation: Mat3,
    /// Translation, world to camera (3-vector).
    pub translation: Vec3,
}

const EPS_ROT: f32 = 1e-8;

/// Convert a rotation vector (axis-angle / Rodrigues) to a 3×3 matrix.
pub fn rodrigues_to_mat(r: &Vec3) -> Mat3 {
    let theta_sq = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    if theta_sq < EPS_ROT * EPS_ROT {
        return [1.0, -r[2], r[1], r[2], 1.0, -r[0], -r[1], r[0], 1.0];
    }
    let theta = theta_sq.sqrt();
    let kx = r[0] / theta;
    let ky = r[1] / theta;
    let kz = r[2] / theta;
    let s = theta.sin();
    let c = theta.cos();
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
pub fn mat_to_rodrigues(r: &Mat3) -> Vec3 {
    let trace = r[0] + r[4] + r[8];
    let cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0);
    let theta = cos_theta.acos();
    if theta < EPS_ROT {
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
// ==CHUNK2==

/// Project a world point with `pose` (pre-intrinsics). Returns `None` when
/// the point lies on the camera plane.
fn project_normalized(pose: &Pose, x: &Vec3) -> Option<(f32, f32)> {
    let xc = [
        pose.rotation[0] * x[0]
            + pose.rotation[1] * x[1]
            + pose.rotation[2] * x[2]
            + pose.translation[0],
        pose.rotation[3] * x[0]
            + pose.rotation[4] * x[1]
            + pose.rotation[5] * x[2]
            + pose.translation[1],
        pose.rotation[6] * x[0]
            + pose.rotation[7] * x[1]
            + pose.rotation[8] * x[2]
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
    Some((k.fx * xn + k.cx, k.fy * yn + k.cy))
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
    for (x, uv) in world.iter().zip(image.iter()) {
        let (u, v) = project_pixel(intrinsics, pose, x)?;
        let du = u - uv[0];
        let dv = v - uv[1];
        total += (du * du + dv * dv).sqrt();
    }
    Some(total / world.len() as f32)
}

/// Solve the dense linear system `a · x = b` (n × n) by Gaussian elimination
/// with partial pivoting in f64. Returns `None` if singular.
fn solve_linear64(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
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
            if f != 0.0 {
                for c in col..n {
                    m[r * n + c] -= f * m[col * n + c];
                }
                rhs[r] -= f * rhs[col];
            }
        }
    }
    let mut x = alloc::vec![0.0f64; n];
    for r in (0..n).rev() {
        let mut s = rhs[r];
        for c in r + 1..n {
            s -= m[r * n + c] * x[c];
        }
        x[r] = s / m[r * n + r];
    }
    Some(x)
}
// ==CHUNK3==

/// DLT linear pose estimate from >= 6 non-degenerate 3D-to-2D
/// correspondences. Pixels are mapped to normalized coordinates with the
/// inverse intrinsic matrix first, so the recovered pose matches
/// DLT linear pose estimate from >= 6 non-degenerate 3D-to-2D
/// correspondences. Pixels are mapped to normalized coordinates with the
/// inverse intrinsic matrix first, so the recovered pose matches
/// [`crate::camera::PinholeCamera`] extrinsics directly.
pub fn solve_pnp_dlt(intrinsics: &Intrinsics, world: &[Vec3], image: &[[f32; 2]]) -> Option<Pose> {
    if world.len() != image.len() || world.len() < 6 {
        return None;
    }
    let k_inv = mat3_inverse(&intrinsics.matrix())?;

    // Hartley normalization of both point sets (world: 3-D; image: 2-D after
    // K^-1). Massively improves conditioning of the constraint system.
    let n_pts = world.len();

    // Map pixels to normalized (K^-1) coordinates first.
    let norm_pts: alloc::vec::Vec<[f64; 2]> = image
        .iter()
        .map(|uv| {
            let h = [
                k_inv[0] * uv[0] + k_inv[1] * uv[1] + k_inv[2],
                k_inv[3] * uv[0] + k_inv[4] * uv[1] + k_inv[5],
                k_inv[6] * uv[0] + k_inv[7] * uv[1] + k_inv[8],
            ];
            [f64::from(h[0] / h[2]), f64::from(h[1] / h[2])]
        })
        .collect();

    let mut c_w = [0.0f64; 3];
    let mut c_i = [0.0f64; 2];
    for (x, p) in world.iter().zip(norm_pts.iter()) {
        c_w[0] += x[0] as f64 / n_pts as f64;
        c_w[1] += x[1] as f64 / n_pts as f64;
        c_w[2] += x[2] as f64 / n_pts as f64;
        c_i[0] += p[0] / n_pts as f64;
        c_i[1] += p[1] / n_pts as f64;
    }
    let mut c_w = [0.0f64; 3];
    let mut c_i = [0.0f64; 2];
    for (x, uv) in world.iter().zip(image.iter()) {
        c_w[0] += f64::from(x[0]) / n_pts as f64;
        c_w[1] += f64::from(x[1]) / n_pts as f64;
        c_w[2] += f64::from(x[2]) / n_pts as f64;
        c_i[0] += f64::from(uv[0]) / n_pts as f64;
        c_i[1] += f64::from(uv[1]) / n_pts as f64;
    }
    let mut d_w = 0.0f64;
    let mut d_i = 0.0f64;
    for (x, uv) in world.iter().zip(image.iter()) {
        d_w += ((f64::from(x[0]) - c_w[0]).powi(2)
            + (f64::from(x[1]) - c_w[1]).powi(2)
            + (f64::from(x[2]) - c_w[2]).powi(2))
        .sqrt();
        d_i += ((f64::from(uv[0]) - c_i[0]).powi(2) + (f64::from(uv[1]) - c_i[1]).powi(2)).sqrt();
    }
    d_w /= n_pts as f64;
    d_i /= n_pts as f64;
    if d_w <= 1e-9 || d_i <= 1e-9 {
        return None;
    }
    let s_w = 3.0f64.sqrt() / d_w;
    let s_i = 2.0f64.sqrt() / d_i;

    // Build constraint rows in f64 with normalized coordinates.
    let n = 12usize;
    let mut ata = alloc::vec![0.0f64; n * n];
    for (x, uv) in world.iter().zip(image.iter()) {
        let xp = (x[0] as f64 - c_w[0]) * s_w;
        let yp = (x[1] as f64 - c_w[1]) * s_w;
        let zp = (x[2] as f64 - c_w[2]) * s_w;
        let up = (f64::from(uv[0]) - c_i[0]) * s_i;
        let vp = (f64::from(uv[1]) - c_i[1]) * s_i;
        let row_a = [
            xp,
            yp,
            zp,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -up * xp,
            -up * yp,
            -up * zp,
            -up,
        ];
        let row_b = [
            0.0,
            0.0,
            0.0,
            0.0,
            xp,
            yp,
            zp,
            1.0,
            -vp * xp,
            -vp * yp,
            -vp * zp,
            -vp,
        ];
        for row in [&row_a, &row_b] {
            for i in 0..n {
                for j in 0..n {
                    ata[i * n + j] += row[i] * row[j];
                }
            }
        }
    }

    // Null vector of ATA via shifted inverse iteration in f64.
    let mu = 1e-10f64;
    let mut v = alloc::vec![1.0f64; n];
    let vnorm0 = (n as f64).sqrt();
    for vv in v.iter_mut() {
        *vv /= vnorm0;
    }
    for _ in 0..300 {
        let mut a = ata.clone();
        for i in 0..n {
            a[i * n + i] += mu;
        }
        let x = solve_linear64(&a, &v, n)?;
        let nrm = x.iter().map(|q| q * q).sum::<f64>().sqrt();
        if nrm <= 1e-300 {
            return None;
        }
        let mut diff = 0.0f64;
        for i in 0..n {
            diff += (x[i] / nrm - v[i]).powi(2);
            v[i] = x[i] / nrm;
        }
        if diff.sqrt() < 1e-14 {
            break;
        }
    }

    // Denormalize: v is proportional to vec([R | t] * Tw^-1) where
    // Tw^-1 maps X to X' = s_w (X - c_w). Composing back:
    // P = v * Tw with Tw = [[s_w*I, s_w*c_w],[0, 1]] gives vec([R | t]).
    let mut p = [0.0f64; 12];
    for i in 0..3 {
        for j in 0..3 {
            p[i * 4 + j] = v[i * 4 + j] * s_w;
        }
        p[i * 4 + 3] = v[i * 4] * s_w * c_w[0]
            + v[i * 4 + 1] * s_w * c_w[1]
            + v[i * 4 + 2] * s_w * c_w[2]
            + v[i * 4 + 3];
    }

    // Extract pose from the denormalized projection matrix [M | p4]:
    // M is proportional to R (rows are scaled rotation rows); normalize each
    // row and average the norms to get the global scale lambda.
    let mut rot64 = [0.0f64; 9];
    let mut lam_sum = 0.0f64;
    for i in 0..3 {
        let r0 = p[i * 4];
        let r1 = p[i * 4 + 1];
        let r2 = p[i * 4 + 2];
        let nrm = (r0 * r0 + r1 * r1 + r2 * r2).sqrt();
        if nrm <= 1e-9 {
            return None;
        }
        rot64[i * 3] = r0 / nrm;
        rot64[i * 3 + 1] = r1 / nrm;
        rot64[i * 3 + 2] = r2 / nrm;
        lam_sum += nrm;
    }
    let lam = lam_sum / 3.0;
    // Translation column of P is lambda * t; recover t.
    let mut t = [0.0f64; 3];
    for j in 0..3 {
        t[j] = p[4 * j + 3] / lam;
    }
    Some(Pose {
        rotation: [
            rot64[0] as f32,
            rot64[1] as f32,
            rot64[2] as f32,
            rot64[3] as f32,
            rot64[4] as f32,
            rot64[5] as f32,
            rot64[6] as f32,
            rot64[7] as f32,
            rot64[8] as f32,
        ],
        translation: [t[0] as f32, t[1] as f32, t[2] as f32],
    })
}
/// reprojection error over the 6 pose parameters (rotation vector + t).
fn refine_gauss_newton(
    intrinsics: &Intrinsics,
    start: Pose,
    world: &[Vec3],
    image: &[[f32; 2]],
    iterations: usize,
) -> Pose {
    let eps = 1e-4f32;
    let rv = mat_to_rodrigues(&start.rotation);
    let mut theta = [
        rv[0],
        rv[1],
        rv[2],
        start.translation[0],
        start.translation[1],
        start.translation[2],
    ];
    let to_pose = |th: &[f32; 6]| Pose {
        rotation: rodrigues_to_mat(&[th[0], th[1], th[2]]),
        translation: [th[3], th[4], th[5]],
    };
    let mut best = to_pose(&theta);
    let Some(mut best_err) = reprojection_error(intrinsics, &best, world, image) else {
        return start;
    };
    // ==CHUNK6==

    for _ in 0..iterations {
        let pose = to_pose(&theta);
        let n_pts = world.len();
        let mut res = alloc::vec![0.0f32; 2 * n_pts];
        let mut jac = alloc::vec![0.0f32; 2 * n_pts * 6];
        let mut ok = true;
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
        if ok {
            'params: for prm in 0..6 {
                let mut tp = theta;
                let mut tm = theta;
                tp[prm] += eps;
                tm[prm] -= eps;
                let pp = to_pose(&tp);
                let pm = to_pose(&tm);
                for (i, x) in world.iter().enumerate() {
                    let (Some((up, vp)), Some((um, vm))) = (
                        project_pixel(intrinsics, &pp, x),
                        project_pixel(intrinsics, &pm, x),
                    ) else {
                        ok = false;
                        break 'params;
                    };
                    jac[(2 * i) * 6 + prm] = (up - um) / (2.0 * eps);
                    jac[(2 * i + 1) * 6 + prm] = (vp - vm) / (2.0 * eps);
                }
            }
        }
        if !ok {
            break;
        }
        // Normal equations: (J^T J) delta = -J^T r.
        let mut jtj = [0.0f32; 36];
        let mut jtr = [0.0f32; 6];
        for a in 0..6 {
            for b in a..6 {
                let mut s = 0.0f32;
                for r in 0..2 * n_pts {
                    s += jac[r * 6 + a] * jac[r * 6 + b];
                }
                jtj[a * 6 + b] = s;
                jtj[b * 6 + a] = s;
            }
            let mut s = 0.0f32;
            for r in 0..2 * n_pts {
                s += jac[r * 6 + a] * -res[r];
            }
            jtr[a] = s;
        }
        for d in 0..6 {
            jtj[d * 6 + d] += 1e-6;
        }
        let Some(delta) = solve_linear64(
            &jtj.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
            &jtr.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
            6,
        ) else {
            break;
        };
        let mut next = theta;
        for (n, d) in next.iter_mut().zip(delta.iter()) {
            *n += (*d as f32).clamp(-0.5, 0.5);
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

    /// Project world points with the given pose through intrinsics.
    fn project_all(k: &Intrinsics, pose: &Pose, world: &[Vec3]) -> Vec<[f32; 2]> {
        world
            .iter()
            .map(|x| match project_pixel(k, pose, x) {
                Some((u, v)) => [u, v],
                None => unreachable!("test points must be in front of the camera"),
            })
            .collect()
    }

    #[test]
    fn rodrigues_roundtrip() {
        for rvec in [[0.1f32, -0.2, 0.3], [0.5, 0.0, 0.0], [-0.3, 0.4, 0.7]] {
            let m = rodrigues_to_mat(&rvec);
            let back = mat_to_rodrigues(&m);
            assert!(
                back.iter()
                    .zip(rvec.iter())
                    .all(|(a, b)| (a - b).abs() < 1e-3),
                "roundtrip {rvec:?} -> {back:?}"
            );
        }
    }

    #[test]
    fn rodrigues_identity_is_identity_matrix() {
        let m = rodrigues_to_mat(&[0.0, 0.0, 0.0]);
        assert!(approx_eq(
            &m,
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            1e-6
        ));
        let z = mat_to_rodrigues(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert!(z.iter().all(|v| v.abs() < 1e-6));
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
            [0.6, -0.35, 1.8],
            [0.55, 0.45, 2.2],
            [-0.55, 0.35, 2.5],
            [-0.2, 0.45, 1.9],
            [0.25, -0.45, 2.4],
            [0.05, 0.1, 1.3],
            [-0.4, 0.2, 1.7],
            [0.45, -0.25, 1.6],
            [-0.1, -0.5, 2.1],
        ];
        let image = project_all(&k, &gt, &world);

        let refined = solve_pnp(&k, &world, &image, 10).expect("PnP failed");
        let e_ref = reprojection_error(&k, &refined, &world, &image).unwrap();
        assert!(e_ref < 1e-2, "refined reprojection error = {e_ref}");

        assert!(
            approx_eq(&refined.rotation, &gt.rotation, 1e-2),
            "rot {:?} vs {:?}",
            refined.rotation,
            gt.rotation
        );
        for (a, b) in refined.translation.iter().zip(gt.translation.iter()) {
            assert!((a - b).abs() < 1e-2, "t {a} vs {b}");
        }
    }

    #[test]
    fn solve_pnp_rejects_degenerate_input() {
        let k = Intrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0);
        let w = vec![[0.0f32, 0.0, 1.0]; 6];
        let img = vec![[100.0f32, 100.0]; 6];
        if let Some(p) = solve_pnp_dlt(&k, &w, &img) {
            let e = reprojection_error(&k, &p, &w, &img).unwrap_or(f32::INFINITY);
            assert!(e > 1e-3 || e.is_nan());
        }
        // Too few points must return None.
        let few_w: Vec<Vec3> = vec![[0.0, 0.0, 1.0]; 4];
        let few_i = vec![[100.0f32, 100.0]; 4];
        assert!(solve_pnp_dlt(&k, &few_w, &few_i).is_none());
    }
}
