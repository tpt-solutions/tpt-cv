// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small dense linear-algebra helpers used by the geometry modules.
//!
//! These are intentionally minimal: just enough 3×3 / 9-vector machinery to
//! support homography, camera calibration, and epipolar geometry without
//! pulling in an external linear-algebra dependency (which would conflict with
//! the project's "zero unnecessary dependencies" rule in `AGENTS.md`).

/// A 3×3 matrix stored row-major as `[m00, m01, m02, m10, m11, m12, m20, m21, m22]`.
pub type Mat3 = [f32; 9];

/// A 3-vector.
pub type Vec3 = [f32; 3];

/// Multiply two 3×3 matrices (`a * b`), row-major.
#[inline]
pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [0.0f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += a[i * 3 + k] * b[k * 3 + j];
            }
            out[i * 3 + j] = s;
        }
    }
    out
}

/// Multiply a 3×3 matrix by a 3-vector.
#[inline]
pub fn mat3_vec(a: &Mat3, v: &Vec3) -> Vec3 {
    [
        a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
        a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
    ]
}

/// Transpose a 3×3 matrix.
#[inline]
pub fn mat3_transpose(a: &Mat3) -> Mat3 {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

/// Invert a 3×3 matrix. Returns `None` if singular.
#[inline]
pub fn mat3_inverse(a: &Mat3) -> Option<Mat3> {
    let det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6])
        + a[2] * (a[3] * a[7] - a[4] * a[6]);
    if det.abs() < 1e-12 {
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

/// Compute the singular value decomposition of a 3×3 matrix `a = u * diag(s) * v^T`
/// using one-sided Jacobi rotations.
///
/// Returns `(u, s, v)` where `u` and `v` are orthonormal 3×3 matrices and `s` is
/// the three singular values (non-negative, descending order best-effort).
pub fn svd_3x3(a: &Mat3) -> (Mat3, Vec3, Mat3) {
    let mut m = *a;
    let mut v = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    const MAX_SWEEPS: usize = 32;
    const TOL: f32 = 1e-12;
    for _ in 0..MAX_SWEEPS {
        let mut off = 0.0f32;
        let mut changed = false;

        for p in 0..2 {
            for q in (p + 1)..3 {
                let app = dot_col(&m, p, p);
                let aqq = dot_col(&m, q, q);
                let apq = dot_col(&m, p, q);
                off += apq * apq;
                if apq.abs() < TOL * (app + aqq + TOL) {
                    continue;
                }
                changed = true;

                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                // Rotate columns p and q of m and v.
                for i in 0..3 {
                    let mp = m[i * 3 + p];
                    let mq = m[i * 3 + q];
                    m[i * 3 + p] = c * mp - s * mq;
                    m[i * 3 + q] = s * mp + c * mq;

                    let vp = v[i * 3 + p];
                    let vq = v[i * 3 + q];
                    v[i * 3 + p] = c * vp - s * vq;
                    v[i * 3 + q] = s * vp + c * vq;
                }
            }
        }

        if !changed && off < TOL {
            break;
        }
    }

    // Singular values are the column norms of m. U columns are the normalized
    // columns, then re-orthonormalized so that U is a proper rotation matrix even
    // when a singular value is (near) zero — the essential-matrix decomposition
    // relies on U being fully orthonormal down to its third column.
    let mut u = [0.0f32; 9];
    let mut s = [0.0f32; 3];
    for j in 0..3 {
        let mut norm = 0.0;
        for i in 0..3 {
            norm += m[i * 3 + j] * m[i * 3 + j];
        }
        norm = norm.sqrt();
        s[j] = norm;
        if norm > 1e-15 {
            for i in 0..3 {
                u[i * 3 + j] = m[i * 3 + j] / norm;
            }
        } else {
            // Zero singular value: start from a canonical axis; Gram–Schmidt below
            // (and a final cross product) turns it into a unit column orthogonal to
            // the others.
            for i in 0..3 {
                u[i * 3 + j] = if i == j { 1.0 } else { 0.0 };
            }
        }
    }
    // Gram–Schmidt so the three U columns are mutually orthonormal.
    for j in 1..3 {
        for k in 0..j {
            let dot = u[j] * u[k] + u[3 + j] * u[3 + k] + u[6 + j] * u[6 + k];
            for i in 0..3 {
                u[i * 3 + j] -= dot * u[i * 3 + k];
            }
        }
        let n = (u[j] * u[j] + u[3 + j] * u[3 + j] + u[6 + j] * u[6 + j]).sqrt();
        if n > 1e-15 {
            for i in 0..3 {
                u[i * 3 + j] /= n;
            }
        } else {
            // Degenerate: recover a unit column orthogonal to the previous two.
            let a = [u[0], u[3], u[6]];
            let prev = 3 * (j - 1);
            let b = [u[prev], u[prev + 1], u[prev + 2]];
            let cr = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            u[j] = cr[0];
            u[3 + j] = cr[1];
            u[6 + j] = cr[2];
        }
    }

    // Ensure positive singular values (flip U column sign to match V).
    for j in 0..3 {
        if s[j] < 0.0 {
            s[j] = -s[j];
            for i in 0..3 {
                u[i * 3 + j] = -u[i * 3 + j];
            }
        }
    }

    // Sort singular values descending, permuting U and V columns accordingly.
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap_or(std::cmp::Ordering::Equal));
    let (s_sorted, u_sorted, v_sorted) = sort_svd(&s, &u, &v, &order);
    s.copy_from_slice(&s_sorted);
    u.copy_from_slice(&u_sorted);
    v.copy_from_slice(&v_sorted);

    // A0 = U S V^T, where V is the accumulated column rotation (one-sided Jacobi:
    // A_final = A0 * V, so A0 = U S V^T with V = v).
    (u, s, v)
}

/// Permute the singular values and corresponding U/V columns into a new order.
fn sort_svd(
    s: &[f32; 3],
    u: &[f32; 9],
    v: &[f32; 9],
    order: &[usize; 3],
) -> ([f32; 3], [f32; 9], [f32; 9]) {
    let mut s_new = [0.0f32; 3];
    let mut u_new = [0.0f32; 9];
    let mut v_new = [0.0f32; 9];
    for (new_j, &old_j) in order.iter().enumerate() {
        s_new[new_j] = s[old_j];
        for i in 0..3 {
            u_new[i * 3 + new_j] = u[i * 3 + old_j];
            v_new[i * 3 + new_j] = v[i * 3 + old_j];
        }
    }
    (s_new, u_new, v_new)
}

/// Dot product of columns `c1` and `c2` of a 3×3 matrix.
#[inline]
fn dot_col(m: &Mat3, c1: usize, c2: usize) -> f32 {
    m[c1] * m[c2] + m[3 + c1] * m[3 + c2] + m[6 + c1] * m[6 + c2]
}

/// Find the eigenvector of a symmetric `n × n` matrix `a` (row-major) that
/// corresponds to its smallest eigenvalue, via shifted inverse iteration.
///
/// `v` must be pre-allocated to length `n`; on success it holds the eigenvector.
/// Used to extract homography / calibration solutions as the null-space of a
/// stacked constraint matrix (the smallest eigenvector of `A^T A`).
pub fn smallest_eigenvector(a: &[f32], n: usize, v: &mut [f32]) -> bool {
    let mut vv: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) * 0.1).collect();
    let norm0: f32 = vv.iter().map(|x| x * x).sum();
    let n0 = norm0.sqrt();
    for x in &mut vv {
        *x /= n0;
    }

    // Shift relative to the matrix scale so the smallest eigen-direction dominates.
    // The shift must stay well above the linear-solver pivot floor, otherwise the
    // (A + mu I) solve fails for small-scale (e.g. normalized-coordinate) inputs.
    let mut scale = 0.0f32;
    for i in 0..n {
        scale = scale.max(a[i * n + i].abs());
    }
    let mu = if scale > 1e-6 { scale * 1e-6 } else { 1e-9 };

    for _ in 0..500 {
        let mut shifted: Vec<f32> = a.to_vec();
        for i in 0..n {
            shifted[i * n + i] += mu;
        }
        let x = match solve_square(&shifted, n, &vv) {
            Some(x) => x,
            None => return false,
        };
        let norm: f32 = x.iter().map(|v| v * v).sum();
        let nrm = norm.sqrt();
        if nrm < 1e-14 {
            return false;
        }
        let mut diff = 0.0;
        for i in 0..n {
            let new_v = x[i] / nrm;
            diff += (new_v - vv[i]).abs();
            vv[i] = new_v;
        }
        if diff < 1e-12 {
            break;
        }
    }

    v[..n].copy_from_slice(&vv);
    true
}

/// Find the eigenvector of a symmetric 9×9 matrix `b` corresponding to its
/// smallest eigenvalue, via shifted inverse iteration.
///
/// Used to extract the fundamental-matrix / homography solution as the
/// null-space of a stacked constraint matrix (the smallest eigenvector of
/// `A^T A`).
pub fn smallest_eigenvector_9x9(b: &[[f32; 9]; 9], v: &mut [f32; 9]) -> bool {
    let flat: Vec<f32> = b.iter().flat_map(|row| row.iter().copied()).collect();
    smallest_eigenvector(&flat, 9, v)
}

/// Solve a dense `n × n` linear system `a x = b` via Gaussian elimination with
/// partial pivoting. `a` is row-major of length `n*n`. Returns `None` if the
/// matrix is (near) singular.
pub fn solve_square(a: &[f32], n: usize, b: &[f32]) -> Option<Vec<f32>> {
    let mut m: Vec<f32> = a.to_vec();
    let mut rhs: Vec<f32> = b.to_vec();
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
        if max < 1e-12 {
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
    let mut x = vec![0.0f32; n];
    for i in (0..n).rev() {
        let mut xi = rhs[i];
        for j in (i + 1)..n {
            xi -= m[i * n + j] * x[j];
        }
        x[i] = xi;
    }
    Some(x)
}

/// Solve an over-determined least-squares system `a x ≈ b` (m equations, n
/// unknowns, `m >= n`) using the normal equations `a^T a x = a^T b`.
///
/// `a` is row-major of length `m*n`. Returns `None` if the normal equations are
/// (near) singular.
pub fn least_squares(a: &[f32], m: usize, n: usize, b: &[f32]) -> Option<Vec<f32>> {
    // Build A^T A (n×n) and A^T b (n).
    let mut ata = vec![0.0f32; n * n];
    let mut atb = vec![0.0f32; n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..m {
                s += a[k * n + i] * a[k * n + j];
            }
            ata[i * n + j] = s;
        }
        let mut s = 0.0;
        for k in 0..m {
            s += a[k * n + i] * b[k];
        }
        atb[i] = s;
    }
    solve_square(&ata, n, &atb)
}

/// Compute `a^T a` for a `(rows × 9)` constraint matrix, returning a 9×9 matrix.
pub fn ata_9(rows: usize, a: &[[f32; 9]]) -> [[f32; 9]; 9] {
    let mut out = [[0.0f32; 9]; 9];
    for i in 0..9 {
        for j in 0..9 {
            let mut s = 0.0;
            for k in 0..rows {
                s += a[k][i] * a[k][j];
            }
            out[i][j] = s;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat3_inverse_identity() {
        let i = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let inv = mat3_inverse(&i).unwrap();
        for k in 0..9 {
            let expected = if k % 4 == 0 { 1.0 } else { 0.0 };
            assert!((inv[k] - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn svd_reconstruct() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let (u, s, v) = svd_3x3(&a);
        // Reconstruct A = U diag(s) V^T
        let mut recon = [0.0f32; 9];
        for i in 0..3 {
            for j in 0..3 {
                recon[i * 3 + j] = u[i * 3] * s[0] * v[j * 3]
                    + u[i * 3 + 1] * s[1] * v[j * 3 + 1]
                    + u[i * 3 + 2] * s[2] * v[j * 3 + 2];
            }
        }
        for k in 0..9 {
            assert!(
                (recon[k] - a[k]).abs() < 1e-3,
                "k={} recon={} a={}",
                k,
                recon[k],
                a[k]
            );
        }
        // Singular values sorted non-increasing.
        assert!(s[0] >= s[1] - 1e-5);
        assert!(s[1] >= s[2] - 1e-5);
    }

    #[test]
    fn svd_orthogonal() {
        let a = [2.0, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0];
        let (u, _s, v) = svd_3x3(&a);
        let ui = mat3_inverse(&u).unwrap();
        let ut = mat3_transpose(&u);
        for k in 0..9 {
            assert!((ui[k] - ut[k]).abs() < 1e-4, "u not orthonormal at {}", k);
        }
        let vi = mat3_inverse(&v).unwrap();
        let vt = mat3_transpose(&v);
        for k in 0..9 {
            assert!((vi[k] - vt[k]).abs() < 1e-4, "v not orthonormal at {}", k);
        }
    }

    #[test]
    fn smallest_eigenvector_known() {
        // Symmetric 6x6 with a known (near-)null direction b = (1,2,3,4,5,6).
        // Build M = V^T V from rows that are perpendicular to b.
        let b = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut vmat: Vec<f32> = Vec::new();
        let mut rng_state = 12345u64;
        let mut rng = || {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rng_state
        };
        for _ in 0..40 {
            let mut r = [0.0f32; 6];
            for x in &mut r {
                *x = (rng() % 1000) as f32 / 100.0 - 5.0;
            }
            let dot: f32 = r.iter().zip(b.iter()).map(|(a, bb)| a * bb).sum();
            let bn: f32 = b.iter().map(|x| x * x).sum();
            for i in 0..6 {
                r[i] -= dot / bn * b[i];
            }
            vmat.extend_from_slice(&r);
        }
        let mut m = vec![0.0f32; 36];
        for i in 0..6 {
            for j in 0..6 {
                let mut s = 0.0;
                for k in 0..40 {
                    s += vmat[k * 6 + i] * vmat[k * 6 + j];
                }
                m[i * 6 + j] = s;
            }
        }
        let mut x = vec![0.0f32; 6];
        assert!(smallest_eigenvector(&m, 6, &mut x));
        let xn: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        let bn: f32 = b.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mut corr = 0.0;
        for i in 0..6 {
            corr += (x[i] / xn) * (b[i] / bn);
        }
        assert!(corr.abs() > 0.99, "eigenvector correlation = {}", corr);
    }
}
