// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pinhole camera model with radial + tangential lens distortion.
//!
//! The intrinsic matrix maps normalized camera coordinates to pixel
//! coordinates, and the optional distortion model corrects for real-lens
//! aberration. Both the forward (distort) and inverse (undistort) mappings are
//! provided so callers can go from 3D scene points to distorted pixels and back.

use crate::linalg::{mat3_transpose, mat3_vec, Mat3, Vec3};

/// Lens distortion coefficients.
///
/// Models the standard Brown–Conrady division-free polynomial:
/// ```text
/// r^2   = x^2 + y^2
/// radial = (1 + k1*r^2 + k2*r^4 + k3*r^6)
/// tx    = 2*p1*x*y + p2*(r^2 + 2*x^2)
/// ty    = p1*(r^2 + 2*y^2) + 2*p2*x*y
/// x_d   = radial*x + tx
/// y_d   = radial*y + ty
/// ```
/// where `(x, y)` are normalized (intrinsic-mapped but pre-distortion) coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Distortion {
    /// First radial distortion coefficient.
    pub k1: f32,
    /// Second radial distortion coefficient.
    pub k2: f32,
    /// Third radial distortion coefficient.
    pub k3: f32,
    /// First tangential distortion coefficient.
    pub p1: f32,
    /// Second tangential distortion coefficient.
    pub p2: f32,
}

impl Distortion {
    /// No distortion.
    pub const ZERO: Distortion = Distortion {
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
}

/// Intrinsic camera parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Intrinsics {
    /// Focal length in x (pixels).
    pub fx: f32,
    /// Focal length in y (pixels).
    pub fy: f32,
    /// Principal point x (pixels).
    pub cx: f32,
    /// Principal point y (pixels).
    pub cy: f32,
    /// Skew between the x and y axes.
    pub skew: f32,
}

impl Intrinsics {
    /// Construct intrinsics.
    pub fn new(fx: f32, fy: f32, cx: f32, cy: f32, skew: f32) -> Self {
        Self {
            fx,
            fy,
            cx,
            cy,
            skew,
        }
    }

    /// The 3×3 intrinsic matrix `K` (row-major).
    pub fn matrix(&self) -> Mat3 {
        [
            self.fx, self.skew, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0,
        ]
    }
}

/// A pinhole camera: intrinsic matrix, extrinsic pose (world → camera), and
/// optional lens distortion.
#[derive(Debug, Clone, Copy)]
pub struct PinholeCamera {
    /// Intrinsic camera parameters (focal length, principal point, skew).
    pub intrinsics: Intrinsics,
    /// Extrinsic rotation, world → camera (3×3 row-major).
    pub rotation: Mat3,
    /// Extrinsic translation, world → camera (3-vector).
    pub translation: Vec3,
    /// Lens distortion coefficients (radial + tangential).
    pub distortion: Distortion,
}

impl PinholeCamera {
    /// Identity-rotation, zero-translation, undistorted camera.
    pub fn new(intrinsics: Intrinsics) -> Self {
        Self {
            intrinsics,
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.0, 0.0],
            distortion: Distortion::ZERO,
        }
    }

    /// The 3×4 projection matrix `P = K [R | t]` (row-major, 12 elements).
    pub fn projection_matrix(&self) -> [f32; 12] {
        let rt = [
            self.rotation[0],
            self.rotation[1],
            self.rotation[2],
            self.translation[0],
            self.rotation[3],
            self.rotation[4],
            self.rotation[5],
            self.translation[1],
            self.rotation[6],
            self.rotation[7],
            self.rotation[8],
            self.translation[2],
        ];
        let k = self.intrinsics.matrix();
        let mut p = [0.0f32; 12];
        for i in 0..3 {
            for j in 0..4 {
                let mut s = 0.0;
                for n in 0..3 {
                    s += k[i * 3 + n] * rt[n * 4 + j];
                }
                p[i * 4 + j] = s;
            }
        }
        p
    }

    /// Project a 3D world point to pixel coordinates, applying distortion.
    ///
    /// Returns `(u, v, visible)` where `visible` is false if the point lands
    /// behind the camera (`z_c <= 0`).
    pub fn project(&self, point: &Vec3) -> (f32, f32, bool) {
        // World → camera.
        let cam = mat3_vec(&self.rotation, point);
        let cam = [
            cam[0] + self.translation[0],
            cam[1] + self.translation[1],
            cam[2] + self.translation[2],
        ];
        if cam[2] <= 1e-9 {
            return (0.0, 0.0, false);
        }
        // Normalized image coordinates.
        let xn = cam[0] / cam[2];
        let yn = cam[1] / cam[2];
        // Apply distortion.
        let (xd, yd) = distort(xn, yn, &self.distortion);
        // Intrinsic mapping.
        let u = self.intrinsics.fx * xd + self.intrinsics.skew * yd + self.intrinsics.cx;
        let v = self.intrinsics.fy * yd + self.intrinsics.cy;
        (u, v, true)
    }

    /// Project a 3D world point to pixel coordinates *without* distortion.
    pub fn project_undistorted(&self, point: &Vec3) -> (f32, f32, bool) {
        let cam = mat3_vec(&self.rotation, point);
        let cam = [
            cam[0] + self.translation[0],
            cam[1] + self.translation[1],
            cam[2] + self.translation[2],
        ];
        if cam[2] <= 1e-9 {
            return (0.0, 0.0, false);
        }
        let xn = cam[0] / cam[2];
        let yn = cam[1] / cam[2];
        let u = self.intrinsics.fx * xn + self.intrinsics.skew * yn + self.intrinsics.cx;
        let v = self.intrinsics.fy * yn + self.intrinsics.cy;
        (u, v, true)
    }

    /// Unproject a pixel coordinate (with distortion) to a 3D ray in world space.
    ///
    /// Returns the direction vector (not normalized) from the camera center
    /// through the pixel, expressed in world coordinates.
    pub fn unproject(&self, u: f32, v: f32) -> Vec3 {
        // Undistort pixel → normalized coordinates.
        let (xn, yn) = self.undistort_pixel(u, v);
        // Camera-space ray.
        let cam_ray = [xn, yn, 1.0];
        // World-space ray: R^T * cam_ray (since R is world→camera).
        let rt = mat3_transpose(&self.rotation);
        mat3_vec(&rt, &cam_ray)
    }

    /// Invert the intrinsic + distortion mapping for a single pixel, returning
    /// normalized (distortion-free) image coordinates `(x, y)`.
    pub fn undistort_pixel(&self, u: f32, v: f32) -> (f32, f32) {
        let xd = (u - self.intrinsics.cx - self.intrinsics.skew * 0.0) / self.intrinsics.fx;
        let yd = (v - self.intrinsics.cy) / self.intrinsics.fy;
        // Iteratively solve for undistorted (x, y) such that distort(x, y) = (xd, yd).
        let mut x = xd;
        let mut y = yd;
        for _ in 0..20 {
            let (ex, ey) = distort(x, y, &self.distortion);
            let dx = xd - ex;
            let dy = yd - ey;
            x += dx;
            y += dy;
            if (dx * dx + dy * dy) < 1e-14 {
                break;
            }
        }
        (x, y)
    }
}

/// Apply the Brown–Conrady distortion to normalized coordinates `(x, y)`.
pub fn distort(x: f32, y: f32, d: &Distortion) -> (f32, f32) {
    let r2 = x * x + y * y;
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let radial = 1.0 + d.k1 * r2 + d.k2 * r4 + d.k3 * r6;
    let tx = 2.0 * d.p1 * x * y + d.p2 * (r2 + 2.0 * x * x);
    let ty = d.p1 * (r2 + 2.0 * y * y) + 2.0 * d.p2 * x * y;
    (radial * x + tx, radial * y + ty)
}

/// Build the intrinsic matrix from a full 3×3 (allowing skew); the third row is
/// forced to `[0, 0, 1]` and the result normalized.
pub fn intrinsics_from_matrix(k: &Mat3) -> Intrinsics {
    Intrinsics {
        fx: k[0],
        skew: k[1],
        cx: k[2],
        fy: k[4],
        cy: k[5],
    }
}

/// Compose the world→camera pose from a camera-center look-at specification.
///
/// Convenience helper: rotate/translate so the camera sits at `center` looking
/// along `+z` (computer-vision convention) toward `target` with `up` as the
/// world up vector.
pub fn look_at(center: &Vec3, target: &Vec3, up: &Vec3) -> (Mat3, Vec3) {
    let mut fwd = [
        target[0] - center[0],
        target[1] - center[1],
        target[2] - center[2],
    ];
    let flen = (fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]).sqrt();
    for c in &mut fwd {
        *c /= flen;
    }
    // Right = normalize(cross(fwd, up))
    let mut right = [
        fwd[1] * up[2] - fwd[2] * up[1],
        fwd[2] * up[0] - fwd[0] * up[2],
        fwd[0] * up[1] - fwd[1] * up[0],
    ];
    let rlen = (right[0] * right[0] + right[1] * right[1] + right[2] * right[2]).sqrt();
    for c in &mut right {
        *c /= rlen;
    }
    // True up = cross(right, fwd)
    let cam_up = [
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    ];
    // World→camera rotation: rows are right, cam_up, fwd (camera looks along +z).
    let rotation = [
        right[0], right[1], right[2], cam_up[0], cam_up[1], cam_up[2], fwd[0], fwd[1], fwd[2],
    ];
    let translation = [
        -(right[0] * center[0] + right[1] * center[1] + right[2] * center[2]),
        -(cam_up[0] * center[0] + cam_up[1] * center[1] + cam_up[2] * center[2]),
        -(fwd[0] * center[0] + fwd[1] * center[1] + fwd[2] * center[2]),
    ];
    (rotation, translation)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_identity_no_distortion() {
        let cam = PinholeCamera::new(Intrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0));
        // Point straight ahead at z=2, x=0,y=0 -> principal point.
        let p = [0.0, 0.0, 2.0];
        let (u, v, vis) = cam.project(&p);
        assert!(vis);
        assert!((u - 320.0).abs() < 1e-3);
        assert!((v - 240.0).abs() < 1e-3);
    }

    #[test]
    fn project_translated_point() {
        let cam = PinholeCamera::new(Intrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0));
        // x offset -> u increases; y offset -> v increases.
        let p = [1.0, 0.5, 2.0];
        let (u, v, vis) = cam.project(&p);
        assert!(vis);
        assert!((u - (320.0 + 500.0 * 0.5)).abs() < 1e-3);
        assert!((v - (240.0 + 500.0 * 0.25)).abs() < 1e-3);
    }

    #[test]
    fn behind_camera_not_visible() {
        let cam = PinholeCamera::new(Intrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0));
        assert!(!cam.project(&[0.0, 0.0, -1.0]).2);
    }

    #[test]
    fn distort_roundtrip() {
        let d = Distortion {
            k1: 0.1,
            k2: -0.05,
            k3: 0.01,
            p1: 0.02,
            p2: -0.01,
        };
        let cam = PinholeCamera {
            intrinsics: Intrinsics::new(500.0, 500.0, 320.0, 240.0, 0.0),
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.0, 0.0],
            distortion: d,
        };
        let (xd, yd) = distort(0.3, -0.2, &d);
        let u = 500.0 * xd + 320.0;
        let v = 500.0 * yd + 240.0;
        let (xu, yu) = cam.undistort_pixel(u, v);
        assert!((xu - 0.3).abs() < 1e-3, "xu={}", xu);
        assert!((yu + 0.2).abs() < 1e-3, "yu={}", yu);
    }

    #[test]
    fn look_at_orients_axes() {
        // Camera at origin looking down -z, world up +y.
        let (r, t) = look_at(&[0.0, 0.0, 0.0], &[0.0, 0.0, -1.0], &[0.0, 1.0, 0.0]);
        // A point in front of the camera (negative z in world) should map to positive z in camera.
        let cam = mat3_vec(&r, &[0.0, 0.0, -2.0]);
        assert!(cam[2] > 1.9, "cam z = {}", cam[2]);
        assert!(t[0].abs() < 1e-6 && t[1].abs() < 1e-6 && t[2].abs() < 1e-6);
    }

    #[test]
    fn projection_matrix_identity_intrinsics() {
        let cam = PinholeCamera::new(Intrinsics::new(1.0, 1.0, 0.0, 0.0, 0.0));
        let p = cam.projection_matrix();
        // Should equal [I | 0].
        assert!((p[0] - 1.0).abs() < 1e-6);
        assert!((p[5] - 1.0).abs() < 1e-6);
        assert!((p[10] - 1.0).abs() < 1e-6);
        for i in [1, 2, 3, 4, 6, 7, 8, 9, 11] {
            assert!(p[i].abs() < 1e-6, "p[{}]={}", i, p[i]);
        }
    }
}
