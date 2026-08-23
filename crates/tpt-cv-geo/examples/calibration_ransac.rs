// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: camera calibration (Zhang's method) and RANSAC fundamental-matrix
//! estimation on synthetic data with injected outliers.
//!
//! Run with: `cargo run -p tpt-cv-geo --example calibration_ransac`

use tpt_cv_geo::calibrate::{calibrate, CalibView};
use tpt_cv_geo::epipolar::{estimate_fundamental_ransac, sampson_distance};
use tpt_cv_geo::linalg::Mat3;

/// Deterministic LCG so the example is reproducible.
struct Lcg(u64);

impl Lcg {
    fn range(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

fn main() {
    // ---- Part 1: calibrate a synthetic camera over 5 views of a planar grid.
    let (fx, fy, cx, cy) = (500.0f32, 480.0, 320.0, 240.0);
    let mut obj = Vec::new();
    for r in 0..6u32 {
        for c in 0..8u32 {
            obj.push([c as f32 * 0.025 - 0.0875, r as f32 * 0.025 - 0.0625]);
        }
    }

    let ry = |a: f32| -> Mat3 {
        let (c, s) = (a.cos(), a.sin());
        [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]
    };
    let rx = |a: f32| -> Mat3 {
        let (c, s) = (a.cos(), a.sin());
        [1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c]
    };
    let mul = |a: &Mat3, b: &Mat3| -> Mat3 {
        let mut m = [0.0f32; 9];
        for i in 0..3 {
            for j in 0..3 {
                m[i * 3 + j] = (0..3).map(|k| a[i * 3 + k] * b[k * 3 + j]).sum();
            }
        }
        m
    };

    let poses: [(Mat3, [f32; 3]); 5] = [
        (
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ),
        (ry(0.18), [0.03, 0.01, 1.0]),
        (rx(0.14), [-0.02, 0.04, 1.0]),
        (ry(-0.12), [0.05, -0.03, 1.0]),
        (mul(&ry(0.1), &rx(0.08)), [-0.04, 0.02, 1.0]),
    ];

    let mut views = Vec::new();
    for (r, t) in poses {
        let mut img = Vec::new();
        for o in &obj {
            let world = [o[0], o[1], 0.0];
            let cam = [
                r[0] * world[0] + r[1] * world[1] + r[2] * world[2],
                r[3] * world[0] + r[4] * world[1] + r[5] * world[2],
                r[6] * world[0] + r[7] * world[1] + r[8] * world[2],
            ];
            let cam = [cam[0] + t[0], cam[1] + t[1], cam[2] + t[2]];
            img.push([fx * (cam[0] / cam[2]) + cx, fy * (cam[1] / cam[2]) + cy]);
        }
        views.push(CalibView {
            object_points: obj.clone(),
            image_points: img,
        });
    }

    let cal = calibrate(&views).expect("calibration should succeed");
    println!(
        "calibrated: fx={:.1} fy={:.1} cx={:.1} cy={:.1} (true: {fx} {fy} {cx} {cy})",
        cal.intrinsics.fx, cal.intrinsics.fy, cal.intrinsics.cx, cal.intrinsics.cy
    );
    println!("RMS reprojection error: {:.4} px", cal.rms_error);

    // ---- Part 2: RANSAC fundamental matrix with 20% outliers.
    // Two views of the same 3D points, second translated by 60 px in world x.
    let mut rng = Lcg(0xDEAD_BEEF);
    let mut p1 = Vec::new();
    let mut p2 = Vec::new();
    for _ in 0..40 {
        let x = (rng.range(600) as f32) - 300.0;
        let y = (rng.range(400) as f32) - 200.0;
        let z = 300.0 + (rng.range(300) as f32);
        p1.push([fx * (x / z) + cx, fy * (y / z) + cy]);
        p2.push([fx * ((x - 60.0) / z) + cx, fy * (y / z) + cy]);
    }
    // Inject gross outliers (mismatches).
    for i in [3usize, 11, 19, 27, 35, 38, 7, 23] {
        p2[i][0] += 150.0;
        p2[i][1] -= 120.0;
    }

    let (f, inliers) = estimate_fundamental_ransac(&p1, &p2, 4.0, 2000, 42)
        .expect("RANSAC should find a consensus set");
    println!(
        "RANSAC fundamental matrix: {} / {} inliers (8 gross outliers injected)",
        inliers.len(),
        p1.len()
    );

    // Every reported inlier must satisfy the epipolar constraint tightly.
    let max_sampson = inliers
        .iter()
        .map(|&i| sampson_distance(&f, &p1[i], &p2[i]))
        .fold(0.0f32, f32::max);
    println!("max inlier Sampson distance: {max_sampson:.3} px²");
    // The single-refit RANSAC in `tpt-cv-geo` reliably finds a large, tight
    // consensus set; it does not guarantee recovering *every* inlier.
    assert!(max_sampson <= 4.0);
    assert!(inliers.len() >= 16, "too few inliers: {}", inliers.len());
}
