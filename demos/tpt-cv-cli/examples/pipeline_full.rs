// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: full multi-crate document-scan pipeline
//! (`tpt-cv-core` → `tpt-cv-filter` → `tpt-cv-geo`).
//!
//! Renders a synthetic "document" (a bright quadrilateral on a dark desk),
//! then runs the classic scan chain: grayscale → Gaussian blur → Canny →
//! contour extraction → largest quadrilateral → perspective warp to a flat,
//! rectangular page.
//!
//! This example lives in the CLI demo crate because it chains three published
//! crates together; the published crates themselves never depend upward on
//! each other (see AGENTS.md's modularity rule).
//!
//! Run with: `cargo run -p tpt-cv-cli --example pipeline_full`

use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;
use tpt_cv_filter::contour::{find_contours, is_quadrilateral, largest_contour, order_quad_points};
use tpt_cv_filter::conv::{gaussian_blur, Border};
use tpt_cv_filter::edge::canny;
use tpt_cv_geo::homography::{apply_homography, estimate_homography};
use tpt_cv_geo::warp::warp_perspective;

const W: usize = 320;
const H: usize = 240;

/// Draw a synthetic scene: dark desk, bright tilted "document" quad with a
/// few dark text-like bars inside it.
fn draw_scene() -> ImageBuf<u8, 3> {
    let quad: [(i32, i32); 4] = [(48, 30), (268, 52), (240, 210), (30, 180)];
    let mut img = ImageBuf::<u8, 3>::new(W, H);
    for y in 0..H {
        for x in 0..W {
            img.as_image_mut().set_pixel(x, y, Pixel::new([40, 42, 46]));
        }
    }
    // Fill the quad (point-in-quad via four consistent half-plane tests for
    // this convex polygon), with a border so Canny has edges to lock onto.
    for y in 0..H {
        for x in 0..W {
            let p = (x as i32, y as i32);
            let inside = (0..4).all(|i| {
                let (x0, y0) = quad[i];
                let (x1, y1) = quad[(i + 1) % 4];
                (x1 - x0) * (p.1 - y0) - (y1 - y0) * (p.0 - x0) >= 0
            });
            if inside {
                img.as_image_mut()
                    .set_pixel(x, y, Pixel::new([225, 222, 214]));
            }
        }
    }
    // Text bars inside the page.
    for k in 0..5u32 {
        let y0 = 60 + k * 24;
        for y in y0..y0 + 6 {
            for x in 70..230usize {
                if x < W && (y as usize) < H {
                    img.as_image_mut()
                        .set_pixel(x, y as usize, Pixel::new([60, 60, 64]));
                }
            }
        }
    }
    img
}

/// Extract the four corners of a convex contour using extreme diagonal sums.
fn quad_corners(points: &[tpt_cv_filter::contour::Point]) -> [[f32; 2]; 4] {
    let mut tl = points[0];
    let mut tr = points[0];
    let mut br = points[0];
    let mut bl = points[0];
    for p in points {
        if p.x + p.y < tl.x + tl.y {
            tl = *p;
        }
        if p.x - p.y > tr.x - tr.y {
            tr = *p;
        }
        if p.x + p.y > br.x + br.y {
            br = *p;
        }
        if p.x - p.y < bl.x - bl.y {
            bl = *p;
        }
    }
    [
        [tl.x as f32, tl.y as f32],
        [tr.x as f32, tr.y as f32],
        [br.x as f32, br.y as f32],
        [bl.x as f32, bl.y as f32],
    ]
}

fn main() {
    // ---- Stage 0 (tpt-cv-core): synthetic RGB source image.
    let rgb = draw_scene();

    // ---- Stage 1 (tpt-cv-core): color conversion RGB → grayscale.
    let mut gray = ImageBuf::<u8, 1>::new(W, H);
    assert!(tpt_cv_core::color::rgb_to_gray(
        &rgb.as_image(),
        &mut gray.as_image_mut()
    ));

    // ---- Stage 2 (tpt-cv-filter): Gaussian blur to suppress sensor noise.
    let kernel = tpt_cv_filter::conv::gaussian_kernel(1.2, 3);
    let mut blurred = ImageBuf::<u8, 1>::new(W, H);
    assert!(gaussian_blur(
        &gray.as_image(),
        1.2,
        kernel.len() / 2,
        &mut blurred.as_image_mut(),
        Border::Replicate,
    ));

    // ---- Stage 3 (tpt-cv-filter): Canny edge map.
    let mut edges = ImageBuf::<u8, 1>::new(W, H);
    assert!(canny(
        &blurred.as_image(),
        40.0,
        120.0,
        1.2,
        &mut edges.as_image_mut()
    ));

    // ---- Stage 4 (tpt-cv-filter): contours → largest quadrilateral.
    let contours = find_contours(&edges.as_image());
    let doc = largest_contour(&contours).expect("expected at least one contour");
    println!(
        "{} contours; largest has {} points; is quad = {}",
        contours.len(),
        doc.points.len(),
        is_quadrilateral(&doc, 0.05)
    );

    let src_pts = quad_corners(&doc.points);
    let ordered = order_quad_points(&[
        tpt_cv_filter::contour::Point {
            x: src_pts[0][0] as i32,
            y: src_pts[0][1] as i32,
        },
        tpt_cv_filter::contour::Point {
            x: src_pts[1][0] as i32,
            y: src_pts[1][1] as i32,
        },
        tpt_cv_filter::contour::Point {
            x: src_pts[2][0] as i32,
            y: src_pts[2][1] as i32,
        },
        tpt_cv_filter::contour::Point {
            x: src_pts[3][0] as i32,
            y: src_pts[3][1] as i32,
        },
    ]);
    let src_pts: [[f32; 2]; 4] = ordered.map(|p| [p.x as f32, p.y as f32]);

    // ---- Stage 5 (tpt-cv-geo): homography to a flat A4-ish rectangle.
    const OUT_W: usize = 248;
    const OUT_H: usize = 186;
    let dst_pts: [[f32; 2]; 4] = [
        [0.0, 0.0],
        [(OUT_W - 1) as f32, 0.0],
        [(OUT_W - 1) as f32, (OUT_H - 1) as f32],
        [0.0, (OUT_H - 1) as f32],
    ];
    let h = estimate_homography(&src_pts, &dst_pts).expect("homography estimation failed");
    println!("detected corners TL {:?} BR {:?}", src_pts[0], src_pts[2]);
    let c = apply_homography(&h, src_pts[2][0], src_pts[2][1]);
    println!(
        "sanity: BR corner maps to ({:.1}, {:.1}), expected ({}, {})",
        c.0,
        c.1,
        OUT_W - 1,
        OUT_H - 1
    );

    // ---- Stage 6 (tpt-cv-geo): perspective warp of the original gray image.
    // `warp_perspective` samples `h_inv`-style: each output pixel is mapped
    // back into the source image, so pass the inverse of the forward mapping.
    let h_inv = tpt_cv_geo::linalg::mat3_inverse(&h).expect("homography is invertible");
    let mut flat = ImageBuf::<u8, 1>::new(OUT_W, OUT_H);
    assert!(warp_perspective(
        &gray.as_image(),
        &h_inv,
        &mut flat.as_image_mut()
    ));

    // The flattened page should be predominantly bright (paper pixels).
    let mut total = 0u64;
    for y in 0..OUT_H {
        for x in 0..OUT_W {
            total += u64::from(flat.as_image().pixel(x, y).scalar());
        }
    }
    let mean = (total / (OUT_W * OUT_H) as u64) as u8;
    println!("flattened-page mean luma: {mean} (desk background was ~41)");
    assert!(mean > 150, "page did not flatten to a bright rectangle");
}
