// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: ORB detection + matching between two views of a synthetic scene.
//!
//! Builds a synthetic image, then a second view translated by (6, 4) pixels,
//! detects ORB keypoints in both, and matches descriptors with the ratio test.
//! Run with: `cargo run -p tpt-cv-feature --example orb_matching`

use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;
use tpt_cv_feature::{orb_detect_and_compute, orb_match};

/// Draw the synthetic scene: three 18×18 textured patches on a black
/// background. Each patch has its own deterministic pseudo-random texture so
/// their BRIEF descriptors are mutually distinguishable.
fn draw_scene(offset: (i32, i32)) -> ImageBuf<u8, 1> {
    let mut img = ImageBuf::<u8, 1>::new(96, 96);
    for &(cx, cy, seed) in &[(10i32, 10, 0x1111u64), (52, 14, 0x2222), (28, 56, 0x3333)] {
        let mut rng = seed;
        for dy in 0..18i32 {
            for dx in 0..18i32 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let v = if (rng >> 33) & 1 == 0 { 230 } else { 70 };
                let x = cx + dx + offset.0;
                let y = cy + dy + offset.1;
                if x >= 0 && y >= 0 && (x as usize) < 96 && (y as usize) < 96 {
                    img.as_image_mut()
                        .set_pixel(x as usize, y as usize, Pixel::new([v]));
                }
            }
        }
    }
    img
}

fn main() {
    let view1 = draw_scene((0, 0));
    let view2 = draw_scene((6, 4));

    let kpts1 = orb_detect_and_compute(&view1.as_image(), 10u8, 50);
    let kpts2 = orb_detect_and_compute(&view2.as_image(), 10u8, 50);
    println!(
        "keypoints: view1 = {}, view2 = {}",
        kpts1.len(),
        kpts2.len()
    );

    let matches = orb_match(&kpts1, &kpts2, 0.8);
    println!("{} matches passed the 0.8 ratio test", matches.len());

    for (i, j) in matches.iter().take(5) {
        println!(
            "  view1 ({}, {}) <-> view2 ({}, {})",
            kpts1[*i].pt.x, kpts1[*i].pt.y, kpts2[*j].pt.x, kpts2[*j].pt.y
        );
    }
}
