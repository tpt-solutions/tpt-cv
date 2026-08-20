// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: ORB keypoint detection on a synthetic high-contrast image.
//!
//! Run with: `cargo run -p tpt-cv-feature --example orb_keypoints`

use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;
use tpt_cv_feature::orb_detect_and_compute;

fn main() {
    // Draw a 40x40 black image with a few small filled white squares. Each
    // square's center pixel has a fully-dark radius-3 ring, which is exactly
    // what FAST-9 needs (>12 contiguous darker neighbours) to fire a corner.
    let mut src = ImageBuf::<u8, 1>::new(40, 40);
    for &(cx, cy) in &[(10u32, 10), (30, 12), (18, 30)] {
        for dy in 0..5u32 {
            for dx in 0..5u32 {
                src.as_image_mut().set_pixel(
                    (cx + dx) as usize,
                    (cy + dy) as usize,
                    Pixel::new([255]),
                );
            }
        }
    }

    let kpts = orb_detect_and_compute(&src.as_image(), 10u8, 50);
    println!("detected {} ORB keypoints", kpts.len());
    assert!(!kpts.is_empty(), "expected at least one keypoint");

    if let Some(k) = kpts.first() {
        println!(
            "first keypoint at ({}, {})  angle={:.2} rad  response={}",
            k.pt.x, k.pt.y, k.angle, k.response
        );
        // Every descriptor is a 256-bit BRIEF packed into four u64 words.
        assert_eq!(k.descriptor.len(), 4);
    }
}
