// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: rectify a detected document quadrilateral into a flat rectangle.
//!
//! Run with: `cargo run -p tpt-cv-geo --example document_warp`

use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;
use tpt_cv_geo::warp::{homography_quad_to_rect, warp_perspective};

fn main() {
    // Source: a 20x20 image with a 10x10 white block at (5,5)..(15,15).
    let mut src = ImageBuf::<u8, 1>::new(20, 20);
    for y in 5..15 {
        for x in 5..15 {
            src.as_image_mut().set_pixel(x, y, Pixel::new([255]));
        }
    }

    // The document appears as this quadrilateral; compute the homography that
    // flattens it into a 10x10 axis-aligned rectangle.
    let quad = [[5.0f32, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0]];
    let h = homography_quad_to_rect(&quad, 10.0, 10.0).unwrap();

    let mut dst = ImageBuf::<u8, 1>::new(10, 10);
    assert!(warp_perspective(
        &src.as_image(),
        &h,
        &mut dst.as_image_mut()
    ));

    let lit: usize = dst
        .as_image()
        .as_contiguous_slice()
        .unwrap()
        .iter()
        .filter(|&&p| p == 255)
        .count();
    println!("rectified document: {lit} of 100 pixels lit");
    assert_eq!(lit, 100, "the rectified block should fill the rectangle");
}
