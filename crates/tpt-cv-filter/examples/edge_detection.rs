// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: Gaussian blur + Canny edge detection on a synthetic step image.
//!
//! Run with: `cargo run -p tpt-cv-filter --example edge_detection`

use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;
use tpt_cv_filter::edge::canny;

fn main() {
    // A 16x16 image with a sharp vertical step at x = 8.
    let mut src = ImageBuf::<u8, 1>::new(16, 16);
    for y in 0..16 {
        for x in 0..16 {
            let v = if x < 8 { 0 } else { 255 };
            src.as_image_mut().set_pixel(x, y, Pixel::new([v]));
        }
    }

    let mut dst = ImageBuf::<u8, 1>::new(16, 16);
    assert!(canny(
        &src.as_image(),
        50.0,
        150.0,
        1.0,
        &mut dst.as_image_mut()
    ));

    let edge_pixels: usize = dst
        .as_image()
        .as_contiguous_slice()
        .unwrap()
        .iter()
        .filter(|&&p| p == 255)
        .count();
    println!("detected {edge_pixels} edge pixels (expected a near-full vertical line)");
    assert!(edge_pixels >= 10, "expected a clear vertical edge");
}
