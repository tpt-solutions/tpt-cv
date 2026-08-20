// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: color conversion and pixel-wise blending.
//!
//! Run with: `cargo run -p tpt-cv-core --example color_and_ops`

use tpt_cv_core::color;
use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::ops;
use tpt_cv_core::pixel::Pixel;

fn main() {
    // Build a small 2x1 RGB image (pure red, pure green).
    let mut rgb = ImageBuf::<u8, 3>::new(2, 1);
    rgb.as_image_mut().set_pixel(0, 0, Pixel::new([255, 0, 0]));
    rgb.as_image_mut().set_pixel(1, 0, Pixel::new([0, 255, 0]));

    // RGB -> grayscale (writes into a caller-provided destination).
    let mut gray = ImageBuf::<u8, 1>::new(2, 1);
    assert!(color::rgb_to_gray(
        &rgb.as_image(),
        &mut gray.as_image_mut()
    ));
    println!(
        "grayscale: {:?}",
        gray.as_image().as_contiguous_slice().unwrap()
    );
    // Pure red (0.299*255 ≈ 76); pure green (0.587*255 ≈ 150).

    // Blend the gray image with itself at 0.5 (should be unchanged).
    let mut blended = ImageBuf::<u8, 1>::new(2, 1);
    ops::blend(
        &gray.as_image(),
        &gray.as_image(),
        0.5,
        &mut blended.as_image_mut(),
    );
    println!(
        "blended:   {:?}",
        blended.as_image().as_contiguous_slice().unwrap()
    );

    // Saturating add of two near-overflow images.
    let a = ImageBuf::<u8, 1>::with_value(2, 1, 250);
    let b = ImageBuf::<u8, 1>::with_value(2, 1, 10);
    let mut sat = ImageBuf::<u8, 1>::new(2, 1);
    ops::add_sat(&a.as_image(), &b.as_image(), &mut sat.as_image_mut());
    println!(
        "add_sat:   {:?}",
        sat.as_image().as_contiguous_slice().unwrap()
    );
    // 250 + 10 saturates to 255, never wraps.
}
