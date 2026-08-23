// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: a document-cleanup pipeline — median denoise, bilateral
//! edge-preserving smoothing, then adaptive thresholding to binarize a
//! scene with uneven lighting.
//!
//! Run with: `cargo run -p tpt-cv-filter --example denoise_and_threshold`

use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;
use tpt_cv_filter::adaptive::{adaptive_threshold, Method, Polarity};
use tpt_cv_filter::bilateral::bilateral_filter;
use tpt_cv_filter::median::median_filter;

fn main() {
    // A gradient-lit "page" (left dim, right bright) with a dark glyph and
    // salt-and-pepper sensor noise sprinkled in.
    let w = 24;
    let h = 8;
    let mut src = ImageBuf::<u8, 1>::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let bg = 90 + x * 4;
            let v = if (10..=13).contains(&x) {
                bg.saturating_sub(60)
            } else {
                bg
            };
            src.as_image_mut().set_pixel(x, y, Pixel::new([v as u8]));
        }
    }
    src.as_image_mut().set_pixel(3, 2, Pixel::new([255])); // salt
    src.as_image_mut().set_pixel(18, 5, Pixel::new([0])); // pepper

    // 1. Median filter kills the impulse noise without blurring the glyph edge.
    let mut denoised = ImageBuf::<u8, 1>::new(w, h);
    assert!(median_filter(
        &src.as_image(),
        1,
        &mut denoised.as_image_mut()
    ));

    // 2. Bilateral filter smooths sensor grain while preserving that edge.
    let mut smoothed = ImageBuf::<u8, 1>::new(w, h);
    assert!(bilateral_filter(
        &denoised.as_image(),
        2,
        3.0,
        30.0,
        &mut smoothed.as_image_mut()
    ));

    // 3. Adaptive threshold segments the glyph despite the lighting gradient
    //    (a single global threshold could not separate both ends of the page).
    let mut binary = ImageBuf::<u8, 1>::new(w, h);
    assert!(adaptive_threshold(
        &smoothed.as_image(),
        4,
        10.0,
        Method::Mean,
        Polarity::BinaryInv,
        &mut binary.as_image_mut()
    ));

    for y in 0..h {
        let row: String = (0..w)
            .map(|x| {
                if binary.as_image().pixel(x, y).scalar() == 255 {
                    '#'
                } else {
                    '.'
                }
            })
            .collect();
        println!("{row}");
    }
}
