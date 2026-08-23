// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: round-trip through HSV, YCbCr, and CIE L*a*b* color spaces.
//!
//! Run with: `cargo run -p tpt-cv-core --example color_spaces`

use tpt_cv_core::color;
use tpt_cv_core::image::ImageBuf;
use tpt_cv_core::pixel::Pixel;

fn snapshot(img: &ImageBuf<u8, 3>) -> ImageBuf<u8, 3> {
    let data = img.as_image().as_contiguous_slice().unwrap().to_vec();
    ImageBuf::from_vec(data, img.width(), img.height()).unwrap()
}

fn main() {
    // A single mid-tone orange pixel, as an RGB image.
    let mut rgb = ImageBuf::<u8, 3>::new(1, 1);
    rgb.as_image_mut()
        .set_pixel(0, 0, Pixel::new([220, 120, 40]));

    // In-place RGB -> HSV -> RGB round trip.
    let mut hsv = snapshot(&rgb);
    color::rgb_to_hsv(&mut hsv.as_image_mut());
    println!(
        "HSV:    {:?}",
        hsv.as_image().as_contiguous_slice().unwrap()
    );
    let mut back = snapshot(&hsv);
    color::hsv_to_rgb(&mut back.as_image_mut());
    println!(
        "HSV->RGB round trip: {:?} (original {:?})",
        back.as_image().as_contiguous_slice().unwrap(),
        rgb.as_image().as_contiguous_slice().unwrap()
    );

    // In-place RGB -> YCbCr -> RGB round trip.
    let mut ycbcr = snapshot(&rgb);
    color::rgb_to_ycbcr(&mut ycbcr.as_image_mut());
    println!(
        "YCbCr:  {:?}",
        ycbcr.as_image().as_contiguous_slice().unwrap()
    );
    let mut back = snapshot(&ycbcr);
    color::ycbcr_to_rgb(&mut back.as_image_mut());
    println!(
        "YCbCr->RGB round trip: {:?}",
        back.as_image().as_contiguous_slice().unwrap()
    );

    // Scalar CIE L*a*b* (D65) helpers work on unit-range floats directly,
    // independent of any `Image` buffer — handy for palette/color-distance
    // work that doesn't need a full image pass.
    let (l, a, b) = color::lab_unit(220.0 / 255.0, 120.0 / 255.0, 40.0 / 255.0);
    println!("Lab:    L*={l:.3} a*={a:.3} b*={b:.3}");
    let (r, g, b2) = color::rgb_from_lab_unit(l, a, b);
    println!("Lab->RGB round trip (unit): ({r:.3}, {g:.3}, {b2:.3})");
}
