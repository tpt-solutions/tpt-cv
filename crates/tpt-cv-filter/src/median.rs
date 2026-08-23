// SPDX-License-Identifier: MIT OR Apache-2.0

//! Median (order-statistic) filter — impulse-noise removal that preserves
//! edges. Fully allocation-free: the window histogram is an inline insertion
//! sort over a fixed stack buffer, capped at [`MAX_RADIUS`] (a 9×9 window).

use tpt_cv_core::image::{Image, ImageMut};
use tpt_cv_core::pixel::Sample;

/// Maximum supported window radius (window side `2 * MAX_RADIUS + 1 == 9`).
pub const MAX_RADIUS: usize = 4;

const MAX_WINDOW: usize = (2 * MAX_RADIUS + 1) * (2 * MAX_RADIUS + 1);

/// Median-filter `src` into `dst` with a square window of radius `radius`.
///
/// Border handling: the window is clipped at image boundaries (only in-bounds
/// samples contribute), matching the common "replicate-free" convention used
/// by the rest of this crate.
///
/// Returns `false` on size mismatch or `radius == 0` / `radius > [`MAX_RADIUS`]`.
pub fn median_filter<T: Sample>(
    src: &Image<'_, T, 1>,
    radius: usize,
    dst: &mut ImageMut<'_, T, 1>,
) -> bool {
    if src.width() != dst.width()
        || src.height() != dst.height()
        || radius == 0
        || radius > MAX_RADIUS
    {
        return false;
    }
    let w = src.width();
    let h = src.height();
    let mut window = [T::ZERO; MAX_WINDOW];

    for y in 0..h {
        for (x, cell) in dst.row_mut(y).iter_mut().enumerate() {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius + 1).min(h);
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            let mut n = 0usize;
            for ny in y0..y1 {
                for nx in x0..x1 {
                    window[n] = src.pixel(nx, ny).scalar();
                    n += 1;
                }
            }
            insertion_sort(&mut window[..n]);
            *cell = window[n / 2];
        }
    }
    true
}

/// Ascending in-place insertion sort — optimal for the tiny (<=81) windows
/// used here and allocation-free.
fn insertion_sort<T: PartialOrd>(v: &mut [T]) {
    for i in 1..v.len() {
        let mut j = i;
        while j > 0 && v[j - 1].partial_cmp(&v[j]) == Some(core::cmp::Ordering::Greater) {
            v.swap(j - 1, j);
            j -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;
    use tpt_cv_core::pixel::Pixel;

    #[test]
    fn removes_salt_pepper_noise() {
        // Flat 100 field with isolated 0 and 255 impulses.
        let w = 7;
        let h = 5;
        let mut src = ImageBuf::<u8, 1>::new(w, h);
        for y in 0..h {
            for x in 0..w {
                src.as_image_mut().set_pixel(x, y, Pixel::new([100]));
            }
        }
        src.as_image_mut().set_pixel(2, 2, Pixel::new([255])); // salt
        src.as_image_mut().set_pixel(4, 1, Pixel::new([0])); // pepper
        let mut dst = ImageBuf::<u8, 1>::new(w, h);
        assert!(median_filter(&src.as_image(), 1, &mut dst.as_image_mut()));
        assert_eq!(dst.as_image().pixel(2, 2).scalar(), 100, "salt removed");
        assert_eq!(dst.as_image().pixel(4, 1).scalar(), 100, "pepper removed");
        // Interior far from impulses is untouched.
        assert_eq!(dst.as_image().pixel(1, 3).scalar(), 100);
    }

    #[test]
    fn preserves_step_edge() {
        // Vertical step 0|255: median must keep the edge sharp.
        let w = 5;
        let h = 5;
        let mut src = ImageBuf::<u8, 1>::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = if x < 3 { 0 } else { 255 };
                src.as_image_mut().set_pixel(x, y, Pixel::new([v]));
            }
        }
        let mut dst = ImageBuf::<u8, 1>::new(w, h);
        assert!(median_filter(&src.as_image(), 1, &mut dst.as_image_mut()));
        assert_eq!(dst.as_image().pixel(2, 2).scalar(), 0);
        assert_eq!(dst.as_image().pixel(3, 2).scalar(), 255);
    }

    #[test]
    fn rejects_invalid_parameters() {
        let src = ImageBuf::<u8, 1>::new(4, 4);
        let mut dst = ImageBuf::<u8, 1>::new(4, 4);
        assert!(!median_filter(&src.as_image(), 0, &mut dst.as_image_mut()));
        assert!(!median_filter(
            &src.as_image(),
            MAX_RADIUS + 1,
            &mut dst.as_image_mut()
        ));
        let mut other = ImageBuf::<u8, 1>::new(3, 3);
        assert!(!median_filter(
            &src.as_image(),
            1,
            &mut other.as_image_mut()
        ));
    }

    #[test]
    fn works_for_f32_samples() {
        let src = ImageBuf::<f32, 1>::with_value(3, 3, 0.5);
        let mut dst = ImageBuf::<f32, 1>::new(3, 3);
        assert!(median_filter(&src.as_image(), 1, &mut dst.as_image_mut()));
        assert_eq!(dst.as_image().pixel(1, 1).scalar(), 0.5);
    }
}
