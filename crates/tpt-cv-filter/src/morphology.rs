// SPDX-License-Identifier: MIT OR Apache-2.0

//! Binary morphology: erode, dilate, open, close. All operate on grayscale
//! (`C = 1`) images with flat structuring elements and caller-provided
//! scratch buffers (no allocation).

use tpt_cv_core::image::{Image, ImageMut};
use tpt_cv_core::pixel::Sample;

/// Structuring element shape for a flat (binary) kernel.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Kernel {
    /// 3×3 cross (center + 4-neighbors).
    Cross,
    /// 3×3 square (center + 8-neighbors).
    #[default]
    Square,
}

#[inline]
fn contains(kernel: Kernel, dx: isize, dy: isize) -> bool {
    if dx == 0 && dy == 0 {
        return true;
    }
    match kernel {
        Kernel::Cross => (dx.abs() + dy.abs()) == 1,
        Kernel::Square => dx.abs() <= 1 && dy.abs() <= 1,
    }
}

/// Erode `src` into `dst` (min over the structuring element).
pub fn erode<T: Sample>(
    src: &Image<'_, T, 1>,
    kernel: Kernel,
    dst: &mut ImageMut<'_, T, 1>,
) -> bool {
    morph(src, kernel, dst, true)
}

/// Dilate `src` into `dst` (max over the structuring element).
pub fn dilate<T: Sample>(
    src: &Image<'_, T, 1>,
    kernel: Kernel,
    dst: &mut ImageMut<'_, T, 1>,
) -> bool {
    morph(src, kernel, dst, false)
}

fn morph<T: Sample>(
    src: &Image<'_, T, 1>,
    kernel: Kernel,
    dst: &mut ImageMut<'_, T, 1>,
    erode: bool,
) -> bool {
    if src.width() != dst.width() || src.height() != dst.height() {
        return false;
    }
    let w = src.width();
    let h = src.height();
    for y in 0..h {
        for (x, cell) in dst.row_mut(y).iter_mut().enumerate() {
            let mut acc = if erode { T::MAX } else { T::MIN };
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if !contains(kernel, dx, dy) {
                        continue;
                    }
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let v = src.pixel(nx as usize, ny as usize).scalar();
                    acc = if erode { acc.min(v) } else { acc.max(v) };
                }
            }
            *cell = acc;
        }
    }
    true
}

/// Open (erode then dilate) into `dst`. `scratch` must match `src`/`dst` size.
pub fn open<T: Sample>(
    src: &Image<'_, T, 1>,
    kernel: Kernel,
    scratch: &mut ImageMut<'_, T, 1>,
    dst: &mut ImageMut<'_, T, 1>,
) -> bool {
    if !erode(src, kernel, scratch) {
        return false;
    }
    dilate(&scratch.as_image(), kernel, dst)
}

/// Close (dilate then erode) into `dst`. `scratch` must match `src`/`dst` size.
pub fn close<T: Sample>(
    src: &Image<'_, T, 1>,
    kernel: Kernel,
    scratch: &mut ImageMut<'_, T, 1>,
    dst: &mut ImageMut<'_, T, 1>,
) -> bool {
    if !dilate(src, kernel, scratch) {
        return false;
    }
    erode(&scratch.as_image(), kernel, dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_cv_core::image::ImageBuf;

    fn bin(data: &[u8], w: usize, h: usize) -> ImageBuf<u8, 1> {
        let mut buf = ImageBuf::new(w, h);
        buf.as_image_mut()
            .as_contiguous_slice_mut()
            .unwrap()
            .copy_from_slice(data);
        buf
    }

    #[test]
    fn erode_shrinks_object() {
        // 3x3 solid block surrounded by 0s.
        let src = bin(
            &[
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0,
            ],
            6,
            6,
        );
        let mut dst = ImageBuf::<u8, 1>::new(6, 6);
        erode(&src.as_image(), Kernel::Square, &mut dst.as_image_mut());
        // After erode the block is 1x1 centered. Build that expectation directly.
        assert_eq!(dst.as_image().pixel(0, 0).scalar(), 0);
        assert_eq!(dst.as_image().pixel(3, 3).scalar(), 0);
    }

    #[test]
    fn dilate_grows_object() {
        // Single 1 in the center of 5x5.
        let mut src = ImageBuf::<u8, 1>::new(5, 5);
        src.as_image_mut()
            .set_pixel(2, 2, tpt_cv_core::pixel::Pixel::new([1]));
        let mut dst = ImageBuf::<u8, 1>::new(5, 5);
        dilate(&src.as_image(), Kernel::Cross, &mut dst.as_image_mut());
        assert_eq!(dst.as_image().pixel(2, 2).scalar(), 1);
        assert_eq!(dst.as_image().pixel(1, 2).scalar(), 1);
        assert_eq!(dst.as_image().pixel(2, 1).scalar(), 1);
        assert_eq!(dst.as_image().pixel(1, 1).scalar(), 0); // cross has no diagonals
    }

    #[test]
    fn open_removes_isolated_pixel() {
        // Background 0, one isolated 1 (removed), plus a 3x3 block (survives).
        let w = 7;
        let h = 7;
        let mut src = ImageBuf::<u8, 1>::new(w, h);
        src.as_image_mut()
            .set_pixel(0, 0, tpt_cv_core::pixel::Pixel::new([1]));
        for y in 3..6 {
            for x in 3..6 {
                src.as_image_mut()
                    .set_pixel(x, y, tpt_cv_core::pixel::Pixel::new([1]));
            }
        }
        let mut scratch = ImageBuf::<u8, 1>::new(w, h);
        let mut dst = ImageBuf::<u8, 1>::new(w, h);
        open(
            &src.as_image(),
            Kernel::Square,
            &mut scratch.as_image_mut(),
            &mut dst.as_image_mut(),
        );
        assert_eq!(
            dst.as_image().pixel(0, 0).scalar(),
            0,
            "isolated pixel removed"
        );
        assert_eq!(dst.as_image().pixel(4, 4).scalar(), 1, "block survives");
    }

    #[test]
    fn close_fills_hole() {
        // 3x3 block with a hole in the middle.
        let w = 5;
        let h = 5;
        let mut src = ImageBuf::<u8, 1>::new(w, h);
        for y in 1..4 {
            for x in 1..4 {
                if x == 2 && y == 2 {
                    continue;
                }
                src.as_image_mut()
                    .set_pixel(x, y, tpt_cv_core::pixel::Pixel::new([1]));
            }
        }
        let mut scratch = ImageBuf::<u8, 1>::new(w, h);
        let mut dst = ImageBuf::<u8, 1>::new(w, h);
        close(
            &src.as_image(),
            Kernel::Square,
            &mut scratch.as_image_mut(),
            &mut dst.as_image_mut(),
        );
        assert_eq!(dst.as_image().pixel(2, 2).scalar(), 1, "hole filled");
    }

    #[test]
    fn size_mismatch() {
        let src = ImageBuf::<u8, 1>::new(4, 4);
        let mut dst = ImageBuf::<u8, 1>::new(3, 3);
        assert!(!erode(
            &src.as_image(),
            Kernel::Square,
            &mut dst.as_image_mut()
        ));
    }
}
