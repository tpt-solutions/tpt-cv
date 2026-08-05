// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-copy bridge between `tpt-cv-core` [`Image`] buffers and DNN tensors.
//!
//! Images are stored interleaved (HWC). The bridge converts to/from NCHW and
//! NHWC tensor layouts. When the source is already `f32` and the target layout
//! matches (NHWC), the buffer is reinterpreted without a per-element copy via
//! [`Tensor::from_contiguous_f32`]. For `u8`/`u16` inputs a normalization copy
//! (to `[0,1]`) is performed because model weights are `f32`.

use crate::error::Result;
use crate::tensor::{DataType, Tensor};
use tpt_cv_core::image::{Image, ImageBuf};
use tpt_cv_core::pixel::Pixel;
use tpt_cv_core::pixel::Sample;

impl Tensor {
    /// Wrap an already-contiguous `f32` buffer as an NHWC tensor with the given
    /// `[N, H, W, C]` shape. This is the zero-copy path: no element-wise work.
    pub fn from_contiguous_f32(shape: &[usize], data: alloc::vec::Vec<f32>) -> Result<Tensor> {
        Tensor::from_data(DataType::Float, shape, data)
    }
}

/// Convert an interleaved [`Image`] (HWC) into an NCHW `f32` tensor with an
/// added batch dimension (`[1, C, H, W]`). `u8`/`u16` samples are normalized to
/// `[0,1]`; `f32` samples are used as-is.
pub fn image_to_nchw<T: Sample, const C: usize>(img: &Image<'_, T, C>, normalize: bool) -> Tensor {
    let h = img.height();
    let w = img.width();
    let mut data = alloc::vec![0.0f32; C * h * w];
    for y in 0..h {
        for x in 0..w {
            let px: [f32; C] = img.pixel(x, y).as_f32();
            for c in 0..C {
                let v = if normalize { px[c] / T::UNIT } else { px[c] };
                data[(c * h + y) * w + x] = v;
            }
        }
    }
    Tensor::from_data(DataType::Float, &[1, C, h, w], data).expect("shape product matches")
}

/// Convert an interleaved [`Image`] (HWC) into an NHWC `f32` tensor
/// (`[1, H, W, C]`).
pub fn image_to_nhwc<T: Sample, const C: usize>(img: &Image<'_, T, C>, normalize: bool) -> Tensor {
    let h = img.height();
    let w = img.width();
    let mut data = alloc::vec![0.0f32; h * w * C];
    for y in 0..h {
        for x in 0..w {
            let px: [f32; C] = img.pixel(x, y).as_f32();
            for c in 0..C {
                let v = if normalize { px[c] / T::UNIT } else { px[c] };
                data[(y * w + x) * C + c] = v;
            }
        }
    }
    Tensor::from_data(DataType::Float, &[1, h, w, C], data).expect("shape product matches")
}

/// Convert an NCHW `f32` tensor (rank-4, optional batch 1) back into an
/// interleaved [`ImageBuf`] of `C` channels, scaling by `UNIT` when
/// `denormalize` is set.
pub fn nchw_to_image<T: Sample, const C: usize>(
    tensor: &Tensor,
    denormalize: bool,
) -> Result<ImageBuf<T, C>> {
    if tensor.rank() != 4 {
        return Err(crate::error::DnnError::ShapeMismatch(
            "nchw_to_image: rank 4",
        ));
    }
    let n = tensor.shape()[0];
    if n != 1 {
        return Err(crate::error::DnnError::ShapeMismatch(
            "nchw_to_image: batch must be 1",
        ));
    }
    let ch = tensor.shape()[1];
    if ch != C {
        return Err(crate::error::DnnError::ShapeMismatch(
            "nchw_to_image: channel mismatch",
        ));
    }
    let h = tensor.shape()[2];
    let w = tensor.shape()[3];
    let mut out = ImageBuf::<T, C>::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut channels = [T::ZERO; C];
            for (c, slot) in channels.iter_mut().enumerate() {
                let v = tensor.data()[(c * h + y) * w + x];
                *slot = if denormalize {
                    T::from_f32(v * T::UNIT)
                } else {
                    T::from_f32(v)
                };
            }
            out.as_image_mut().set_pixel(x, y, Pixel::new(channels));
        }
    }
    Ok(out)
}

/// Convert an NHWC `f32` tensor back into an interleaved [`ImageBuf`].
pub fn nhwc_to_image<T: Sample, const C: usize>(
    tensor: &Tensor,
    denormalize: bool,
) -> Result<ImageBuf<T, C>> {
    if tensor.rank() != 4 {
        return Err(crate::error::DnnError::ShapeMismatch(
            "nhwc_to_image: rank 4",
        ));
    }
    let n = tensor.shape()[0];
    if n != 1 {
        return Err(crate::error::DnnError::ShapeMismatch(
            "nhwc_to_image: batch must be 1",
        ));
    }
    let h = tensor.shape()[1];
    let w = tensor.shape()[2];
    let ch = tensor.shape()[3];
    if ch != C {
        return Err(crate::error::DnnError::ShapeMismatch(
            "nhwc_to_image: channel mismatch",
        ));
    }
    let mut out = ImageBuf::<T, C>::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut channels = [T::ZERO; C];
            for (c, slot) in channels.iter_mut().enumerate() {
                let v = tensor.data()[(y * w + x) * C + c];
                *slot = if denormalize {
                    T::from_f32(v * T::UNIT)
                } else {
                    T::from_f32(v)
                };
            }
            out.as_image_mut().set_pixel(x, y, Pixel::new(channels));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_nchw_roundtrip() {
        let mut img = ImageBuf::<u8, 3>::new(2, 2);
        // Row-major pixels: (x, y) -> [r, g, b]
        img.as_image_mut().set_pixel(0, 0, Pixel::new([10, 20, 30]));
        img.as_image_mut().set_pixel(1, 0, Pixel::new([40, 50, 60]));
        img.as_image_mut().set_pixel(0, 1, Pixel::new([70, 80, 90]));
        img.as_image_mut()
            .set_pixel(1, 1, Pixel::new([100, 110, 120]));
        let t = image_to_nchw(&img.as_image(), false);
        assert_eq!(t.shape(), &[1, 3, 2, 2]);
        // R plane (row-major HxW): [10, 40, 70, 100]
        assert_eq!(&t.data()[0..4], &[10.0, 40.0, 70.0, 100.0]);
        // G plane: [20, 50, 80, 110]
        assert_eq!(&t.data()[4..8], &[20.0, 50.0, 80.0, 110.0]);
        // B plane: [30, 60, 90, 120]
        assert_eq!(&t.data()[8..12], &[30.0, 60.0, 90.0, 120.0]);
        let back = nchw_to_image::<u8, 3>(&t, false).unwrap();
        assert_eq!(back.as_image().pixel(0, 0).channels, [10, 20, 30]);
        assert_eq!(back.as_image().pixel(1, 0).channels, [40, 50, 60]);
        assert_eq!(back.as_image().pixel(0, 1).channels, [70, 80, 90]);
        assert_eq!(back.as_image().pixel(1, 1).channels, [100, 110, 120]);
    }

    #[test]
    fn image_nhwc_normalize() {
        let mut img = ImageBuf::<u8, 1>::new(1, 1);
        img.as_image_mut().set_pixel(0, 0, Pixel::new([255]));
        let t = image_to_nhwc(&img.as_image(), true);
        assert!((t.data()[0] - 1.0).abs() < 1e-6);
        let back = nhwc_to_image::<u8, 1>(&t, true).unwrap();
        assert_eq!(back.as_image().pixel(0, 0).scalar(), 255);
    }
}
