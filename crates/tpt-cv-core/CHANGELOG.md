# Changelog

All notable changes to `tpt-cv-core` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-08-26

### Added
- `image`: zero-copy `Image` (borrowed view), `ImageMut` (mutable view), and
  `ImageBuf` (owned, `alloc`-gated) image buffers over contiguous `&[T]`.
- `image`: row-stride / ROI support with zero-copy `sub_image`, `row`,
  `iter`, `iter_rows`, and `map_into` into a caller-provided destination.
- `pixel`: the `Sample` trait for `u8` / `u16` / `f32` (saturating, wrapping,
  normalized `[0,1]` conversions, per-channel arithmetic) and `Pixel<T, C>`.
- `color`: RGB↔BGR, RGB↔grayscale, RGB↔HSV, and RGB↔YUV (full-range BT.601)
  conversions operating in normalized space across all sample types.
- `ops`: pixel-wise `add`/`sub`/`mul` (saturating + wrapping), `scale`,
  `blend`, `clamp`, and `absdiff` writing into caller-provided destinations.
- `no_std` support (default `std` + `alloc`); scalar fallback for the
  nightly-only `portable-simd` feature.
- `color`: YCbCr (BT.601) conversions (`ycbcr_unit`, `rgb_from_ycbcr_unit`,
  `rgb_to_ycbcr`, `ycbcr_to_rgb`) and CIE L\*a\*b\* (D65) conversions
  (`lab_unit`, `rgb_from_lab_unit`), generic over sample type.
- `examples/color_spaces.rs`: HSV/YCbCr/Lab round-trip walkthrough.
- `color`'s Lab gamma correction now uses `libm::powf` instead of `f32::powf`,
  fixing a `no_std` build break (`f32::powf` needs `std`) uncovered while
  wiring up `tpt-cv-dnn`'s `no_std` INT8 inference path.
