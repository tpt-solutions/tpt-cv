# Changelog

All notable changes to `tpt-cv-filter` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-08-26

### Added
- `conv`: separable convolution (`convolve_x` / `convolve_y` / `convolve_separable`)
  with `Border` handling (`Replicate` / `Reflect` / `Zero`), plus `alloc`-gated
  `gaussian_kernel` and `gaussian_blur`.
- `gradient`: Sobel / Scharr gradients (`sobel_x`, `sobel_y`, `sobel`,
  `scharr`) and `gradient_magnitude` with optional angle, all allocation-free.
- `edge`: Canny edge detection (`canny`) — Gaussian blur → Sobel → non-maximum
  suppression → hysteresis (`alloc`-gated).
- `morphology`: erode / dilate / open / close with `Cross`/`Square` flat
  structuring elements, caller-provided scratch (no allocation).
- `contour`: `find_contours` (Suzuki–Abe), Ramer–Douglas–Peucker
  `approx_poly_dp`, `largest_contour`, `is_quadrilateral`, `order_quad_points`
  (`alloc`-gated).
- `simd`: SIMD-accelerated `convolve_x_f32_valid` behind `portable-simd` with an
  exact scalar fallback; `uses_simd()` reports the active path.
- `no_std` support (default `std` + `alloc`).
- `bilateral`: edge-preserving `bilateral_filter` (spatial + range Gaussian
  weighting, allocation-free, `no_std` compatible).
- `median`: order-statistic `median_filter` for impulse-noise removal
  (allocation-free, `no_std` compatible).
- `hough`: Hough transform line (`hough_lines`) and circle (`hough_circles`)
  detection.
- `adaptive`: standalone `adaptive_threshold` (`Method::Mean`/`Gaussian`,
  `Polarity::Binary`/`BinaryInv`) for locally-lit scenes.
- `pipeline`: declarative zero-copy `Pipeline`/`Stage`/`PipelineRunner`
  abstraction chaining filter stages with automatic scratch-buffer reuse.
- `examples/denoise_and_threshold.rs`: median + bilateral + adaptive-threshold
  document-cleanup pipeline.
