# Migrating from OpenCV to `tpt-cv`

A practical mapping from common OpenCV (`cv::`) calls to `tpt-cv` APIs. This is
not a drop-in replacement — `tpt-cv` is a ground-up rewrite with different
conventions — but the algorithm-level equivalents are here.

## Critical differences to internalize first

1. **Channel order is RGB, not BGR.** OpenCV stores 3-channel images as BGR;
   `tpt-cv` stores them as RGB. Use `color::bgr_to_rgb` when handing an
   OpenCV-originated buffer to `tpt-cv`, and `color::rgb_to_bgr` before giving a
   `tpt-cv` buffer back to OpenCV.
2. **Destination-out convention.** Most `tpt-cv` ops take a caller-provided
   destination `&mut Image` (or `&mut [f32]`) instead of returning a new buffer.
   This keeps the pipeline allocation-free and zero-copy. Reuse scratch buffers
   across frames.
3. **Generic over sample type.** `Image<T, C>` is generic over `u8`/`u16`/`f32`
   samples and a const channel count `C`. There is no single `Mat` type.
4. **No implicit graph / no G-API.** Pipelines are composed by calling functions
   in sequence. DNN inference *is* graph-based (see `tpt-cv-dnn`).

## Core / color

| OpenCV | `tpt-cv` |
|--------|----------|
| `cv::Mat` / `cv::InputArray` | `tpt_cv_core::Image<T, C>` |
| `cv::cvtColor(src, dst, cv::COLOR_BGR2GRAY)` | `core::color::rgb_to_gray(&src, &mut dst)` |
| `cv::cvtColor(src, dst, cv::COLOR_GRAY2BGR)` | `core::color::gray_to_rgb(&src, &mut dst)` |
| `cv::cvtColor(src, dst, cv::COLOR_BGR2RGB)` | `core::color::bgr_to_rgb(&mut img)` |
| `cv::cvtColor(src, dst, cv::COLOR_RGB2HSV)` | `core::color::rgb_to_hsv(&mut img)` |
| `cv::cvtColor(src, dst, cv::COLOR_HSV2RGB)` | `core::color::hsv_to_rgb(&mut img)` |
| `cv::cvtColor(src, dst, cv::COLOR_RGB2YUV)` / `YUV2RGB` | `core::color::rgb_to_yuv` / `yuv_to_rgb` |
| `cv::add` / `cv::subtract` (saturating) | `core::ops::add_sat` / `sub_sat` |
| `cv::multiply` / `cv::scaleAdd` | `core::ops::mul_sat` / `scale_sat` |
| `cv::blendLinear` / alpha blend | `core::ops::blend` |
| `cv::minMaxLoc` clamping | `core::ops::clamp` |
| `cv::absdiff` | `core::ops::absdiff` |

## Filters

| OpenCV | `tpt-cv` |
|--------|----------|
| `cv::GaussianBlur` | `filter::conv::gaussian_blur` (build kernel with `filter::conv::gaussian_kernel`) |
| `cv::bilateralFilter` | `filter::bilateral_filter` (edge-preserving; bounded `MAX_RADIUS`) |
| `cv::medianBlur` | `filter::median_filter` |
| `cv::adaptiveThreshold` | `filter::adaptive_threshold` (mean-based, radius + offset `c`) |
| `cv::HoughLines` | `filter::hough::hough_lines` |
| `cv::HoughCircles` | `filter::hough::hough_circles` |
| `cv::sepFilter2D` / separable conv | `filter::conv::convolve_separable` (`convolve_x` + `convolve_y`) |
| `cv::Sobel` | `filter::gradient::sobel` / `sobel_x` / `sobel_y` |
| `cv::Scharr` | `filter::gradient::scharr` |
| `cv::magnitude` | `filter::gradient::gradient_magnitude` |
| `cv::Canny` | `filter::edge::canny` |
| `cv::erode` / `cv::dilate` | `filter::morphology::erode` / `dilate` |
| `cv::morphologyEx(MORPH_OPEN)` | `filter::morphology::open` |
| `cv::morphologyEx(MORPH_CLOSE)` | `filter::morphology::close` |
| `cv::findContours` | `filter::contour::find_contours` |
| largest blob selection | `filter::contour::largest_contour` |
| `cv::approxPolyDP` (quad) | `filter::contour::is_quadrilateral` + `order_quad_points` |

## Geometry / camera

| OpenCV | `tpt-cv` |
|--------|----------|
| `cv::getPerspectiveTransform` | `geo::homography::estimate_homography` (4 pts) |
| `cv::findHomography` (RANSAC) | `geo::homography::estimate_homography_from_points` |
| `cv::warpPerspective` | `geo::warp::warp_perspective` / `warp_perspective_roi` |
| document flatten (quad→rect) | `geo::warp::homography_quad_to_rect` |
| `cv::solvePnP` / `solvePnPDLT` | `geo::pnp::solve_pnp` (DLT + Gauss–Newton refinement) / `solve_pnp_dlt` |
| `cv::reprojectImageTo3D`-style checks | `geo::pnp::reprojection_error` |

| `cv::calibrateCamera` | `geo::calibrate::calibrate` (with `CalibView`s) |
| `cv::undistort` / `initUndistortMap` | `geo::camera::PinholeCamera` + `Distortion` (forward `distort`; inverse via sampling) |
| `cv::findFundamentalMat` | `geo::epipolar::estimate_fundamental_8point` / `estimate_fundamental_ransac` |
| `cv::findEssentialMat` | `geo::epipolar::estimate_essential_8point` / `fundamental_to_essential` |
| `cv::stereoRectify` / pose from E | `geo::epipolar::decompose_essential` |

## Features

| OpenCV | `tpt-cv` |
|--------|----------|
| `cv::FastFeatureDetector` | `feature::fast::fast_corners` / `fast_corners_with_scores` |
| `cv::ORB` (detect + compute) | `feature::orb::orb_detect_and_compute` |
| `cv::BFMatcher(cv::NORM_HAMMING)` | `feature::orb::match_descriptors` / `orb_match` |
| Hamming distance of descriptors | `feature::orb::hamming_distance` |

## DNN / ONNX

| OpenCV | `tpt-cv` |
|--------|----------|
| `cv::dnn::readNetFromONNX("model.onnx")` | `dnn::Session::from_bytes(&std::fs::read("model.onnx")?)` |
| `net.setInput(blob); net.forward()` | `session.run(&[(name, tensor)])` |
| `cv::dnn::blobFromImage` (NCHW) | build a `dnn::Tensor` and use `bridge` for `Image<T>` ↔ tensor |
| selecting CPU/GPU backend | `dnn::backend::select_backend` / `CpuBackend` / `WgpuBackend` (GPU behind `gpu`) |

`Session` is the untrusted-input boundary: it parses the ONNX protobuf with a
clean-room, dependency-free decoder (`dnn::onnx::parse_model`) and runs static
shape inference + topological execution. There is no C/C++ `onnxruntime` FFI.

## Minimal port sketch

```rust,ignore
// OpenCV:
//   cv::Mat bgr = cv::imread("in.jpg");
//   cv::Mat gray; cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
//   cv::Mat blurred; cv::GaussianBlur(gray, blurred, {5,5}, 1.0);
//   cv::Mat edges; cv::Canny(blurred, edges, 50.0, 150.0);

use tpt_cv_core::color::{bgr_to_rgb, rgb_to_gray};
use tpt_cv_filter::conv::gaussian_blur;
use tpt_cv_filter::edge::canny;

// `img` is an `Image<u8, 3>` in RGB order.
bgr_to_rgb(&mut img);              // if it came from OpenCV/BGR source
let mut gray = Image::<u8, 1>::new(w, h);
rgb_to_gray(&img, &mut gray);
let mut blurred = Image::<u8, 1>::new(w, h);
gaussian_blur(&gray, &mut blurred, 1.0);
let mut edges = Image::<u8, 1>::new(w, h);
canny(&blurred, &mut edges, 50.0, 150.0);
```
