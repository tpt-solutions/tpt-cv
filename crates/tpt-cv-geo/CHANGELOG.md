# Changelog

All notable changes to `tpt-cv-geo` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-08-26

### Changed
- `warp::warp_perspective_roi` now performs real ROI-restricted sampling:
  bilinear neighbor lookups are clamped to the ROI and destination points
  mapping outside it are zero-filled (previously delegated to the full-image
  warp, ignoring the ROI).

### Added
- `homography`: normalized Direct Linear Transform estimation
  (`estimate_homography`, `estimate_homography_from_points`), `apply_homography`,
  `compose_homography`, `invert_homography`, and collinear/coincident
  degeneracy guards.
- `camera`: pinhole `PinholeCamera` with Brown–Conrady radial + tangential
  distortion, forward/undistorted projection, `unproject`, and `look_at`.
- `calibrate`: Zhang camera calibration from planar pattern views
  (`calibrate`) returning intrinsics, distortion, per-view extrinsics, and RMS
  error (`alloc`-gated). Computed in `f64` for numerical stability.
- `warp`: `warp_perspective` (bilinear sampling), `homography_quad_to_rect`,
  `homography_rect_to_quad` for document rectification.
- `epipolar`: normalized 8-point fundamental matrix, RANSAC estimator with
  Sampson distance, essential matrix conversion, and 4-solution decomposition;
  `recover_pose_from_matches` (`cv::recoverPose` equivalent) selecting the
  cheirality-consistent pose by least-squares triangulation vote.
- `linalg`: small dense helpers (`Mat3`/`Vec3`, SVD via one-sided Jacobi,
  eigenvector extraction, least squares) with no external dependency.
- `no_std` support (default `std` + `alloc`).
- `pnp`: `solvePnP`-equivalent pose-from-correspondences solver (`solve_pnp`,
  `solve_pnp_dlt` DLT with Hartley normalization + Gauss-Newton refinement,
  `reprojection_error`, Rodrigues conversions).
- `examples/calibration_ransac.rs`: Zhang calibration + RANSAC fundamental
  matrix estimation on synthetic correspondences.
- `examples/document_warp.rs`: homography + `warp_perspective` document
  rectification.
