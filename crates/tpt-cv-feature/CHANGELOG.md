# Changelog

All notable changes to `tpt-cv-feature` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-08-26

### Added
- `agile`: AGILE (Angle-Gradient Integrated Local Edge-response) corner
  detector (`agile_corners`, `agile_corners_with_scores`) — a gradient-
  magnitude + local-angle-divergence corner test over a 5x5 Sobel window,
  distinct from FAST's ring-intensity comparison, with threshold + optional
  3x3 non-maximum suppression.
- `optical_flow`: pyramidal (coarse-to-fine) Lucas–Kanade tracking via
  `track_points_pyramidal`. Pyramid levels are built with a 3×3 binomial
  low-pass before 2× decimation to prevent aliasing, tracking starts at the
  coarsest level, and the flow is doubled and refined down to full resolution;
  subdivision stops when a level becomes too small for the integration window.

### Fixed
- `optical_flow`: the single-level LK kernel now recomputes target-image
  gradients every iteration (the previous fixed reference-gradient Hessian only
  converged for near-zero displacements), uses a scale-invariant texture test
  so blurred pyramid levels are not misjudged as flat, and handles windows that
  partially leave the frame instead of failing the point outright.
- `fast`: FAST-9 corner detector (`fast_corners`, `fast_corners_with_scores`)
  with optional non-maximum suppression (`alloc`-gated).
- `orb`: ORB keypoint detection + rotated BRIEF descriptors
  (`orb_detect_and_compute`), `KeyPoint`, `hamming_distance`,
  `match_descriptors` (Lowe ratio test), and `orb_match` (`alloc`-gated).
- `matcher`: `LshMatcher`, a Locality-Sensitive Hashing approximate
  nearest-neighbour matcher for binary descriptors with exact-scan fallback
  (`alloc`-gated).
- Core `Point` type and `hamming_distance` available without `alloc`.
- `no_std` support (default `std` + `alloc`).
- `optical_flow`: sparse Lucas-Kanade `track_points`/`TrackResult` — single-
  level forward-additive tracking with bilinear sampling and a texture
  (determinant) check.
- `examples/orb_matching.rs`: ORB detect + describe + brute-force match
  between an image pair.
