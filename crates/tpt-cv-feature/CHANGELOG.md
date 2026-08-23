# Changelog

All notable changes to `tpt-cv-feature` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0]

### Added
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
