# tpt-cv-feature

Keypoint detection (FAST, ORB), binary descriptors, and matching for the
[`tpt-cv`](https://github.com/tpt-solutions/tpt-cv) computer-vision framework.

`100% pure Rust`, `no_std`-capable, zero FFI, MIT **or** Apache-2.0. Built on
[`tpt-cv-core`](../tpt-cv-core).

## Why

Local features are what let a system recognize the *same* object or scene under
different viewpoints, scale, and lighting — the heart of SLAM, tracking, and
image retrieval. `tpt-cv-feature` provides the classic, well-understood
detector/descriptor pair (FAST + ORB) with a clean, allocation-aware API, plus
two matchers: an exact brute-force matcher for small sets and an LSH
approximate-nearest-neighbour matcher for high throughput.

## Features

| Feature | Default | Description                                          |
|---------|---------|------------------------------------------------------|
| `std`   | yes     | Standard-library support.                            |
| `alloc` | yes     | Detectors, descriptors, and both matchers.           |

On a `no_std` target without `alloc`, only the core `Point` type and the
`hamming_distance` primitive are available.

## Quick start

```rust
use tpt_cv_feature::{hamming_distance, KeyPoint, Point};

// A 256-bit ORB descriptor is four u64 words. Hamming distance counts
// differing bits.
let a: [u64; 4] = [0, 0, 0, 0];
let b: [u64; 4] = [0, 0, 0, 0];
assert_eq!(hamming_distance(&a, &b), 0);

let c: [u64; 4] = [u64::MAX; 4];
assert_eq!(hamming_distance(&a, &c), 256);
```

## What's inside

### `fast` — FAST corner detector *(alloc)*

`fast_corners` and `fast_corners_with_scores` implement the Features from
Accelerated Segment Test (FAST-9): a central pixel is a corner if a
contiguous 12 of the 16 pixels on a radius-3 ring are all brighter or all
darker than it by `threshold`. Optional non-maximum suppression keeps only
local maxima.

### `orb` — ORB descriptor & matcher *(alloc)*

`orb_detect_and_compute` runs FAST detection, prunes to the top-`max_features`
by score, adds orientation (intensity centroid) and packs a 256-bit rotated
BRIEF descriptor into `[u64; 4]`.

- `hamming_distance` — bit-count distance between two descriptors.
- `match_descriptors` — brute-force matcher with the Lowe ratio test.
- `orb_match` — convenience wrapper over detected `KeyPoint`s.

```rust
use tpt_cv_core::image::ImageBuf;
use tpt_cv_feature::{orb_detect_and_compute, orb_match};

// Draw a high-contrast square border so FAST finds corners.
let mut src = ImageBuf::<u8, 1>::new(40, 40);
for y in 0..40 {
    for x in 0..40 {
        let edge = x == 10 || x == 29 || y == 10 || y == 29;
        src.as_image_mut()
            .set_pixel(x, y, tpt_cv_core::pixel::Pixel::new([if edge { 255 } else { 128 }]));
    }
}
let kpts = orb_detect_and_compute(&src.as_image(), 10u8, 50);
assert!(!kpts.is_empty());
// Every descriptor is 256 bits = 4 × u64.
assert_eq!(kpts[0].descriptor.len(), 4);
let _ = orb_match(&kpts, &kpts, 0.8);
```

### `matcher` — LSH approximate matcher *(alloc)*

`LshMatcher` is the FLANN-equivalent for binary descriptors: it builds several
hash tables over random bit-subsets and prunes the candidate set by bucket
collision, then falls back to an exact scan when too few candidates remain.
This scales with the number of *collisions* rather than the full training set,
so it stays fast on thousands-to-millions of descriptors where O(n·m) brute
force becomes the bottleneck.

```rust
use tpt_cv_feature::LshMatcher;

// 2000 random descriptors; query one verbatim -> must match itself.
let train: Vec<[u64; 4]> = (0..2000)
    .map(|i| [i as u64, i as u64 * 2, i as u64 * 3, i as u64 * 4])
    .collect();
let matcher = LshMatcher::new(&train, 16, 12, 50);
let m = matcher.match_one(&train[1234], 0.8).unwrap();
assert_eq!(m.0, 1234);
```

### `optical_flow` — Lucas-Kanade tracking *(alloc)*

Sparse single-level `track_points` and coarse-to-fine
`track_points_pyramidal`: the pyramid builds up to `levels` half-resolution
frames (binomial low-pass before 2× decimation to prevent aliasing), tracks at
the coarsest level to capture large motion, then doubles and refines the flow
down to full resolution. The LK core recomputes target-image gradients each
iteration (with a scale-invariant texture test) and handles partially
out-of-frame windows instead of failing the point.

## License

Dual-licensed under MIT OR Apache-2.0. Copyright (c) 2026 TPT Solutions.
See [LICENSE-MIT](../LICENSE-MIT) and [LICENSE-APACHE](../LICENSE-APACHE).
