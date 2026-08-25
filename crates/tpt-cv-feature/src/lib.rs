// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-cv-feature` — keypoint detection (FAST, ORB), descriptors, and matching.
//!
//! # Example
//!
//! ```
//! use tpt_cv_feature::{hamming_distance, Point};
//!
//! // A 256-bit ORB descriptor is four u64 words; Hamming distance counts
//! // differing bits.
//! let a: [u64; 4] = [0; 4];
//! let b: [u64; 4] = [0; 4];
//! assert_eq!(hamming_distance(&a, &b), 0);
//! let c: [u64; 4] = [u64::MAX; 4];
//! assert_eq!(hamming_distance(&a, &c), 256);
//! let _ = Point::new(0, 0);
//! ```

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(missing_docs)]

extern crate alloc;

/// A 2D point with integer coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    /// Horizontal coordinate.
    pub x: i32,
    /// Vertical coordinate.
    pub y: i32,
}

impl Point {
    #[inline]
    /// Create a new point from its coordinates.
    pub fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

pub mod fast;
#[cfg(feature = "alloc")]
pub mod matcher;
pub mod optical_flow;
pub mod orb;

#[cfg(feature = "alloc")]
pub mod agile;

#[cfg(feature = "alloc")]
pub use agile::{agile_corners, agile_corners_with_scores};
#[cfg(feature = "alloc")]
pub use fast::{fast_corners, fast_corners_with_scores};
#[cfg(feature = "alloc")]
pub use matcher::LshMatcher;
#[cfg(feature = "alloc")]
pub use optical_flow::{track_points, track_points_pyramidal, TrackResult};
#[cfg(feature = "alloc")]
pub use orb::{hamming_distance, match_descriptors, orb_detect_and_compute, orb_match, KeyPoint};
