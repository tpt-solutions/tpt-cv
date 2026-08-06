// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-cv-feature` — keypoint detection (FAST, ORB), descriptors, and matching.

#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;

/// A 2D point with integer coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    #[inline]
    pub fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

pub mod fast;
#[cfg(feature = "alloc")]
pub mod matcher;
pub mod orb;

#[cfg(feature = "alloc")]
pub use fast::{fast_corners, fast_corners_with_scores};
#[cfg(feature = "alloc")]
pub use matcher::LshMatcher;
#[cfg(feature = "alloc")]
pub use orb::{hamming_distance, match_descriptors, orb_detect_and_compute, orb_match, KeyPoint};
