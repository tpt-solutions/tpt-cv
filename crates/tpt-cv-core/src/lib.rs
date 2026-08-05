// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-cv-core` — zero-copy image buffers, color spaces, and pixel math.
//!
//! This crate is `no_std` capable: the core math has zero `alloc` dependency in
//! the `no_std` path. Allocating types (owned images, vectors) require the
//! `alloc` or `std` features.

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(feature = "portable-simd", feature(portable_simd))]
#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;

pub mod color;
pub mod image;
pub mod ops;
pub mod pixel;
