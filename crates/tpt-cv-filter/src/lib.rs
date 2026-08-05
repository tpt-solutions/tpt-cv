// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-cv-filter` — convolutions, blurs, edge detection, and morphology.
//!
//! `no_std` capable with feature-gated `std`/`alloc`. Convolution, gradient,
//! and morphology kernels take caller-provided destination buffers so the
//! pipeline never allocates per frame; `alloc`-gated convenience wrappers
//! allocate temporary scratch internally.

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(feature = "portable-simd", feature(portable_simd))]
#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;

#[cfg(feature = "alloc")]
pub mod contour;
pub mod conv;
#[cfg(feature = "alloc")]
pub mod edge;
pub mod gradient;
pub mod morphology;
pub mod simd;
