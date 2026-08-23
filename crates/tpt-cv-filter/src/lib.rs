// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-cv-filter` — convolutions, blurs, edge detection, and morphology.
//!
//! `no_std` capable with feature-gated `std`/`alloc`. Convolution, gradient,
//! and morphology kernels take caller-provided destination buffers so the
//! pipeline never allocates per frame; `alloc`-gated convenience wrappers
//! allocate temporary scratch internally.
//!
//! # Example
//!
//! ```
//! use tpt_cv_core::image::ImageBuf;
//! use tpt_cv_filter::conv::{convolve_separable, Border};
//!
//! // A flat 3×3 image of 7s; a center-tap (identity) kernel passes it through.
//! let src = ImageBuf::<u8, 1>::with_value(3, 3, 7);
//! let mut dst = ImageBuf::<u8, 1>::new(3, 3);
//! let mut scratch = ImageBuf::<f32, 1>::new(3, 3);
//! let ok = convolve_separable(
//!     &src.as_image(),
//!     &[0.0, 1.0, 0.0],
//!     &mut dst.as_image_mut(),
//!     &mut scratch.as_image_mut(),
//!     Border::Replicate,
//! );
//! assert!(ok);
//! assert_eq!(dst.as_image().pixel(1, 1).scalar(), 7);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(feature = "portable-simd", feature(portable_simd))]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;

#[cfg(feature = "std")]
pub mod adaptive;
#[cfg(feature = "std")]
pub mod bilateral;
#[cfg(feature = "alloc")]
pub mod contour;
pub mod conv;
#[cfg(feature = "alloc")]
pub mod edge;
pub mod gradient;
#[cfg(feature = "alloc")]
pub mod hough;
pub mod median;
pub mod morphology;
#[cfg(feature = "alloc")]
pub mod pipeline;
pub mod simd;
