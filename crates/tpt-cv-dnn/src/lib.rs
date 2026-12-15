// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-cv-dnn` — a clean-room ONNX inference runtime.
//!
//! Implements a pragmatic subset of the ONNX operator set with a CPU/SIMD
//! kernel backend and an optional `wgpu` GPU compute backend. The ONNX model
//! parser is hand-written (no `protobuf`/`onnx` FFI), per
//! `docs/adr/0001-spec-clarifications.md`.
//!
//! Quick start:
//! ```no_run
//! use tpt_cv_dnn::{Session, Tensor};
//! # #[cfg(feature = "std")]
//! # fn main() -> Result<(), tpt_cv_dnn::DnnError> {
//! let bytes = std::fs::read("model.onnx").unwrap();
//! let session = Session::from_bytes(&bytes)?;
//! let input = Tensor::new(tpt_cv_dnn::DataType::Float, &[1, 3, 224, 224]);
//! let outputs = session.run(&[(session.input_names()[0].clone(), input)])?;
//! # let _ = outputs;
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "std"))]
//! # fn main() {}
//! ```
//!
//! # Example
//!
//! ```
//! use tpt_cv_dnn::{Tensor, DataType};
//!
//! let t = Tensor::from_data(DataType::Float, &[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
//! assert_eq!(t.numel(), 4);
//! assert_eq!(t.shape(), &[2, 2]);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(feature = "portable-simd", feature(portable_simd))]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;

pub mod attention;
pub mod backend;
#[cfg(feature = "gpu")]
pub mod benchmark;
pub mod bridge;
pub mod error;
pub mod graph;
pub mod onnx;
pub mod ops;
pub mod ops_control;
pub mod ops_recurrent;
pub mod session;
pub mod tensor;

pub use backend::{Backend, CpuBackend};
pub use error::{DnnError, Result};
pub use graph::Graph;
pub use onnx::ModelProto;
pub use session::Session;
pub use tensor::{DataType, Tensor};

#[cfg(feature = "gpu")]
pub use backend::TptMatrixBackend;
