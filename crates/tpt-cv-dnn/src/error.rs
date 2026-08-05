// SPDX-License-Identifier: MIT OR Apache-2.0

//! Error types for the `tpt-cv-dnn` runtime.

use core::fmt;

/// All errors that can be produced while loading or executing a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DnnError {
    /// The supplied bytes are not a valid ONNX model (or are truncated).
    InvalidModel(&'static str),
    /// A number/integer read from the protobuf stream overflowed `usize`.
    IntegerOverflow(&'static str),
    /// An operator or attribute is outside the supported subset.
    Unsupported(&'static str),
    /// A tensor had an unexpected rank, shape, or layout.
    ShapeMismatch(&'static str),
    /// Static shape inference could not determine an output dimension.
    Infer(&'static str),
    /// A value was out of the range required by an operator.
    ValueError(&'static str),
    /// A graph referenced an input/output name that was never defined.
    Graph(&'static str),
    /// A GPU/device operation failed.
    Device(&'static str),
    /// End of buffer while more protobuf fields were expected.
    UnexpectedEof,
}

impl fmt::Display for DnnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DnnError::InvalidModel(s) => write!(f, "invalid ONNX model: {s}"),
            DnnError::IntegerOverflow(s) => write!(f, "integer overflow: {s}"),
            DnnError::Unsupported(s) => write!(f, "unsupported: {s}"),
            DnnError::ShapeMismatch(s) => write!(f, "shape mismatch: {s}"),
            DnnError::Infer(s) => write!(f, "shape inference failed: {s}"),
            DnnError::ValueError(s) => write!(f, "value error: {s}"),
            DnnError::Graph(s) => write!(f, "graph error: {s}"),
            DnnError::Device(s) => write!(f, "device error: {s}"),
            DnnError::UnexpectedEof => write!(f, "unexpected end of buffer"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DnnError {}

/// Convenience result alias.
pub type Result<T> = core::result::Result<T, DnnError>;
