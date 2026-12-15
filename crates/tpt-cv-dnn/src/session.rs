// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Session`: an owned, compiled model bound to a compute backend, with a
//! simple `run` API keyed by input/output names.

use crate::backend::{select_backend, Backend};
use crate::error::Result;
use crate::graph::Graph;
use crate::onnx::{self, ModelProto};
use crate::tensor::Tensor;
use alloc::string::String;
use alloc::vec::Vec;

/// A compiled model ready to execute.
pub struct Session {
    graph: Graph,
    backend: alloc::boxed::Box<dyn Backend>,
    model: ModelProto,
}

impl Session {
    /// Load and compile a model from raw ONNX bytes (e.g. a `.onnx` file).
    pub fn from_bytes(bytes: &[u8]) -> Result<Session> {
        Self::from_bytes_with_backend(bytes, select_backend())
    }

    /// Load with an explicit backend (e.g. [`CpuBackend`](crate::CpuBackend),
    /// or `TptMatrixBackend` when the `gpu` feature is enabled).
    pub fn from_bytes_with_backend(
        bytes: &[u8],
        backend: alloc::boxed::Box<dyn Backend>,
    ) -> Result<Session> {
        let model = onnx::parse_model(bytes)?;
        let graph = Graph::from_model(&model)?;
        Ok(Session {
            graph,
            backend,
            model,
        })
    }

    /// Build a session from an already-parsed model.
    pub fn from_model(model: ModelProto) -> Result<Session> {
        let graph = Graph::from_model(&model)?;
        Ok(Session {
            graph,
            backend: select_backend(),
            model,
        })
    }

    /// The ONNX IR version the model was written against.
    pub fn ir_version(&self) -> i64 {
        self.model.ir_version
    }

    /// Names of the graph inputs (in declaration order, excluding weights).
    pub fn input_names(&self) -> &[String] {
        &self.graph.inputs
    }

    /// Names of the graph outputs (in declaration order).
    pub fn output_names(&self) -> &[String] {
        &self.graph.outputs
    }

    /// The backend this session is bound to.
    pub fn backend_name(&self) -> &str {
        self.backend.name()
    }

    /// Run inference with named inputs; returns graph outputs in order.
    pub fn run(&self, inputs: &[(String, Tensor)]) -> Result<Vec<Tensor>> {
        for name in &self.graph.inputs {
            if !inputs.iter().any(|(n, _)| n == name) {
                return Err(crate::error::DnnError::Graph("missing required input"));
            }
        }
        self.backend.execute(&self.graph, inputs)
    }

    /// Borrow the underlying graph (used by benchmarks and backends).
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
}

#[cfg(feature = "std")]
impl Session {
    /// Load a model from a file path (requires the `std` feature).
    pub fn from_file(path: &str) -> Result<Session> {
        let bytes =
            std::fs::read(path).map_err(|_| crate::error::DnnError::InvalidModel("file read"))?;
        Self::from_bytes(&bytes)
    }
}

#[cfg(all(test, feature = "std", feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn from_bytes_rejects_garbage() {
        // Not a valid protobuf ONNX payload.
        assert!(Session::from_bytes(&[0xff, 0xff, 0xff, 0x00]).is_err());
    }

    #[test]
    fn from_bytes_rejects_truncated_header() {
        // A plausible field tag but the buffer ends mid-message.
        assert!(Session::from_bytes(&[0x08]).is_err());
    }

    #[test]
    fn from_file_missing_path_is_an_error() {
        assert!(Session::from_file("definitely/not/a/real/model.onnx").is_err());
    }
}
