// SPDX-License-Identifier: MIT OR Apache-2.0

//! Compute backends. The CPU backend executes the graph directly; the optional
//! `tpt-matrix` GPU backend (feature `gpu`) dispatches compute-shader kernels and
//! falls back to the CPU path for unsupported operators.

use crate::error::Result;
use crate::graph::Graph;
use crate::tensor::Tensor;
use alloc::string::String;
use alloc::vec::Vec;

/// A device capable of executing an inference graph.
pub trait Backend: Send + Sync {
    /// Human-readable backend name (`"cpu"`, `"tpt-matrix:..."`).
    fn name(&self) -> &str;
    /// Run the graph, returning the outputs in declared order.
    fn execute(&self, graph: &Graph, inputs: &[(String, Tensor)]) -> Result<Vec<Tensor>>;
}

/// The default scalar/SIMD CPU backend.
pub struct CpuBackend;

impl CpuBackend {
    /// Create a new CPU backend.
    pub fn new() -> Self {
        CpuBackend
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        CpuBackend::new()
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }
    fn execute(&self, graph: &Graph, inputs: &[(String, Tensor)]) -> Result<Vec<Tensor>> {
        graph.execute_cpu(inputs)
    }
}

#[cfg(all(feature = "gpu", not(feature = "real-gpu")))]
mod tpt_matrix_fallback;
#[cfg(all(feature = "gpu", not(feature = "real-gpu")))]
pub use tpt_matrix_fallback::TptMatrixBackend;

#[cfg(feature = "real-gpu")]
mod tpt_matrix_real;
#[cfg(feature = "real-gpu")]
pub use tpt_matrix_real::TptMatrixBackend;

/// Select the best available backend: a GPU adapter when the `gpu` feature is
/// enabled and one is present, otherwise the CPU backend.
pub fn select_backend() -> alloc::boxed::Box<dyn Backend> {
    #[cfg(feature = "gpu")]
    {
        if let Ok(b) = TptMatrixBackend::try_new() {
            return alloc::boxed::Box::new(b);
        }
    }
    alloc::boxed::Box::new(CpuBackend::new())
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::graph::{Graph, GraphNode};
    use crate::tensor::DataType;
    use alloc::collections::BTreeMap;

    /// y = x + w, with `w` an initializer and `x` a runtime input.
    fn add_graph() -> Graph {
        let w = Tensor::from_data(DataType::Float, &[2], vec![10.0, 20.0]).unwrap();
        let mut initializers = BTreeMap::new();
        initializers.insert("w".to_string(), w);
        Graph {
            nodes: vec![GraphNode {
                op: crate::ops::build("Add", &[]).unwrap(),
                inputs: vec!["x".to_string(), "w".to_string()],
                outputs: vec!["y".to_string()],
            }],
            inputs: vec!["x".to_string()],
            outputs: vec!["y".to_string()],
            initializers,
        }
    }

    #[test]
    fn select_backend_returns_a_named_backend() {
        let b = select_backend();
        let name = b.name();
        assert!(!name.is_empty(), "backend must report a name, got `{name}`");
        #[cfg(not(feature = "gpu"))]
        assert_eq!(name, "cpu");
    }

    #[test]
    fn cpu_backend_executes_add() {
        let b = CpuBackend::new();
        assert_eq!(Backend::name(&b), "cpu");
        let g = add_graph();
        let x = Tensor::from_data(DataType::Float, &[2], vec![1.0, 2.0]).unwrap();
        let outs = b.execute(&g, &[("x".to_string(), x)]).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].data(), &[11.0, 22.0]);
    }

    #[test]
    fn cpu_backend_default_matches_new() {
        let b = CpuBackend;
        assert_eq!(Backend::name(&b), "cpu");
    }

    #[test]
    fn cpu_backend_reports_missing_input_as_error() {
        let b = CpuBackend::new();
        let g = add_graph();
        let junk = Tensor::from_data(DataType::Float, &[1], vec![0.0]).unwrap();
        assert!(b.execute(&g, &[("wrong-name".to_string(), junk)]).is_err());
    }
}
