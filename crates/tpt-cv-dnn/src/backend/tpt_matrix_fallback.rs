// SPDX-License-Identifier: MIT OR Apache-2.0

//! CPU-backed `TptMatrixBackend` placeholder used when the `gpu` feature is enabled
//! but the real `tpt-matrix` dependency is not linked (see `real-gpu` and
//! `backend/tpt_matrix_real.rs`).
//!
//! This keeps the `Backend` selection API uniform and lets the benchmark
//! harness run without a GPU adapter. It is *not* a GPU implementation; it
//! delegates to the CPU kernels.

use crate::backend::Backend;
use crate::error::Result;
use crate::graph::Graph;
use crate::tensor::Tensor;
use alloc::string::String;
use alloc::vec::Vec;

/// A `Backend` that reports as `tpt-matrix` but executes on the CPU. Enable
/// `--features real-gpu` (after linking the `tpt-matrix` crate) for an actual GPU
/// device.
pub struct TptMatrixBackend {
    inner: crate::backend::CpuBackend,
    adapter: String,
}

impl TptMatrixBackend {
    /// Always succeeds; reports that no GPU adapter is linked.
    pub fn try_new() -> Result<Self> {
        Ok(Self {
            inner: crate::backend::CpuBackend::new(),
            adapter: "cpu-fallback (link `tpt-matrix` + enable `real-gpu` for a device)"
                .to_string(),
        })
    }

    /// Human-readable adapter note.
    pub fn adapter_name(&self) -> &str {
        &self.adapter
    }
}

impl Backend for TptMatrixBackend {
    fn name(&self) -> &str {
        "tpt-matrix(fallback)"
    }
    fn execute(&self, graph: &Graph, inputs: &[(String, Tensor)]) -> Result<Vec<Tensor>> {
        self.inner.execute(graph, inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphNode;
    use crate::tensor::DataType;
    use alloc::boxed::Box;
    use alloc::collections::BTreeMap;
    use alloc::vec;

    /// y = x + w, with `w` an initializer and `x` a runtime input.
    fn add_graph() -> Graph {
        let w = Tensor::from_data(DataType::Float, &[2], vec![10.0, 20.0]).unwrap();
        let mut initializers = BTreeMap::new();
        initializers.insert("w".to_string(), w);
        Graph {
            nodes: vec![GraphNode {
                op: Box::new(crate::ops::build("Add", &[]).unwrap()),
                inputs: vec!["x".to_string(), "w".to_string()],
                outputs: vec!["y".to_string()],
            }],
            inputs: vec!["x".to_string()],
            outputs: vec!["y".to_string()],
            initializers,
        }
    }

    #[test]
    fn try_new_always_succeeds_and_reports_fallback() {
        let b = TptMatrixBackend::try_new().expect("fallback backend always constructs");
        assert_eq!(b.name(), "tpt-matrix(fallback)");
        assert!(
            b.adapter_name().contains("cpu-fallback"),
            "adapter must advertise the fallback: {}",
            b.adapter_name()
        );
    }

    #[test]
    fn execute_delegates_to_cpu_kernels() {
        let b = TptMatrixBackend::try_new().unwrap();
        let g = add_graph();
        let x = Tensor::from_data(DataType::Float, &[2], vec![1.0, 2.0]).unwrap();
        let outs = b.execute(&g, &[("x".to_string(), x)]).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].shape(), &[2]);
        assert_eq!(outs[0].data(), &[11.0, 22.0]);
    }

    #[test]
    fn execute_missing_input_is_an_error() {
        let b = TptMatrixBackend::try_new().unwrap();
        let g = add_graph();
        let other = Tensor::from_data(DataType::Float, &[1], vec![0.0]).unwrap();
        let err = b.execute(&g, &[("z".to_string(), other)]);
        assert!(err.is_err(), "missing required input must fail");
    }
}
