// SPDX-License-Identifier: MIT OR Apache-2.0

//! Compute backends. The CPU backend executes the graph directly; the optional
//! `wgpu` GPU backend (feature `gpu`) dispatches compute-shader kernels and
//! falls back to the CPU path for unsupported operators.

use crate::error::Result;
use crate::graph::Graph;
use crate::tensor::Tensor;
use alloc::string::String;
use alloc::vec::Vec;

/// A device capable of executing an inference graph.
pub trait Backend: Send + Sync {
    /// Human-readable backend name (`"cpu"`, `"wgpu:..."`).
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
mod wgpu_fallback;
#[cfg(all(feature = "gpu", not(feature = "real-gpu")))]
pub use wgpu_fallback::WgpuBackend;

#[cfg(feature = "real-gpu")]
mod wgpu_real;
#[cfg(feature = "real-gpu")]
pub use wgpu_real::WgpuBackend;

/// Select the best available backend: a GPU adapter when the `gpu` feature is
/// enabled and one is present, otherwise the CPU backend.
pub fn select_backend() -> alloc::boxed::Box<dyn Backend> {
    #[cfg(feature = "gpu")]
    {
        if let Ok(b) = WgpuBackend::try_new() {
            return alloc::boxed::Box::new(b);
        }
    }
    alloc::boxed::Box::new(CpuBackend::new())
}
