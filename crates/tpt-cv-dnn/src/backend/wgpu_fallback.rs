// SPDX-License-Identifier: MIT OR Apache-2.0

//! CPU-backed `WgpuBackend` placeholder used when the `gpu` feature is enabled
//! but the real `wgpu` dependency is not linked (see `real-gpu` and
//! `backend/wgpu_real.rs`).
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

/// A `Backend` that reports as `wgpu` but executes on the CPU. Enable
/// `--features real-gpu` (after linking the `wgpu` crate) for an actual GPU
/// device.
pub struct WgpuBackend {
    inner: crate::backend::CpuBackend,
    adapter: String,
}

impl WgpuBackend {
    /// Always succeeds; reports that no GPU adapter is linked.
    pub fn try_new() -> Result<Self> {
        Ok(Self {
            inner: crate::backend::CpuBackend::new(),
            adapter: "cpu-fallback (link `wgpu` + enable `real-gpu` for a device)".to_string(),
        })
    }

    /// Human-readable adapter note.
    pub fn adapter_name(&self) -> &str {
        &self.adapter
    }
}

impl Backend for WgpuBackend {
    fn name(&self) -> &str {
        "wgpu(fallback)"
    }
    fn execute(&self, graph: &Graph, inputs: &[(String, Tensor)]) -> Result<Vec<Tensor>> {
        self.inner.execute(graph, inputs)
    }
}
