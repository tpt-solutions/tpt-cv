// SPDX-License-Identifier: MIT OR Apache-2.0

//! Backend comparison harness (CPU vs GPU), available with the `gpu` feature.

#[cfg(feature = "gpu")]
use crate::backend::{Backend, CpuBackend, WgpuBackend};
#[cfg(feature = "gpu")]
use crate::graph::{Graph, GraphNode};
#[cfg(feature = "gpu")]
use crate::ops::Operator;
#[cfg(feature = "gpu")]
use crate::tensor::Tensor;

/// Result of comparing CPU and GPU execution of the same graph.
#[cfg(feature = "gpu")]
#[derive(Debug)]
pub struct BackendReport {
    /// Name of the GPU adapter used.
    pub adapter: String,
    /// GPU execution time in milliseconds (single call).
    pub gpu_ms: f64,
    /// Maximum absolute difference between CPU and GPU outputs.
    pub max_diff: f32,
}

/// Build a single-Conv graph and run it on the CPU backend and (if available)
/// the GPU backend, returning the timing and the max output difference.
#[cfg(feature = "gpu")]
pub fn compare_backends_conv(
    x: &Tensor,
    w: &Tensor,
    conv: crate::ops::Conv,
) -> crate::error::Result<BackendReport> {
    use std::time::Instant;
    let graph = Graph {
        nodes: vec![GraphNode {
            op: alloc::boxed::Box::new(conv.clone()),
            inputs: alloc::vec!["X".to_string(), "W".to_string()],
            outputs: alloc::vec!["Y".to_string()],
        }],
        inputs: alloc::vec!["X".to_string()],
        outputs: alloc::vec!["Y".to_string()],
        initializers: alloc::collections::BTreeMap::new(),
    };
    let cpu = CpuBackend::new();
    let cpu_out = cpu.execute(
        &graph,
        &[("X".to_string(), x.clone()), ("W".to_string(), w.clone())],
    )?;

    let gpu = WgpuBackend::try_new()?;
    let t0 = Instant::now();
    let gpu_out = gpu.execute(
        &graph,
        &[("X".to_string(), x.clone()), ("W".to_string(), w.clone())],
    )?;
    let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let max_diff = cpu_out[0].max_abs_diff(&gpu_out[0]);
    Ok(BackendReport {
        adapter: gpu.adapter_name().to_string(),
        gpu_ms,
        max_diff,
    })
}
