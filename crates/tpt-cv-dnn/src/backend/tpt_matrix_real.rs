// SPDX-License-Identifier: MIT OR Apache-2.0

//! tpt-matrix GPU compute backend, active only with `--features real-gpu`.
//!
//! Drives the same graph IR as the CPU backend and dispatches compute kernels for the dominant
//! operators (activations, convolution, matrix multiply, pooling, batch-norm, softmax). Operators
//! without a GPU kernel (Reshape, Transpose, Concat, Slice, Resize, NMS) are computed on the CPU
//! and uploaded, so the GPU path always agrees with the CPU path.
//!
//! The kernels are GLSL in `shaders/`, compiled offline to SPIR-V with `glslc`
//! (`--target-env=vulkan1.2 -O`) and embedded with `include_bytes!`. They are translations of the
//! earlier WGSL kernels, with the same parameter layout and bounds checks.

use crate::backend::Backend;
use crate::error::{DnnError, Result};
use crate::graph::Graph;
use crate::tensor::Tensor;
use alloc::string::String;
use alloc::vec::Vec;

mod gpu {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::Duration;

    use tpt_matrix::{
        submit, Barrier, BindingKind, CommandPool, ComputePipeline, DescriptorSet, Device, Fence,
        Instance, Resource, ShaderModule, StorageBuffer,
    };

    /// How long one kernel may run before the call fails.
    const TIMEOUT: Duration = Duration::from_secs(30);

    const ELEM_SPV: &[u8] = include_bytes!("../../shaders/elem.spv");
    const POOL_SPV: &[u8] = include_bytes!("../../shaders/pool.spv");
    const BN_SPV: &[u8] = include_bytes!("../../shaders/bn.spv");
    const SOFTMAX_SPV: &[u8] = include_bytes!("../../shaders/softmax.spv");
    const CONV_SPV: &[u8] = include_bytes!("../../shaders/conv.spv");
    const MATMUL_SPV: &[u8] = include_bytes!("../../shaders/matmul.spv");

    /// Maps a tpt-matrix error to the crate's error type. The message is fixed, because
    /// `DnnError::Device` takes a static string.
    fn device_error(_: tpt_matrix::Error) -> DnnError {
        DnnError::Device("tpt-matrix GPU call failed")
    }

    /// A tpt-matrix compute backend. Holds the instance and device, and caches one compute
    /// pipeline per kernel name.
    pub struct TptMatrixBackend {
        _instance: Instance,
        device: Device,
        adapter_name: String,
        pipelines: Mutex<HashMap<&'static str, ComputePipeline>>,
    }

    impl TptMatrixBackend {
        /// Creates the instance and device, returning `Err` if no adapter is available.
        pub fn try_new() -> Result<Self> {
            let instance =
                Instance::new("tpt-cv-dnn").map_err(|_| DnnError::Device("instance failed"))?;
            let adapter = instance
                .select_adapter()
                .map_err(|_| DnnError::Device("no GPU adapter"))?;
            let adapter_name = adapter.name().to_string();
            let device = instance
                .create_device(&adapter)
                .map_err(|_| DnnError::Device("device creation failed"))?;
            Ok(Self {
                _instance: instance,
                device,
                adapter_name,
                pipelines: Mutex::new(HashMap::new()),
            })
        }

        /// The name of the selected GPU adapter.
        pub fn adapter_name(&self) -> &str {
            &self.adapter_name
        }

        /// A storage buffer of at least `len` floats. Buffers are at least 16 bytes, as before.
        fn buffer(&self, len: usize) -> Result<StorageBuffer> {
            let bytes = len
                .checked_mul(4)
                .expect("tensor byte size overflow")
                .max(16);
            StorageBuffer::new(&self.device, bytes as u64).map_err(device_error)
        }

        /// A storage buffer holding `data`.
        fn upload(&self, data: &[f32]) -> Result<StorageBuffer> {
            let mut buf = self.buffer(data.len())?;
            if !data.is_empty() {
                buf.write_f32(data).map_err(device_error)?;
            }
            Ok(buf)
        }

        /// Runs the kernel `name` once, copies `out` into a host-cached readback buffer, waits,
        /// and returns the first `len` floats. The pipeline is built from `spirv` the first time
        /// it is needed.
        ///
        /// Reading the output directly would be slow: device-local memory on discrete GPUs is
        /// write-combined, so CPU reads from it run at tens of MB/s.
        fn dispatch_read(
            &self,
            name: &'static str,
            spirv: &[u8],
            buffers: &[&StorageBuffer],
            workgroups: u32,
            out: &StorageBuffer,
            len: usize,
        ) -> Result<Vec<f32>> {
            if len == 0 {
                return Ok(Vec::new());
            }
            let bytes = (len * 4) as u64;
            let readback =
                StorageBuffer::new_readback(&self.device, bytes.max(16)).map_err(device_error)?;

            let mut cache = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
            if !cache.contains_key(name) {
                let shader = ShaderModule::from_spirv(&self.device, spirv).map_err(device_error)?;
                let kinds = vec![BindingKind::StorageBuffer; buffers.len()];
                let pipeline = ComputePipeline::new(&self.device, &shader, "main", &kinds)
                    .map_err(device_error)?;
                cache.insert(name, pipeline);
            }
            let pipeline = cache
                .get(name)
                .ok_or(DnnError::Device("pipeline not found in cache"))?;
            let resources: Vec<Resource<'_>> =
                buffers.iter().map(|b| Resource::StorageBuffer(b)).collect();
            let set = DescriptorSet::new(pipeline, &resources).map_err(device_error)?;

            let pool = CommandPool::new(&self.device).map_err(device_error)?;
            let mut cb = pool.allocate().map_err(device_error)?;
            cb.record(|r| {
                r.bind_pipeline(pipeline);
                r.bind_descriptor_set(pipeline, &set)?;
                r.dispatch(workgroups, 1, 1);
                r.barrier(Barrier::ComputeToTransfer);
                r.copy_buffer(out, &readback, bytes)?;
                r.barrier(Barrier::TransferToHost);
                Ok(())
            })
            .map_err(device_error)?;
            let fence = Fence::new(&self.device).map_err(device_error)?;
            submit(std::slice::from_mut(&mut cb), &fence).map_err(device_error)?;
            fence.wait(TIMEOUT).map_err(device_error)?;

            let mut result = vec![0f32; len];
            readback.read_f32(&mut result).map_err(device_error)?;
            Ok(result)
        }

        /// Run a single node, choosing GPU or CPU.
        fn run_node(
            &self,
            graph: &Graph,
            i: usize,
            ins: &[&Tensor],
            outs: &mut [Tensor],
        ) -> Result<()> {
            let op_type = graph.nodes[i].op.op_type();
            match op_type {
                "Relu" | "LeakyRelu" | "Sigmoid" => {
                    let mode = if op_type == "Relu" {
                        0.0
                    } else if op_type == "Sigmoid" {
                        1.0
                    } else {
                        2.0
                    };
                    let alpha = if op_type == "LeakyRelu" {
                        graph.nodes[i].op.op_alpha().unwrap_or(0.01)
                    } else {
                        0.0
                    };
                    let params = [mode, alpha];
                    let xb = self.upload(ins[0].data())?;
                    let yb = self.buffer(outs[0].numel())?;
                    let pb = self.upload(&params)?;
                    let out = self.dispatch_read(
                        "elem",
                        ELEM_SPV,
                        &[&xb, &yb, &pb],
                        ins[0].numel().div_ceil(64) as u32,
                        &yb,
                        outs[0].numel(),
                    )?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                // The pool and conv kernels only handle NCHW (rank 4). Other ranks run on the CPU.
                "MaxPool" | "AveragePool" if ins[0].rank() == 4 => {
                    let ((n, c, h, w), (kh, kw), st, pad, oh, ow) = pool_params(graph, i, ins[0]);
                    let params = [
                        n as f32,
                        c as f32,
                        h as f32,
                        w as f32,
                        kh as f32,
                        kw as f32,
                        st as f32,
                        pad as f32,
                        if op_type == "MaxPool" { 0.0 } else { 1.0 },
                        oh as f32,
                        ow as f32,
                    ];
                    let xb = self.upload(ins[0].data())?;
                    let yb = self.buffer(outs[0].numel())?;
                    let pb = self.upload(&params)?;
                    let out = self.dispatch_read(
                        "pool",
                        POOL_SPV,
                        &[&xb, &yb, &pb],
                        outs[0].numel().div_ceil(64) as u32,
                        &yb,
                        outs[0].numel(),
                    )?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                "BatchNormalization" => {
                    let c = ins[0].shape()[1] as f32;
                    let inner: usize = ins[0].shape()[2..].iter().product();
                    let eps = graph.nodes[i].op.op_epsilon().unwrap_or(1e-5);
                    let params = [c, inner as f32, eps];
                    let xb = self.upload(ins[0].data())?;
                    let yb = self.buffer(outs[0].numel())?;
                    let pb = self.upload(&params)?;
                    let sb = self.upload(ins[1].data())?;
                    let bb = self.upload(ins[2].data())?;
                    let mb = self.upload(ins[3].data())?;
                    let vb = self.upload(ins[4].data())?;
                    let out = self.dispatch_read(
                        "bn",
                        BN_SPV,
                        &[&xb, &yb, &pb, &sb, &bb, &mb, &vb],
                        outs[0].numel().div_ceil(64) as u32,
                        &yb,
                        outs[0].numel(),
                    )?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                "Softmax" => {
                    let rank = ins[0].rank();
                    let axis = graph.nodes[i].op.op_axis().unwrap_or(1);
                    let axis = if axis < 0 {
                        (rank as isize + axis) as usize
                    } else {
                        axis as usize
                    }
                    .min(rank.saturating_sub(1));
                    let dim = ins[0].shape()[axis] as f32;
                    let inner: usize = ins[0].shape()[axis + 1..].iter().product();
                    let outer: usize = ins[0].shape()[..axis].iter().product();
                    let groups = outer * inner;
                    let params = [dim, inner as f32];
                    let xb = self.upload(ins[0].data())?;
                    let yb = self.buffer(outs[0].numel())?;
                    let pb = self.upload(&params)?;
                    let out = self.dispatch_read(
                        "softmax",
                        SOFTMAX_SPV,
                        &[&xb, &yb, &pb],
                        groups.div_ceil(64) as u32,
                        &yb,
                        outs[0].numel(),
                    )?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                "Conv" if ins[0].rank() == 4 => {
                    let (st, pad, cin_g, grp, oh, ow) = conv_params(graph, i, ins[0], &outs[0]);
                    let (n, cin, hin, win) = (
                        ins[0].shape()[0],
                        ins[0].shape()[1],
                        ins[0].shape()[2],
                        ins[0].shape()[3],
                    );
                    let w = ins[1];
                    let cout = w.shape()[0];
                    let (kh, kw) = (w.shape()[2], w.shape()[3]);
                    let params = [
                        n as f32,
                        cin as f32,
                        hin as f32,
                        win as f32,
                        cout as f32,
                        kh as f32,
                        kw as f32,
                        pad as f32,
                        st as f32,
                        cin_g as f32,
                        grp as f32,
                        oh as f32,
                        ow as f32,
                    ];
                    let xb = self.upload(ins[0].data())?;
                    let wb = self.upload(w.data())?;
                    let bias_data: Vec<f32> = if ins.len() > 2 {
                        ins[2].data().to_vec()
                    } else {
                        vec![0.0; cout]
                    };
                    let bb = self.upload(&bias_data)?;
                    let yb = self.buffer(outs[0].numel())?;
                    let pb = self.upload(&params)?;
                    let out = self.dispatch_read(
                        "conv",
                        CONV_SPV,
                        &[&xb, &wb, &bb, &yb, &pb],
                        outs[0].numel().div_ceil(64) as u32,
                        &yb,
                        outs[0].numel(),
                    )?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                "MatMul" | "Gemm" => {
                    let (m, k, n, batch) = matmul_params(ins);
                    let params = [m as f32, k as f32, n as f32, batch as f32];
                    let ab = self.upload(ins[0].data())?;
                    let bb = self.upload(ins[1].data())?;
                    let yb = self.buffer(outs[0].numel())?;
                    let pb = self.upload(&params)?;
                    let out = self.dispatch_read(
                        "matmul",
                        MATMUL_SPV,
                        &[&ab, &bb, &yb, &pb],
                        ((batch * m * n).div_ceil(64)) as u32,
                        &yb,
                        outs[0].numel(),
                    )?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                _ => graph.nodes[i].op.run(ins, outs),
            }
        }
    }

    impl Backend for TptMatrixBackend {
        fn name(&self) -> &str {
            "tpt-matrix"
        }
        fn execute(&self, graph: &Graph, inputs: &[(String, Tensor)]) -> Result<Vec<Tensor>> {
            let backend = self;
            graph.execute_with(inputs, |i, ins, outs| backend.run_node(graph, i, ins, outs))
        }
    }

    #[allow(clippy::type_complexity)]
    fn pool_params(
        graph: &Graph,
        i: usize,
        x: &Tensor,
    ) -> (
        (usize, usize, usize, usize),
        (usize, usize),
        usize,
        usize,
        usize,
        usize,
    ) {
        let node = &graph.nodes[i];
        let (kh, kw) = node.op.op_kernel_shape().unwrap_or((1, 1));
        let (st0, st1) = node.op.op_strides().unwrap_or((1, 1));
        let pad = node.op.op_pads().unwrap_or(0);
        let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let oh = (h + 2 * pad - kh) / st0 + 1;
        let ow = (w + 2 * pad - kw) / st1 + 1;
        ((n, c, h, w), (kh, kw), st0, pad, oh, ow)
    }

    fn conv_params(
        graph: &Graph,
        i: usize,
        x: &Tensor,
        out: &Tensor,
    ) -> (usize, usize, usize, usize, usize, usize) {
        let node = &graph.nodes[i];
        let (st0, _st1) = node.op.op_strides().unwrap_or((1, 1));
        let grp = node.op.op_group().unwrap_or(1);
        let pad = node.op.op_pads().unwrap_or(0);
        let cin_g = x.shape()[1] / grp;
        let oh = out.shape()[2];
        let ow = out.shape()[3];
        (st0, pad, cin_g, grp, oh, ow)
    }

    fn matmul_params(ins: &[&Tensor]) -> (usize, usize, usize, usize) {
        let a = ins[0].shape();
        let b = ins[1].shape();
        let a_log = if a.len() == 1 {
            vec![1, a[0]]
        } else {
            a.to_vec()
        };
        let b_log = if b.len() == 1 {
            vec![b[0], 1]
        } else {
            b.to_vec()
        };
        let m = a_log[a_log.len() - 2];
        let k = a_log[a_log.len() - 1];
        let n = b_log[b_log.len() - 1];
        let a_batch: usize = a_log[..a_log.len() - 2].iter().product();
        let b_batch: usize = b_log[..b_log.len() - 2].iter().product();
        let batch = a_batch.max(b_batch).max(1);
        (m, k, n, batch)
    }
}

pub use gpu::TptMatrixBackend;
