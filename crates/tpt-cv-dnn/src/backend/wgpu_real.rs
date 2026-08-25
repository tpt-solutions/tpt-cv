// SPDX-License-Identifier: MIT OR Apache-2.0

//! Real `wgpu` GPU compute backend, active only with `--features real-gpu`
//! (which requires `wgpu` and `pollster` to be linked as dependencies).
//!
//! Drives the same graph IR as the CPU backend but dispatches compute-shader
//! kernels for the dominant operators (activations, convolution, matrix
//! multiply, pooling, batch-norm, softmax). Operators without a GPU kernel
//! (Reshape, Transpose, Concat, Slice, Resize, NMS) are computed on the CPU
//! and uploaded, so the GPU path always agrees with the CPU path.
//!
//! # Safety of the `f32` → `u8` byte views
//!
//! Several helpers re-interpret an `f32` slice as raw bytes for
//! `queue.write_buffer` via `slice::from_raw_parts(data.as_ptr() as *const u8,
//! data.len() * 4)`. This is sound because `f32` is 4 bytes and has alignment
//! `4 >= 1` (the alignment of `u8`), so the pointer/length are valid for a
//! `u8` view and `len * 4` is the correct byte count. The `len * 4` product is
//! additionally bounded by the tensor size caps enforced in `tensor.rs`
//! (`MAX_TENSOR_ELEMENTS * 4` fits in `usize` even on 32-bit targets), so it
//! cannot overflow.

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

    /// A compiled compute pipeline plus its bind-group layout, cached by name.
    struct Pipeline {
        layout: wgpu::BindGroupLayout,
        module: wgpu::ComputePipeline,
    }

    /// A real `wgpu` compute backend holding the device, queue, and a cache of
    /// compiled compute pipelines keyed by kernel name.
    pub struct WgpuBackend {
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        cache: Mutex<HashMap<String, Pipeline>>,
    }

    impl WgpuBackend {
        /// Initialize a device, returning `Err` if no adapter is available.
        pub fn try_new() -> Result<Self> {
            let (device, queue, adapter_name) = pollster::block_on(Self::init())?;
            Ok(Self {
                device,
                queue,
                adapter_name,
                cache: Mutex::new(HashMap::new()),
            })
        }

        /// The name of the selected GPU adapter.
        pub fn adapter_name(&self) -> &str {
            &self.adapter_name
        }

        async fn init() -> Result<(wgpu::Device, wgpu::Queue, String)> {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    ..Default::default()
                })
                .await
                .ok_or(DnnError::Device("no GPU adapter"))?;
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor::default(), None)
                .await
                .map_err(|_| DnnError::Device("device request failed"))?;
            let name = adapter.get_info().name;
            Ok((device, queue, name))
        }

        fn storage_buf(&self, data: &[f32], _read_write: bool) -> wgpu::Buffer {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (data
                    .len()
                    .checked_mul(4)
                    .expect("tensor byte size overflow"))
                .max(16) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            if !data.is_empty() {
                let bytes = unsafe {
                    core::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
                };
                self.queue.write_buffer(&buf, 0, bytes);
            }
            buf
        }

        fn output_buf(&self, numel: usize) -> wgpu::Buffer {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (numel.checked_mul(4).expect("tensor byte size overflow")).max(16) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        }

        fn params_buf(&self, params: &[f32]) -> wgpu::Buffer {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (params
                    .len()
                    .checked_mul(4)
                    .expect("tensor byte size overflow"))
                .max(16) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if !params.is_empty() {
                let bytes = unsafe {
                    core::slice::from_raw_parts(params.as_ptr() as *const u8, params.len() * 4)
                };
                self.queue.write_buffer(&buf, 0, bytes);
            }
            buf
        }

        fn readback(&self, buf: &wgpu::Buffer, len: usize) -> Result<Vec<f32>> {
            let size = (len.checked_mul(4).expect("tensor byte size overflow")).max(4) as u64;
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
            self.queue.submit([enc.finish()]);
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|_| DnnError::Device("map recv"))?
                .map_err(|_| DnnError::Device("map failed"))?;
            let mapped = slice.get_mapped_range();
            let mut out = vec![0.0f32; len];
            let bytes: &[u8] = &mapped;
            for (i, c) in bytes.chunks_exact(4).enumerate() {
                if i < len {
                    out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            drop(mapped);
            staging.unmap();
            Ok(out)
        }

        fn ensure(&self, name: &str, read_only: &[bool], wgsl: &'static str) {
            if self
                .cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(name)
            {
                return;
            }
            let entries: Vec<wgpu::BindGroupLayoutEntry> = read_only
                .iter()
                .enumerate()
                .map(|(b, ro)| wgpu::BindGroupLayoutEntry {
                    binding: b as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: *ro },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            let layout = self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &entries,
                });
            let module_src = wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(wgsl)),
            };
            let module = self.device.create_shader_module(module_src);
            let module = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: Some(&self.device.create_pipeline_layout(
                        &wgpu::PipelineLayoutDescriptor {
                            label: None,
                            bind_group_layouts: &[&layout],
                            push_constant_ranges: &[],
                        },
                    )),
                    compilation_options: Default::default(),
                    module: &module,
                    entry_point: "main",
                });
            self.cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(name.to_string(), Pipeline { layout, module });
        }

        fn dispatch_cached(
            &self,
            name: &str,
            buffers: &[&wgpu::Buffer],
            workgroups: u32,
        ) -> Result<()> {
            let cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let pipeline = cache
                .get(name)
                .ok_or(DnnError::Device("pipeline not found in cache"))?;
            let entries: Vec<wgpu::BindGroupEntry> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: b,
                        offset: 0,
                        size: None,
                    }),
                })
                .collect();
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.layout,
                entries: &entries,
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&pipeline.module);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            self.queue.submit([enc.finish()]);
            Ok(())
        }

        const ELEM_WGSL: &'static str = "@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&inp)) { return; }
  var v = inp[i];
  let mode = params[0];
  if (mode < 0.5) { v = max(v, 0.0); }
  else if (mode < 1.5) { v = 1.0 / (1.0 + exp(-v)); }
  else { if (v < 0.0) { v = params[1] * v; } }
  outp[i] = v;
}";

        const POOL_WGSL: &'static str = "@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> P: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let n = u32(P[0]); let c = u32(P[1]); let h = u32(P[2]); let w = u32(P[3]);
  let kh = u32(P[4]); let kw = u32(P[5]); let st = u32(P[6]); let pad = u32(P[7]); let mode = P[8];
  let oh = u32(P[9]); let ow = u32(P[10]);
  if (idx >= n * c * oh * ow) { return; }
  let ow_i = idx % ow; let t1 = idx / ow;
  let oh_i = t1 % oh; let t2 = t1 / oh;
  let ch = t2 % c; let bn = t2 / c;
  var acc = 0.0; var cnt = 0.0; var mx = -3.0e38;
  for (var ky: u32 = 0u; ky < kh; ky = ky + 1u) {
    let yy = i32(oh_i * st) + i32(ky) - i32(pad);
    if (yy < 0 || yy >= i32(h)) { continue; }
    for (var kx: u32 = 0u; kx < kw; kx = kx + 1u) {
      let xx = i32(ow_i * st) + i32(kx) - i32(pad);
      if (xx < 0 || xx >= i32(w)) { continue; }
      let v = x[(bn * c + ch) * (h * w) + u32(yy) * w + u32(xx)];
      if (mode < 0.5) { mx = max(mx, v); } else { acc = acc + v; cnt = cnt + 1.0; }
    }
  }
  if (mode < 0.5) { y[idx] = mx; } else { y[idx] = select(0.0, acc / cnt, cnt > 0.0); }
}";

        const BN_WGSL: &'static str = "@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> P: array<f32>;
@group(0) @binding(3) var<storage, read> scale: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read> mean: array<f32>;
@group(0) @binding(6) var<storage, read> varr: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&x)) { return; }
  let c = u32(P[0]);
  let inner = u32(P[1]);
  let ch = (i / inner) % c;
  let s = scale[ch]; let b = bias[ch]; let m = mean[ch]; let v = varr[ch];
  let eps = P[2];
  y[i] = (x[i] - m) / sqrt(v + eps) * s + b;
}";

        const SOFTMAX_WGSL: &'static str = "@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> P: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  let dim = u32(P[0]); let inner = u32(P[1]);
  let base = g * dim * inner;
  var mx = -3.0e38;
  for (var d: u32 = 0u; d < dim; d = d + 1u) { mx = max(mx, x[base + d * inner]); }
  var sum = 0.0;
  for (var d: u32 = 0u; d < dim; d = d + 1u) { let e = exp(x[base + d * inner] - mx); y[base + d * inner] = e; sum = sum + e; }
  for (var d: u32 = 0u; d < dim; d = d + 1u) { y[base + d * inner] = y[base + d * inner] / sum; }
}";

        const CONV_WGSL: &'static str = "@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> P: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let n = u32(P[0]); let cin = u32(P[1]); let hin = u32(P[2]); let win = u32(P[3]);
  let cout = u32(P[4]); let kh = u32(P[5]); let kw = u32(P[6]); let pad = u32(P[7]); let st = u32(P[8]);
  let cin_g = u32(P[9]); let grp = u32(P[10]);
  let oh = u32(P[11]); let ow = u32(P[12]);
  if (idx >= n * cout * oh * ow) { return; }
  let ow_i = idx % ow; let t1 = idx / ow;
  let oh_i = t1 % oh; let t2 = t1 / oh;
  let oc = t2 % cout; let bn = t2 / cout;
  let g = oc / (cout / grp);
  let oc_in_g = oc % (cout / grp);
  var acc = 0.0;
  for (var ic: u32 = 0u; ic < cin_g; ic = ic + 1u) {
    let xc = g * cin_g + ic;
    for (var ky: u32 = 0u; ky < kh; ky = ky + 1u) {
      let yy = i32(oh_i * st) + i32(ky) - i32(pad);
      if (yy < 0 || yy >= i32(hin)) { continue; }
      for (var kx: u32 = 0u; kx < kw; kx = kx + 1u) {
        let xx = i32(ow_i * st) + i32(kx) - i32(pad);
        if (xx < 0 || xx >= i32(win)) { continue; }
        let xv = x[(bn * cin + xc) * (hin * win) + u32(yy) * win + u32(xx)];
        let wv = w[(oc * cin_g + ic) * (kh * kw) + ky * kw + kx];
        acc = acc + xv * wv;
      }
    }
  }
  y[idx] = acc + bias[oc];
}";

        const MATMUL_WGSL: &'static str = "@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> P: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let m = u32(P[0]); let k = u32(P[1]); let n = u32(P[2]); let batch = u32(P[3]);
  if (idx >= batch * m * n) { return; }
  let row = (idx / n) % m;
  let col = idx % n;
  let bi = idx / (m * n);
  var acc = 0.0;
  for (var p: u32 = 0u; p < k; p = p + 1u) {
    let av = a[bi * m * k + row * k + p];
    let bv = b[bi * k * n + p * n + col];
    acc = acc + av * bv;
  }
  y[idx] = acc;
}";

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
                    let xb = self.storage_buf(ins[0].data(), false);
                    let yb = self.output_buf(outs[0].numel());
                    let pb = self.params_buf(&params);
                    self.ensure("elem", &[true, false, true], Self::ELEM_WGSL);
                    self.dispatch_cached(
                        "elem",
                        &[&xb, &yb, &pb],
                        ins[0].numel().div_ceil(64) as u32,
                    );
                    let out = self.readback(&yb, outs[0].numel())?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                "MaxPool" | "AveragePool" => {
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
                    let xb = self.storage_buf(ins[0].data(), false);
                    let yb = self.output_buf(outs[0].numel());
                    let pb = self.params_buf(&params);
                    self.ensure("pool", &[true, false, true], Self::POOL_WGSL);
                    self.dispatch_cached(
                        "pool",
                        &[&xb, &yb, &pb],
                        outs[0].numel().div_ceil(64) as u32,
                    );
                    let out = self.readback(&yb, outs[0].numel())?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                "BatchNormalization" => {
                    let c = ins[0].shape()[1] as f32;
                    let inner: usize = ins[0].shape()[2..].iter().product();
                    let eps = graph.nodes[i].op.op_epsilon().unwrap_or(1e-5);
                    let params = [c, inner as f32, eps];
                    let xb = self.storage_buf(ins[0].data(), false);
                    let yb = self.output_buf(outs[0].numel());
                    let pb = self.params_buf(&params);
                    let sb = self.storage_buf(ins[1].data(), false);
                    let bb = self.storage_buf(ins[2].data(), false);
                    let mb = self.storage_buf(ins[3].data(), false);
                    let vb = self.storage_buf(ins[4].data(), false);
                    self.ensure(
                        "bn",
                        &[true, false, true, true, true, true, true],
                        Self::BN_WGSL,
                    );
                    self.dispatch_cached(
                        "bn",
                        &[&xb, &yb, &pb, &sb, &bb, &mb, &vb],
                        outs[0].numel().div_ceil(64) as u32,
                    );
                    let out = self.readback(&yb, outs[0].numel())?;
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
                    let xb = self.storage_buf(ins[0].data(), false);
                    let yb = self.output_buf(outs[0].numel());
                    let pb = self.params_buf(&params);
                    self.ensure("softmax", &[true, false, true], Self::SOFTMAX_WGSL);
                    self.dispatch_cached("softmax", &[&xb, &yb, &pb], groups.div_ceil(64) as u32);
                    let out = self.readback(&yb, outs[0].numel())?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                "Conv" => {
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
                    let xb = self.storage_buf(ins[0].data(), false);
                    let wb = self.storage_buf(w.data(), false);
                    let bias_data: Vec<f32> = if ins.len() > 2 {
                        ins[2].data().to_vec()
                    } else {
                        vec![0.0; cout]
                    };
                    let bb = self.storage_buf(&bias_data, false);
                    let yb = self.output_buf(outs[0].numel());
                    let pb = self.params_buf(&params);
                    self.ensure("conv", &[true, true, true, false, true], Self::CONV_WGSL);
                    self.dispatch_cached(
                        "conv",
                        &[&xb, &wb, &bb, &yb, &pb],
                        outs[0].numel().div_ceil(64) as u32,
                    );
                    let out = self.readback(&yb, outs[0].numel())?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                "MatMul" | "Gemm" => {
                    let (m, k, n, batch) = matmul_params(ins);
                    let params = [m as f32, k as f32, n as f32, batch as f32];
                    let ab = self.storage_buf(ins[0].data(), false);
                    let bb = self.storage_buf(ins[1].data(), false);
                    let yb = self.output_buf(outs[0].numel());
                    let pb = self.params_buf(&params);
                    self.ensure("matmul", &[true, true, false, true], Self::MATMUL_WGSL);
                    self.dispatch_cached(
                        "matmul",
                        &[&ab, &bb, &yb, &pb],
                        ((batch * m * n).div_ceil(64)) as u32,
                    );
                    let out = self.readback(&yb, outs[0].numel())?;
                    outs[0].data_mut().copy_from_slice(&out);
                    Ok(())
                }
                _ => graph.nodes[i].op.run(ins, outs),
            }
        }
    }

    impl Backend for WgpuBackend {
        fn name(&self) -> &str {
            "wgpu"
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

pub use gpu::WgpuBackend;
