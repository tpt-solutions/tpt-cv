// SPDX-License-Identifier: MIT OR Apache-2.0

//! Operator kernels for the supported ONNX subset, implemented CPU-first with
//! an optional `portable-simd` fast path (nightly only; scalar fallback always
//! present). Each kernel implements [`Operator`] so the graph executor can
//! treat them uniformly.

use crate::error::{DnnError, Result};
use crate::onnx::Attribute;
use crate::tensor::{validate_shape, Tensor};
use alloc::vec::Vec;

/// A single graph node's compute + shape-inference behavior.
pub trait Operator: Send + Sync {
    /// The ONNX op type this kernel implements.
    fn op_type(&self) -> &'static str;

    /// Static shape inference. `inputs` are `Some(shape)` for known inputs
    /// (initializers or already-computed tensors) and `None` for dynamic ones.
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>>;

    /// Execute on CPU, writing into preallocated `outputs` (sized by `infer`).
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()>;

    // Attribute accessors used by the GPU backend to reconstruct kernel
    // parameters. Default to "unknown" so callers fall back to CPU.
    /// Operator-specific scalar parameter, surfaced for the GPU backend.
    /// Returns `None` by default.
    fn op_alpha(&self) -> Option<f32> {
        None
    }
    /// Numerical stability epsilon (e.g. `BatchNormalization`).
    /// Returns `None` by default.
    fn op_epsilon(&self) -> Option<f32> {
        None
    }
    /// Reduction/softmax axis as a signed index. Returns `None` by default.
    fn op_axis(&self) -> Option<isize> {
        None
    }
    /// Convolution/pooling kernel shape `(height, width)`. Returns `None`.
    fn op_kernel_shape(&self) -> Option<(usize, usize)> {
        None
    }
    /// Convolution/pooling strides `(height, width)`. Returns `None` by default.
    fn op_strides(&self) -> Option<(usize, usize)> {
        None
    }
    /// Leading padding amount. Returns `None` by default.
    fn op_pads(&self) -> Option<usize> {
        None
    }
    /// Grouped-convolution group count. Returns `None` by default.
    fn op_group(&self) -> Option<usize> {
        None
    }
    /// Auto-pad mode string (e.g. `"SAME_UPPER"`). Empty by default.
    fn op_auto_pad(&self) -> alloc::string::String {
        alloc::string::String::new()
    }
}

fn attr<'a>(attrs: &'a [Attribute], name: &str) -> Option<&'a Attribute> {
    attrs.iter().find(|a| a.name == name)
}

fn attr_int(attrs: &[Attribute], name: &str, default: i64) -> i64 {
    // ONNX exporters may serialize a scalar-int attribute (e.g. Softmax
    // `axis`) as either an `int64` (`i`, field 2) or a `float` (`f`, field 3);
    // exactly one value field is ever set per attribute, so fall back to the
    // float when the int is unset.
    match attr(attrs, name) {
        Some(a) => {
            if a.i != 0 {
                a.i
            } else {
                a.f as i64
            }
        }
        None => default,
    }
}

fn attr_float(attrs: &[Attribute], name: &str, default: f32) -> f32 {
    attr(attrs, name).map(|a| a.f).unwrap_or(default)
}

fn attr_str(attrs: &[Attribute], name: &str, default: &str) -> alloc::string::String {
    attr(attrs, name)
        .map(|a| a.s.clone())
        .unwrap_or_else(|| default.to_string())
}

fn attr_ints(attrs: &[Attribute], name: &str) -> Vec<i64> {
    attr(attrs, name)
        .map(|a| a.ints.clone())
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

/// Rectified Linear Unit activation: `max(0, x)`.
pub struct Relu;
impl Operator for Relu {
    fn op_type(&self) -> &'static str {
        "Relu"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("Relu input"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        for (o, &v) in outputs[0]
            .data_mut()
            .iter_mut()
            .zip(inputs[0].data().iter())
        {
            *o = if v > 0.0 { v } else { 0.0 };
        }
        Ok(())
    }
}

/// Leaky ReLU activation: `x` if `x > 0`, else `alpha * x`.
pub struct LeakyRelu {
    alpha: f32,
}
impl LeakyRelu {
    /// Build a LeakyRelu from parsed ONNX attributes (`alpha`, default 0.01).
    pub fn new(attrs: &[Attribute]) -> Self {
        LeakyRelu {
            alpha: attr_float(attrs, "alpha", 0.01),
        }
    }
}
impl Operator for LeakyRelu {
    fn op_type(&self) -> &'static str {
        "LeakyRelu"
    }
    fn op_alpha(&self) -> Option<f32> {
        Some(self.alpha)
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("LeakyRelu input"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        for (o, &v) in outputs[0]
            .data_mut()
            .iter_mut()
            .zip(inputs[0].data().iter())
        {
            *o = if v > 0.0 { v } else { self.alpha * v };
        }
        Ok(())
    }
}

/// Logistic sigmoid activation: `1 / (1 + exp(-x))`.
pub struct Sigmoid;
impl Operator for Sigmoid {
    fn op_type(&self) -> &'static str {
        "Sigmoid"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("Sigmoid input"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        for (o, &v) in outputs[0]
            .data_mut()
            .iter_mut()
            .zip(inputs[0].data().iter())
        {
            *o = 1.0 / (1.0 + (-v).exp());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 2D convolution (NCHW)
// ---------------------------------------------------------------------------

/// 2D convolution (NCHW) kernel, with grouped/depthwise and dilation support.
#[derive(Clone)]
pub struct Conv {
    kernel_shape: Vec<usize>,
    strides: Vec<usize>,
    pads: Vec<usize>,
    dilations: Vec<usize>,
    group: usize,
    auto_pad: alloc::string::String,
}

impl Conv {
    /// Build a convolution kernel from parsed ONNX attributes.
    pub fn new(attrs: &[Attribute]) -> Result<Self> {
        let kernel_shape = if let Some(a) = attr(attrs, "kernel_shape") {
            a.ints_usize()
        } else {
            return Err(DnnError::Unsupported("Conv requires kernel_shape"));
        };
        let strides = if let Some(a) = attr(attrs, "strides") {
            a.ints_usize()
        } else {
            vec![1, 1]
        };
        let dilations = if let Some(a) = attr(attrs, "dilations") {
            a.ints_usize()
        } else {
            vec![1, 1]
        };
        let auto_pad = attr_str(attrs, "auto_pad", "");
        let pads = if let Some(a) = attr(attrs, "pads") {
            a.ints_usize()
        } else {
            vec![0, 0, 0, 0]
        };
        let group = attr_int(attrs, "group", 1) as usize;
        if kernel_shape.len() != 2 {
            return Err(DnnError::Unsupported("Conv requires 2-D kernel_shape"));
        }
        if strides.len() != 2 {
            return Err(DnnError::Unsupported("Conv requires 2-D strides"));
        }
        if dilations.len() != 2 {
            return Err(DnnError::Unsupported("Conv requires 2-D dilations"));
        }
        if kernel_shape.contains(&0) {
            return Err(DnnError::ValueError("Conv kernel dimension must be > 0"));
        }
        if strides.contains(&0) {
            return Err(DnnError::ValueError("Conv strides must be > 0"));
        }
        if dilations.contains(&0) {
            return Err(DnnError::ValueError("Conv dilations must be > 0"));
        }
        if group == 0 {
            return Err(DnnError::ValueError("Conv group must be > 0"));
        }
        Ok(Conv {
            kernel_shape,
            strides,
            pads,
            dilations,
            group,
            auto_pad,
        })
    }

    fn pad(&self, in_size: usize, k: usize, d: usize, dim_index: usize) -> (usize, usize) {
        if !self.auto_pad.is_empty() && self.auto_pad != "NOTSET" {
            let out = (in_size + k - 1) / self.strides[dim_index] + 1;
            let total_pad =
                ((out - 1) * self.strides[dim_index] + (k - 1) * d + 1).saturating_sub(in_size);
            let p0 = total_pad / 2;
            let p1 = total_pad - p0;
            return (p0, p1);
        }
        // Explicit pads: [x_begin, y_begin, x_end, y_end]
        let p = if self.pads.len() == 4 {
            self.pads.clone()
        } else if self.pads.len() == 2 {
            vec![self.pads[0], self.pads[1], self.pads[0], self.pads[1]]
        } else {
            vec![0, 0, 0, 0]
        };
        (p[dim_index], p[dim_index + 2])
    }
}

impl Operator for Conv {
    fn op_type(&self) -> &'static str {
        "Conv"
    }
    fn op_kernel_shape(&self) -> Option<(usize, usize)> {
        Some((self.kernel_shape[0], self.kernel_shape[1]))
    }
    fn op_strides(&self) -> Option<(usize, usize)> {
        Some((self.strides[0], self.strides[1]))
    }
    fn op_pads(&self) -> Option<usize> {
        Some(self.pads.first().copied().unwrap_or(0))
    }
    fn op_group(&self) -> Option<usize> {
        Some(self.group)
    }
    fn op_auto_pad(&self) -> alloc::string::String {
        self.auto_pad.clone()
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs[0].clone().ok_or(DnnError::Infer("Conv X"))?;
        let w = inputs[1].clone().ok_or(DnnError::Infer("Conv W"))?;
        let (n, _c_in, hin, win) = (x[0], x[1], x[2], x[3]);
        let c_out = w[0];
        let k_h = self.kernel_shape[0];
        let k_w = self.kernel_shape[1];
        let (pt, pb) = self.pad(hin, k_h, self.dilations[0], 0);
        let (pl, pr) = self.pad(win, k_w, self.dilations[1], 1);
        let kern_h = self.dilations[0]
            .checked_mul(
                k_h.checked_sub(1)
                    .ok_or(DnnError::ValueError("Conv bad kernel"))?,
            )
            .ok_or(DnnError::ShapeMismatch("Conv dilation overflow"))?;
        let kern_w = self.dilations[1]
            .checked_mul(
                k_w.checked_sub(1)
                    .ok_or(DnnError::ValueError("Conv bad kernel"))?,
            )
            .ok_or(DnnError::ShapeMismatch("Conv dilation overflow"))?;
        let padded_h = hin
            .checked_add(pt)
            .and_then(|v| v.checked_add(pb))
            .ok_or(DnnError::ShapeMismatch("Conv padded height overflow"))?;
        let padded_w = win
            .checked_add(pl)
            .and_then(|v| v.checked_add(pr))
            .ok_or(DnnError::ShapeMismatch("Conv padded width overflow"))?;
        let num_h = padded_h
            .checked_sub(kern_h)
            .and_then(|v| v.checked_sub(1))
            .ok_or(DnnError::ShapeMismatch("Conv output height underflow"))?;
        let num_w = padded_w
            .checked_sub(kern_w)
            .and_then(|v| v.checked_sub(1))
            .ok_or(DnnError::ShapeMismatch("Conv output width underflow"))?;
        let out_h = num_h / self.strides[0] + 1;
        let out_w = num_w / self.strides[1] + 1;
        let shape = vec![n, c_out, out_h, out_w];
        validate_shape(&shape)?;
        Ok(vec![shape])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let w = inputs[1];
        let bias = inputs.get(2).map(|t| t.data());
        let (n, c_in, h, win) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let c_out = w.shape()[0];
        let k_h = self.kernel_shape[0];
        let k_w = self.kernel_shape[1];
        let group = self.group;
        if !c_in.is_multiple_of(group) || !c_out.is_multiple_of(group) {
            return Err(DnnError::ShapeMismatch(
                "Conv group does not divide input/output channels",
            ));
        }
        let c_in_g = c_in / group;
        let expected_w = c_out * c_in_g * k_h * k_w;
        if w.numel() != expected_w {
            return Err(DnnError::ShapeMismatch("Conv weight shape mismatch"));
        }
        if let Some(b) = bias {
            if b.len() != c_out {
                return Err(DnnError::ShapeMismatch("Conv bias length mismatch"));
            }
        }
        let (pt, _pb) = self.pad(h, k_h, self.dilations[0], 0);
        let (pl, _pr) = self.pad(win, k_w, self.dilations[1], 1);
        let out_h = outputs[0].shape()[2];
        let out_w = outputs[0].shape()[3];
        let xd = x.data();
        let wd = inputs[1].data();
        let od = outputs[0].data_mut();

        for bn in 0..n {
            for g in 0..group {
                let in_off = g * c_in_g;
                let out_off = g * (c_out / group);
                for oc in 0..(c_out / group) {
                    let wt_base = (out_off + oc) * (c_in_g * k_h * k_w);
                    for oh in 0..out_h {
                        let sh = oh as isize * self.strides[0] as isize - pt as isize;
                        for ow in 0..out_w {
                            let sw = ow as isize * self.strides[1] as isize - pl as isize;
                            let mut acc = 0.0f32;
                            for ic in 0..c_in_g {
                                let xc = in_off + ic;
                                for ky in 0..k_h {
                                    let y = sh + ky as isize * self.dilations[0] as isize;
                                    if y < 0 || y >= h as isize {
                                        continue;
                                    }
                                    let y = y as usize;
                                    for kx in 0..k_w {
                                        let xx = sw + kx as isize * self.dilations[1] as isize;
                                        if xx < 0 || xx >= win as isize {
                                            continue;
                                        }
                                        let xx = xx as usize;
                                        let xv = xd[((bn * c_in + xc) * h + y) * win + xx];
                                        let wv = wd[wt_base + (ic * k_h + ky) * k_w + kx];
                                        acc += xv * wv;
                                    }
                                }
                            }
                            if let Some(b) = bias {
                                acc += b[out_off + oc];
                            }
                            let idx = ((bn * c_out + (out_off + oc)) * out_h + oh) * out_w + ow;
                            od[idx] = acc;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Pooling (Max/Average), 2D NCHW
// ---------------------------------------------------------------------------

/// 2D pooling (max or average) kernel over NCHW tensors.
pub struct Pool {
    op: PoolKind,
    kernel_shape: Vec<usize>,
    strides: Vec<usize>,
    pads: Vec<usize>,
    auto_pad: alloc::string::String,
    ceil_mode: usize,
}

/// The pooling reduction applied by [`Pool`].
#[derive(Clone, Copy)]
pub enum PoolKind {
    /// Maximum over the window.
    Max,
    /// Arithmetic mean over the window.
    Average,
}

impl Pool {
    /// Build a pooling kernel of the given `kind` from parsed ONNX attributes.
    pub fn new(kind: PoolKind, attrs: &[Attribute]) -> Result<Self> {
        let kernel_shape = attr(attrs, "kernel_shape")
            .map(|a| a.ints_usize())
            .ok_or(DnnError::Unsupported("Pool requires kernel_shape"))?;
        let strides = attr(attrs, "strides")
            .map(|a| a.ints_usize())
            .unwrap_or_else(|| vec![1, 1]);
        let pads = attr(attrs, "pads")
            .map(|a| a.ints_usize())
            .unwrap_or_else(|| vec![0, 0, 0, 0]);
        let auto_pad = attr_str(attrs, "auto_pad", "");
        let ceil_mode = attr_int(attrs, "ceil_mode", 0) as usize;
        if kernel_shape.len() != 2 {
            return Err(DnnError::Unsupported("Pool requires 2-D kernel_shape"));
        }
        if strides.len() != 2 {
            return Err(DnnError::Unsupported("Pool requires 2-D strides"));
        }
        if kernel_shape.contains(&0) {
            return Err(DnnError::ValueError("Pool kernel dimension must be > 0"));
        }
        if strides.contains(&0) {
            return Err(DnnError::ValueError("Pool strides must be > 0"));
        }
        Ok(Pool {
            op: kind,
            kernel_shape,
            strides,
            pads,
            auto_pad,
            ceil_mode,
        })
    }
}

impl Operator for Pool {
    fn op_type(&self) -> &'static str {
        match self.op {
            PoolKind::Max => "MaxPool",
            PoolKind::Average => "AveragePool",
        }
    }
    fn op_kernel_shape(&self) -> Option<(usize, usize)> {
        Some((self.kernel_shape[0], self.kernel_shape[1]))
    }
    fn op_strides(&self) -> Option<(usize, usize)> {
        Some((self.strides[0], self.strides[1]))
    }
    fn op_pads(&self) -> Option<usize> {
        Some(self.pads.first().copied().unwrap_or(0))
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs[0].clone().ok_or(DnnError::Infer("Pool X"))?;
        let (n, c, h, w) = (x[0], x[1], x[2], x[3]);
        let k_h = self.kernel_shape[0];
        let k_w = self.kernel_shape[1];
        let (pt, pb) = self.pad(h, k_h, 0);
        let (pl, pr) = self.pad(w, k_w, 1);
        let padded_h = h
            .checked_add(pt)
            .and_then(|v| v.checked_add(pb))
            .ok_or(DnnError::ShapeMismatch("Pool padded height overflow"))?;
        let padded_w = w
            .checked_add(pl)
            .and_then(|v| v.checked_add(pr))
            .ok_or(DnnError::ShapeMismatch("Pool padded width overflow"))?;
        let num_h = padded_h
            .checked_sub(k_h)
            .ok_or(DnnError::ShapeMismatch("Pool output height underflow"))?;
        let num_w = padded_w
            .checked_sub(k_w)
            .ok_or(DnnError::ShapeMismatch("Pool output width underflow"))?;
        let out_h = if self.ceil_mode == 1 {
            num_h.div_ceil(self.strides[0]) + 1
        } else {
            num_h / self.strides[0] + 1
        };
        let out_w = if self.ceil_mode == 1 {
            num_w.div_ceil(self.strides[1]) + 1
        } else {
            num_w / self.strides[1] + 1
        };
        let shape = vec![n, c, out_h, out_w];
        validate_shape(&shape)?;
        Ok(vec![shape])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let k_h = self.kernel_shape[0];
        let k_w = self.kernel_shape[1];
        let (pt, _) = self.pad(h, k_h, 0);
        let (pl, _) = self.pad(w, k_w, 1);
        let out_h = outputs[0].shape()[2];
        let out_w = outputs[0].shape()[3];
        let xd = x.data();
        let od = outputs[0].data_mut();
        for bn in 0..n {
            for ch in 0..c {
                for oh in 0..out_h {
                    let y0 = oh as isize * self.strides[0] as isize - pt as isize;
                    for ow in 0..out_w {
                        let x0 = ow as isize * self.strides[1] as isize - pl as isize;
                        let mut acc = 0.0f32;
                        let mut count = 0usize;
                        let mut maxv = f32::NEG_INFINITY;
                        for ky in 0..k_h {
                            let y = y0 + ky as isize;
                            if y < 0 || y >= h as isize {
                                continue;
                            }
                            let y = y as usize;
                            for kx in 0..k_w {
                                let xx = x0 + kx as isize;
                                if xx < 0 || xx >= w as isize {
                                    continue;
                                }
                                let xx = xx as usize;
                                let v = xd[((bn * c + ch) * h + y) * w + xx];
                                match self.op {
                                    PoolKind::Max => maxv = maxv.max(v),
                                    PoolKind::Average => {
                                        acc += v;
                                        count += 1;
                                    }
                                }
                            }
                        }
                        let out = match self.op {
                            PoolKind::Max => maxv,
                            PoolKind::Average => {
                                if count > 0 {
                                    acc / count as f32
                                } else {
                                    0.0
                                }
                            }
                        };
                        od[((bn * c + ch) * out_h + oh) * out_w + ow] = out;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Pool {
    fn pad(&self, in_size: usize, k: usize, _dim: usize) -> (usize, usize) {
        if !self.auto_pad.is_empty() && self.auto_pad != "NOTSET" {
            let out = (in_size + k - 1) / self.strides[_dim] + 1;
            let total_pad = ((out - 1) * self.strides[_dim] + k).saturating_sub(in_size);
            let p0 = total_pad / 2;
            return (p0, total_pad - p0);
        }
        let p = if self.pads.len() == 4 {
            self.pads.clone()
        } else if self.pads.len() == 2 {
            vec![self.pads[0], self.pads[1], self.pads[0], self.pads[1]]
        } else {
            vec![0, 0, 0, 0]
        };
        (p[_dim], p[_dim + 2])
    }
}

// ---------------------------------------------------------------------------
// Batch Normalization (inference)
// ---------------------------------------------------------------------------

/// Inference-mode batch normalization: `(x - mean) / sqrt(var + eps) * scale + bias`.
pub struct BatchNorm {
    epsilon: f32,
}
impl BatchNorm {
    /// Build batch normalization from parsed ONNX attributes (`epsilon`).
    pub fn new(attrs: &[Attribute]) -> Self {
        BatchNorm {
            epsilon: attr_float(attrs, "epsilon", 1e-5),
        }
    }
}
impl Operator for BatchNorm {
    fn op_type(&self) -> &'static str {
        "BatchNormalization"
    }
    fn op_epsilon(&self) -> Option<f32> {
        Some(self.epsilon)
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("BatchNorm X"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let scale = inputs[1].data();
        let b = inputs[2].data();
        let mean = inputs[3].data();
        let var = inputs[4].data();
        let c = x.shape()[1];
        let inner: usize = x.shape()[2..].iter().product();
        let xd = x.data();
        let od = outputs[0].data_mut();
        for i in 0..x.numel() {
            let ch = (i / inner) % c;
            let s = scale[ch];
            let bb = b[ch];
            let m = mean[ch];
            let v = var[ch];
            od[i] = (xd[i] - m) / (v + self.epsilon).sqrt() * s + bb;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Gemm / MatMul
// ---------------------------------------------------------------------------

/// General matrix multiplication `alpha * A' * B' + beta * C` (`Gemm`).
pub struct Gemm {
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
}
impl Gemm {
    /// Build a `Gemm` kernel from parsed ONNX attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        Gemm {
            alpha: attr_float(attrs, "alpha", 1.0),
            beta: attr_float(attrs, "beta", 1.0),
            trans_a: attr_int(attrs, "transA", 0) != 0,
            trans_b: attr_int(attrs, "transB", 0) != 0,
        }
    }
}
impl Operator for Gemm {
    fn op_type(&self) -> &'static str {
        "Gemm"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let a = inputs[0].clone().ok_or(DnnError::Infer("Gemm A"))?;
        let b = inputs[1].clone().ok_or(DnnError::Infer("Gemm B"))?;
        let (m, ka) = if self.trans_a {
            (a[1], a[0])
        } else {
            (a[0], a[1])
        };
        let (_kb, n) = if self.trans_b {
            (b[1], b[0])
        } else {
            (b[0], b[1])
        };
        let _ = ka;
        let _ = _kb;
        Ok(vec![vec![m, n]])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let a = inputs[0];
        let b = inputs[1];
        let (m, k) = if self.trans_a {
            (a.shape()[1], a.shape()[0])
        } else {
            (a.shape()[0], a.shape()[1])
        };
        let n = if self.trans_b {
            b.shape()[0]
        } else {
            b.shape()[1]
        };
        let bias = inputs.get(2).map(|t| t.data());
        let od = outputs[0].data_mut();
        let ad = a.data();
        let bd = b.data();
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    let av = if self.trans_a {
                        ad[p * m + i]
                    } else {
                        ad[i * k + p]
                    };
                    let bv = if self.trans_b {
                        bd[j * k + p]
                    } else {
                        bd[p * n + j]
                    };
                    acc += av * bv;
                }
                let mut v = self.alpha * acc;
                if let Some(bi) = bias {
                    // C is [M, N]; broadcast if shape is [N] (bias-like).
                    if bi.len() == n {
                        v += self.beta * bi[j];
                    } else {
                        v += self.beta * bi[i * n + j];
                    }
                }
                od[i * n + j] = v;
            }
        }
        Ok(())
    }
}

/// Matrix multiplication (`MatMul`); broadcast-compatible over batch dims.
pub struct MatMul;
impl Operator for MatMul {
    fn op_type(&self) -> &'static str {
        "MatMul"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let a = inputs[0].clone().ok_or(DnnError::Infer("MatMul A"))?;
        let b = inputs[1].clone().ok_or(DnnError::Infer("MatMul B"))?;
        Ok(vec![matmul_shape(&a, &b)?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        matmul(inputs[0], inputs[1], &mut outputs[0])
    }
}

/// Broadcast-compatible matrix-multiply shape following numpy semantics
/// (the last two dims are the matrix; earlier dims broadcast). 1-D operands
/// are treated as `[1, K]` / `[K, 1]` for the math and the singleton is
/// stripped from the result.
fn matmul_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    use core::cmp::max;
    if a.is_empty() || b.is_empty() {
        return Err(DnnError::ShapeMismatch("MatMul needs rank>=1"));
    }
    let a_1d = a.len() == 1;
    let b_1d = b.len() == 1;
    let a_log = if a_1d { &[1, a[0]][..] } else { a };
    let b_log = if b_1d { &[b[0], 1][..] } else { b };
    if a_log.len() < 2 || b_log.len() < 2 {
        return Err(DnnError::ShapeMismatch("MatMul needs matrix dims"));
    }
    let a_m = a_log[a_log.len() - 2];
    let a_k = a_log[a_log.len() - 1];
    let b_k = b_log[b_log.len() - 2];
    let b_n = b_log[b_log.len() - 1];
    if a_k != b_k {
        return Err(DnnError::ShapeMismatch("MatMul inner dim mismatch"));
    }
    let a_batch = &a_log[..a_log.len() - 2];
    let b_batch = &b_log[..b_log.len() - 2];
    let n = max(a_batch.len(), b_batch.len());
    let mut out = Vec::with_capacity(n + 2);
    for i in 0..n {
        let ai = if i < n - a_batch.len() {
            1
        } else {
            a_batch[i - (n - a_batch.len())]
        };
        let bi = if i < n - b_batch.len() {
            1
        } else {
            b_batch[i - (n - b_batch.len())]
        };
        if ai != bi && ai != 1 && bi != 1 {
            return Err(DnnError::ShapeMismatch("MatMul batch broadcast"));
        }
        out.push(max(ai, bi));
    }
    out.push(a_m);
    out.push(b_n);
    if a_1d {
        out.remove(out.len() - 2); // drop the prepended M=1
    }
    if b_1d {
        out.pop(); // drop the appended N=1
    }
    Ok(out)
}

fn matmul(a: &Tensor, b: &Tensor, out: &mut Tensor) -> Result<()> {
    let a_s = a.shape();
    let b_s = b.shape();
    let a_1d = a_s.len() == 1;
    let b_1d = b_s.len() == 1;
    let a_log: Vec<usize> = if a_1d {
        alloc::vec![1, a_s[0]]
    } else {
        a_s.to_vec()
    };
    let b_log: Vec<usize> = if b_1d {
        alloc::vec![b_s[0], 1]
    } else {
        b_s.to_vec()
    };
    let a_m = a_log[a_log.len() - 2];
    let a_k = a_log[a_log.len() - 1];
    let b_k = b_log[b_log.len() - 2];
    let b_n = b_log[b_log.len() - 1];
    let a_batch = &a_log[..a_log.len() - 2];
    let b_batch = &b_log[..b_log.len() - 2];
    let n = a_batch.len().max(b_batch.len());
    let mut batch = alloc::vec![1usize; n];
    for i in 0..n {
        let ai = if i < n - a_batch.len() {
            1
        } else {
            a_batch[i - (n - a_batch.len())]
        };
        let bi = if i < n - b_batch.len() {
            1
        } else {
            b_batch[i - (n - b_batch.len())]
        };
        batch[i] = ai.max(bi);
    }
    let ad = a.data();
    let bd = b.data();
    let od = out.data_mut();

    let total_batch: usize = batch.iter().product();
    for bt in 0..total_batch.max(1) {
        let mut rem = bt;
        let mut bidx = alloc::vec![0usize; n];
        for i in (0..n).rev() {
            bidx[i] = if batch[i] == 0 { 0 } else { rem % batch[i] };
            rem /= batch[i].max(1);
        }
        let a_bi = operand_batch_index(&bidx, a_batch, n);
        let b_bj = operand_batch_index(&bidx, b_batch, n);
        let a_off = a_bi * (a_m * a_k);
        let b_off = b_bj * (b_k * b_n);
        let o_off = bt * (a_m * b_n);
        for i in 0..a_m {
            for j in 0..b_n {
                let mut acc = 0.0f32;
                for p in 0..a_k {
                    acc += ad[a_off + i * a_k + p] * bd[b_off + p * b_n + j];
                }
                od[o_off + i * b_n + j] = acc;
            }
        }
    }
    Ok(())
}

/// Map a broadcasted batch index to an operand's flattened batch index,
/// collapsing size-1 dimensions.
fn operand_batch_index(bcast: &[usize], sb: &[usize], n: usize) -> usize {
    let offset = n.saturating_sub(sb.len());
    let mut off = 0usize;
    let mut stride = 1usize;
    for i in (0..sb.len()).rev() {
        let d = i + offset;
        let v = if sb[i] == 1 { 0 } else { bcast[d] };
        off += v * stride;
        stride *= sb[i].max(1);
    }
    off
}

// ---------------------------------------------------------------------------
// Softmax
// ---------------------------------------------------------------------------

/// Softmax activation over a specified axis.
pub struct Softmax {
    axis: isize,
}
impl Softmax {
    /// Build a softmax kernel from parsed ONNX attributes (`axis`, default 1).
    pub fn new(attrs: &[Attribute]) -> Self {
        Softmax {
            axis: attr_int(attrs, "axis", 1) as isize,
        }
    }
}
impl Operator for Softmax {
    fn op_type(&self) -> &'static str {
        "Softmax"
    }
    fn op_axis(&self) -> Option<isize> {
        Some(self.axis)
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("Softmax X"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let rank = x.rank();
        let axis = if self.axis < 0 {
            (rank as isize + self.axis) as usize
        } else {
            self.axis as usize
        };
        let axis = axis.min(rank.saturating_sub(1));
        let outer: usize = x.shape()[..axis].iter().product();
        let dim = x.shape()[axis];
        let inner: usize = x.shape()[axis + 1..].iter().product();
        let xd = x.data();
        let od = outputs[0].data_mut();
        for o in 0..outer {
            for i in 0..inner {
                let base = o * dim * inner + i;
                let mut max = f32::NEG_INFINITY;
                for d in 0..dim {
                    max = max.max(xd[base + d * inner]);
                }
                let mut sum = 0.0f32;
                for d in 0..dim {
                    let e = (xd[base + d * inner] - max).exp();
                    od[base + d * inner] = e;
                    sum += e;
                }
                for d in 0..dim {
                    od[base + d * inner] /= sum;
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Reshape / Transpose / Concat / Slice
// ---------------------------------------------------------------------------

/// Reshape: reinterpret the input tensor's data under a new shape.
pub struct Reshape;
impl Operator for Reshape {
    fn op_type(&self) -> &'static str {
        "Reshape"
    }
    fn infer(&self, _inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        // shape is input 1; treated as a constant tensor of int64.
        Err(DnnError::Infer("Reshape needs runtime shape input"))
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let data = inputs[0];
        let shape_t = inputs[1];
        let new_shape: Vec<isize> = shape_t.data().iter().map(|v| *v as isize).collect();
        outputs[0] = data.reshape(&new_shape)?;
        Ok(())
    }
}

/// Transpose: permute tensor axes according to `perm`.
pub struct Transpose {
    perm: Vec<usize>,
}
impl Transpose {
    /// Build a transpose kernel from parsed ONNX attributes (`perm`).
    pub fn new(attrs: &[Attribute]) -> Self {
        let perm = attr_ints(attrs, "perm")
            .iter()
            .map(|v| *v as usize)
            .collect();
        Transpose { perm }
    }
}
impl Operator for Transpose {
    fn op_type(&self) -> &'static str {
        "Transpose"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let s = inputs[0].clone().ok_or(DnnError::Infer("Transpose X"))?;
        let perm = if self.perm.is_empty() {
            (0..s.len()).rev().collect()
        } else {
            self.perm.clone()
        };
        Ok(vec![perm.iter().map(|&p| s[p]).collect()])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let perm = if self.perm.is_empty() {
            (0..inputs[0].rank()).rev().collect()
        } else {
            self.perm.clone()
        };
        outputs[0] = inputs[0].transpose(&perm)?;
        Ok(())
    }
}

/// Concatenate a list of tensors along a single axis.
pub struct Concat {
    axis: isize,
}
impl Concat {
    /// Build a concatenation kernel from parsed ONNX attributes (`axis`).
    pub fn new(attrs: &[Attribute]) -> Self {
        Concat {
            axis: attr_int(attrs, "axis", 1) as isize,
        }
    }
}
impl Operator for Concat {
    fn op_type(&self) -> &'static str {
        "Concat"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let mut out = inputs[0].clone().ok_or(DnnError::Infer("Concat input 0"))?;
        let rank = out.len();
        let axis = if self.axis < 0 {
            (rank as isize + self.axis) as usize
        } else {
            self.axis as usize
        };
        for inp in &inputs[1..] {
            let s = inp.clone().ok_or(DnnError::Infer("Concat input"))?;
            out[axis] += s[axis];
        }
        Ok(vec![out])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let rank = inputs[0].rank();
        let axis = if self.axis < 0 {
            (rank as isize + self.axis) as usize
        } else {
            self.axis as usize
        };
        let mut offsets = Vec::with_capacity(inputs.len());
        let mut off = 0usize;
        for t in inputs {
            offsets.push(off);
            off += t.shape()[axis];
        }
        let out_axis = outputs[0].shape()[axis];
        let od = outputs[0].data_mut();
        for (ti, t) in inputs.iter().enumerate() {
            let td = t.data();
            let axis_size = t.shape()[axis];
            // Iterate all elements, remapping axis index.
            let outer_stride: usize = t.shape()[axis..].iter().product();
            let inner = outer_stride / axis_size;
            let dst_axis_base = offsets[ti];
            for (flat, &val) in td.iter().enumerate() {
                let outer_linear = flat / outer_stride;
                let within = flat % outer_stride;
                let local_axis = within / inner;
                let inner_idx = within % inner;
                let dst_flat = outer_linear * (out_axis * inner)
                    + (dst_axis_base + local_axis) * inner
                    + inner_idx;
                od[dst_flat] = val;
            }
        }
        Ok(())
    }
}

/// Slice: extract a sub-tensor using starts/ends/axes/steps inputs.
pub struct Slice;
impl Operator for Slice {
    fn op_type(&self) -> &'static str {
        "Slice"
    }
    fn infer(&self, _inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Err(DnnError::Infer("Slice needs runtime starts/ends"))
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let starts = inputs[1].data();
        let ends = inputs[2].data();
        let axes: Vec<usize> = if inputs.len() > 3 && inputs[3].numel() > 0 {
            inputs[3].data().iter().map(|v| *v as usize).collect()
        } else {
            (0..x.rank()).collect()
        };
        let steps = if inputs.len() > 4 && inputs[4].numel() > 0 {
            inputs[4].data().iter().map(|v| *v as isize).collect()
        } else {
            vec![1isize; axes.len()]
        };
        let rank = x.rank();
        let mut ranges: Vec<(usize, usize, isize)> = (0..rank).map(|_| (0, 1, 1)).collect();
        for (i, &ax) in axes.iter().enumerate() {
            let s = starts[i] as isize;
            let e = ends[i] as isize;
            let st = steps[i];
            let dim = x.shape()[ax] as isize;
            let lo = if s < 0 { dim + s } else { s }.clamp(0, dim);
            let hi = if e < 0 { dim + e } else { e }.clamp(0, dim);
            ranges[ax] = (lo as usize, hi as usize, if st == 0 { 1 } else { st });
        }
        // Build output shape.
        let mut out_shape = Vec::with_capacity(rank);
        for &(lo, hi, st) in ranges.iter() {
            let span = hi as isize - lo as isize;
            let len = (span.abs() + st.abs() - 1) / st.abs();
            out_shape.push(len.max(0) as usize);
        }
        validate_shape(&out_shape)?;
        let out = Tensor::new(x.dtype(), &out_shape);
        // Iterate output, map back.
        let od = out.data();
        let _ = od;
        let mut result = out;
        // Fill.
        let mut idx = vec![0usize; rank];
        fill_slice(x, &ranges, &mut idx, 0, &mut result);
        outputs[0] = result;
        Ok(())
    }
}

fn fill_slice(
    x: &Tensor,
    ranges: &[(usize, usize, isize)],
    idx: &mut [usize],
    dim: usize,
    out: &mut Tensor,
) {
    if dim == x.rank() {
        // Compute source and dest flat indices.
        let mut s_flat = 0usize;
        let mut d_flat = 0usize;
        for (d, slot) in idx.iter().enumerate() {
            s_flat += slot * x.strides()[d];
            d_flat += slot * out.strides()[d];
        }
        out.data_mut()[d_flat] = x.data()[s_flat];
        return;
    }
    let (lo, _hi, st) = ranges[dim];
    let (lo2, hi2, _st2) = ranges[dim];
    let mut cur = lo2 as isize;
    while if st > 0 {
        cur < hi2 as isize
    } else {
        cur > hi2 as isize
    } {
        idx[dim] = lo + (cur - lo2 as isize).unsigned_abs();
        fill_slice(x, ranges, idx, dim + 1, out);
        cur += st;
    }
    let _ = (lo, _hi);
}

// ---------------------------------------------------------------------------
// Resize (nearest / linear), supports `scales` or `sizes`
// ---------------------------------------------------------------------------

/// Resize: resample a tensor by `scales` or `sizes` (nearest/linear).
pub struct Resize {
    mode: alloc::string::String,
    coord: alloc::string::String,
}
impl Resize {
    /// Build a resize kernel from parsed ONNX attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        Resize {
            mode: attr_str(attrs, "mode", "nearest"),
            coord: attr_str(attrs, "coordinate_transformation_mode", "half_pixel"),
        }
    }
}
impl Operator for Resize {
    fn op_type(&self) -> &'static str {
        "Resize"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        // Use sizes (input 3) if present, else scales (input 2).
        if let Some(sizes) = &inputs.get(3).and_then(|s| s.clone()) {
            validate_shape(sizes)?;
            return Ok(vec![sizes.to_vec()]);
        }
        let x = inputs[0].clone().ok_or(DnnError::Infer("Resize X"))?;
        if let Some(scales) = &inputs.get(2).and_then(|s| s.clone()) {
            let out: Vec<usize> = x
                .iter()
                .zip(scales.iter())
                .map(|(a, s)| (*a as f64 * *s as f64).round() as usize)
                .collect();
            validate_shape(&out)?;
            return Ok(vec![out]);
        }
        Err(DnnError::Infer("Resize needs scales or sizes"))
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let out_shape = outputs[0].shape().to_vec();
        let rank = x.rank();
        let out_numel = outputs[0].numel();
        let od = outputs[0].data_mut();
        let xd = x.data();
        let linear = self.mode == "linear";
        for flat in 0..out_numel {
            // decode output multi-index
            let mut rem = flat;
            let mut oidx = vec![0usize; rank];
            for d in (0..rank).rev() {
                oidx[d] = rem / out_shape[d].max(1);
                rem %= out_shape[d].max(1);
            }
            let mut sidx = vec![0f32; rank];
            let in_shape = x.shape();
            for d in 0..rank {
                let scale = out_shape[d] as f32 / in_shape[d].max(1) as f32;
                let mut coord = if self.coord == "asymmetric" {
                    oidx[d] as f32 / scale
                } else {
                    (oidx[d] as f32 + 0.5) / scale - 0.5
                };
                coord = coord.clamp(0.0, (in_shape[d].max(1) - 1) as f32);
                sidx[d] = coord;
            }
            if linear {
                // bilinear only for rank-4 (NCHW) images; else nearest fallback.
                if rank == 4 {
                    let v = sample_bilinear(xd, in_shape, oidx[1], sidx[2], sidx[3]);
                    let c_off = oidx[1] * out_shape[2] * out_shape[3];
                    let out_flat = (oidx[0] * out_shape[1] * out_shape[2] * out_shape[3])
                        + c_off
                        + oidx[2] * out_shape[3]
                        + oidx[3];
                    od[out_flat] = v;
                } else {
                    let sf = flat_src(xd, in_shape, &sidx, true);
                    od[flat] = sf;
                }
            } else {
                let sf = flat_src(xd, in_shape, &sidx, true);
                od[flat] = sf;
            }
        }
        Ok(())
    }
}

fn flat_src(xd: &[f32], shape: &[usize], sidx: &[f32], nearest: bool) -> f32 {
    let rank = shape.len();
    let mut idx = vec![0usize; rank];
    for d in 0..rank {
        let v = if nearest {
            sidx[d].round()
        } else {
            sidx[d].floor()
        };
        idx[d] = v.clamp(0.0, (shape[d].max(1) - 1) as f32) as usize;
    }
    let mut off = 0usize;
    for d in 0..rank {
        off += idx[d] * shape[d + 1..].iter().product::<usize>();
    }
    // recompute properly using strides
    let _ = off;
    let mut off2 = 0usize;
    for d in 0..rank {
        off2 = off2 * shape[d] + idx[d];
    }
    xd[off2]
}

fn sample_bilinear(xd: &[f32], shape: &[usize], c: usize, y: f32, x: f32) -> f32 {
    let h = shape[2];
    let w = shape[3];
    let y0 = y.floor().clamp(0.0, (h - 1) as f32) as usize;
    let x0 = x.floor().clamp(0.0, (w - 1) as f32) as usize;
    let y1 = (y0 + 1).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let dy = y - y0 as f32;
    let dx = x - x0 as f32;
    let c_stride = h * w;
    let base = c * c_stride;
    let v00 = xd[base + y0 * w + x0];
    let v01 = xd[base + y0 * w + x1];
    let v10 = xd[base + y1 * w + x0];
    let v11 = xd[base + y1 * w + x1];
    let top = v00 * (1.0 - dx) + v01 * dx;
    let bot = v10 * (1.0 - dx) + v11 * dx;
    top * (1.0 - dy) + bot * dy
}

// ---------------------------------------------------------------------------
// NonMaxSuppression (detection post-processing)
// ---------------------------------------------------------------------------

/// Non-maximum suppression for detection post-processing.
pub struct NonMaxSuppression;
impl Operator for NonMaxSuppression {
    fn op_type(&self) -> &'static str {
        "NonMaxSuppression"
    }
    fn infer(&self, _inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![vec![0, 3]]) // dynamic; executor grows this.
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let boxes = inputs[0];
        let scores = inputs[1];
        let max_out = inputs
            .get(2)
            .map(|t| t.data().first().copied().unwrap_or(0.0) as usize)
            .unwrap_or(usize::MAX);
        let iou_thr = inputs
            .get(3)
            .map(|t| t.data().first().copied().unwrap_or(0.5))
            .unwrap_or(0.5);
        let score_thr = inputs
            .get(4)
            .map(|t| t.data().first().copied().unwrap_or(f32::NEG_INFINITY))
            .unwrap_or(f32::NEG_INFINITY);

        let (batches, num_boxes) = if boxes.rank() == 3 {
            (boxes.shape()[0], boxes.shape()[1])
        } else {
            (1, boxes.shape()[0])
        };
        let num_classes = if scores.rank() == 3 {
            scores.shape()[1]
        } else {
            1
        };

        let mut selected: Vec<[usize; 3]> = Vec::new();
        for b in 0..batches {
            for c in 0..num_classes {
                let mut cand: Vec<(usize, f32)> = Vec::new();
                for box_i in 0..num_boxes {
                    let sc = if scores.rank() == 3 {
                        scores.data()[(b * num_classes + c) * num_boxes + box_i]
                    } else {
                        scores.data()[box_i]
                    };
                    if sc > score_thr {
                        cand.push((box_i, sc));
                    }
                }
                cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
                let mut suppressed = alloc::vec![false; cand.len()];
                for i in 0..cand.len() {
                    if suppressed[i] {
                        continue;
                    }
                    if selected.len() >= max_out {
                        break;
                    }
                    selected.push([b, c, cand[i].0]);
                    let bi = cand[i].0;
                    for j in (i + 1)..cand.len() {
                        if suppressed[j] {
                            continue;
                        }
                        let bj = cand[j].0;
                        if iou(boxes, b, bi, bj) > iou_thr {
                            suppressed[j] = true;
                        }
                    }
                }
            }
        }
        let mut out = Tensor::new(crate::tensor::DataType::Int64, &[selected.len(), 3]);
        for (row, s) in selected.iter().enumerate() {
            out.data_mut()[row * 3] = s[0] as f32;
            out.data_mut()[row * 3 + 1] = s[1] as f32;
            out.data_mut()[row * 3 + 2] = s[2] as f32;
        }
        outputs[0] = out;
        Ok(())
    }
}

fn iou(boxes: &Tensor, b: usize, i: usize, j: usize) -> f32 {
    let base = if boxes.rank() == 3 {
        b * boxes.shape()[1]
    } else {
        0
    };
    let bi = base + i;
    let bj = base + j;
    let bx = boxes.data();
    let (xi0, yi0, xi1, yi1) = (bx[bi * 4], bx[bi * 4 + 1], bx[bi * 4 + 2], bx[bi * 4 + 3]);
    let (xj0, yj0, xj1, yj1) = (bx[bj * 4], bx[bj * 4 + 1], bx[bj * 4 + 2], bx[bj * 4 + 3]);
    let inter_x0 = xi0.max(xj0);
    let inter_y0 = yi0.max(yj0);
    let inter_x1 = xi1.min(xj1);
    let inter_y1 = yi1.min(yj1);
    let inter_w = (inter_x1 - inter_x0).max(0.0);
    let inter_h = (inter_y1 - inter_y0).max(0.0);
    let inter = inter_w * inter_h;
    let area_i = (xi1 - xi0).max(0.0) * (yi1 - yi0).max(0.0);
    let area_j = (xj1 - xj0).max(0.0) * (yj1 - yj0).max(0.0);
    let union = area_i + area_j - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Build a kernel for `op_type` from parsed attributes.
pub fn build(op_type: &str, attrs: &[Attribute]) -> Result<alloc::boxed::Box<dyn Operator>> {
    let boxed: alloc::boxed::Box<dyn Operator> = match op_type {
        "Relu" => Box::new(Relu),
        "LeakyRelu" => Box::new(LeakyRelu::new(attrs)),
        "Sigmoid" => Box::new(Sigmoid),
        "Conv" => Box::new(Conv::new(attrs)?),
        "MaxPool" => Box::new(Pool::new(PoolKind::Max, attrs)?),
        "AveragePool" => Box::new(Pool::new(PoolKind::Average, attrs)?),
        "BatchNormalization" => Box::new(BatchNorm::new(attrs)),
        "Gemm" => Box::new(Gemm::new(attrs)),
        "MatMul" => Box::new(MatMul),
        "Softmax" => Box::new(Softmax::new(attrs)),
        "Reshape" => Box::new(Reshape),
        "Transpose" => Box::new(Transpose::new(attrs)),
        "Concat" => Box::new(Concat::new(attrs)),
        "Slice" => Box::new(Slice),
        "Resize" => Box::new(Resize::new(attrs)),
        "NonMaxSuppression" => Box::new(NonMaxSuppression),
        _other => return Err(DnnError::Unsupported("unknown operator type")),
    };
    Ok(boxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{DataType, Tensor};

    fn attr(name: &str, ints: &[i64]) -> Attribute {
        Attribute {
            name: name.to_string(),
            i: 0,
            f: 0.0,
            s: String::new(),
            ints: ints.to_vec(),
            floats: Vec::new(),
            tensor: None,
        }
    }

    #[test]
    fn relu_negative_zeroed() {
        let op = Relu;
        let x = Tensor::from_data(DataType::Float, &[3], vec![-1.0, 0.0, 2.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[3])];
        op.run(&[&x], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[0.0, 0.0, 2.0]);
    }

    #[test]
    fn leaky_relu_negative_scaled() {
        let op = LeakyRelu::new(&[]); // alpha defaults to 0.01
        let x = Tensor::from_data(DataType::Float, &[2], vec![-2.0, 3.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[2])];
        op.run(&[&x], &mut outs).unwrap();
        assert!((outs[0].data()[0] - (-0.02)).abs() < 1e-6);
        assert!((outs[0].data()[1] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn sigmoid_half_at_zero() {
        let op = Sigmoid;
        let x = Tensor::from_data(DataType::Float, &[1], vec![0.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[1])];
        op.run(&[&x], &mut outs).unwrap();
        assert!((outs[0].data()[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn conv_pointwise_with_bias() {
        let op = Conv::new(&[attr("kernel_shape", &[1, 1])]).unwrap();
        let x = Tensor::from_data(DataType::Float, &[1, 1, 1, 1], vec![2.0]).unwrap();
        let w = Tensor::from_data(DataType::Float, &[1, 1, 1, 1], vec![3.0]).unwrap();
        let b = Tensor::from_data(DataType::Float, &[1], vec![1.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[1, 1, 1, 1])];
        op.run(&[&x, &w, &b], &mut outs).unwrap();
        assert!((outs[0].data()[0] - 7.0).abs() < 1e-6);
    }

    #[test]
    fn conv_rejects_zero_stride() {
        let op = Conv::new(&[attr("kernel_shape", &[3, 3]), attr("strides", &[0, 0])]);
        assert!(op.is_err());
    }

    #[test]
    fn pool_rejects_zero_stride() {
        let op = Pool::new(
            PoolKind::Max,
            &[attr("kernel_shape", &[2, 2]), attr("strides", &[0, 1])],
        );
        assert!(op.is_err());
    }

    #[test]
    fn conv_infer_underflow_is_error() {
        // A kernel taller than the (padded) input must not underflow; static
        // `infer` returns `Err` rather than wrapping into a wrong shape.
        let op = Conv::new(&[attr("kernel_shape", &[5, 5])]).unwrap();
        let x = Some(vec![1usize, 1, 2, 2]);
        let w = Some(vec![1usize, 1, 5, 5]);
        assert!(op.infer(&[x, w]).is_err());
    }

    #[test]
    fn conv_3x3_valid() {
        // 1x1x3x3 input, single 3x3 kernel of ones, no bias, stride 1, pad 0.
        // Output is 1x1x1x1 equal to the sum of all 9 inputs.
        let op = Conv::new(&[attr("kernel_shape", &[3, 3])]).unwrap();
        let x = Tensor::from_data(
            DataType::Float,
            &[1, 1, 3, 3],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        )
        .unwrap();
        let w = Tensor::from_data(DataType::Float, &[1, 1, 3, 3], vec![1.0; 9]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[1, 1, 1, 1])];
        op.run(&[&x, &w], &mut outs).unwrap();
        assert!((outs[0].data()[0] - 45.0).abs() < 1e-6);
    }

    #[test]
    fn maxpool_2x2() {
        let op = Pool::new(PoolKind::Max, &[attr("kernel_shape", &[2, 2])]).unwrap();
        let x =
            Tensor::from_data(DataType::Float, &[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[1, 1, 1, 1])];
        op.run(&[&x], &mut outs).unwrap();
        assert!((outs[0].data()[0] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn averagepool_2x2() {
        let op = Pool::new(PoolKind::Average, &[attr("kernel_shape", &[2, 2])]).unwrap();
        let x =
            Tensor::from_data(DataType::Float, &[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[1, 1, 1, 1])];
        op.run(&[&x], &mut outs).unwrap();
        assert!((outs[0].data()[0] - 2.5).abs() < 1e-6);
    }

    #[test]
    fn softmax_sums_to_one() {
        let op = Softmax::new(&[]);
        let x = Tensor::from_data(DataType::Float, &[1, 3], vec![1.0, 2.0, 3.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[1, 3])];
        op.run(&[&x], &mut outs).unwrap();
        let sum: f32 = outs[0].data().iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        // Strictly increasing because exp is monotonic on sorted inputs.
        assert!(outs[0].data()[2] > outs[0].data()[1] && outs[0].data()[1] > outs[0].data()[0]);
    }

    #[test]
    fn transpose_2x3() {
        let op = Transpose::new(&[]);
        let x = Tensor::from_data(DataType::Float, &[2, 3], (0..6).map(|v| v as f32).collect())
            .unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[3, 2])];
        op.run(&[&x], &mut outs).unwrap();
        // out[(j,i)] = x[(i,j)]; row-major out: [0,3,1,4,2,5]
        assert_eq!(outs[0].data(), &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn concat_axis_zero() {
        let op = Concat::new(&[attr("axis", &[0])]);
        let a = Tensor::from_data(DataType::Float, &[1, 2], vec![1.0, 2.0]).unwrap();
        let b = Tensor::from_data(DataType::Float, &[2, 2], vec![3.0, 4.0, 5.0, 6.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[3, 2])];
        op.run(&[&a, &b], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn reshape_flatten() {
        let op = Reshape;
        let x = Tensor::from_data(DataType::Float, &[2, 3], (0..6).map(|v| v as f32).collect())
            .unwrap();
        let shape = Tensor::from_data(DataType::Float, &[2], vec![3.0, 2.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[3, 2])];
        op.run(&[&x, &shape], &mut outs).unwrap();
        assert_eq!(outs[0].shape(), &[3, 2]);
        assert_eq!(outs[0].data(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn matmul_2x2() {
        let op = MatMul;
        let a = Tensor::from_data(DataType::Float, &[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Tensor::from_data(DataType::Float, &[2, 2], vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[2, 2])];
        op.run(&[&a, &b], &mut outs).unwrap();
        // [19 22; 43 50]
        assert_eq!(outs[0].data(), &[19.0, 22.0, 43.0, 50.0]);
    }
}
