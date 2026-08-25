// SPDX-License-Identifier: MIT OR Apache-2.0

//! Operator kernels for the supported ONNX subset, implemented CPU-first with
//! an optional `portable-simd` fast path (nightly only; scalar fallback always
//! present). Each kernel implements [`Operator`] so the graph executor can
//! treat them uniformly.

use crate::error::{DnnError, Result};
use crate::onnx::Attribute;
use crate::tensor::{validate_shape, DataType, Tensor};

use alloc::boxed::Box;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;

/// Round-half-to-even, matching `f32::round_ties_even`'s tie-breaking rule.
/// `core`/`libm` only provide round-half-away-from-zero, so ties are
/// resolved here by hand.
#[inline]
fn round_ties_even(x: f32) -> f32 {
    let flr = libm::floorf(x);
    let diff = x - flr;
    if diff < 0.5 {
        flr
    } else if diff > 0.5 {
        flr + 1.0
    } else if libm::fmodf(flr, 2.0) == 0.0 {
        flr
    } else {
        flr + 1.0
    }
}

/// A single graph node's compute + shape-inference behavior.
pub trait Operator: Send + Sync {
    /// The ONNX op type this kernel implements.
    fn op_type(&self) -> &'static str;

    /// Static shape inference. `inputs` are `Some(shape)` for known inputs
    /// (initializers or already-computed tensors) and `None` for dynamic ones.
    /// Control-flow operators that allocate their own outputs
    /// ([`Operator::allocates_outputs`]) never call this.
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let _ = inputs;
        Err(DnnError::Infer("operator does not support shape inference"))
    }

    /// Execute on CPU, writing into preallocated `outputs` (sized by `infer`).
    /// Operators that allocate their own outputs implement
    /// [`Operator::run_dynamic`] instead.
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let _ = inputs;
        let _ = outputs;
        Err(DnnError::Unsupported("operator requires dynamic outputs"))
    }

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

    /// Whether the operator allocates its own output tensors at run time
    /// (control-flow operators whose output shapes depend on sub-graph
    /// execution). When `true`, the executor calls [`Operator::run_dynamic`]
    /// instead of preallocating outputs from shape inference.
    fn allocates_outputs(&self) -> bool {
        false
    }

    /// Allocate and compute the outputs at run time. Only called when
    /// [`Operator::allocates_outputs`] returns `true`.
    fn run_dynamic(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        let _ = inputs;
        Err(DnnError::Unsupported("run_dynamic not implemented"))
    }
}

fn attr<'a>(attrs: &'a [Attribute], name: &str) -> Option<&'a Attribute> {
    attrs.iter().find(|a| a.name == name)
}

pub(crate) fn attr_int(attrs: &[Attribute], name: &str, default: i64) -> i64 {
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

pub(crate) fn attr_str(attrs: &[Attribute], name: &str, default: &str) -> alloc::string::String {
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
            *o = 1.0 / (1.0 + libm::expf(-v));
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
    /// Spatial dimensionality: 2 (NCHW) or 3 (NCDHW).
    spatial: usize,
}

impl Conv {
    /// Build a convolution kernel from parsed ONNX attributes.
    pub fn new(attrs: &[Attribute]) -> Result<Self> {
        let kernel_shape = if let Some(a) = attr(attrs, "kernel_shape") {
            a.ints_usize()
        } else {
            return Err(DnnError::Unsupported("Conv requires kernel_shape"));
        };
        let spatial = kernel_shape.len();
        let two = vec![1usize; spatial];
        let strides = if let Some(a) = attr(attrs, "strides") {
            a.ints_usize()
        } else {
            two.clone()
        };
        let dilations = if let Some(a) = attr(attrs, "dilations") {
            a.ints_usize()
        } else {
            two.clone()
        };
        let auto_pad = attr_str(attrs, "auto_pad", "");
        let pads = if let Some(a) = attr(attrs, "pads") {
            a.ints_usize()
        } else {
            vec![0; 2 * spatial]
        };
        let group = attr_int(attrs, "group", 1) as usize;
        if spatial != 2 && spatial != 3 {
            return Err(DnnError::Unsupported(
                "Conv requires 2-D or 3-D kernel_shape",
            ));
        }
        if strides.len() != spatial {
            return Err(DnnError::Unsupported(
                "Conv strides must match spatial dims",
            ));
        }
        if dilations.len() != spatial {
            return Err(DnnError::Unsupported(
                "Conv dilations must match spatial dims",
            ));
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
            spatial,
        })
    }

    /// Resolve `(begin, end)` padding for one spatial dimension.
    fn pad(&self, in_size: usize, dim_index: usize) -> (usize, usize) {
        if !self.auto_pad.is_empty() && self.auto_pad != "NOTSET" {
            let out = (in_size + self.kernel_shape[dim_index] - 1) / self.strides[dim_index] + 1;
            let total_pad = ((out - 1) * self.strides[dim_index]
                + (self.kernel_shape[dim_index] - 1) * self.dilations[dim_index]
                + 1)
            .saturating_sub(in_size);
            let p0 = total_pad / 2;
            let p1 = total_pad - p0;
            return (p0, p1);
        }
        match self.pads.len() {
            // [h_begin, w_begin(, d_begin), h_end, w_end(, d_end)] or symmetric.
            n if n == self.spatial => (self.pads[dim_index], self.pads[dim_index]),
            n if n == 2 * self.spatial => {
                (self.pads[dim_index], self.pads[self.spatial + dim_index])
            }
            _ => (0, 0),
        }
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
        let c_out = *w
            .first()
            .ok_or(DnnError::ShapeMismatch("Conv W must have a rank"))?;
        // The spatial rank comes from `kernel_shape`; the data rank must match
        // it (N, C, then one dim per spatial axis).
        if x.len() != self.spatial + 2 {
            return Err(DnnError::ShapeMismatch(
                "Conv X rank must be kernel rank + 2",
            ));
        }
        if x.len() == 5 {
            // 3-D NCDHW convolution.
            let (n, _c_in, din, hin, win) = (x[0], x[1], x[2], x[3], x[4]);
            let mut out = vec![n, c_out];
            let in_dims = [din, hin, win];
            for (d, &ind) in in_dims.iter().enumerate() {
                let (p0, p1) = self.pad(ind, d);
                let kern = self.dilations[d]
                    .checked_mul(
                        self.kernel_shape[d]
                            .checked_sub(1)
                            .ok_or(DnnError::ValueError("Conv bad kernel"))?,
                    )
                    .ok_or(DnnError::ShapeMismatch("Conv dilation overflow"))?;
                let padded = ind
                    .checked_add(p0)
                    .and_then(|v| v.checked_add(p1))
                    .ok_or(DnnError::ShapeMismatch("Conv padded dim overflow"))?;
                let num = padded
                    .checked_sub(kern)
                    .and_then(|v| v.checked_sub(1))
                    .ok_or(DnnError::ShapeMismatch("Conv output dim underflow"))?;
                out.push(num / self.strides[d] + 1);
            }
            validate_shape(&out)?;
            return Ok(vec![out]);
        }
        let (n, _c_in, hin, win) = (x[0], x[1], x[2], x[3]);
        let k_h = self.kernel_shape[0];
        let k_w = self.kernel_shape[1];
        let (pt, pb) = self.pad(hin, 0);
        let (pl, pr) = self.pad(win, 1);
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
        if inputs[0].rank() == 5 {
            return conv3d_run(self, inputs, outputs);
        }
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
        let (pt, _pb) = self.pad(h, 0);
        let (pl, _pr) = self.pad(win, 1);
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
// 3-D convolution (NCDHW) kernel
// ---------------------------------------------------------------------------

/// 3-D (`NCDHW`) convolution kernel. Weight layout is
/// `[C_out, C_in / group, kD, kH, kW]`; optional bias is `[C_out]`.
fn conv3d_run(k: &Conv, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
    let x = inputs[0];
    let w = inputs[1];
    let bias = inputs.get(2).map(|t| t.data());
    if x.rank() != 5 || w.rank() != 5 {
        return Err(DnnError::ShapeMismatch("Conv3D expects rank-5 x/w"));
    }
    let (n, c_in, din, h, win) = (
        x.shape()[0],
        x.shape()[1],
        x.shape()[2],
        x.shape()[3],
        x.shape()[4],
    );
    let c_out = w.shape()[0];
    let group = k.group;
    if !c_in.is_multiple_of(group) || !c_out.is_multiple_of(group) {
        return Err(DnnError::ShapeMismatch(
            "Conv group does not divide input/output channels",
        ));
    }
    let c_in_g = c_in / group;
    let (kd, kh, kw) = (k.kernel_shape[0], k.kernel_shape[1], k.kernel_shape[2]);
    let expected_w = c_out * c_in_g * kd * kh * kw;
    if w.numel() != expected_w {
        return Err(DnnError::ShapeMismatch("Conv weight shape mismatch"));
    }
    if let Some(b) = bias {
        if b.len() != c_out {
            return Err(DnnError::ShapeMismatch("Conv bias length mismatch"));
        }
    }
    let in_dims = [din, h, win];
    let out_shape = outputs[0].shape();
    let out_dims = [out_shape[2], out_shape[3], out_shape[4]];
    let pads: Vec<(usize, usize)> = (0..3).map(|d| k.pad(in_dims[d], d)).collect();
    let od = outputs[0].data_mut();
    let xd = x.data();
    let wd = w.data();

    for bn in 0..n {
        for g in 0..group {
            let in_off = g * c_in_g;
            let out_off = g * (c_out / group);
            for oc in 0..(c_out / group) {
                let wt_base = (out_off + oc) * (c_in_g * kd * kh * kw);
                for oz in 0..out_dims[0] {
                    let sz = oz as isize * k.strides[0] as isize - pads[0].0 as isize;
                    for oy in 0..out_dims[1] {
                        let sy = oy as isize * k.strides[1] as isize - pads[1].0 as isize;
                        for ox in 0..out_dims[2] {
                            let sx = ox as isize * k.strides[2] as isize - pads[2].0 as isize;
                            let mut acc = 0.0f32;
                            for ic in 0..c_in_g {
                                let xc = in_off + ic;
                                for kz in 0..kd {
                                    let z = sz + kz as isize * k.dilations[0] as isize;
                                    if z < 0 || z >= din as isize {
                                        continue;
                                    }
                                    let z = z as usize;
                                    for ky in 0..kh {
                                        let y = sy + ky as isize * k.dilations[1] as isize;
                                        if y < 0 || y >= h as isize {
                                            continue;
                                        }
                                        let y = y as usize;
                                        for kx in 0..kw {
                                            let xx = sx + kx as isize * k.dilations[2] as isize;
                                            if xx < 0 || xx >= win as isize {
                                                continue;
                                            }
                                            let xx = xx as usize;
                                            let xv = xd
                                                [(((bn * c_in + xc) * din + z) * h + y) * win + xx];
                                            let wv =
                                                wd[wt_base + ((ic * kd + kz) * kh + ky) * kw + kx];
                                            acc += xv * wv;
                                        }
                                    }
                                }
                            }
                            if let Some(b) = bias {
                                acc += b[out_off + oc];
                            }
                            let idx = ((((bn * c_out + out_off + oc) * out_dims[0]) + oz)
                                * out_dims[1]
                                + oy)
                                * out_dims[2]
                                + ox;
                            od[idx] = acc;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Transposed convolution (ConvTranspose), 2D NCHW
// ---------------------------------------------------------------------------

/// 2-D transposed convolution (`ConvTranspose`) over NCHW tensors — the
/// learnable upsampling used by segmentation/decoder heads. Implemented as
/// scatter-accumulation: every input element distributes `x * W` over its
/// receptive field in the output.
///
/// Weight layout is `[C_in, C_out / group, kH, kW]` (ONNX order); optional
/// bias is `[C_out]`. `auto_pad` other than `NOTSET` is rejected.
pub struct ConvTranspose {
    kernel_shape: Vec<usize>,
    strides: Vec<usize>,
    dilations: Vec<usize>,
    pads: Vec<usize>,
    output_padding: Vec<usize>,
    group: usize,
}

impl ConvTranspose {
    /// Build a kernel from parsed ONNX attributes.
    pub fn new(attrs: &[Attribute]) -> Result<Self> {
        let kernel_shape = match attr(attrs, "kernel_shape") {
            Some(a) => a.ints_usize(),
            None => return Err(DnnError::Unsupported("ConvTranspose requires kernel_shape")),
        };
        let strides = match attr(attrs, "strides") {
            Some(a) => a.ints_usize(),
            None => vec![1, 1],
        };
        let dilations = match attr(attrs, "dilations") {
            Some(a) => a.ints_usize(),
            None => vec![1, 1],
        };
        let pads = match attr(attrs, "pads") {
            Some(a) => a.ints_usize(),
            None => vec![0, 0, 0, 0],
        };
        let output_padding = match attr(attrs, "output_padding") {
            Some(a) => a.ints_usize(),
            None => vec![0, 0],
        };
        let group = attr_int(attrs, "group", 1) as usize;
        let auto_pad = attr_str(attrs, "auto_pad", "");
        if kernel_shape.len() != 2 || strides.len() != 2 || dilations.len() != 2 {
            return Err(DnnError::Unsupported(
                "ConvTranspose requires 2-D kernel_shape/strides/dilations",
            ));
        }
        if kernel_shape.contains(&0) || strides.contains(&0) || dilations.contains(&0) {
            return Err(DnnError::ValueError(
                "ConvTranspose kernel/stride/dilation must be > 0",
            ));
        }
        if group == 0 {
            return Err(DnnError::ValueError("ConvTranspose group must be > 0"));
        }
        if !auto_pad.is_empty() && auto_pad != "NOTSET" {
            return Err(DnnError::Unsupported(
                "ConvTranspose auto_pad modes are not supported",
            ));
        }
        // ONNX pads order: [h_begin, w_begin, h_end, w_end].
        let pads = if pads.len() == 4 {
            pads
        } else if pads.len() == 2 {
            vec![pads[0], pads[1], pads[0], pads[1]]
        } else {
            vec![0, 0, 0, 0]
        };
        let output_padding = if output_padding.len() == 2 {
            output_padding
        } else {
            vec![0, 0]
        };
        Ok(Self {
            kernel_shape,
            strides,
            dilations,
            pads,
            output_padding,
            group,
        })
    }
}

impl Operator for ConvTranspose {
    fn op_type(&self) -> &'static str {
        "ConvTranspose"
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

    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs[0]
            .clone()
            .ok_or(DnnError::Infer("ConvTranspose X"))?;
        let w = inputs[1]
            .clone()
            .ok_or(DnnError::Infer("ConvTranspose W"))?;
        if x.len() != 4 || w.len() != 4 {
            return Err(DnnError::ShapeMismatch(
                "ConvTranspose expects NCHW input and 4-D weight",
            ));
        }
        let (n, _c_in, h, win) = (x[0], x[1], x[2], x[3]);
        let c_out = w[1] * self.group;
        let (k_h, k_w) = (self.kernel_shape[0], self.kernel_shape[1]);
        let (sh, sw) = (self.strides[0], self.strides[1]);
        let (dh, dw) = (self.dilations[0], self.dilations[1]);
        let (op_h, op_w) = (self.output_padding[0], self.output_padding[1]);
        // out = (in - 1) * stride - 2 * pad + dilation * (kernel - 1) +
        //       output_padding + 1
        let out_dim = |size: usize,
                       stride: usize,
                       pad_total: usize,
                       dil: usize,
                       k: usize,
                       op: usize|
         -> Result<usize> {
            let base = size
                .checked_sub(1)
                .and_then(|v| v.checked_mul(stride))
                .ok_or(DnnError::ShapeMismatch("ConvTranspose output overflow"))?;
            if pad_total > base {
                return Err(DnnError::ShapeMismatch(
                    "ConvTranspose padding exceeds input extent",
                ));
            }
            let kern = dil
                .checked_mul(k)
                .and_then(|v| v.checked_sub(dil))
                .ok_or(DnnError::ShapeMismatch("ConvTranspose dilation overflow"))?;
            base.checked_sub(pad_total)
                .and_then(|v| v.checked_add(kern))
                .and_then(|v| v.checked_add(op))
                .and_then(|v| v.checked_add(1))
                .ok_or(DnnError::ShapeMismatch("ConvTranspose output overflow"))
        };
        let out_h = out_dim(h, sh, self.pads[0] + self.pads[2], dh, k_h, op_h)?;
        let out_w = out_dim(win, sw, self.pads[1] + self.pads[3], dw, k_w, op_w)?;
        if out_h == 0 || out_w == 0 {
            return Err(DnnError::ShapeMismatch(
                "ConvTranspose non-positive output size",
            ));
        }
        let shape = vec![n, c_out, out_h, out_w];
        validate_shape(&shape)?;
        Ok(vec![shape])
    }

    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let w = inputs[1];
        let bias = inputs.get(2).map(|t| t.data());
        let (n, c_in, h, win) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let c_out_g = w.shape()[1];
        let c_out = c_out_g * self.group;
        let (k_h, k_w) = (self.kernel_shape[0], self.kernel_shape[1]);
        let expected_w = c_in * c_out_g * k_h * k_w;
        if w.numel() != expected_w {
            return Err(DnnError::ShapeMismatch(
                "ConvTranspose weight shape mismatch",
            ));
        }
        if let Some(b) = bias {
            if b.len() != c_out {
                return Err(DnnError::ShapeMismatch(
                    "ConvTranspose bias length mismatch",
                ));
            }
        }
        let (p_hb, p_wb) = (self.pads[0], self.pads[1]);
        let (sh, sw) = (self.strides[0], self.strides[1]);
        let (dh, dw) = (self.dilations[0], self.dilations[1]);
        let out_h = outputs[0].shape()[2];
        let out_w = outputs[0].shape()[3];
        let od = outputs[0].data_mut();
        let xd = x.data();
        let wd = w.data();
        let c_in_g = c_in / self.group;

        for bn in 0..n {
            for g in 0..self.group {
                for ic_g in 0..c_in_g {
                    let ic = g * c_in_g + ic_g;
                    let w_base = (ic * c_out_g) * k_h * k_w;
                    for iy in 0..h {
                        for ix in 0..win {
                            let xv = xd[((bn * c_in + ic) * h + iy) * win + ix];
                            for oc_g in 0..c_out_g {
                                let oc = g * c_out_g + oc_g;
                                for ky in 0..k_h {
                                    let oy = iy as isize * sh as isize - p_hb as isize
                                        + (ky * dh) as isize;
                                    if oy < 0 || oy >= out_h as isize {
                                        continue;
                                    }
                                    for kx in 0..k_w {
                                        let ox = ix as isize * sw as isize - p_wb as isize
                                            + (kx * dw) as isize;
                                        if ox < 0 || ox >= out_w as isize {
                                            continue;
                                        }
                                        let wv = wd[w_base + (oc_g * k_h + ky) * k_w + kx];
                                        let idx = ((bn * c_out + oc) * out_h + oy as usize) * out_w
                                            + ox as usize;
                                        od[idx] += xv * wv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(b) = bias {
            let plane = out_h * out_w;
            for (oc, bv) in b.iter().enumerate() {
                let base = oc * plane;
                for bn in 0..n {
                    let base = base + bn * c_out * plane;
                    for o in od[base..base + plane].iter_mut() {
                        *o += bv;
                    }
                }
            }
        }
        Ok(())
    }
}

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
        if x.len() != 4 {
            return Err(DnnError::ShapeMismatch("Pool X must be NCHW rank 4"));
        }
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
        if x.rank() < 2 {
            return Err(DnnError::ShapeMismatch(
                "BatchNormalization needs a channel axis",
            ));
        }
        let c = x.shape()[1];
        // Every per-channel parameter is indexed by channel below.
        if scale.len() < c || b.len() < c || mean.len() < c || var.len() < c {
            return Err(DnnError::ShapeMismatch(
                "BatchNormalization: scale/B/mean/var shorter than channels",
            ));
        }
        let inner: usize = x.shape()[2..].iter().product();
        if inner == 0 || c == 0 {
            return Ok(());
        }
        let xd = x.data();
        let od = outputs[0].data_mut();
        if od.len() < xd.len() {
            return Err(DnnError::ShapeMismatch(
                "BatchNormalization: output smaller than input",
            ));
        }
        for i in 0..x.numel() {
            let ch = (i / inner) % c;
            let s = scale[ch];
            let bb = b[ch];
            let m = mean[ch];
            let v = var[ch];
            od[i] = (xd[i] - m) / libm::sqrtf(v + self.epsilon) * s + bb;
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
        if a.len() != 2 || b.len() != 2 {
            return Err(DnnError::ShapeMismatch("Gemm operands must be rank 2"));
        }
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
// MatMulInteger
// ---------------------------------------------------------------------------

/// `MatMulInteger` — integer matrix multiply on quantized operands:
///
/// ```text
/// y[m, n] = Σ_k (a[m, k] - a_zp[k]) * (b[k, n] - b_zp[n])
/// ```
///
/// Operands are `uint8`/`int8` values stored in the `f32` activation buffer.
/// Zero points may be scalars or vectors (per-row of `A` / per-column of `B`).
/// The integer-32 result is stored exactly as integral `f32` values tagged
/// `Int32`.
pub struct MatMulInteger;

impl Operator for MatMulInteger {
    fn op_type(&self) -> &'static str {
        "MatMulInteger"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let a = inputs[0]
            .clone()
            .ok_or(DnnError::Infer("MatMulInteger A"))?;
        let b = inputs[1]
            .clone()
            .ok_or(DnnError::Infer("MatMulInteger B"))?;
        let shape = matmul_shape(&a, &b)?;
        Ok(vec![shape])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        if inputs.len() < 2 {
            return Err(DnnError::ValueError("MatMulInteger needs A and B"));
        }
        outputs[0].set_dtype(DataType::Int32);
        // Logical [batch, M, K] / [batch, K, N] views with broadcasting on the
        // leading dims (same semantics as the float `MatMul`).
        let a = inputs[0];
        let b = inputs[1];
        if a.rank() == 0 || b.rank() == 0 {
            return Err(DnnError::ShapeMismatch(
                "MatMulInteger operands must have a rank",
            ));
        }
        let a_1d = a.rank() == 1;
        let b_1d = b.rank() == 1;
        let a_log: Vec<usize> = if a_1d {
            alloc::vec![1, a.shape()[0]]
        } else {
            a.shape().to_vec()
        };
        let b_log: Vec<usize> = if b_1d {
            alloc::vec![b.shape()[0], 1]
        } else {
            b.shape().to_vec()
        };
        let m = a_log[a_log.len() - 2];
        let ka = a_log[a_log.len() - 1];
        let kb = b_log[b_log.len() - 2];
        if ka != kb {
            return Err(DnnError::ShapeMismatch("MatMulInteger inner dim mismatch"));
        }
        let nn = b_log[b_log.len() - 1];
        let a_batch = &a_log[..a_log.len() - 2];
        let b_batch = &b_log[..b_log.len() - 2];
        let nb = a_batch.len().max(b_batch.len());
        let mut batch = alloc::vec![1usize; nb];
        for i in 0..nb {
            let ai = if i < nb - a_batch.len() {
                1
            } else {
                a_batch[i - (nb - a_batch.len())]
            };
            let bi = if i < nb - b_batch.len() {
                1
            } else {
                b_batch[i - (nb - b_batch.len())]
            };
            if ai != bi && ai != 1 && bi != 1 {
                return Err(DnnError::ShapeMismatch("MatMulInteger batch broadcast"));
            }
            batch[i] = ai.max(bi);
        }

        // Zero points: scalar, per-row (length M) for A, per-column (N) for B.
        let azp_t = inputs.get(2).copied();
        let bzp_t = inputs.get(3).copied();
        let azp = azp_t.map(|t| t.data().to_vec()).unwrap_or_default();
        let bzp = bzp_t.map(|t| t.data().to_vec()).unwrap_or_default();

        let ad = a.data();
        let bd = b.data();
        let od = outputs[0].data_mut();
        for bi in 0..batch.iter().product::<usize>() {
            let a_bi = operand_batch_index(&batch, a_batch, bi);
            let b_bi = operand_batch_index(&batch, b_batch, bi);
            let a_off = a_bi * m * ka;
            let b_off = b_bi * kb * nn;
            for i in 0..m {
                let azp_i = match azp.len() {
                    0 => 0.0f32,
                    1 => azp[0],
                    len if len == m => azp[i],
                    _ => return Err(DnnError::ShapeMismatch("MatMulInteger a_zero_point")),
                };
                // Quantized operands are integral; saturate the cast so a
                // malformed model cannot overflow the accumulator.
                let azp_i = azp_i as i64;
                for j in 0..nn {
                    let mut acc = 0i64;
                    for k in 0..ka {
                        let av = *ad
                            .get(a_off + i * ka + k)
                            .ok_or(DnnError::ShapeMismatch("MatMulInteger A/shape mismatch"))?
                            as i64;
                        let bv = *bd
                            .get(b_off + k * nn + j)
                            .ok_or(DnnError::ShapeMismatch("MatMulInteger B/shape mismatch"))?
                            as i64;
                        let bzp_v = match bzp.len() {
                            0 => 0i64,
                            1 => bzp[0] as i64,
                            len if len == nn => bzp[j] as i64,
                            _ => return Err(DnnError::ShapeMismatch("MatMulInteger b_zero_point")),
                        };
                        acc = acc.saturating_add(
                            av.saturating_sub(azp_i)
                                .saturating_mul(bv.saturating_sub(bzp_v)),
                        );
                    }
                    let slot = od
                        .get_mut(bi * m * nn + i * nn + j)
                        .ok_or(DnnError::ShapeMismatch("MatMulInteger output too small"))?;
                    *slot = acc as f32;
                }
            }
        }
        Ok(())
    }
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
        if rank == 0 {
            return Err(DnnError::ShapeMismatch("Softmax input must have a rank"));
        }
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
                    let e = libm::expf(xd[base + d * inner] - max);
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
        if perm.iter().any(|&p| p >= s.len()) {
            return Err(DnnError::ShapeMismatch(
                "Transpose perm index out of range for input rank",
            ));
        }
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

    /// Resolve the (possibly negative) `axis` attribute against `rank`.
    fn axis(&self, rank: usize) -> Result<usize> {
        let axis = if self.axis < 0 {
            self.axis + rank as isize
        } else {
            self.axis
        };
        if axis < 0 || axis as usize >= rank {
            return Err(DnnError::ShapeMismatch("Concat: axis out of range"));
        }
        Ok(axis as usize)
    }
}
impl Operator for Concat {
    fn op_type(&self) -> &'static str {
        "Concat"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let mut out = inputs[0].clone().ok_or(DnnError::Infer("Concat input 0"))?;
        let rank = out.len();
        let axis = self.axis(rank)?;
        for inp in &inputs[1..] {
            let s = inp.clone().ok_or(DnnError::Infer("Concat input"))?;
            if s.len() != rank {
                return Err(DnnError::ShapeMismatch("Concat: inputs differ in rank"));
            }
            for (d, (&want, &got)) in out.iter().zip(s.iter()).enumerate() {
                if d != axis && want != got {
                    return Err(DnnError::ShapeMismatch(
                        "Concat: non-axis dimensions differ",
                    ));
                }
            }
            out[axis] = out[axis]
                .checked_add(s[axis])
                .ok_or(DnnError::ShapeMismatch("Concat: axis size overflow"))?;
        }
        validate_shape(&out)?;
        Ok(vec![out])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let rank = inputs[0].rank();
        let axis = self.axis(rank)?;
        let mut offsets = Vec::with_capacity(inputs.len());
        let mut off = 0usize;
        for t in inputs {
            if t.rank() != rank {
                return Err(DnnError::ShapeMismatch("Concat: inputs differ in rank"));
            }
            offsets.push(off);
            off += t.shape()[axis];
        }
        if outputs[0].rank() != rank {
            return Err(DnnError::ShapeMismatch("Concat: output rank mismatch"));
        }
        let out_axis = outputs[0].shape()[axis];
        let od = outputs[0].data_mut();
        for (ti, t) in inputs.iter().enumerate() {
            let td = t.data();
            let axis_size = t.shape()[axis];
            // Nothing to copy from an empty input (and the strides below would
            // divide by zero).
            if axis_size == 0 || td.is_empty() {
                continue;
            }
            // Iterate all elements, remapping axis index.
            let outer_stride: usize = t.shape()[axis..].iter().product();
            if outer_stride == 0 {
                continue;
            }
            let inner = outer_stride / axis_size;
            let dst_axis_base = offsets[ti];
            for (flat, &val) in td.iter().enumerate() {
                let outer_linear = flat / outer_stride;
                let within = flat % outer_stride;
                let local_axis = within / inner.max(1);
                let inner_idx = within % inner.max(1);
                let dst_flat = outer_linear * (out_axis * inner)
                    + (dst_axis_base + local_axis) * inner
                    + inner_idx;
                let slot = od
                    .get_mut(dst_flat)
                    .ok_or(DnnError::ShapeMismatch("Concat: output too small"))?;
                *slot = val;
            }
        }
        Ok(())
    }
}

/// One axis of a resolved `Slice`: take `len` elements from the source axis
/// starting at `start`, advancing by the (non-zero, possibly negative) `step`.
///
/// Every index produced by a `SliceRange` (`start + step * i` for
/// `i in 0..len`) is guaranteed to be inside the source dimension, so the
/// executor cannot index out of bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SliceRange {
    /// First source index along this axis.
    pub start: i64,
    /// Signed stride between consecutive source indices (never zero).
    pub step: i64,
    /// Number of elements taken along this axis (the output dimension).
    pub len: usize,
}

/// Cap applied to raw `starts`/`ends`/`steps`/`axes` operands so that all
/// subsequent `i64` index arithmetic is overflow-free. Tensor dimensions are
/// bounded by [`crate::tensor::MAX_TENSOR_ELEMENTS`] (`2^28`), so any operand
/// beyond this cap is already saturating in effect.
const SLICE_OPERAND_CAP: i64 = 1 << 40;

/// Read a `Slice` index operand, clamped into the overflow-free range.
///
/// The tensor storage is `f32`, and `f32 as i64` saturates (and maps `NaN` to
/// `0`) in Rust, so a malformed model cannot produce an out-of-range cast.
#[inline]
fn slice_operand(v: f32) -> i64 {
    (v as i64).clamp(-SLICE_OPERAND_CAP, SLICE_OPERAND_CAP)
}

/// Resolve the ONNX `Slice` inputs (`data`, `starts`, `ends`, optional `axes`
/// and `steps`) into one [`SliceRange`] per input axis.
///
/// Axes not named by `axes` keep their full extent. All operands come from
/// untrusted model data, so every length, axis, and step is validated here;
/// shape inference ([`crate::graph::Graph`]) and the kernel share this
/// function so the preallocated output shape can never disagree with the
/// indices the kernel walks.
pub(crate) fn resolve_slice(inputs: &[&Tensor]) -> Result<Vec<SliceRange>> {
    if inputs.len() < 3 {
        return Err(DnnError::Graph("Slice needs data/starts/ends inputs"));
    }
    let x = inputs[0];
    let rank = x.rank();
    let starts = inputs[1].data();
    let ends = inputs[2].data();
    if starts.len() != ends.len() {
        return Err(DnnError::ShapeMismatch("Slice: starts/ends length differ"));
    }
    if starts.len() > rank {
        return Err(DnnError::ShapeMismatch("Slice: more starts than axes"));
    }
    // `axes`/`steps` are optional; an empty tensor means "not supplied".
    let axes = inputs.get(3).filter(|t| t.numel() > 0).map(|t| t.data());
    let steps = inputs.get(4).filter(|t| t.numel() > 0).map(|t| t.data());
    if axes.is_some_and(|a| a.len() != starts.len()) {
        return Err(DnnError::ShapeMismatch("Slice: axes/starts length differ"));
    }
    if steps.is_some_and(|s| s.len() != starts.len()) {
        return Err(DnnError::ShapeMismatch("Slice: steps/starts length differ"));
    }

    // Default: every axis fully retained.
    let mut ranges: Vec<SliceRange> = x
        .shape()
        .iter()
        .map(|&d| SliceRange {
            start: 0,
            step: 1,
            len: d,
        })
        .collect();
    let mut seen = vec![false; rank];
    for i in 0..starts.len() {
        // `axes` defaults to the leading axes, and negative axes count from
        // the end (ONNX Slice-10 and later).
        let raw_axis = axes.map_or(i as i64, |a| slice_operand(a[i]));
        let axis = if raw_axis < 0 {
            raw_axis + rank as i64
        } else {
            raw_axis
        };
        if axis < 0 || axis >= rank as i64 {
            return Err(DnnError::ValueError("Slice: axis out of range"));
        }
        let axis = axis as usize;
        if seen[axis] {
            return Err(DnnError::ValueError("Slice: duplicate axis"));
        }
        seen[axis] = true;

        let step = steps.map_or(1, |s| slice_operand(s[i]));
        if step == 0 {
            return Err(DnnError::ValueError("Slice step must be non-zero"));
        }
        let dim = x.shape()[axis] as i64;
        if dim == 0 {
            ranges[axis] = SliceRange {
                start: 0,
                step,
                len: 0,
            };
            continue;
        }
        let raw_start = slice_operand(starts[i]);
        let raw_end = slice_operand(ends[i]);
        let start = if raw_start < 0 {
            raw_start + dim
        } else {
            raw_start
        };
        let end = if raw_end < 0 { raw_end + dim } else { raw_end };
        // Forward slices clamp into `[0, dim]`; reverse slices walk down to
        // (but not past) `end`, so they clamp into `[0, dim - 1]` with `-1`
        // meaning "run off the front".
        let (start, len) = if step > 0 {
            let start = start.clamp(0, dim);
            let end = end.clamp(0, dim);
            (start, ((end - start).max(0) + step - 1) / step)
        } else {
            let start = start.clamp(0, dim - 1);
            let end = end.clamp(-1, dim - 1);
            let back = -step;
            (start, ((start - end).max(0) + back - 1) / back)
        };
        ranges[axis] = SliceRange {
            start,
            step,
            len: len as usize,
        };
    }
    Ok(ranges)
}

/// The output shape implied by resolved [`SliceRange`]s.
pub(crate) fn slice_out_shape(ranges: &[SliceRange]) -> Vec<usize> {
    ranges.iter().map(|r| r.len).collect()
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
        if outputs.is_empty() {
            return Err(DnnError::Graph("Slice needs an output"));
        }
        let ranges = resolve_slice(inputs)?;
        let x = inputs[0];
        let out_shape = slice_out_shape(&ranges);
        validate_shape(&out_shape)?;
        let mut result = Tensor::new(x.dtype(), &out_shape);
        fill_slice(x, &ranges, &mut result)?;
        outputs[0] = result;
        Ok(())
    }
}

/// Copy the selected elements of `x` into `out`, walking the output in
/// row-major order so each output element is written exactly once.
fn fill_slice(x: &Tensor, ranges: &[SliceRange], out: &mut Tensor) -> Result<()> {
    let rank = ranges.len();
    let total = out.numel();
    let src_shape = x.shape().to_vec();
    let src_strides = x.strides().to_vec();
    let mut coord = vec![0usize; rank];
    let src_data = x.data();
    for slot in out.data_mut().iter_mut().take(total) {
        let mut src = 0usize;
        for (d, r) in ranges.iter().enumerate() {
            let idx = r.start + r.step * coord[d] as i64;
            if idx < 0 || idx as usize >= src_shape[d] {
                return Err(DnnError::ValueError("Slice: index out of range"));
            }
            src += idx as usize * src_strides[d];
        }
        // `resolve_slice` keeps every index in range, so this is defensive.
        *slot = *src_data
            .get(src)
            .ok_or(DnnError::ShapeMismatch("Slice: source index out of range"))?;
        // Row-major increment of the output coordinate.
        for d in (0..rank).rev() {
            coord[d] += 1;
            if coord[d] < ranges[d].len {
                break;
            }
            coord[d] = 0;
        }
    }
    Ok(())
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
                .map(|(a, s)| libm::round(*a as f64 * *s as f64) as usize)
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
        if out_shape.len() != rank {
            return Err(DnnError::ShapeMismatch(
                "Resize output rank does not match input rank",
            ));
        }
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
            libm::roundf(sidx[d])
        } else {
            libm::floorf(sidx[d])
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
    let y0 = libm::floorf(y).clamp(0.0, (h - 1) as f32) as usize;
    let x0 = libm::floorf(x).clamp(0.0, (w - 1) as f32) as usize;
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

        let (batches, num_boxes) = match boxes.rank() {
            // [batch, num_boxes, 4]
            3 => (boxes.shape()[0], boxes.shape()[1]),
            // [num_boxes, 4]
            2 => (1, boxes.shape()[0]),
            _ => {
                return Err(DnnError::ShapeMismatch(
                    "NonMaxSuppression boxes must be rank 2 or 3",
                ))
            }
        };
        if boxes.shape()[boxes.rank() - 1] != 4 {
            return Err(DnnError::ShapeMismatch(
                "NonMaxSuppression boxes must end in 4 coordinates",
            ));
        }
        let num_classes = if scores.rank() == 3 {
            scores.shape()[1]
        } else {
            1
        };
        // Scores are indexed as [batch, class, box]; a malformed model can
        // declare a shape that does not cover that, so check it once here.
        let needed = batches
            .checked_mul(num_classes)
            .and_then(|v| v.checked_mul(num_boxes))
            .ok_or(DnnError::ShapeMismatch("NonMaxSuppression scores overflow"))?;
        if scores.numel() < needed {
            return Err(DnnError::ShapeMismatch(
                "NonMaxSuppression scores smaller than boxes/classes",
            ));
        }

        let mut selected: Vec<[usize; 3]> = Vec::new();
        for b in 0..batches {
            for c in 0..num_classes {
                let mut cand: Vec<(usize, f32)> = Vec::new();
                for box_i in 0..num_boxes {
                    let flat = if scores.rank() == 3 {
                        (b * num_classes + c) * num_boxes + box_i
                    } else {
                        box_i
                    };
                    let sc = *scores
                        .data()
                        .get(flat)
                        .ok_or(DnnError::ShapeMismatch("NonMaxSuppression score index"))?;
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
    // Defensive: `NonMaxSuppression::run` validates the box layout, so a
    // missing coordinate can only come from a malformed tensor. Treat it as an
    // empty box rather than panicking.
    let coord = |b: usize, k: usize| bx.get(b * 4 + k).copied().unwrap_or(0.0);
    let (xi0, yi0, xi1, yi1) = (coord(bi, 0), coord(bi, 1), coord(bi, 2), coord(bi, 3));
    let (xj0, yj0, xj1, yj1) = (coord(bj, 0), coord(bj, 1), coord(bj, 2), coord(bj, 3));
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

// ---------------------------------------------------------------------------
// Standalone elementwise binary ops (with NumPy-style broadcasting)
// ---------------------------------------------------------------------------

/// Broadcast two shapes following ONNX multidirectional broadcasting rules.
pub(crate) fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = alloc::vec![0usize; rank];
    for (i, slot) in out.iter_mut().enumerate() {
        // Right-align both shapes against the output rank.
        let ai = i as isize - (rank - a.len()) as isize;
        let bi = i as isize - (rank - b.len()) as isize;
        let da = (ai >= 0)
            .then(|| a.get(ai as usize).copied())
            .flatten()
            .unwrap_or(1);
        let db = (bi >= 0)
            .then(|| b.get(bi as usize).copied())
            .flatten()
            .unwrap_or(1);
        if da != db && da != 1 && db != 1 {
            return Err(DnnError::ShapeMismatch(
                "broadcast: incompatible dimensions",
            ));
        }
        *slot = da.max(db);
    }
    validate_shape(&out)?;
    Ok(out)
}

/// Strides for walking `shape` as if laid out inside `out_shape` (right
/// aligned); broadcast (size-1 vs >1) dimensions get stride 0.
///
/// A `shape` with a higher rank than `out_shape` cannot be broadcast into it;
/// the extra leading dimensions are dropped rather than indexing out of
/// bounds (callers validate compatibility via [`broadcast_shapes`] first).
fn broadcast_strides(shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let mut s = alloc::vec![0usize; out_shape.len()];
    // Right-align `shape` inside `out_shape`.
    let skip = shape.len().saturating_sub(out_shape.len());
    let shape = &shape[skip..];
    let off = out_shape.len() - shape.len();
    let mut own = alloc::vec![0usize; shape.len()];
    let mut acc = 1usize;
    for i in (0..shape.len()).rev() {
        own[i] = acc;
        acc = acc.saturating_mul(shape[i]);
    }
    for i in 0..shape.len() {
        s[off + i] = if shape[i] == 1 && out_shape[off + i] != 1 {
            0
        } else {
            own[i]
        };
    }
    s
}

/// The supported standalone binary elementwise kernels.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinaryKind {
    /// Elementwise addition.
    Add,
    /// Elementwise subtraction.
    Sub,
    /// Elementwise multiplication.
    Mul,
    /// Elementwise division.
    Div,
    /// Elementwise minimum.
    Min,
    /// Elementwise maximum.
    Max,
    /// First operand raised to the power of the second (`Pow`).
    Pow,
}

impl BinaryKind {
    fn op_type_name(self) -> &'static str {
        match self {
            BinaryKind::Add => "Add",
            BinaryKind::Sub => "Sub",
            BinaryKind::Mul => "Mul",
            BinaryKind::Div => "Div",
            BinaryKind::Min => "Min",
            BinaryKind::Max => "Max",
            BinaryKind::Pow => "Pow",
        }
    }

    fn eval(self, a: f32, b: f32) -> f32 {
        match self {
            BinaryKind::Add => a + b,
            BinaryKind::Sub => a - b,
            BinaryKind::Mul => a * b,
            BinaryKind::Div => a / b,
            BinaryKind::Min => a.min(b),
            BinaryKind::Max => a.max(b),
            BinaryKind::Pow => libm::powf(a, b),
        }
    }
}

/// A standalone broadcasted binary elementwise operator (`Add`/`Sub`/`Mul`/
/// `Div`/`Min`/`Max` as explicit graph nodes rather than fused kernels).
pub struct BinaryElementwise {
    kind: BinaryKind,
}

impl BinaryElementwise {
    /// Build a kernel for `kind`.
    pub const fn new(kind: BinaryKind) -> Self {
        Self { kind }
    }
}

impl Operator for BinaryElementwise {
    fn op_type(&self) -> &'static str {
        self.kind.op_type_name()
    }

    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let a = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("elementwise lhs"))?;
        let b = inputs
            .get(1)
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("elementwise rhs"))?;
        Ok(vec![broadcast_shapes(&a, &b)?])
    }

    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let a = inputs.first().ok_or(DnnError::Graph("missing lhs"))?;
        let b = inputs.get(1).ok_or(DnnError::Graph("missing rhs"))?;
        let out_shape = outputs[0].shape().to_vec();
        let rank = out_shape.len();
        let sa = broadcast_strides(a.shape(), &out_shape);
        let sb = broadcast_strides(b.shape(), &out_shape);
        let (adata, bdata, odata) = (a.data(), b.data(), outputs[0].data_mut());
        for (flat, o) in odata.iter_mut().enumerate() {
            let mut rem = flat;
            let mut oa = 0usize;
            let mut ob = 0usize;
            for i in (0..rank).rev() {
                let d = rem % out_shape[i];
                rem /= out_shape[i];
                oa += d * sa[i];
                ob += d * sb[i];
            }
            *o = self.kind.eval(adata[oa], bdata[ob]);
        }
        Ok(())
    }
}

/// Elementwise clip: `min(max(x, min), max)` with optional lower/upper bounds
/// taken from runtime inputs 1/2 (opset >= 11) or the `min`/`max` attributes
/// (older opsets).
pub struct Clip {
    min_attr: Option<f32>,
    max_attr: Option<f32>,
}

impl Clip {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        let min_attr = attr(attrs, "min").map(|a| a.f);
        let max_attr = attr(attrs, "max").map(|a| a.f);
        Self { min_attr, max_attr }
    }
}

impl Operator for Clip {
    fn op_type(&self) -> &'static str {
        "Clip"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("Clip input"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let lo = inputs
            .get(1)
            .filter(|t| t.numel() > 0)
            .map(|t| t.data()[0])
            .or(self.min_attr);
        let hi = inputs
            .get(2)
            .filter(|t| t.numel() > 0)
            .map(|t| t.data()[0])
            .or(self.max_attr);
        for (o, &v) in outputs[0]
            .data_mut()
            .iter_mut()
            .zip(inputs[0].data().iter())
        {
            let mut x = v;
            if let Some(lo) = lo {
                x = x.max(lo);
            }
            if let Some(hi) = hi {
                x = x.min(hi);
            }
            *o = x;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------

/// Which statistic a [`Reduce`] kernel computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReduceKind {
    /// Sum over the reduced axes.
    Sum,
    /// Arithmetic mean over the reduced axes.
    Mean,
    /// Maximum over the reduced axes (`ReduceMax`).
    Max,
    /// Minimum over the reduced axes (`ReduceMin`).
    Min,
    /// Product over the reduced axes (`ReduceProd`).
    Prod,
}

impl ReduceKind {
    fn init(self) -> f32 {
        match self {
            ReduceKind::Sum | ReduceKind::Mean => 0.0,
            ReduceKind::Max => f32::NEG_INFINITY,
            ReduceKind::Min => f32::INFINITY,
            ReduceKind::Prod => 1.0,
        }
    }

    fn combine(self, acc: f32, v: f32) -> f32 {
        match self {
            ReduceKind::Sum | ReduceKind::Mean => acc + v,
            ReduceKind::Max => acc.max(v),
            ReduceKind::Min => acc.min(v),
            ReduceKind::Prod => acc * v,
        }
    }
    fn finish(self, acc: f32, count: usize) -> f32 {
        match self {
            ReduceKind::Sum => acc,
            ReduceKind::Mean => {
                if count == 0 {
                    0.0
                } else {
                    acc / count as f32
                }
            }
            // Max/Min/Prod need no post-pass.
            ReduceKind::Max | ReduceKind::Min | ReduceKind::Prod => acc,
        }
    }
    fn op_type_name(self) -> &'static str {
        match self {
            ReduceKind::Sum => "ReduceSum",
            ReduceKind::Mean => "ReduceMean",
            ReduceKind::Max => "ReduceMax",
            ReduceKind::Min => "ReduceMin",
            ReduceKind::Prod => "ReduceProd",
        }
    }
}

/// `ReduceSum` / `ReduceMean`: reduce over `axes` (runtime input 1 for opset
/// 13 and later, else the `axes` attribute). An empty axes set reduces all
/// dimensions unless `noop_with_empty_axes` is set. `keepdims` (default on)
/// keeps reduced dimensions as size-1.
pub struct Reduce {
    kind: ReduceKind,
    axes_attr: Vec<i64>,
    keepdims: bool,
    noop_with_empty_axes: bool,
}

impl Reduce {
    /// Build a kernel from parsed attributes.
    pub fn new(kind: ReduceKind, attrs: &[Attribute]) -> Self {
        Self {
            kind,
            axes_attr: attr_ints(attrs, "axes"),
            keepdims: attr_int(attrs, "keepdims", 1) != 0,
            noop_with_empty_axes: attr_int(attrs, "noop_with_empty_axes", 0) != 0,
        }
    }

    fn resolve_axes(&self, rank: usize, axes_input: Option<&[f32]>) -> Vec<usize> {
        let raw: Vec<i64> = match axes_input {
            Some(v) if !v.is_empty() => v.iter().map(|&a| a as i64).collect(),
            _ => self.axes_attr.clone(),
        };
        if raw.is_empty() {
            if self.noop_with_empty_axes {
                return Vec::new();
            }
            return (0..rank).collect();
        }
        raw.iter()
            .map(|&a| if a < 0 { a + rank as i64 } else { a })
            .filter(|&a| a >= 0 && (a as usize) < rank)
            .map(|a| a as usize)
            .collect()
    }
}

impl Operator for Reduce {
    fn op_type(&self) -> &'static str {
        self.kind.op_type_name()
    }

    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("reduce input"))?;
        let axes_input = inputs.get(1).cloned().flatten();
        let axes = match &axes_input {
            // Runtime axes values only exist at run time; static shape
            // inference for dynamic-axes reductions is not supported.
            Some(_) => return Err(DnnError::Infer("reduce axes resolved at run time")),
            None => self.resolve_axes(x.len(), None),
        };
        let mut out = Vec::new();
        for (i, &d) in x.iter().enumerate() {
            if axes.contains(&i) {
                if self.keepdims {
                    out.push(1);
                }
            } else {
                out.push(d);
            }
        }
        validate_shape(&out)?;
        Ok(vec![out])
    }

    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let axes_vec = inputs
            .get(1)
            .filter(|t| t.numel() > 0)
            .map(|t| t.data().to_vec());
        let axes = self.resolve_axes(x.rank(), axes_vec.as_deref());
        if axes.is_empty() && self.noop_with_empty_axes {
            return copy_passthrough(x, &mut outputs[0]);
        }
        let in_shape = x.shape().to_vec();
        let out_numel = outputs[0].numel();
        let per_cell = x.numel() / out_numel.max(1);
        let out_strides = outputs[0].strides().to_vec();
        let odata = outputs[0].data_mut();
        for o in odata.iter_mut() {
            *o = self.kind.init();
        }
        // Per-input-dim output stride: 0 for reduced dims, otherwise the
        // stride of the corresponding *kept* output dimension (which differs
        // from the input position when keepdims is false).
        let mut dim_stride = alloc::vec![0usize; in_shape.len()];
        let mut pos = 0usize;
        for (i, stride) in dim_stride.iter_mut().enumerate() {
            if !axes.contains(&i) {
                *stride = out_strides.get(pos).copied().unwrap_or(0);
                pos += 1;
            }
        }
        for (flat, &v) in x.data().iter().enumerate() {
            let mut rem = flat;
            let mut off = 0usize;
            for i in (0..in_shape.len()).rev() {
                let d = rem % in_shape[i];
                rem /= in_shape[i];
                off += d * dim_stride[i];
            }
            odata[off] = self.kind.combine(odata[off], v);
        }
        for o in odata.iter_mut() {
            *o = self.kind.finish(*o, per_cell);
        }
        Ok(())
    }
}

/// `GlobalAveragePool`: spatial (H,W) mean per NCHW sample/channel.
/// Output shape is `[N, C, 1, 1]`.
pub struct GlobalAveragePool;

impl Operator for GlobalAveragePool {
    fn op_type(&self) -> &'static str {
        "GlobalAveragePool"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("GlobalAveragePool input"))?;
        if x.len() != 4 {
            return Err(DnnError::ShapeMismatch(
                "GlobalAveragePool expects NCHW rank 4",
            ));
        }
        Ok(vec![vec![x[0], x[1], 1, 1]])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        if x.shape()[2] == 0 || x.shape()[3] == 0 {
            return Ok(());
        }
        let (n, c) = (x.shape()[0], x.shape()[1]);
        let hw = x.shape()[2] * x.shape()[3];
        let od = outputs[0].data_mut();
        for (nc, o) in od.iter_mut().enumerate().take(n * c) {
            let base = nc * hw;
            let sum: f32 = x.data()[base..base + hw].iter().sum();
            *o = sum / hw as f32;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Shape / tensor-manipulation ops
// ---------------------------------------------------------------------------

/// `Shape`: produces the input's dimensions as a 1-D tensor.
pub struct Shape;

impl Operator for Shape {
    fn op_type(&self) -> &'static str {
        "Shape"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("Shape input"))?;
        Ok(vec![vec![x.len()]])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        for (o, &d) in outputs[0]
            .data_mut()
            .iter_mut()
            .zip(inputs[0].shape().iter())
        {
            *o = d as f32;
        }
        Ok(())
    }
}

/// `Gather`: slice out sub-tensors along `axis` using an index tensor.
pub struct Gather {
    axis: isize,
}

impl Gather {
    /// Build a kernel from parsed attributes (`axis`, default 0).
    pub fn new(attrs: &[Attribute]) -> Self {
        Self {
            axis: attr_int(attrs, "axis", 0) as isize,
        }
    }
}

impl Operator for Gather {
    fn op_type(&self) -> &'static str {
        "Gather"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let data = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("Gather data"))?;
        let idx = inputs
            .get(1)
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("Gather indices"))?;
        let rank = data.len();
        let axis = if self.axis < 0 {
            (self.axis + rank as isize) as usize
        } else {
            self.axis as usize
        };
        if axis >= rank {
            return Err(DnnError::ShapeMismatch("Gather: axis out of range"));
        }
        let mut out = Vec::with_capacity(rank - 1 + idx.len());
        out.extend_from_slice(&data[..axis]);
        out.extend_from_slice(&idx);
        out.extend_from_slice(&data[axis + 1..]);
        validate_shape(&out)?;
        Ok(vec![out])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let data = inputs[0];
        let idx = inputs[1];
        let rank = data.rank();
        let axis = if self.axis < 0 {
            (self.axis + rank as isize) as usize
        } else {
            self.axis as usize
        };
        if axis >= rank || idx.rank() != 1 {
            return Err(DnnError::ShapeMismatch("Gather: bad axis or indices"));
        }
        let dim = data.shape()[axis];
        let inner: usize = data.shape()[axis + 1..].iter().product();
        let idx_numel = idx.numel();
        let od = outputs[0].data_mut();
        for (o, out) in od.iter_mut().enumerate() {
            let pre = o / (idx_numel * inner);
            let rest = o % (idx_numel * inner);
            let ii = rest / inner;
            let post = rest % inner;
            let mut iv = idx.data()[ii] as i64;
            if iv < 0 {
                iv += dim as i64;
            }
            if iv < 0 || iv as usize >= dim {
                return Err(DnnError::ShapeMismatch("Gather: index out of range"));
            }
            *out = data.data()[(pre * dim + iv as usize) * inner + post];
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Quantization: QuantizeLinear / DequantizeLinear / QLinearConv
// ---------------------------------------------------------------------------

/// Saturate-and-round helper shared by the quantization kernels.
/// `qmin`/`qmax` come from the zero-point tensor's declared type
/// (`Uint8`: 0..=255, `Int8`: -128..=127).
fn quantize_value(v: f32, scale: f32, zp: f32, qmin: f32, qmax: f32) -> f32 {
    if !v.is_finite() || scale <= 0.0 {
        return zp;
    }
    let q = round_ties_even(v / scale) + zp;
    q.clamp(qmin, qmax)
}

fn saturation_range(dtype: Option<DataType>) -> (f32, f32) {
    match dtype {
        Some(DataType::Int8) => (-128.0, 127.0),
        _ => (0.0, 255.0),
    }
}

/// `QuantizeLinear` — map a float tensor to an 8-bit representation:
/// `y = saturate(round(x / y_scale) + y_zero_point)`.
///
/// The runtime stores activations as `f32`, so the quantized output is kept
/// as exact integer values in the `f32` buffer with the element type tag of
/// the zero-point input (`Uint8` when omitted). Scales may be per-axis
/// (`axis`, default 1).
#[derive(Debug, Clone)]
pub struct QuantizeLinear {
    /// Axis for per-axis scales (negative indexing supported).
    axis: isize,
}

impl QuantizeLinear {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        QuantizeLinear {
            axis: attr_int(attrs, "axis", 1) as isize,
        }
    }
}

impl Operator for QuantizeLinear {
    fn op_type(&self) -> &'static str {
        "QuantizeLinear"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("QuantizeLinear input"))?;
        Ok(vec![x])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let scales = inputs
            .get(1)
            .map(|s| s.data().to_vec())
            .ok_or(DnnError::ValueError("QuantizeLinear requires y_scale"))?;
        if scales.is_empty() || scales.iter().any(|&s| s <= 0.0) {
            return Err(DnnError::ValueError(
                "QuantizeLinear scales must be non-empty and > 0",
            ));
        }
        let zt = inputs.get(2).copied();
        let zps: Vec<f32> = zt.map(|t| t.data().to_vec()).unwrap_or_else(|| vec![0.0]);
        let (qmin, qmax) = saturation_range(zt.map(|t| t.dtype()));
        let xd = x.data();
        let od = outputs[0].data_mut();
        if scales.len() == 1 && zps.len() == 1 {
            for (o, &v) in od.iter_mut().zip(xd.iter()) {
                *o = quantize_value(v, scales[0], zps[0], qmin, qmax);
            }
        } else {
            let axis = resolve_axis(self.axis, x.rank())?;
            for (i, o) in od.iter_mut().enumerate() {
                let sc = channel_param(x.shape(), axis, &scales, i);
                let zp = channel_param(x.shape(), axis, &zps, i);
                *o = quantize_value(xd[i], sc, zp, qmin, qmax);
            }
        }
        Ok(())
    }
}

/// `DequantizeLinear` — the inverse mapping:
/// `x = (y - y_zero_point) * y_scale`. Scales may be per-axis (`axis`,
/// default 1).
#[derive(Debug, Clone)]
pub struct DequantizeLinear {
    /// Axis for per-axis scales (negative indexing supported).
    axis: isize,
}

impl DequantizeLinear {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        DequantizeLinear {
            axis: attr_int(attrs, "axis", 1) as isize,
        }
    }
}

impl Operator for DequantizeLinear {
    fn op_type(&self) -> &'static str {
        "DequantizeLinear"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let y = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("DequantizeLinear input"))?;
        Ok(vec![y])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let y = inputs[0];
        let scales = inputs
            .get(1)
            .map(|s| s.data().to_vec())
            .ok_or(DnnError::ValueError("DequantizeLinear requires y_scale"))?;
        if scales.is_empty() || scales.iter().any(|&s| s <= 0.0) {
            return Err(DnnError::ValueError(
                "DequantizeLinear scales must be non-empty and > 0",
            ));
        }
        let zps: Vec<f32> = inputs
            .get(2)
            .map(|t| t.data().to_vec())
            .unwrap_or_else(|| vec![0.0]);
        let yd = y.data();
        let od = outputs[0].data_mut();
        if scales.len() == 1 && zps.len() == 1 {
            for (o, &q) in od.iter_mut().zip(yd.iter()) {
                *o = (q - zps[0]) * scales[0];
            }
        } else {
            let axis = resolve_axis(self.axis, y.rank())?;
            for (i, o) in od.iter_mut().enumerate() {
                let sc = channel_param(y.shape(), axis, &scales, i);
                let zp = channel_param(y.shape(), axis, &zps, i);
                *o = (yd[i] - zp) * sc;
            }
        }
        Ok(())
    }
}

/// Resolve a possibly-negative ONNX axis into a valid dimension index.
fn resolve_axis(axis: isize, rank: usize) -> Result<usize> {
    let resolved = if axis < 0 { rank as isize + axis } else { axis };
    if resolved < 0 || resolved as usize >= rank {
        return Err(DnnError::ShapeMismatch("axis out of range"));
    }
    Ok(resolved as usize)
}

/// Pick the per-channel parameter (scale or zero point) that owns the given
/// flat element index along `axis`.
fn channel_param(shape: &[usize], axis: usize, params: &[f32], flat: usize) -> f32 {
    let inner: usize = shape[axis + 1..].iter().product();
    let dim = shape[axis];
    let c = flat.checked_div(inner).map(|v| v % dim).unwrap_or(0);
    params.get(c).copied().unwrap_or(params[0])
}

/// `QLinearConv` — integer convolution on quantized tensors:
///
/// ```text
/// acc = Σ ((x_q - x_zp) · (w_q - w_zp)) + bias
/// y_q = saturate(round(acc · x_scale · w_scale / y_scale) + y_zp)
/// ```
///
/// Inputs follow ONNX order: `x, x_scale, x_zero_point, w, w_scale,
/// w_zero_point, y_scale, y_zero_point [, B]`. NCHW, 2-D kernels; explicit
/// `pads`, dilation, `group`, and per-axis `y_scale`/`y_zero_point`
/// (`axis`, default 1) are supported. Like [`QuantizeLinear`], quantized
/// values are stored exactly in the `f32` activation buffer.
pub struct QLinearConv {
    kernel_shape: Vec<usize>,
    strides: Vec<usize>,
    pads: Vec<usize>,
    dilations: Vec<usize>,
    /// Grouped-convolution group count.
    group: usize,
    /// Axis for per-axis `y_scale` (default 1, i.e. per-output-channel).
    y_axis: isize,
}

impl QLinearConv {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Result<Self> {
        let kernel_shape = attr(attrs, "kernel_shape")
            .map(|a| a.ints_usize())
            .ok_or(DnnError::Unsupported("QLinearConv requires kernel_shape"))?;
        let strides = match attr(attrs, "strides") {
            Some(a) => a.ints_usize(),
            None => vec![1, 1],
        };
        let dilations = match attr(attrs, "dilations") {
            Some(a) => a.ints_usize(),
            None => vec![1, 1],
        };
        let pads = match attr(attrs, "pads") {
            Some(a) => a.ints_usize(),
            None => vec![0, 0, 0, 0],
        };
        let group = attr_int(attrs, "group", 1) as usize;
        let y_axis = attr_int(attrs, "axis", 1) as isize;
        if group == 0 {
            return Err(DnnError::ValueError("QLinearConv group must be > 0"));
        }
        if kernel_shape.len() != 2 || strides.len() != 2 || dilations.len() != 2 {
            return Err(DnnError::Unsupported(
                "QLinearConv requires 2-D kernel_shape/strides/dilations",
            ));
        }
        if kernel_shape.contains(&0) || strides.contains(&0) || dilations.contains(&0) {
            return Err(DnnError::ValueError("QLinearConv dims must be > 0"));
        }
        let p = if pads.len() == 4 {
            pads
        } else if pads.len() == 2 {
            vec![pads[0], pads[1], pads[0], pads[1]]
        } else {
            vec![0, 0, 0, 0]
        };
        Ok(QLinearConv {
            kernel_shape,
            strides,
            pads: p,
            dilations,
            group,
            y_axis,
        })
    }

    fn pad_begin(&self, dim_index: usize) -> usize {
        self.pads[dim_index.min(self.pads.len() - 1)]
    }
}

impl Operator for QLinearConv {
    fn op_type(&self) -> &'static str {
        "QLinearConv"
    }
    fn op_kernel_shape(&self) -> Option<(usize, usize)> {
        Some((self.kernel_shape[0], self.kernel_shape[1]))
    }
    fn op_strides(&self) -> Option<(usize, usize)> {
        Some((self.strides[0], self.strides[1]))
    }
    fn op_pads(&self) -> Option<usize> {
        Some(self.pad_begin(0))
    }

    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("QLinearConv x shape"))?;
        let w = inputs
            .get(3)
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("QLinearConv w shape"))?;
        if x.len() != 4 || w.len() != 4 {
            return Err(DnnError::ShapeMismatch("QLinearConv expects rank-4 x/w"));
        }
        let (n, _c, h, wid) = (x[0], x[1], x[2], x[3]);
        let c_out = w[0];
        let k_h = self.kernel_shape[0];
        let k_w = self.kernel_shape[1];
        let pt = self.pad_begin(0);
        let pl = self.pad_begin(1);
        let out_h = (h + 2 * pt - (k_h - 1) * self.dilations[0] - 1) / self.strides[0] + 1;
        let out_w = (wid + 2 * pl - (k_w - 1) * self.dilations[1] - 1) / self.strides[1] + 1;
        Ok(vec![vec![n, c_out, out_h, out_w]])
    }

    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        qlinear_conv_run(self, inputs, outputs)
    }
}

fn qlinear_conv_run(k: &QLinearConv, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
    if inputs.len() < 8 {
        return Err(DnnError::ValueError(
            "QLinearConv needs x,x_scale,x_zp,w,w_scale,w_zp,y_scale,y_zp[,B]",
        ));
    }
    let x = inputs[0];
    let w = inputs[3];
    let xs = scalar_operand(inputs[1], "QLinearConv: empty x_scale")?;
    let xzp = scalar_operand(inputs[2], "QLinearConv: empty x_zero_point")?;
    let ws = scalar_operand(inputs[4], "QLinearConv: empty w_scale")?;
    let wzp = scalar_operand(inputs[5], "QLinearConv: empty w_zero_point")?;
    const Y_SCALE_IDX: usize = 6;
    const Y_ZP_IDX: usize = 7;
    let y_scales = inputs[Y_SCALE_IDX].data().to_vec();
    let y_zps = inputs[Y_ZP_IDX].data().to_vec();
    let bias = inputs.get(8).map(|t| t.data());
    if xs <= 0.0 || ws <= 0.0 {
        return Err(DnnError::ValueError("QLinearConv scales must be > 0"));
    }
    if y_scales.is_empty() || y_scales.iter().any(|&s| s <= 0.0) || y_zps.is_empty() {
        return Err(DnnError::ValueError(
            "QLinearConv y_scale/y_zero_point must be non-empty (scales > 0)",
        ));
    }

    let x_shape = x.shape();
    if x_shape.len() != 4 {
        return Err(DnnError::ShapeMismatch("QLinearConv x must be rank 4"));
    }
    let n = x_shape[0];
    let c_in = x_shape[1];
    let h = x_shape[2];
    let win = x_shape[3];
    let w_shape = w.shape();
    if w_shape.len() != 4 {
        return Err(DnnError::ShapeMismatch("QLinearConv w must be rank 4"));
    }
    let c_out = w_shape[0];
    let c_in_g = w_shape[1];
    let group = k.group;
    if !c_in.is_multiple_of(group) || !c_out.is_multiple_of(group) {
        return Err(DnnError::ShapeMismatch(
            "QLinearConv group does not divide input/output channels",
        ));
    }
    if c_in_g * group != c_in {
        return Err(DnnError::ShapeMismatch("QLinearConv weight shape mismatch"));
    }
    let kh = k.kernel_shape[0];
    let kw = k.kernel_shape[1];
    let expected_w = c_out * c_in_g * kh * kw;
    if w.numel() != expected_w {
        return Err(DnnError::ShapeMismatch("QLinearConv weight shape mismatch"));
    }

    let pt = k.pad_begin(0);
    let pl = k.pad_begin(1);
    let out_h = outputs[0].shape()[2];
    let out_w = outputs[0].shape()[3];

    // Per-axis `y_scale`/`y_zero_point` resolve along the output-channel axis
    // (default 1); scalar tensors behave identically to before.
    let y_axis_resolved = resolve_axis(k.y_axis, 4)?;
    let c_out_g = c_out / group;
    let out_shape = outputs[0].shape();
    let out_inner: usize = out_shape[2..].iter().product();
    let requant_per_oc: Vec<f32> = (0..c_out)
        .map(|oc| {
            let ys_c = channel_param(out_shape, y_axis_resolved, &y_scales, out_inner * oc);
            xs * ws / ys_c
        })
        .collect();
    let yzp_per_oc: Vec<f32> = (0..c_out)
        .map(|oc| channel_param(out_shape, y_axis_resolved, &y_zps, out_inner * oc))
        .collect();

    let xd = x.data();
    let wd = w.data();
    let od = outputs[0].data_mut();
    let (qmin, qmax) = saturation_range(Some(inputs[Y_ZP_IDX].dtype()));

    for bn in 0..n {
        for g in 0..group {
            let in_off = g * c_in_g;
            let out_off = g * c_out_g;
            for oc in 0..c_out_g {
                let global_oc = out_off + oc;
                let wt_base = global_oc * c_in_g * kh * kw;
                // Requantization factor for this output channel.
                let requant = requant_per_oc[global_oc];
                let yzp_c = yzp_per_oc[global_oc];
                for oh in 0..out_h {
                    let sh = oh as isize * k.strides[0] as isize - pt as isize;
                    for ow in 0..out_w {
                        let sw = ow as isize * k.strides[1] as isize - pl as isize;
                        // Integer accumulation: exact for int8 activations/weights.
                        let mut acc = 0i64;
                        for ic in 0..c_in_g {
                            let xc = in_off + ic;
                            for ky in 0..kh {
                                let y = sh + ky as isize * k.dilations[0] as isize;
                                if y < 0 || y >= h as isize {
                                    continue;
                                }
                                let y = y as usize;
                                for kx in 0..kw {
                                    let xx = sw + kx as isize * k.dilations[1] as isize;
                                    if xx < 0 || xx >= win as isize {
                                        continue;
                                    }
                                    let xx = xx as usize;
                                    let xv = xd[((bn * c_in + xc) * h + y) * win + xx];
                                    let wv = wd[wt_base + (ic * kh + ky) * kw + kx];
                                    acc += (xv as i64 - xzp as i64) * (wv as i64 - wzp as i64);
                                }
                            }
                        }
                        if let Some(b) = bias {
                            acc += b[global_oc] as i64;
                        }
                        let scaled = acc as f32 * requant;
                        let q = (round_ties_even(scaled) + yzp_c).clamp(qmin, qmax);
                        let idx = ((bn * c_out + global_oc) * out_h + oh) * out_w + ow;
                        od[idx] = q;
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Unary elementwise ops and remaining activations
// ---------------------------------------------------------------------------

/// The supported unary elementwise kernels (including the remaining ONNX
/// activations). Parameterized variants carry their attributes directly.
#[derive(Clone, Copy, Debug)]
pub enum UnaryKind {
    /// Negation (`Neg`).
    Neg,
    /// Absolute value (`Abs`).
    Abs,
    /// Hyperbolic tangent (`Tanh`).
    Tanh,
    /// Exponential linear unit (`Elu`) with parameter `alpha`.
    Elu(f32),
    /// Scaled exponential linear unit (`Selu`) with `alpha`/`gamma`.
    Selu(f32, f32),
    /// Continuously differentiable ELU (`Celu`) with parameter `alpha`.
    Celu(f32),
    /// `HardSigmoid` with `alpha`/`beta`.
    HardSigmoid(f32, f32),
    /// `Softplus`: `ln(1 + exp(x))`.
    Softplus,
    /// `Softsign`: `x / (1 + |x|)`.
    Softsign,
    /// `ThresholdedRelu` with parameter `alpha`.
    ThresholdedRelu(f32),
    /// Gaussian-error linear unit (`Gelu`, tanh approximation).
    Gelu,
}

impl UnaryKind {
    fn op_type_name(self) -> &'static str {
        match self {
            UnaryKind::Neg => "Neg",
            UnaryKind::Abs => "Abs",
            UnaryKind::Tanh => "Tanh",
            UnaryKind::Elu(_) => "Elu",
            UnaryKind::Selu(..) => "Selu",
            UnaryKind::Celu(_) => "Celu",
            UnaryKind::HardSigmoid(..) => "HardSigmoid",
            UnaryKind::Softplus => "Softplus",
            UnaryKind::Softsign => "Softsign",
            UnaryKind::ThresholdedRelu(_) => "ThresholdedRelu",
            UnaryKind::Gelu => "Gelu",
        }
    }

    fn eval(self, x: f32) -> f32 {
        match self {
            UnaryKind::Neg => -x,
            UnaryKind::Abs => x.abs(),
            UnaryKind::Tanh => libm::tanhf(x),
            UnaryKind::Elu(alpha) => {
                if x >= 0.0 {
                    x
                } else {
                    alpha * libm::expm1f(x)
                }
            }
            UnaryKind::Selu(alpha, gamma) => {
                if x >= 0.0 {
                    gamma * x
                } else {
                    gamma * alpha * libm::expm1f(x)
                }
            }
            UnaryKind::Celu(alpha) => {
                if x >= 0.0 {
                    x
                } else {
                    alpha * libm::expm1f(x)
                }
            }
            UnaryKind::HardSigmoid(alpha, beta) => (alpha * x + beta).clamp(0.0, 1.0),
            // Numerically stable softplus: ln(1+e^x) = max(x,0) + ln1p(e^-|x|).
            UnaryKind::Softplus => x.max(0.0) + libm::log1pf(libm::expf(-x.abs())),
            UnaryKind::Softsign => x / (1.0 + x.abs()),
            UnaryKind::ThresholdedRelu(alpha) => {
                if x > alpha {
                    x
                } else {
                    0.0
                }
            }
            UnaryKind::Gelu => {
                const SQRT_2_OVER_PI: f32 = 0.797_884_6;
                let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
                0.5 * x * (1.0 + libm::tanhf(inner))
            }
        }
    }
}

/// A standalone unary elementwise operator (`Neg`, `Abs`, and the activation
/// set `Tanh`/`Elu`/`Selu`/`Celu`/`HardSigmoid`/`Softplus`/`Softsign`/
/// `ThresholdedRelu`/`Gelu`).
pub struct UnaryElementwise {
    kind: UnaryKind,
}

impl UnaryElementwise {
    /// Build a kernel for `kind`.
    pub const fn new(kind: UnaryKind) -> Self {
        Self { kind }
    }
}

impl Operator for UnaryElementwise {
    fn op_type(&self) -> &'static str {
        self.kind.op_type_name()
    }

    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("unary input"))?])
    }

    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        for (o, &v) in outputs[0]
            .data_mut()
            .iter_mut()
            .zip(inputs[0].data().iter())
        {
            *o = self.kind.eval(v);
        }
        Ok(())
    }
}

/// `PRelu`: leaky ReLU with a broadcastable per-channel slope taken from
/// runtime input 1 (`slope`). For each element: `x >= 0 ? x : x * slope`.
pub struct Prelu;

impl Operator for Prelu {
    fn op_type(&self) -> &'static str {
        "PRelu"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let a = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("PRelu input"))?;
        let b = inputs
            .get(1)
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("PRelu slope"))?;
        Ok(vec![broadcast_shapes(&a, &b)?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs.first().ok_or(DnnError::Graph("missing input"))?;
        let slope = inputs.get(1).ok_or(DnnError::Graph("missing slope"))?;
        let out_shape = outputs[0].shape().to_vec();
        let rank = out_shape.len();
        let sx = broadcast_strides(x.shape(), &out_shape);
        let ss = broadcast_strides(slope.shape(), &out_shape);
        let (xd, sd, od) = (x.data(), slope.data(), outputs[0].data_mut());
        for (flat, o) in od.iter_mut().enumerate() {
            let mut rem = flat;
            let mut ox = 0usize;
            let mut os = 0usize;
            for i in (0..rank).rev() {
                let d = rem % out_shape[i];
                rem /= out_shape[i];
                ox += d * sx[i];
                os += d * ss[i];
            }
            let v = xd[ox];
            *o = if v < 0.0 { v * sd[os] } else { v };
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Normalization ops
// ---------------------------------------------------------------------------

fn attr_epsilon(attrs: &[Attribute]) -> f32 {
    attr(attrs, "epsilon").map(|a| a.f).unwrap_or(1e-5)
}

/// `LayerNormalization` (opset 17): normalize over the trailing axes starting
/// at `axis`, then scale (and optionally shift). Inputs: `[x, scale, bias?]`.
pub struct LayerNormalization {
    axis: i64,
    epsilon: f32,
}

impl LayerNormalization {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        Self {
            axis: attr_int(attrs, "axis", -1),
            epsilon: attr_epsilon(attrs),
        }
    }
}

impl Operator for LayerNormalization {
    fn op_type(&self) -> &'static str {
        "LayerNormalization"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("LayerNormalization input"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let rank = x.rank();
        let axis_raw = if self.axis < 0 {
            self.axis + rank as i64
        } else {
            self.axis
        };
        if axis_raw < 0 || axis_raw as usize > rank {
            return Err(DnnError::ShapeMismatch(
                "LayerNormalization: axis out of range",
            ));
        }
        let axis = axis_raw as usize;
        let outer: usize = x.shape()[..axis].iter().product();
        let inner: usize = x.shape()[axis..].iter().product();
        let scale = inputs[1].data();
        let bias = inputs.get(2).map(|t| t.data());
        if scale.len() < inner {
            return Err(DnnError::ShapeMismatch(
                "LayerNormalization: scale too small",
            ));
        }
        let (xd, od) = (x.data(), outputs[0].data_mut());
        for row in 0..outer {
            let base = row * inner;
            let mean = xd[base..base + inner].iter().sum::<f32>() / inner as f32;
            let var = xd[base..base + inner]
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f32>()
                / inner as f32;
            let inv = 1.0 / libm::sqrtf(var + self.epsilon);
            for j in 0..inner {
                let norm = (xd[base + j] - mean) * inv;
                od[base + j] = norm * scale[j] + bias.map_or(0.0, |b| b[j]);
            }
        }
        Ok(())
    }
}

/// Validate an NCHW tensor and return `(n * c, h * w)` row geometry.
fn nchw_rows(x: &Tensor) -> Result<(usize, usize)> {
    if x.rank() != 4 {
        return Err(DnnError::ShapeMismatch("expected NCHW rank 4"));
    }
    let s = x.shape();
    Ok((s[0] * s[1], s[2] * s[3]))
}

/// Extract per-row scale/bias vectors of length `rows` from inputs 1 and 2.
fn affine_params<'a>(inputs: &[&'a Tensor], rows: usize) -> Result<(&'a [f32], &'a [f32])> {
    let s = inputs[1].data();
    let b = inputs[2].data();
    if s.len() < rows || b.len() < rows {
        return Err(DnnError::ShapeMismatch("scale/bias size mismatch"));
    }
    Ok((s, b))
}

/// `InstanceNormalization`: per-sample, per-channel spatial normalization.
/// Inputs `[x, scale, bias]`; attribute `epsilon`.
pub struct InstanceNormalization {
    epsilon: f32,
}

impl InstanceNormalization {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        Self {
            epsilon: attr_epsilon(attrs),
        }
    }
}

impl Operator for InstanceNormalization {
    fn op_type(&self) -> &'static str {
        "InstanceNormalization"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("InstanceNormalization input"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let (rows, hw) = nchw_rows(inputs[0])?;
        if hw == 0 {
            return Ok(());
        }
        let (scale, bias) = affine_params(inputs, rows)?;
        let (xd, od) = (inputs[0].data(), outputs[0].data_mut());
        for row in 0..rows {
            let base = row * hw;
            let mean = xd[base..base + hw].iter().sum::<f32>() / hw as f32;
            let var = xd[base..base + hw]
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f32>()
                / hw as f32;
            let inv = 1.0 / libm::sqrtf(var + self.epsilon);
            for j in 0..hw {
                od[base + j] = (xd[base + j] - mean) * inv * scale[row] + bias[row];
            }
        }
        Ok(())
    }
}

/// `GroupNormalization`: split channels into groups; normalize per sample and
/// group. Attributes `num_groups` and `epsilon`. NCHW only.
pub struct GroupNormalization {
    num_groups: usize,
    epsilon: f32,
}

impl GroupNormalization {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        Self {
            num_groups: attr_int(attrs, "num_groups", 1).max(1) as usize,
            epsilon: attr_epsilon(attrs),
        }
    }
}

impl Operator for GroupNormalization {
    fn op_type(&self) -> &'static str {
        "GroupNormalization"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("GroupNormalization input"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let shape = inputs[0].shape();
        if shape.len() != 4 {
            return Err(DnnError::ShapeMismatch(
                "GroupNormalization expects NCHW rank 4",
            ));
        }
        let (n, c, h, w) = (shape[0], shape[1], shape[2], shape[3]);
        if c % self.num_groups != 0 || h == 0 || w == 0 {
            return Err(DnnError::ShapeMismatch(
                "GroupNormalization: channels not divisible by num_groups",
            ));
        }
        let cpg = c / self.num_groups;
        let spatial = h * w;
        let scale = inputs[1].data();
        let bias = inputs[2].data();
        if scale.len() < c || bias.len() < c {
            return Err(DnnError::ShapeMismatch("scale/bias size mismatch"));
        }
        let count = cpg * spatial;
        let (xd, od) = (inputs[0].data(), outputs[0].data_mut());
        for ni in 0..n {
            for g in 0..self.num_groups {
                let base = ((ni * c) + g * cpg) * spatial;
                let mean = xd[base..base + count].iter().sum::<f32>() / count as f32;
                let var = xd[base..base + count]
                    .iter()
                    .map(|&v| (v - mean) * (v - mean))
                    .sum::<f32>()
                    / count as f32;
                let inv = 1.0 / libm::sqrtf(var + self.epsilon);
                for ci in 0..cpg {
                    let ch = g * cpg + ci;
                    let cb = base + ci * spatial;
                    for j in 0..spatial {
                        od[cb + j] = (xd[cb + j] - mean) * inv * scale[ch] + bias[ch];
                    }
                }
            }
        }
        Ok(())
    }
}

/// `LRN` (Local Response Normalization), across-channels mode on NCHW:
/// `y = x / (bias + alpha/size * sum_{c' in window} x_{c'}^2)^beta`.
pub struct Lrn {
    size: usize,
    alpha: f32,
    beta: f32,
    bias: f32,
}

impl Lrn {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        Self {
            size: attr_int(attrs, "size", 1).max(1) as usize,
            alpha: attr(attrs, "alpha").map(|a| a.f).unwrap_or(0.0001),
            beta: attr(attrs, "beta").map(|a| a.f).unwrap_or(0.75),
            bias: attr(attrs, "bias").map(|a| a.f).unwrap_or(1.0),
        }
    }
}

impl Operator for Lrn {
    fn op_type(&self) -> &'static str {
        "LRN"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("LRN input"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let shape = inputs[0].shape();
        if shape.len() != 4 {
            return Err(DnnError::ShapeMismatch("LRN expects NCHW rank 4"));
        }
        let (n, c, spatial) = (shape[0], shape[1], shape[2] * shape[3]);
        if c == 0 {
            return Ok(());
        }
        let half = (self.size / 2) as isize;
        let (xd, od) = (inputs[0].data(), outputs[0].data_mut());
        for ni in 0..n {
            let cb = ni * c * spatial;
            for ch in 0..c {
                let lo = (ch as isize - half).max(0) as usize;
                let hi = (ch as isize + half).min(c as isize - 1) as usize;
                for j in 0..spatial {
                    let mut acc = 0.0f32;
                    for cc in lo..=hi {
                        let v = xd[cb + cc * spatial + j];
                        acc += v * v;
                    }
                    od[cb + ch * spatial + j] = xd[cb + ch * spatial + j]
                        / libm::powf(self.bias + (self.alpha / self.size as f32) * acc, self.beta);
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Shape / tensor-manipulation additions
// ---------------------------------------------------------------------------

/// `Tile`: repeat the input along each axis by the counts in runtime input 1.
pub struct Tile;

impl Operator for Tile {
    fn op_type(&self) -> &'static str {
        "Tile"
    }
    fn infer(&self, _inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Err(DnnError::Infer("Tile repeats resolved at run time"))
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let in_shape = inputs[0].shape().to_vec();
        let out_shape = outputs[0].shape().to_vec();
        let rank = out_shape.len();
        // Strides of the input laid out inside the output (right-aligned).
        let in_strides: Vec<usize> = {
            let mut s = alloc::vec![0usize; rank];
            let off = rank.saturating_sub(in_shape.len());
            let mut own = alloc::vec![1usize; in_shape.len()];
            let mut acc = 1usize;
            for i in (0..in_shape.len()).rev() {
                own[i] = acc;
                acc = acc.saturating_mul(in_shape[i]);
            }
            s[off..off + in_shape.len()].copy_from_slice(&own);
            s
        };
        let (xd, od) = (inputs[0].data(), outputs[0].data_mut());
        for (flat, o) in od.iter_mut().enumerate() {
            let mut rem = flat;
            let mut src_off = 0usize;
            for i in (0..rank).rev() {
                let d = rem % out_shape[i];
                rem /= out_shape[i];
                let dim = if i + in_shape.len() >= rank {
                    in_shape[i + rank - in_shape.len()]
                } else {
                    1
                };
                if dim > 0 {
                    src_off += (d % dim) * in_strides[i];
                }
            }
            *o = *xd
                .get(src_off)
                .ok_or(DnnError::ShapeMismatch("Tile: source index out of range"))?;
        }
        Ok(())
    }
}

/// `Expand`: broadcast the input to runtime input 1's shape (NumPy rules).
pub struct Expand;

impl Operator for Expand {
    fn op_type(&self) -> &'static str {
        "Expand"
    }
    fn infer(&self, _inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Err(DnnError::Infer("Expand target shape resolved at run time"))
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let out_shape = outputs[0].shape().to_vec();
        let rank = out_shape.len();
        let strides = broadcast_strides(inputs[0].shape(), &out_shape);
        let (xd, od) = (inputs[0].data(), outputs[0].data_mut());
        for (flat, o) in od.iter_mut().enumerate() {
            let mut rem = flat;
            let mut off = 0usize;
            for i in (0..rank).rev() {
                let d = rem % out_shape[i];
                rem /= out_shape[i];
                off += d * strides[i];
            }
            *o = *xd
                .get(off)
                .ok_or(DnnError::ShapeMismatch("Expand: source index out of range"))?;
        }
        Ok(())
    }
}

/// `ConstantOfShape`: fill a tensor whose shape is given by runtime input 0
/// with a constant (attribute `value`, default 0).
pub struct ConstantOfShape {
    value: f32,
}

impl ConstantOfShape {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        let value = attr(attrs, "value")
            .and_then(|a| a.tensor.as_ref())
            .and_then(|t| t.raw.first().copied())
            .or_else(|| attr(attrs, "value").map(|a| a.f))
            .unwrap_or(0.0);
        Self { value }
    }
}

impl Operator for ConstantOfShape {
    fn op_type(&self) -> &'static str {
        "ConstantOfShape"
    }
    fn infer(&self, _inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Err(DnnError::Infer("ConstantOfShape resolved at run time"))
    }
    fn run(&self, _inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        for o in outputs[0].data_mut().iter_mut() {
            *o = self.value;
        }
        Ok(())
    }
}

/// Read the single element of a scalar operand tensor, rejecting empty
/// tensors instead of indexing out of bounds.
pub(crate) fn scalar_operand(t: &Tensor, what: &'static str) -> Result<f32> {
    t.data().first().copied().ok_or(DnnError::ValueError(what))
}

/// `Range`: 1-D tensor of evenly spaced values from runtime scalar inputs
/// `start`, `limit`, `delta`.
pub struct Range;

impl Operator for Range {
    fn op_type(&self) -> &'static str {
        "Range"
    }
    fn infer(&self, _inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Err(DnnError::Infer("Range bounds resolved at run time"))
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        if inputs.len() < 3 {
            return Err(DnnError::Graph("Range needs start/limit/delta"));
        }
        let start = scalar_operand(inputs[0], "Range: empty start")?;
        let limit = scalar_operand(inputs[1], "Range: empty limit")?;
        let delta = scalar_operand(inputs[2], "Range: empty delta")?;
        if delta == 0.0 {
            return Err(DnnError::ValueError("Range: delta must be non-zero"));
        }
        // The executor sizes the output from the same closed-form count;
        // recompute it defensively and fail rather than emit a partial range.
        let count = (libm::ceilf((limit - start) / delta).max(0.0)) as usize;
        if outputs[0].numel() != count {
            return Err(DnnError::ShapeMismatch("Range: output size mismatch"));
        }
        for (i, o) in outputs[0].data_mut().iter_mut().enumerate() {
            *o = start + i as f32 * delta;
        }
        Ok(())
    }
}

/// Reduction applied when scattering duplicate indices.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScatterReduction {
    /// Overwrite (`reduction = "none"`).
    None,
    /// Add into the existing value (`"add"`).
    Add,
    /// Multiply into the existing value (`"mul"`).
    Mul,
}

/// `ScatterElements` (also accepted under the legacy alias `Scatter`):
/// replace slices of `data` selected by `indices` with `updates`, along
/// `axis`. Attribute `reduction` selects replacement (`"none"`), accumulation
/// (`"add"`), or multiplication (`"mul"`).
pub struct ScatterElements {
    axis: i64,
    reduction: ScatterReduction,
}

impl ScatterElements {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        let reduction = match attr(attrs, "reduction").map(|a| a.s.as_str()) {
            Some("add") => ScatterReduction::Add,
            Some("mul") => ScatterReduction::Mul,
            _ => ScatterReduction::None,
        };
        Self {
            axis: attr_int(attrs, "axis", 0),
            reduction,
        }
    }
}

impl Operator for ScatterElements {
    fn op_type(&self) -> &'static str {
        "ScatterElements"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("ScatterElements data"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let data = inputs[0];
        let indices = inputs[1];
        let updates = inputs[2];
        let rank = data.rank();
        if indices.rank() != rank || updates.rank() != rank {
            return Err(DnnError::ShapeMismatch(
                "ScatterElements: indices/updates rank must match data rank",
            ));
        }
        let axis_raw = if self.axis < 0 {
            self.axis + rank as i64
        } else {
            self.axis
        };
        if axis_raw < 0 || axis_raw as usize >= rank {
            return Err(DnnError::ShapeMismatch("ScatterElements: bad axis"));
        }
        let axis = axis_raw as usize;
        if indices.shape() != updates.shape() {
            return Err(DnnError::ShapeMismatch(
                "ScatterElements: indices/updates shapes differ",
            ));
        }
        copy_passthrough(data, &mut outputs[0])?;
        let idx_shape = indices.shape().to_vec();
        let dim_axis = data.shape()[axis] as i64;
        let out_strides = outputs[0].strides().to_vec();
        let idx_strides: Vec<usize> = {
            let mut s = alloc::vec![1usize; rank];
            for i in (0..rank.saturating_sub(1)).rev() {
                s[i] = s[i + 1] * idx_shape[i + 1];
            }
            s
        };
        let total: usize = idx_shape.iter().product();
        let (id, ud, od) = (indices.data(), updates.data(), outputs[0].data_mut());
        for flat in 0..total {
            // Decode flat index into coordinates of the indices/updates tensor
            // and the matching source offset into it.
            let mut rem = flat;
            let mut src_off = 0usize;
            let mut coords = alloc::vec![0usize; rank];
            for i in (0..rank).rev() {
                let d = rem % idx_shape[i];
                rem /= idx_shape[i];
                coords[i] = d;
                src_off += d * idx_strides[i];
            }
            let raw = id[src_off];
            if !raw.is_finite() {
                return Err(DnnError::ValueError("ScatterElements: non-finite index"));
            }
            let idx_val = raw as i64;
            let coord = if idx_val < 0 {
                idx_val + dim_axis
            } else {
                idx_val
            };
            if coord < 0 || coord >= dim_axis {
                return Err(DnnError::ValueError("ScatterElements: index out of range"));
            }
            let mut dst = 0usize;
            for i in 0..rank {
                let d = if i == axis { coord as usize } else { coords[i] };
                dst += d * out_strides[i];
            }
            od[dst] = match self.reduction {
                ScatterReduction::None => ud[src_off],
                ScatterReduction::Add => od[dst] + ud[src_off],
                ScatterReduction::Mul => od[dst] * ud[src_off],
            };
        }
        Ok(())
    }
}

/// The number of inputs an operator kernel requires before it is safe to run.
///
/// Keyed by [`Operator::op_type`] (the canonical ONNX name), the counts are
/// the *mandatory* inputs from the ONNX spec, matching what each kernel here
/// indexes unconditionally. Optional trailing inputs (bias, `axes`, `steps`,
/// `initial_h`, …) are excluded because kernels probe those with
/// `inputs.get(..)`.
///
/// The graph executor checks this before shape inference and before dispatch,
/// so a malformed model with too few inputs fails with a [`DnnError`] instead
/// of panicking on an out-of-bounds slice index.
pub(crate) fn min_inputs(op_type: &str) -> usize {
    match op_type {
        // Two data inputs.
        "Add" | "Sub" | "Mul" | "Div" | "Min" | "Max" | "Pow" | "PRelu" | "MatMul"
        | "MatMulInteger" | "Gemm" | "Conv" | "ConvTranspose" | "Gather" | "Reshape" | "Tile"
        | "Expand" | "QuantizeLinear" | "DequantizeLinear" | "LayerNormalization"
        | "NonMaxSuppression" => 2,
        // Three data inputs.
        "Slice"
        | "Range"
        | "ScatterElements"
        | "InstanceNormalization"
        | "GroupNormalization"
        | "RNN"
        | "GRU"
        | "LSTM" => 3,
        // Fully-parameterized normalization / quantized convolution.
        "BatchNormalization" => 5,
        "QLinearConv" => 8,
        // Everything else (unary/activation/reduction/shape ops, control flow)
        // needs its first input only. Control-flow kernels validate their own
        // optional inputs.
        _ => 1,
    }
}

/// Build a kernel for `op_type` from parsed attributes.
pub fn build(op_type: &str, attrs: &[Attribute]) -> Result<alloc::boxed::Box<dyn Operator>> {
    let boxed: alloc::boxed::Box<dyn Operator> = match op_type {
        "Relu" => Box::new(Relu),
        "LeakyRelu" => Box::new(LeakyRelu::new(attrs)),
        "Sigmoid" => Box::new(Sigmoid),
        "Conv" => Box::new(Conv::new(attrs)?),
        "ConvTranspose" => Box::new(ConvTranspose::new(attrs)?),
        "MaxPool" => Box::new(Pool::new(PoolKind::Max, attrs)?),
        "AveragePool" => Box::new(Pool::new(PoolKind::Average, attrs)?),
        "GlobalAveragePool" => Box::new(GlobalAveragePool),
        "BatchNormalization" => Box::new(BatchNorm::new(attrs)),
        "Gemm" => Box::new(Gemm::new(attrs)),
        "MatMul" => Box::new(MatMul),
        "MatMulInteger" => Box::new(MatMulInteger),
        "Softmax" => Box::new(Softmax::new(attrs)),
        "Reshape" => Box::new(Reshape),
        "Transpose" => Box::new(Transpose::new(attrs)),
        "Concat" => Box::new(Concat::new(attrs)),
        "Slice" => Box::new(Slice),
        "Resize" => Box::new(Resize::new(attrs)),
        "NonMaxSuppression" => Box::new(NonMaxSuppression),
        // Standalone elementwise ops.
        "Add" => Box::new(BinaryElementwise::new(BinaryKind::Add)),
        "Sub" => Box::new(BinaryElementwise::new(BinaryKind::Sub)),
        "Mul" => Box::new(BinaryElementwise::new(BinaryKind::Mul)),
        "Div" => Box::new(BinaryElementwise::new(BinaryKind::Div)),
        "Min" => Box::new(BinaryElementwise::new(BinaryKind::Min)),
        "Max" => Box::new(BinaryElementwise::new(BinaryKind::Max)),
        "Pow" => Box::new(BinaryElementwise::new(BinaryKind::Pow)),
        "Clip" => Box::new(Clip::new(attrs)),
        // Unary elementwise ops / remaining activations.
        "Neg" => Box::new(UnaryElementwise::new(UnaryKind::Neg)),
        "Abs" => Box::new(UnaryElementwise::new(UnaryKind::Abs)),
        "Tanh" => Box::new(UnaryElementwise::new(UnaryKind::Tanh)),
        "Elu" => {
            let alpha = attr(attrs, "alpha").map(|a| a.f).unwrap_or(1.0);
            Box::new(UnaryElementwise::new(UnaryKind::Elu(alpha)))
        }
        "Selu" => {
            let alpha = attr(attrs, "alpha").map(|a| a.f).unwrap_or(1.673_263_2);
            let gamma = attr(attrs, "gamma").map(|a| a.f).unwrap_or(1.050_701);
            Box::new(UnaryElementwise::new(UnaryKind::Selu(alpha, gamma)))
        }
        "Celu" => {
            let alpha = attr(attrs, "alpha").map(|a| a.f).unwrap_or(1.0);
            Box::new(UnaryElementwise::new(UnaryKind::Celu(alpha)))
        }
        "HardSigmoid" => {
            let alpha = attr(attrs, "alpha").map(|a| a.f).unwrap_or(0.2);
            let beta = attr(attrs, "beta").map(|a| a.f).unwrap_or(0.5);
            Box::new(UnaryElementwise::new(UnaryKind::HardSigmoid(alpha, beta)))
        }
        "Softplus" => Box::new(UnaryElementwise::new(UnaryKind::Softplus)),
        "Softsign" => Box::new(UnaryElementwise::new(UnaryKind::Softsign)),
        "ThresholdedRelu" => {
            let alpha = attr(attrs, "alpha").map(|a| a.f).unwrap_or(1.0);
            Box::new(UnaryElementwise::new(UnaryKind::ThresholdedRelu(alpha)))
        }
        "Gelu" => Box::new(UnaryElementwise::new(UnaryKind::Gelu)),
        "PRelu" => Box::new(Prelu),
        // Reductions.
        "ReduceSum" => Box::new(Reduce::new(ReduceKind::Sum, attrs)),
        "ReduceMean" => Box::new(Reduce::new(ReduceKind::Mean, attrs)),
        "ReduceMax" => Box::new(Reduce::new(ReduceKind::Max, attrs)),
        "ReduceMin" => Box::new(Reduce::new(ReduceKind::Min, attrs)),
        "ReduceProd" => Box::new(Reduce::new(ReduceKind::Prod, attrs)),
        // Shape / tensor-manipulation ops.
        "Shape" => Box::new(Shape),
        "Gather" => Box::new(Gather::new(attrs)),
        "Squeeze" => Box::new(Squeeze::new(attrs)),
        "Unsqueeze" => Box::new(Unsqueeze::new(attrs)),
        "Flatten" => Box::new(Flatten::new(attrs)),
        "Split" => Box::new(Split::new(attrs)),
        "Cast" => Box::new(Cast::new(attrs)?),
        // Remaining normalization ops.
        "LayerNormalization" => Box::new(LayerNormalization::new(attrs)),
        "InstanceNormalization" => Box::new(InstanceNormalization::new(attrs)),
        "GroupNormalization" => Box::new(GroupNormalization::new(attrs)),
        "LRN" => Box::new(Lrn::new(attrs)),
        // Shape / tensor-manipulation additions.
        "Tile" => Box::new(Tile),
        "Expand" => Box::new(Expand),
        "ConstantOfShape" => Box::new(ConstantOfShape::new(attrs)),
        "Range" => Box::new(Range),
        "ScatterElements" | "Scatter" => Box::new(ScatterElements::new(attrs)),
        // Quantization (INT8) — CPU-only; the GPU backend falls back.
        "QuantizeLinear" => Box::new(QuantizeLinear::new(attrs)),
        "DequantizeLinear" => Box::new(DequantizeLinear::new(attrs)),
        "QLinearConv" => Box::new(QLinearConv::new(attrs)?),
        // Recurrent operators.
        "RNN" | "LSTM" | "GRU" => crate::ops_recurrent::build(op_type, attrs)?,
        // Control-flow operators.
        "If" => crate::ops_control::build_if(attrs)?,
        "Loop" => crate::ops_control::build_loop(attrs)?,
        "Scan" => crate::ops_control::build_scan(attrs)?,

        _other => return Err(DnnError::Unsupported("unknown operator type")),
    };
    Ok(boxed)
}

// ---------------------------------------------------------------------------
// Squeeze / Unsqueeze / Flatten
// ---------------------------------------------------------------------------

/// Copy `src` into `dst` for shape-only (view) operators, rejecting a size
/// mismatch instead of panicking inside `copy_from_slice`.
fn copy_passthrough(src: &Tensor, dst: &mut Tensor) -> Result<()> {
    if dst.numel() != src.numel() {
        return Err(DnnError::ShapeMismatch(
            "output element count differs from input",
        ));
    }
    dst.data_mut().copy_from_slice(src.data());
    Ok(())
}

/// `Squeeze`: remove size-1 dimensions listed by the axes input/attribute
/// (all size-1 dims when no axes are given).
pub struct Squeeze {
    axes_attr: Vec<i64>,
}

impl Squeeze {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        Self {
            axes_attr: attr_ints(attrs, "axes"),
        }
    }
}

impl Operator for Squeeze {
    fn op_type(&self) -> &'static str {
        "Squeeze"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("Squeeze input"))?;
        let axes_input = inputs.get(1).cloned().flatten();
        let axes: Vec<usize> = match &axes_input {
            Some(a) if !a.is_empty() => a.to_vec(),
            _ => self.axes_attr.iter().map(|&a| a as usize).collect(),
        };
        let out: Vec<usize> = x
            .iter()
            .enumerate()
            .filter(|(i, &d)| d != 1 || !axes.contains(i))
            .map(|(_, d)| *d)
            .collect();
        validate_shape(&out)?;
        Ok(vec![out])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        copy_passthrough(inputs[0], &mut outputs[0])
    }
}

/// `Unsqueeze`: insert size-1 dimensions at the given positions.
pub struct Unsqueeze {
    axes_attr: Vec<i64>,
}

impl Unsqueeze {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        Self {
            axes_attr: attr_ints(attrs, "axes"),
        }
    }

    fn resolve_axes(&self, axes_input: Option<&[usize]>, out_rank: usize) -> Result<Vec<usize>> {
        let raw: Vec<i64> = match axes_input {
            Some(v) if !v.is_empty() => v.iter().map(|&a| a as i64).collect(),
            _ => self.axes_attr.clone(),
        };
        let mut axes: Vec<usize> = raw
            .into_iter()
            .map(|a| if a < 0 { a + out_rank as i64 } else { a })
            .map(|a| a as usize)
            .collect();
        axes.sort_unstable();
        if axes.last().is_some_and(|&d| d >= out_rank) {
            return Err(DnnError::ShapeMismatch("Unsqueeze: axis out of range"));
        }
        Ok(axes)
    }
}

impl Operator for Unsqueeze {
    fn op_type(&self) -> &'static str {
        "Unsqueeze"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("Unsqueeze input"))?;
        let axes_input = inputs.get(1).cloned().flatten();
        let n_new = match &axes_input {
            Some(a) => a.len(),
            None => self.axes_attr.len(),
        };
        let out_rank = x.len() + n_new;
        let axes = self.resolve_axes(axes_input.as_deref(), out_rank)?;
        // `resolve_axes` returns sorted axes; duplicates would leave one of the
        // reserved slots unfilled and read past the input shape below.
        if axes.windows(2).any(|w| w[0] == w[1]) {
            return Err(DnnError::ShapeMismatch("Unsqueeze: duplicate axis"));
        }
        let mut out = Vec::with_capacity(out_rank);
        let mut xi = 0usize;
        for d in 0..out_rank {
            if axes.contains(&d) {
                out.push(1);
            } else {
                out.push(
                    *x.get(xi)
                        .ok_or(DnnError::ShapeMismatch("Unsqueeze: axes exceed rank"))?,
                );
                xi += 1;
            }
        }
        validate_shape(&out)?;
        Ok(vec![out])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        copy_passthrough(inputs[0], &mut outputs[0])
    }
}

/// `Flatten`: reshape to 2-D `[prod(dims before axis), prod(dims from axis)]`.
pub struct Flatten {
    axis: isize,
}

impl Flatten {
    /// Build a kernel from parsed attributes (`axis`, default 1).
    pub fn new(attrs: &[Attribute]) -> Self {
        Self {
            axis: attr_int(attrs, "axis", 1) as isize,
        }
    }
}

impl Operator for Flatten {
    fn op_type(&self) -> &'static str {
        "Flatten"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("Flatten input"))?;
        let rank = x.len();
        let axis = if self.axis < 0 {
            (self.axis + rank as isize) as usize
        } else {
            self.axis as usize
        };
        if axis > rank {
            return Err(DnnError::ShapeMismatch("Flatten: axis out of range"));
        }
        let first: usize = x[..axis].iter().product();
        let second: usize = x[axis..].iter().product();
        Ok(vec![vec![first, second]])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        copy_passthrough(inputs[0], &mut outputs[0])
    }
}

/// `Split`: split a tensor into parts along `axis`. Part sizes come from the
/// optional `split` runtime input/attribute; without them the axis dimension
/// must divide evenly into `num_outputs` parts.
pub struct Split {
    axis: isize,
    num_outputs: usize,
    split_attr: Vec<i64>,
}

impl Split {
    /// Build a kernel from parsed attributes.
    pub fn new(attrs: &[Attribute]) -> Self {
        Self {
            axis: attr_int(attrs, "axis", 0) as isize,
            num_outputs: attr_int(attrs, "num_outputs", 0) as usize,
            split_attr: attr_ints(attrs, "split"),
        }
    }

    fn resolve_sizes(&self, dim: usize, split_input: Option<&[f32]>) -> Result<Vec<usize>> {
        let sizes: Vec<usize> = match split_input {
            Some(v) if !v.is_empty() => v.iter().map(|&s| s as usize).collect(),
            _ if !self.split_attr.is_empty() => {
                self.split_attr.iter().map(|&s| s as usize).collect()
            }
            _ => {
                let n = self.num_outputs;
                #[allow(clippy::manual_is_multiple_of)] // is_multiple_of needs a newer MSRV
                if n == 0 || dim % n != 0 {
                    return Err(DnnError::ShapeMismatch("Split: uneven division"));
                }
                alloc::vec![dim / n; n]
            }
        };
        if sizes.iter().sum::<usize>() != dim {
            return Err(DnnError::ShapeMismatch("Split: sizes exceed dimension"));
        }
        Ok(sizes)
    }
}

impl Operator for Split {
    fn op_type(&self) -> &'static str {
        "Split"
    }

    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("Split input"))?;
        let rank = x.len();
        let axis = if self.axis < 0 {
            (self.axis + rank as isize) as usize
        } else {
            self.axis as usize
        };
        if axis >= rank {
            return Err(DnnError::ShapeMismatch("Split: axis out of range"));
        }
        let split_input = inputs.get(1).cloned().flatten();
        let sizes = match &split_input {
            Some(_) => return Err(DnnError::Infer("Split sizes resolved at run time")),
            None => self.resolve_sizes(x[axis], None)?,
        };
        let mut outs = Vec::with_capacity(sizes.len());
        for &sz in &sizes {
            let mut shape = x.clone();
            shape[axis] = sz;
            validate_shape(&shape)?;
            outs.push(shape);
        }
        Ok(outs)
    }

    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        let x = inputs[0];
        let rank = x.rank();
        let axis = if self.axis < 0 {
            (self.axis + rank as isize) as usize
        } else {
            self.axis as usize
        };
        if axis >= rank {
            return Err(DnnError::ShapeMismatch("Split: axis out of range"));
        }
        let dim = x.shape()[axis];
        let split_input = inputs
            .get(1)
            .filter(|t| t.numel() > 0)
            .map(|t| t.data().to_vec());
        let sizes = self.resolve_sizes(dim, split_input.as_deref())?;
        let outer: usize = x.shape()[..axis].iter().product();
        let inner: usize = x.shape()[axis + 1..].iter().product();
        let src = x.data();
        let mut offset = 0usize;
        for (out, &sz) in outputs.iter_mut().zip(sizes.iter()) {
            for o in 0..outer {
                let src_base = (o * dim + offset) * inner;
                let dst_base = o * sz * inner;
                out.data_mut()[dst_base..dst_base + sz * inner]
                    .copy_from_slice(&src[src_base..src_base + sz * inner]);
            }
            offset += sz;
        }
        Ok(())
    }
}

/// `Cast`: retags the element type. Values are stored as `f32`; casting to
/// integer types truncates toward zero, everything else passes through.
pub struct Cast {
    to: crate::tensor::DataType,
}

impl Cast {
    /// Build a kernel from parsed attributes (`to`, an ONNX dtype enum).
    pub fn new(attrs: &[Attribute]) -> Result<Self> {
        let to = attr_int(attrs, "to", 0);
        Ok(Self {
            to: crate::tensor::DataType::from_onnx(to as i32)?,
        })
    }
}

impl Operator for Cast {
    fn op_type(&self) -> &'static str {
        "Cast"
    }
    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        Ok(vec![inputs[0]
            .clone()
            .ok_or(DnnError::Infer("Cast input"))?])
    }
    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        outputs[0].set_dtype(self.to);
        match self.to {
            crate::tensor::DataType::Int8
            | crate::tensor::DataType::Int16
            | crate::tensor::DataType::Int32
            | crate::tensor::DataType::Int64 => {
                for (o, &v) in outputs[0]
                    .data_mut()
                    .iter_mut()
                    .zip(inputs[0].data().iter())
                {
                    *o = libm::truncf(v);
                }
            }
            _ => {
                copy_passthrough(inputs[0], &mut outputs[0])?;
            }
        }
        Ok(())
    }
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
            graph: None,
        }
    }

    #[test]
    fn conv3d_identity_and_sum() {
        // 1x1x1 identity kernel passes the volume through (times weight).
        let k = Conv {
            kernel_shape: vec![1, 1, 1],
            strides: vec![1, 1, 1],
            pads: vec![0, 0, 0, 0, 0, 0],
            dilations: vec![1, 1, 1],
            group: 1,
            auto_pad: String::new(),
            spatial: 3,
        };
        let x = Tensor::from_data(
            DataType::Float,
            &[1, 1, 2, 2, 2],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap();
        let w = Tensor::from_data(DataType::Float, &[1, 1, 1, 1, 1], vec![2.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[1, 1, 2, 2, 2])];
        k.run(&[&x, &w], &mut outs).unwrap();
        for (o, i) in outs[0].data().iter().zip(x.data()) {
            assert_eq!(o, &(2.0 * i));
        }

        // Shape inference for a rank-5 input.
        let shapes = k
            .infer(&[Some(vec![1, 1, 4, 8, 8]), Some(vec![1, 1, 1, 1, 1]), None])
            .unwrap();
        assert_eq!(shapes[0], vec![1, 1, 4, 8, 8]);
    }

    #[test]
    fn matmul_integer_identity_and_zero_points() {
        let op = MatMulInteger;
        let a = Tensor::from_data(DataType::Uint8, &[2, 2], vec![10.0, 20.0, 30.0, 40.0]).unwrap();
        let b = Tensor::from_data(DataType::Int8, &[2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let mut azp = Tensor::new(DataType::Uint8, &[]);
        azp.set_dtype(DataType::Uint8);
        azp.data_mut()[0] = 10.0;
        let mut outs = [Tensor::new(DataType::Int32, &[2, 2])];
        op.run(&[&a, &b, &azp], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[0.0, 10.0, 20.0, 30.0]);
    }

    #[test]
    fn dequantize_per_axis_scales() {
        let op = DequantizeLinear { axis: 1 };
        let x = Tensor::from_data(DataType::Uint8, &[1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let scale = Tensor::from_data(DataType::Float, &[2], vec![1.0, 2.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[1, 2, 2])];
        op.run(&[&x, &scale], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[1.0, 2.0, 6.0, 8.0]);
    }

    #[test]
    fn qlinear_conv_grouped_channels() {
        let k = QLinearConv {
            kernel_shape: vec![1, 1],
            strides: vec![1, 1],
            pads: vec![0, 0, 0, 0],
            dilations: vec![1, 1],
            group: 2,
            y_axis: 1,
        };
        // Two independent 1-channel groups: out = [+x0, -x1].
        let x = Tensor::from_data(DataType::Uint8, &[1, 2, 1, 1], vec![100.0, 60.0]).unwrap();
        let xs = scalar_tensor(1.0);
        let mut xzp = Tensor::new(DataType::Uint8, &[]);
        xzp.set_dtype(DataType::Uint8);
        let w = Tensor::from_data(DataType::Int8, &[2, 1, 1, 1], vec![1.0, -1.0]).unwrap();
        let ws = scalar_tensor(1.0);
        let mut wzp = Tensor::new(DataType::Int8, &[]);
        wzp.set_dtype(DataType::Int8);
        let ys = scalar_tensor(1.0);
        let mut yzp = Tensor::new(DataType::Uint8, &[]);
        yzp.set_dtype(DataType::Uint8);
        let mut outs = [Tensor::new(DataType::Uint8, &[1, 2, 1, 1])];
        k.run(&[&x, &xs, &xzp, &w, &ws, &wzp, &ys, &yzp], &mut outs)
            .unwrap();
        assert_eq!(outs[0].data(), &[100.0, 0.0]); // -60 saturates at the uint8 floor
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
    fn conv_transpose_upsamples_identity_kernel() {
        // kernel [2,2], weight all ones, input 1x1 -> output 2x2 filled with x.
        let op = ConvTranspose::new(&[attr("kernel_shape", &[2, 2])]).unwrap();
        let x = Tensor::from_data(DataType::Float, &[1, 1, 1, 1], vec![3.0]).unwrap();
        let w = Tensor::from_data(DataType::Float, &[1, 1, 2, 2], vec![1.0; 4]).unwrap();
        let shapes = op
            .infer(&[Some(x.shape().to_vec()), Some(w.shape().to_vec())])
            .unwrap();
        assert_eq!(shapes, vec![vec![1, 1, 2, 2]]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 1, 2, 2])];
        op.run(&[&x, &w], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[3.0, 3.0, 3.0, 3.0]);
    }

    #[test]
    fn conv_transpose_stride2_output_size_and_values() {
        // Input 1x1x2x2 with values [[1,2],[3,4]], 1x1 kernel of weight 1,
        // stride 2 -> per ONNX: out = (in-1)*s + k = 3, so a 3x3 output with
        // the values scattered on a 2-px grid.
        let op =
            ConvTranspose::new(&[attr("kernel_shape", &[1, 1]), attr("strides", &[2, 2])]).unwrap();
        let x =
            Tensor::from_data(DataType::Float, &[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let w = Tensor::from_data(DataType::Float, &[1, 1, 1, 1], vec![1.0]).unwrap();
        let shapes = op
            .infer(&[Some(x.shape().to_vec()), Some(w.shape().to_vec())])
            .unwrap();
        assert_eq!(shapes, vec![vec![1, 1, 3, 3]]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 1, 3, 3])];
        op.run(&[&x, &w], &mut outs).unwrap();
        assert_eq!(
            outs[0].data(),
            &[1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0]
        );
    }

    #[test]
    fn conv_transpose_output_padding_extends() {
        // Same setup but with output_padding=1 -> out = 3 + 1 = 4.
        let op = ConvTranspose::new(&[
            attr("kernel_shape", &[1, 1]),
            attr("strides", &[2, 2]),
            attr("output_padding", &[1, 1]),
        ])
        .unwrap();
        let x =
            Tensor::from_data(DataType::Float, &[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let w = Tensor::from_data(DataType::Float, &[1, 1, 1, 1], vec![1.0]).unwrap();
        let shapes = op
            .infer(&[Some(x.shape().to_vec()), Some(w.shape().to_vec())])
            .unwrap();
        assert_eq!(shapes, vec![vec![1, 1, 4, 4]]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 1, 4, 4])];
        op.run(&[&x, &w], &mut outs).unwrap();
        assert_eq!(
            outs[0].data(),
            &[1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn conv_transpose_bias_adds_per_channel() {
        let op = ConvTranspose::new(&[attr("kernel_shape", &[1, 1])]).unwrap();
        let x = Tensor::from_data(DataType::Float, &[1, 1, 1, 1], vec![2.0]).unwrap();
        let w = Tensor::from_data(DataType::Float, &[1, 1, 1, 1], vec![1.0]).unwrap();
        let b = Tensor::from_data(DataType::Float, &[1], vec![5.0]).unwrap();
        let shapes = op
            .infer(&[Some(x.shape().to_vec()), Some(w.shape().to_vec())])
            .unwrap();
        assert_eq!(shapes, vec![vec![1, 1, 1, 1]]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 1, 1, 1])];
        op.run(&[&x, &w, &b], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[7.0]);
    }

    #[test]
    fn conv_transpose_rejects_autopad() {
        let mut a = attr("auto_pad", &[]);
        a.s = "SAME_UPPER".to_string();
        let op = ConvTranspose::new(&[attr("kernel_shape", &[2, 2]), a]);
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

    #[test]
    fn add_broadcast_scalar() {
        let op = BinaryElementwise::new(BinaryKind::Add);
        let x = Tensor::from_data(DataType::Float, &[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Tensor::from_data(DataType::Float, &[1], vec![10.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[2, 2])];
        op.run(&[&x, &b], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[11.0, 12.0, 13.0, 14.0]);
    }

    #[test]
    fn mul_sub_min_max_elementwise() {
        let x = Tensor::from_data(DataType::Float, &[3], vec![1.0, 6.0, 4.0]).unwrap();
        let y = Tensor::from_data(DataType::Float, &[3], vec![2.0, 3.0, 5.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[3])];
        for (kind, expected) in [
            (BinaryKind::Mul, &[2.0, 18.0, 20.0][..]),
            (BinaryKind::Sub, &[-1.0, 3.0, -1.0][..]),
            (BinaryKind::Min, &[1.0, 3.0, 4.0][..]),
            (BinaryKind::Max, &[2.0, 6.0, 5.0][..]),
        ] {
            BinaryElementwise::new(kind)
                .run(&[&x, &y], &mut outs)
                .unwrap();
            assert_eq!(outs[0].data(), expected, "{kind:?}");
        }
    }

    #[test]
    fn div_broadcast_infer_shape() {
        let op = BinaryElementwise::new(BinaryKind::Div);
        let shapes = op.infer(&[Some(vec![2, 1, 4]), Some(vec![3, 1])]).unwrap();
        assert_eq!(shapes, vec![vec![2, 3, 4]]);
    }

    #[test]
    fn clip_with_runtime_bounds() {
        let op = Clip::new(&[]);
        let x = Tensor::from_data(DataType::Float, &[4], vec![-3.0, 0.5, 7.0, 2.0]).unwrap();
        let lo = Tensor::from_data(DataType::Float, &[1], vec![-1.0]).unwrap();
        let hi = Tensor::from_data(DataType::Float, &[1], vec![3.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[4])];
        op.run(&[&x, &lo, &hi], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[-1.0, 0.5, 3.0, 2.0]);
    }

    #[test]
    fn reduce_mean_axis_attr() {
        let op = Reduce::new(ReduceKind::Mean, &[attr("axes", &[1])]);
        let x = Tensor::from_data(DataType::Float, &[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let shapes = op.infer(&[Some(x.shape().to_vec()), None]).unwrap();
        assert_eq!(shapes, vec![vec![2, 1]]);
        let mut outs = [Tensor::new(DataType::Float, &[2, 1])];
        op.run(&[&x], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[1.5, 3.5]);
    }

    #[test]
    fn reduce_sum_all_axes_keepdims_false() {
        let op = Reduce::new(ReduceKind::Sum, &[attr("keepdims", &[0])]);
        let x = Tensor::from_data(DataType::Float, &[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let shapes = op.infer(&[Some(x.shape().to_vec()), None]).unwrap();
        assert_eq!(shapes, vec![Vec::<usize>::new()]);
        let mut outs = [Tensor::new(DataType::Float, &[])];
        op.run(&[&x], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[10.0]);
    }

    #[test]
    fn global_average_pool_nchw() {
        let op = GlobalAveragePool;
        let x =
            Tensor::from_data(DataType::Float, &[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let shapes = op.infer(&[Some(x.shape().to_vec())]).unwrap();
        assert_eq!(shapes, vec![vec![1, 1, 1, 1]]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 1, 1, 1])];
        op.run(&[&x], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[2.5]);
    }

    #[test]
    fn shape_op_lists_dims() {
        let op = Shape;
        let x = Tensor::from_data(DataType::Float, &[2, 3, 4], vec![0.0; 24]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[3])];
        op.run(&[&x], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[2.0, 3.0, 4.0]);
    }

    #[test]
    fn gather_axis_0() {
        let op = Gather::new(&[]);
        let data = Tensor::from_data(DataType::Float, &[3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        let idx = Tensor::from_data(DataType::Float, &[2], vec![2.0, 0.0]).unwrap();
        let shapes = op
            .infer(&[Some(data.shape().to_vec()), Some(idx.shape().to_vec())])
            .unwrap();
        assert_eq!(shapes, vec![vec![2, 2]]);
        let mut outs = [Tensor::new(DataType::Float, &[2, 2])];
        op.run(&[&data, &idx], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[5.0, 6.0, 1.0, 2.0]);
    }

    #[test]
    fn squeeze_unsqueeze_shapes_and_passthrough() {
        let sq = Squeeze::new(&[attr("axes", &[1])]);
        assert_eq!(
            sq.infer(&[Some(vec![2, 1, 3]), None]).unwrap(),
            vec![vec![2, 3]]
        );

        let unsq = Unsqueeze::new(&[attr("axes", &[0, -1])]);
        assert_eq!(
            unsq.infer(&[Some(vec![2, 3]), None]).unwrap(),
            vec![vec![1, 2, 3, 1]]
        );

        let x = Tensor::from_data(DataType::Float, &[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[1, 2, 3, 1])];
        unsq.run(&[&x], &mut outs).unwrap();
        assert_eq!(outs[0].data(), x.data());
    }

    #[test]
    fn flatten_default_axis() {
        let op = Flatten::new(&[]);
        assert_eq!(
            op.infer(&[Some(vec![2, 3, 4]), None]).unwrap(),
            vec![vec![2, 12]]
        );
    }

    #[test]
    fn split_equal_parts() {
        let mut num_outputs = attr("num_outputs", &[]);
        num_outputs.i = 2;
        let op = Split::new(&[num_outputs]);
        let x = Tensor::from_data(DataType::Float, &[4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let shapes = op.infer(&[Some(x.shape().to_vec()), None]).unwrap();
        assert_eq!(shapes, vec![vec![2], vec![2]]);
        let mut outs = [
            Tensor::new(DataType::Float, &[2]),
            Tensor::new(DataType::Float, &[2]),
        ];
        op.run(&[&x], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[1.0, 2.0]);
        assert_eq!(outs[1].data(), &[3.0, 4.0]);
    }

    #[test]
    fn split_explicit_sizes() {
        let op = Split::new(&[attr("split", &[1, 3])]);
        let x = Tensor::from_data(DataType::Float, &[4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let shapes = op.infer(&[Some(x.shape().to_vec()), None]).unwrap();
        assert_eq!(shapes, vec![vec![1], vec![3]]);
        let mut outs = [
            Tensor::new(DataType::Float, &[1]),
            Tensor::new(DataType::Float, &[3]),
        ];
        op.run(&[&x], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[1.0]);
        assert_eq!(outs[1].data(), &[2.0, 3.0, 4.0]);
    }

    #[test]
    fn cast_to_int32_truncates() {
        let mut a = attr("to", &[]);
        a.i = 6; // ONNX INT32
        let op = Cast::new(&[a]).unwrap();
        let x = Tensor::from_data(DataType::Float, &[3], vec![1.7, -2.3, 3.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Int32, &[3])];
        op.run(&[&x], &mut outs).unwrap();
        assert_eq!(outs[0].dtype(), DataType::Int32);
        assert_eq!(outs[0].data(), &[1.0, -2.0, 3.0]);
    }

    // ---- Quantization kernels ------------------------------------------------

    fn scalar_tensor(v: f32) -> Tensor {
        let mut t = Tensor::new(DataType::Float, &[1]);
        t.data_mut()[0] = v;
        t
    }

    #[test]
    fn quantize_dequantize_roundtrip() {
        let mut x = Tensor::new(DataType::Float, &[6]);
        x.data_mut()
            .copy_from_slice(&[-1.0, -0.5, 0.0, 0.25, 0.5, 1.2]);
        let scale = scalar_tensor(0.01);
        let step = scale.data()[0];
        let mut zp_t = Tensor::new(DataType::Uint8, &[1]);

        zp_t.data_mut()[0] = 128.0;

        let q = QuantizeLinear { axis: 1 };
        let mut outq = [Tensor::new(DataType::Uint8, &[6])];
        q.run(&[&x, &scale, &zp_t], &mut outq).unwrap();
        // Quantized values are exact small integers.
        for v in outq[0].data() {
            assert!(*v >= 0.0 && *v <= 255.0 && v.fract() == 0.0);
        }
        assert_eq!(outq[0].data()[2], 128.0); // x=0 -> zp

        let dq = DequantizeLinear { axis: 1 };
        let mut outd = [Tensor::new(DataType::Float, &[6])];
        dq.run(&[&outq[0], &scale, &zp_t], &mut outd).unwrap();
        for (orig, back) in x.data().iter().zip(outd[0].data()) {
            assert!((orig - back).abs() <= step / 2.0 + 1e-6);
        }
    }

    #[test]
    fn quantize_saturates() {
        let mut x = Tensor::new(DataType::Float, &[3]);
        x.data_mut().copy_from_slice(&[-100.0, 0.0, 100.0]);

        let scale = scalar_tensor(0.02);
        let mut zp_t = Tensor::new(DataType::Uint8, &[1]);
        zp_t.data_mut()[0] = 10.0;

        let q = QuantizeLinear { axis: 1 };
        let mut outq = [Tensor::new(DataType::Uint8, &[3])];
        q.run(&[&x, &scale, &zp_t], &mut outq).unwrap();
        assert_eq!(outq[0].data()[0], 0.0); // saturates low
        assert_eq!(outq[0].data()[2], 255.0); // saturates high
    }

    #[test]
    fn qlinear_conv_matches_float_conv() {
        fn kattr(name: &str, ints: &[i64]) -> Attribute {
            Attribute {
                name: name.to_string(),
                i: 0,
                f: 0.0,
                s: String::new(),
                ints: ints.to_vec(),
                floats: Vec::new(),
                tensor: None,
                graph: None,
            }
        }

        // Small deterministic quantized problem.
        let mut x = Tensor::new(DataType::Uint8, &[1, 1, 4, 4]);
        for (i, v) in x.data_mut().iter_mut().enumerate() {
            *v = ((i * 37) % 200) as f32; // 0..199, zp=128 offsets
        }
        let mut w = Tensor::new(DataType::Int8, &[1, 1, 3, 3]);
        for (i, v) in w.data_mut().iter_mut().enumerate() {
            *v = ((i % 7) as f32) - 3.0 - 0.0; // int8 weights around zero
        }
        let xs = scalar_tensor(1.0 / 128.0);
        let ws = scalar_tensor(1.0 / 64.0);
        let ys = scalar_tensor((1.0 / 128.0) * (1.0 / 64.0) / 0.002);

        let mut xzp = Tensor::new(DataType::Uint8, &[1]);
        xzp.data_mut()[0] = 128.0;
        let wzp = scalar_tensor(0.0);
        let mut yzp = Tensor::new(DataType::Uint8, &[1]);
        yzp.data_mut()[0] = 128.0;

        let attrs = [
            kattr("kernel_shape", &[3, 3]),
            kattr("strides", &[1, 1]),
            kattr("pads", &[1, 1, 1, 1]),
            kattr("dilations", &[1, 1]),
        ];
        let op = QLinearConv::new(&attrs).unwrap();
        let shapes = op
            .infer(&[
                Some(vec![1, 1, 4, 4]),
                Some(vec![1]),
                Some(vec![1]),
                Some(vec![1, 1, 3, 3]),
                Some(vec![1]),
                Some(vec![1]),
                Some(vec![1]),
                Some(vec![1]),
            ])
            .unwrap();
        assert_eq!(shapes[0], vec![1, 1, 4, 4]);

        let mut outs = [Tensor::new(DataType::Uint8, &shapes[0])];
        op.run(&[&x, &xs, &xzp, &w, &ws, &wzp, &ys, &yzp], &mut outs)
            .unwrap();

        // Independent reference: dequantize inputs by hand, convolve in f32,
        // requantize, compare exactly (integer math must match bit-for-bit).
        let dqx: Vec<f32> = x
            .data()
            .iter()
            .map(|&v| (v - 128.0) * (1.0 / 128.0))
            .collect();
        let dqw: Vec<f32> = w.data().iter().map(|&v| (v - 0.0) * (1.0 / 64.0)).collect();
        let mut expected = [0f32; 16];
        for oh in 0..4usize {
            for ow in 0..4usize {
                let mut acc = 0f32;
                for ky in 0..3usize {
                    for kx in 0..3usize {
                        let iy = oh as isize + ky as isize - 1;
                        let ix = ow as isize + kx as isize - 1;
                        if iy < 0 || ix < 0 || iy >= 4 || ix >= 4 {
                            continue;
                        }
                        acc += dqx[iy as usize * 4 + ix as usize] * dqw[ky * 3 + kx];
                    }
                }
                expected[oh * 4 + ow] = acc;
            }
        }
        // The float reference must land inside one output quantization step of
        // the integer result (rounding differences only), and the kernel's own
        // outputs must be exact integers.
        let step = ys.data()[0];
        for (o, &e) in outs[0].data().iter().zip(expected.iter()) {
            assert!(o.fract() == 0.0, "kernel output not an integer: {o}");
            assert!(
                ((*o - 128.0) * step - e).abs() <= step / 2.0 + 1e-4,
                "kernel={o} ref={e}"
            );
        }
    }

    fn fattr(name: &str, v: f32) -> Attribute {
        let mut a = attr(name, &[]);
        a.f = v;
        a
    }

    fn sattr(name: &str, s: &str) -> Attribute {
        let mut a = attr(name, &[]);
        a.s = s.to_string();
        a
    }

    fn f32_tensor(shape: &[usize], data: Vec<f32>) -> Tensor {
        Tensor::from_data(DataType::Float, shape, data).unwrap()
    }

    #[test]
    fn pow_neg_abs_elementwise() {
        let x = f32_tensor(&[3], vec![2.0, -3.0, 4.0]);
        let p = f32_tensor(&[3], vec![2.0, 2.0, 0.5]);

        let mut outs = [Tensor::new(DataType::Float, &[3])];
        BinaryElementwise::new(BinaryKind::Pow)
            .run(&[&x, &p], &mut outs)
            .unwrap();
        assert_eq!(outs[0].data(), &[4.0, 9.0, 2.0]);

        let mut outs = [Tensor::new(DataType::Float, &[3])];
        UnaryElementwise::new(UnaryKind::Neg)
            .run(&[&x], &mut outs)
            .unwrap();
        assert_eq!(outs[0].data(), &[-2.0, 3.0, -4.0]);

        let mut outs = [Tensor::new(DataType::Float, &[3])];
        UnaryElementwise::new(UnaryKind::Abs)
            .run(&[&x], &mut outs)
            .unwrap();
        assert_eq!(outs[0].data(), &[2.0, 3.0, 4.0]);
    }

    #[test]
    fn reduce_max_min_prod() {
        let op = Reduce::new(ReduceKind::Max, &[]);
        let x = f32_tensor(&[2, 3], vec![1.0, 5.0, 3.0, -2.0, 4.0, 0.5]);
        // Reduce over all axes with keepdims -> [1, 1].
        let shapes = op.infer(&[Some(vec![2, 3])]).unwrap();
        assert_eq!(shapes, vec![vec![1, 1]]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 1])];
        op.run(&[&x], &mut outs).unwrap();
        assert!((outs[0].data()[0] - 5.0).abs() < 1e-6);

        let op = Reduce::new(ReduceKind::Min, &[]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 1])];
        op.run(&[&x], &mut outs).unwrap();
        assert!((outs[0].data()[0] - (-2.0)).abs() < 1e-6);

        let op = Reduce::new(ReduceKind::Prod, &[]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 1])];
        op.run(&[&x], &mut outs).unwrap();
        let want = 1.0 * 5.0 * 3.0 * -2.0 * 4.0 * 0.5;
        assert!((outs[0].data()[0] - want).abs() < 1e-4);
    }

    #[test]
    fn activations_tanh_elu_gelu_hardsigmoid() {
        let x = f32_tensor(&[2], vec![0.0, 1.0]);
        let mut outs = [Tensor::new(DataType::Float, &[2])];
        UnaryElementwise::new(UnaryKind::Tanh)
            .run(&[&x], &mut outs)
            .unwrap();
        assert_eq!(outs[0].data()[0], 0.0);
        assert!((outs[0].data()[1] - 1.0f32.tanh()).abs() < 1e-6);

        let elu = UnaryElementwise::new(UnaryKind::Elu(1.0));
        let xn = f32_tensor(&[2], vec![1.0, -1.0]);
        let mut outs = [Tensor::new(DataType::Float, &[2])];
        elu.run(&[&xn], &mut outs).unwrap();
        assert!((outs[0].data()[0] - 1.0).abs() < 1e-6);
        // ELU(-1) = alpha * (exp(-1) - 1).
        assert!((outs[0].data()[1] - (-1.0f32).exp_m1()).abs() < 1e-6);

        // Gelu(0) == 0; Gelu is ~linear for large positive inputs.
        let g = UnaryElementwise::new(UnaryKind::Gelu);
        let mut outs = [Tensor::new(DataType::Float, &[2])];
        g.run(&[&f32_tensor(&[2], vec![0.0, 10.0])], &mut outs)
            .unwrap();
        assert!(outs[0].data()[0].abs() < 1e-6);
        assert!((outs[0].data()[1] - 10.0).abs() < 0.1);

        // HardSigmoid with alpha=0.2 beta=0.5: h(0)=0.5, clamps at 0/1.
        let hs = UnaryElementwise::new(UnaryKind::HardSigmoid(0.2, 0.5));
        let mut outs = [Tensor::new(DataType::Float, &[3])];
        hs.run(&[&f32_tensor(&[3], vec![0.0, -10.0, 10.0])], &mut outs)
            .unwrap();
        assert_eq!(outs[0].data(), &[0.5, 0.0, 1.0]);
    }

    #[test]
    fn prelu_channel_slopes() {
        let op = Prelu;
        // NCHW with C=2, per-channel slopes [1, 2].
        let x = f32_tensor(&[1, 2, 1, 2], vec![1.0, -2.0, 3.0, -4.0]);
        let slope = f32_tensor(&[2, 1, 1], vec![1.0, 2.0]);
        let shapes = op
            .infer(&[Some(vec![1, 2, 1, 2]), Some(vec![2, 1, 1])])
            .unwrap();
        assert_eq!(shapes, vec![vec![1, 2, 1, 2]]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 2, 1, 2])];
        op.run(&[&x, &slope], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[1.0, -2.0, 3.0, -8.0]);
    }

    #[test]
    fn layer_normalization_zero_mean_unit_var() {
        let op = LayerNormalization::new(&[]);
        let x = f32_tensor(&[2, 4], (0..8).map(|i| i as f32).collect());
        let scale = f32_tensor(&[4], vec![1.0; 4]);
        let mut outs = [Tensor::new(DataType::Float, &[2, 4])];
        op.run(&[&x, &scale], &mut outs).unwrap();
        for row in 0..2 {
            let r = &outs[0].data()[row * 4..row * 4 + 4];
            let mean = r.iter().sum::<f32>() / 4.0;
            assert!(mean.abs() < 1e-5);
            let var = r.iter().map(|v| v * v).sum::<f32>() / 4.0;
            assert!((var - 1.0).abs() < 1e-2, "var={var}");
        }
    }

    #[test]
    fn instance_and_group_normalization() {
        let inst = InstanceNormalization::new(&[]);
        // One sample, two channels, 2x2 spatial.
        let x = f32_tensor(&[1, 2, 2, 2], (0..8).map(|i| i as f32).collect());
        let scale = f32_tensor(&[2], vec![1.0, 1.0]);
        let bias = f32_tensor(&[2], vec![0.0, 0.0]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 2, 2, 2])];
        inst.run(&[&x, &scale, &bias], &mut outs).unwrap();
        for ch in 0..2 {
            let r = &outs[0].data()[ch * 4..ch * 4 + 4];
            let mean = r.iter().sum::<f32>() / 4.0;
            assert!(mean.abs() < 1e-5, "ch{ch} mean={mean}");
        }

        let grp = GroupNormalization::new(&[attr("num_groups", &[1])]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 2, 2, 2])];
        grp.run(&[&x, &scale, &bias], &mut outs).unwrap();
        let mean: f32 = outs[0].data().iter().sum::<f32>() / 8.0;
        assert!(mean.abs() < 1e-5, "group mean={mean}");
    }

    #[test]
    fn lrn_divides_by_local_energy() {
        let mut size_attr = attr("size", &[]);
        size_attr.i = 3;
        let op = Lrn::new(&[size_attr, fattr("alpha", 1.0)]);
        let x = f32_tensor(&[1, 3, 1, 1], vec![1.0, 2.0, 3.0]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 3, 1, 1])];
        op.run(&[&x], &mut outs).unwrap();
        // Center channel window covers all three: denom=(1+(1+4+9)/3)^0.75.
        let expected_center = 2.0 / (1.0 + 14.0f32 / 3.0).powf(0.75);
        assert!((outs[0].data()[1] - expected_center).abs() < 1e-5);
    }

    #[test]
    fn tile_repeats_each_axis() {
        let op = Tile;
        let x = f32_tensor(&[2, 1], vec![1.0, 2.0]);
        let repeats = Tensor::from_data(DataType::Int64, &[2], vec![2.0, 3.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[4, 3])];
        op.run(&[&x, &repeats], &mut outs).unwrap();
        assert_eq!(outs[0].shape(), &[4, 3]);
        for r in 0..4 {
            for c in 0..3 {
                // ONNX Tile uses modulo repetition along each axis.
                let want = if r % 2 == 0 { 1.0 } else { 2.0 };
                assert_eq!(outs[0].data()[r * 3 + c], want);
            }
        }
    }

    #[test]
    fn expand_broadcasts() {
        let op = Expand;
        let x = f32_tensor(&[1, 3], vec![7.0, 8.0, 9.0]);
        let target = Tensor::from_data(DataType::Int64, &[2], vec![2.0, 3.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[2, 3])];
        op.run(&[&x, &target], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[7.0, 8.0, 9.0, 7.0, 8.0, 9.0]);
    }

    #[test]
    fn constant_of_shape_fills_value() {
        let op = ConstantOfShape::new(&[]);
        let shape_in = Tensor::from_data(DataType::Int64, &[2], vec![2.0, 2.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[2, 2])];
        op.run(&[&shape_in], &mut outs).unwrap();
        assert!(outs[0].data().iter().all(|&v| v == 0.0));

        let op = ConstantOfShape::new(&[fattr("value", 5.0)]);
        let mut outs = [Tensor::new(DataType::Float, &[2, 2])];
        op.run(&[&shape_in], &mut outs).unwrap();
        assert!(outs[0].data().iter().all(|&v| v == 5.0));
    }

    #[test]
    fn range_start_limit_delta() {
        let op = Range;
        let start = f32_tensor(&[], vec![3.0]);
        let limit = f32_tensor(&[], vec![10.0]);
        let delta = f32_tensor(&[], vec![2.0]);
        let mut outs = [Tensor::new(DataType::Float, &[4])];
        op.run(&[&start, &limit, &delta], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[3.0, 5.0, 7.0, 9.0]);

        // Zero delta is an error, not a panic or infinite loop.
        let zero = f32_tensor(&[], vec![0.0]);
        let mut outs = [Tensor::new(DataType::Float, &[4])];
        assert!(op.run(&[&start, &limit, &zero], &mut outs).is_err());
    }

    #[test]
    fn scatter_elements_overwrite_add_and_bounds() {
        let data = f32_tensor(&[4], vec![0.0; 4]);
        let idx = Tensor::from_data(DataType::Int64, &[2], vec![1.0, 3.0]).unwrap();
        let upd = f32_tensor(&[2], vec![10.0, 20.0]);

        let op = ScatterElements::new(&[]);
        let mut outs = [Tensor::new(DataType::Float, &[4])];
        op.run(&[&data, &idx, &upd], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[0.0, 10.0, 0.0, 20.0]);

        // Duplicate indices with reduction="add" accumulate.
        let op = ScatterElements::new(&[sattr("reduction", "add")]);
        let idx_dup = Tensor::from_data(DataType::Int64, &[2], vec![2.0, 2.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[4])];
        op.run(&[&data, &idx_dup, &upd], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[0.0, 0.0, 30.0, 0.0]);

        // Negative index resolves from the end.
        let op = ScatterElements::new(&[]);
        let idx_neg = Tensor::from_data(DataType::Int64, &[1], vec![-1.0]).unwrap();
        let upd_one = f32_tensor(&[1], vec![7.0]);
        let mut outs = [Tensor::new(DataType::Float, &[4])];
        op.run(&[&data, &idx_neg, &upd_one], &mut outs).unwrap();
        assert_eq!(outs[0].data(), &[0.0, 0.0, 0.0, 7.0]);

        // Out-of-range index must error, not panic.
        let idx_bad = Tensor::from_data(DataType::Int64, &[1], vec![9.0]).unwrap();
        let mut outs = [Tensor::new(DataType::Float, &[4])];
        assert!(ScatterElements::new(&[])
            .run(&[&data, &idx_bad, &upd_one], &mut outs)
            .is_err());
    }

    #[test]
    fn build_dispatch_accepts_new_ops() {
        for name in [
            "Pow",
            "Neg",
            "Abs",
            "Tanh",
            "Elu",
            "Selu",
            "Celu",
            "HardSigmoid",
            "Softplus",
            "Softsign",
            "ThresholdedRelu",
            "Gelu",
            "PRelu",
            "ReduceMax",
            "ReduceMin",
            "ReduceProd",
            "LayerNormalization",
            "InstanceNormalization",
            "GroupNormalization",
            "LRN",
            "Tile",
            "Expand",
            "ConstantOfShape",
            "Range",
            "ScatterElements",
            "Scatter",
        ] {
            assert!(build(name, &[]).is_ok(), "{name} not registered");
        }
    }

    /// `starts`/`ends`/`axes`/`steps` operand tensor (ONNX stores these as
    /// int64; the runtime keeps all storage in `f32`).
    fn i64_tensor(data: &[f32]) -> Tensor {
        Tensor::from_data(DataType::Int64, &[data.len()], data.to_vec()).unwrap()
    }

    fn run_slice(inputs: &[&Tensor]) -> Result<Tensor> {
        let mut outs = [Tensor::new(DataType::Float, &[0])];
        Slice.run(inputs, &mut outs)?;
        let [out] = outs;
        Ok(out)
    }

    #[test]
    fn slice_offset_start_copies_the_selected_window() {
        // A non-zero `start` must not shift the *output* indices (regression:
        // the old kernel indexed the output with source coordinates).
        let x = f32_tensor(&[5], vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        let out = run_slice(&[&x, &i64_tensor(&[1.0]), &i64_tensor(&[4.0])]).unwrap();
        assert_eq!(out.shape(), &[3]);
        assert_eq!(out.data(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn slice_negative_bounds_and_step_two() {
        let x = f32_tensor(&[6], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        // x[-4:-1] == [2, 3, 4]
        let out = run_slice(&[&x, &i64_tensor(&[-4.0]), &i64_tensor(&[-1.0])]).unwrap();
        assert_eq!(out.data(), &[2.0, 3.0, 4.0]);

        // x[0:5:2] == [0, 2, 4]
        let out = run_slice(&[
            &x,
            &i64_tensor(&[0.0]),
            &i64_tensor(&[5.0]),
            &i64_tensor(&[0.0]),
            &i64_tensor(&[2.0]),
        ])
        .unwrap();
        assert_eq!(out.data(), &[0.0, 2.0, 4.0]);
    }

    #[test]
    fn slice_negative_step_reverses() {
        // x[4:1:-1] == [4, 3, 2]; the old kernel walked *up* from `start` and
        // read out of bounds.
        let x = f32_tensor(&[5], vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        let out = run_slice(&[
            &x,
            &i64_tensor(&[4.0]),
            &i64_tensor(&[1.0]),
            &i64_tensor(&[0.0]),
            &i64_tensor(&[-1.0]),
        ])
        .unwrap();
        assert_eq!(out.shape(), &[3]);
        assert_eq!(out.data(), &[4.0, 3.0, 2.0]);

        // A full reverse uses `end = -(dim + 1)`-style saturation.
        let out = run_slice(&[
            &x,
            &i64_tensor(&[-1.0]),
            &i64_tensor(&[-6.0]),
            &i64_tensor(&[0.0]),
            &i64_tensor(&[-1.0]),
        ])
        .unwrap();
        assert_eq!(out.data(), &[4.0, 3.0, 2.0, 1.0, 0.0]);
    }

    #[test]
    fn slice_single_axis_of_a_matrix_keeps_other_axes() {
        // 2x3 matrix, take column 1..3 -> 2x2.
        let x = f32_tensor(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let out = run_slice(&[
            &x,
            &i64_tensor(&[1.0]),
            &i64_tensor(&[3.0]),
            &i64_tensor(&[1.0]),
        ])
        .unwrap();
        assert_eq!(out.shape(), &[2, 2]);
        assert_eq!(out.data(), &[2.0, 3.0, 5.0, 6.0]);

        // Negative axis indexes from the end and is equivalent.
        let same = run_slice(&[
            &x,
            &i64_tensor(&[1.0]),
            &i64_tensor(&[3.0]),
            &i64_tensor(&[-1.0]),
        ])
        .unwrap();
        assert_eq!(same, out);
    }

    #[test]
    fn slice_rejects_malformed_operands_without_panicking() {
        let x = f32_tensor(&[4], vec![1.0, 2.0, 3.0, 4.0]);
        let one = i64_tensor(&[0.0]);

        // Missing `starts`/`ends`.
        assert!(Slice
            .run(&[&x], &mut [Tensor::new(DataType::Float, &[0])])
            .is_err());
        assert!(Slice
            .run(&[&x, &one], &mut [Tensor::new(DataType::Float, &[0])])
            .is_err());
        // Mismatched operand lengths.
        assert!(run_slice(&[&x, &i64_tensor(&[0.0, 0.0]), &one]).is_err());
        assert!(run_slice(&[&x, &one, &one, &i64_tensor(&[0.0, 1.0])]).is_err());
        // More starts than the input has axes.
        assert!(run_slice(&[&x, &i64_tensor(&[0.0, 0.0]), &i64_tensor(&[1.0, 1.0])]).is_err());
        // Zero step, out-of-range axis, duplicate axis.
        assert!(run_slice(&[&x, &one, &one, &one, &i64_tensor(&[0.0])]).is_err());
        assert!(run_slice(&[&x, &one, &one, &i64_tensor(&[7.0])]).is_err());
        assert!(run_slice(&[
            &x,
            &i64_tensor(&[0.0, 0.0]),
            &i64_tensor(&[1.0, 1.0]),
            &i64_tensor(&[0.0, 0.0])
        ])
        .is_err());
        // Saturating operands (±inf / NaN / huge) clamp instead of overflowing.
        let wild = i64_tensor(&[f32::NEG_INFINITY]);
        let huge = i64_tensor(&[f32::INFINITY]);
        let out = run_slice(&[&x, &wild, &huge]).unwrap();
        assert_eq!(out.data(), x.data());
        let nan = i64_tensor(&[f32::NAN]);
        assert!(run_slice(&[&x, &nan, &nan, &nan, &nan]).is_err());
    }

    #[test]
    fn slice_of_empty_axis_yields_an_empty_output() {
        let x = f32_tensor(&[0, 2], vec![]);
        let out = run_slice(&[&x, &i64_tensor(&[0.0]), &i64_tensor(&[3.0])]).unwrap();
        assert_eq!(out.shape(), &[0, 2]);
        assert!(out.data().is_empty());
    }

    #[test]
    fn min_inputs_matches_mandatory_onnx_arity() {
        assert_eq!(min_inputs("Slice"), 3);
        assert_eq!(min_inputs("Reshape"), 2);
        assert_eq!(min_inputs("BatchNormalization"), 5);
        assert_eq!(min_inputs("QLinearConv"), 8);
        // Ops whose extra inputs are optional keep a minimum of one.
        assert_eq!(min_inputs("Relu"), 1);
        assert_eq!(min_inputs("Resize"), 1);
        assert_eq!(min_inputs("Squeeze"), 1);
        assert_eq!(min_inputs("Concat"), 1);
        assert_eq!(min_inputs("Unknown"), 1);
    }

    #[test]
    fn batch_norm_rejects_short_parameter_vectors() {
        let x = f32_tensor(&[1, 2, 1, 1], vec![1.0, 2.0]);
        let one = f32_tensor(&[1], vec![1.0]);
        let mut outs = [Tensor::new(DataType::Float, &[1, 2, 1, 1])];
        // scale/B/mean/var must cover all 2 channels.
        assert!(BatchNorm::new(&[])
            .run(&[&x, &one, &one, &one, &one], &mut outs)
            .is_err());
        // A rank-1 input has no channel axis.
        let flat = f32_tensor(&[2], vec![1.0, 2.0]);
        assert!(BatchNorm::new(&[])
            .run(&[&flat, &one, &one, &one, &one], &mut outs)
            .is_err());
    }

    #[test]
    fn scalar_operand_rejects_empty_tensors() {
        let empty = Tensor::new(DataType::Float, &[0]);
        assert!(scalar_operand(&empty, "empty").is_err());
        assert!(Range
            .run(
                &[&empty, &empty, &empty],
                &mut [Tensor::new(DataType::Float, &[0])]
            )
            .is_err());
    }
}
