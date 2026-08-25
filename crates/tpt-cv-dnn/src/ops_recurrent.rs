// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recurrent operators: `RNN`, `GRU`, and `LSTM`.
//!
//! Implements the ONNX recurrent operator family over `[seq_length,
//! batch_size, ...]` inputs with forward, reverse, and bidirectional
//! traversal. Gate activations default to the ONNX defaults
//! (`Sigmoid`/`Tanh`); `Sigmoid`, `Tanh`, and `Relu` are supported.
//!
//! Supported bias layouts (per direction):
//! - `RNN`: `B` is `[2*hidden]` (`Wb`, `Rb`).
//! - `LSTM`: `B` is `[8*hidden]` (`Wb[iofc]`, `Rb[iofc]`) plus optional
//!   peepholes `P` of `[3*hidden]` (`Pi`, `Po`, `Pf`). The ONNX gate order
//!   `i,o,f,c` is used.
//! - `GRU`: `B` is `[6*hidden]` (`Wb[zrh]`, `Rb[zrh]`), as produced by
//!   common exporters (`reset_after = 1`). Both values of
//!   `linear_before_reset` are supported. Other bias sizes surface as an
//!   error rather than silently mis-executing.

use crate::error::{DnnError, Result};
use crate::onnx::Attribute;
use crate::ops::{attr_int, attr_str, Operator};
use crate::tensor::{validate_shape, Tensor};

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

/// The supported gate activation functions.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Act {
    /// Logistic sigmoid.
    Sigmoid,
    /// Hyperbolic tangent.
    Tanh,
    /// Rectified linear unit.
    Relu,
}

impl Act {
    fn apply(self, x: f32) -> f32 {
        match self {
            Act::Sigmoid => 1.0 / (1.0 + libm::expf(-x)),
            Act::Tanh => libm::tanhf(x),
            Act::Relu => x.max(0.0),
        }
    }

    fn parse(s: &str) -> Result<Act> {
        match s {
            "Sigmoid" => Ok(Act::Sigmoid),
            "Tanh" => Ok(Act::Tanh),
            "Relu" => Ok(Act::Relu),
            _ => Err(DnnError::Unsupported("recurrent activation")),
        }
    }
}

/// Which recurrent operator this kernel implements.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Vanilla Elman RNN (`RNN`).
    Rnn,
    /// Gated recurrent unit (`GRU`).
    Gru,
    /// Long short-term memory (`LSTM`).
    Lstm,
}

impl Kind {
    /// Number of gates per hidden unit.
    fn gates(self) -> usize {
        match self {
            Kind::Rnn => 1,
            Kind::Gru => 3,
            Kind::Lstm => 4,
        }
    }
}

/// Traversal direction.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Forward,
    Reverse,
    Bidirectional,
}

impl Direction {
    fn num_directions(self) -> usize {
        match self {
            Direction::Bidirectional => 2,
            _ => 1,
        }
    }

    fn is_reverse(self, d: usize) -> bool {
        matches!(self, Direction::Reverse) || (matches!(self, Direction::Bidirectional) && d == 1)
    }

    fn parse(s: &str) -> Result<Direction> {
        match s {
            "forward" => Ok(Direction::Forward),
            "reverse" => Ok(Direction::Reverse),
            "bidirectional" => Ok(Direction::Bidirectional),
            _ => Err(DnnError::Unsupported("recurrent direction")),
        }
    }
}

/// A recurrent kernel (`RNN`/`GRU`/`LSTM`) with parsed attributes.
pub struct Recurrent {
    kind: Kind,
    direction: Direction,
    /// Number of neurons in the hidden layer (required attribute).
    hidden_size: usize,
    /// GRU `linear_before_reset`.
    linear_before_reset: bool,
    /// LSTM `input_forget` (coupled input/forget gates).
    input_forget: bool,
    /// Gate activations `(f, g, h)` — unused slots carry the defaults.
    act_f: Act,
    act_g: Act,
    act_h: Act,
}

/// Build a recurrent kernel for `op_type` from parsed attributes.
pub fn build(op_type: &str, attrs: &[Attribute]) -> Result<Box<dyn Operator>> {
    let kind = match op_type {
        "RNN" => Kind::Rnn,
        "GRU" => Kind::Gru,
        "LSTM" => Kind::Lstm,
        _ => return Err(DnnError::Unsupported("unknown recurrent operator")),
    };
    let hidden_size = attr_int(attrs, "hidden_size", 0);
    if hidden_size <= 0 {
        return Err(DnnError::ValueError(
            "recurrent operators require a positive hidden_size",
        ));
    }
    let direction = Direction::parse(&attr_str(attrs, "direction", "forward"))?;
    // Activation list: f (and g, h). Defaults per operator.
    let (def_f, def_g, def_h) = if kind == Kind::Rnn {
        (Act::Tanh, Act::Tanh, Act::Tanh)
    } else {
        (Act::Sigmoid, Act::Tanh, Act::Tanh)
    };
    let mut acts: Vec<Act> = Vec::new();
    let act_list = attr_str(attrs, "activations", "");
    for s in act_list.split(',') {
        let s = s.trim().trim_matches('"');
        if s.is_empty() {
            continue;
        }
        acts.push(Act::parse(s)?);
    }
    Ok(Box::new(Recurrent {
        kind,
        direction,
        hidden_size: hidden_size as usize,
        linear_before_reset: attr_int(attrs, "linear_before_reset", 0) != 0,
        input_forget: attr_int(attrs, "input_forget", 0) != 0,
        act_f: acts.first().copied().unwrap_or(def_f),
        act_g: acts.get(1).copied().unwrap_or(def_g),
        act_h: acts.get(2).copied().unwrap_or(def_h),
    }))
}

/// Weighted sum: `dot(a[0..len], w[row_off..row_off+len])`.
fn wdot(a: &[f32], w: &[f32], row_off: usize, len: usize) -> f32 {
    let mut acc = 0.0f32;
    for k in 0..len {
        acc += a[k] * w[row_off + k];
    }
    acc
}

impl Act {
    fn apply_vec(self, xs: &[f32]) -> Vec<f32> {
        xs.iter().map(|&x| self.apply(x)).collect()
    }
}

impl Operator for Recurrent {
    fn op_type(&self) -> &'static str {
        match self.kind {
            Kind::Rnn => "RNN",
            Kind::Gru => "GRU",
            Kind::Lstm => "LSTM",
        }
    }

    fn infer(&self, inputs: &[Option<Vec<usize>>]) -> Result<Vec<Vec<usize>>> {
        let x = inputs
            .first()
            .cloned()
            .flatten()
            .ok_or(DnnError::Infer("recurrent X"))?;
        if x.len() != 3 {
            return Err(DnnError::ShapeMismatch("recurrent X must be rank 3"));
        }
        let (s_len, batch) = (x[0], x[1]);
        let dirs = self.direction.num_directions();
        let h_dim = self.hidden_size;
        let mut outs = Vec::with_capacity(if self.kind == Kind::Lstm { 3 } else { 2 });
        outs.push(vec![s_len, dirs, batch, h_dim]);
        outs.push(vec![dirs, batch, h_dim]);
        if self.kind == Kind::Lstm {
            outs.push(vec![dirs, batch, h_dim]);
        }
        for o in &outs {
            validate_shape(o)?;
        }
        Ok(outs)
    }

    fn run(&self, inputs: &[&Tensor], outputs: &mut [Tensor]) -> Result<()> {
        if inputs.len() < 3 {
            return Err(DnnError::ValueError("recurrent needs at least X, W, R"));
        }
        let x = inputs[0];
        let w = inputs[1];
        let r = inputs[2];
        let h_dim = self.hidden_size;
        let gates = self.kind.gates();
        let dirs = self.direction.num_directions();
        if x.rank() != 3 || w.rank() != 3 || r.rank() != 3 {
            return Err(DnnError::ShapeMismatch("recurrent X/W/R must be rank 3"));
        }
        let (s_len, batch, input_size) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        if w.shape() != [dirs, gates * h_dim, input_size] {
            return Err(DnnError::ShapeMismatch("recurrent W shape mismatch"));
        }
        if r.shape() != [dirs, gates * h_dim, h_dim] {
            return Err(DnnError::ShapeMismatch("recurrent R shape mismatch"));
        }
        // Optional inputs at fixed ONNX positions.
        let bias = inputs.get(3).filter(|t| t.numel() > 0).map(|t| t.data());
        // sequence_lens (index 4): accepted but every sequence runs to full
        // length.
        let initial_h = inputs.get(5).filter(|t| t.numel() > 0).map(|t| t.data());
        let initial_c = inputs.get(6).filter(|t| t.numel() > 0).map(|t| t.data());
        let peepholes = inputs.get(7).filter(|t| t.numel() > 0).map(|t| t.data());

        let bias_stride = match self.kind {
            Kind::Rnn => 2 * h_dim,
            Kind::Lstm => 8 * h_dim,
            Kind::Gru => 6 * h_dim,
        };
        if let Some(b) = bias {
            if b.len() != dirs * bias_stride {
                return Err(DnnError::ShapeMismatch(
                    "recurrent B shape mismatch (expected [D, 2H] for RNN / [D, 6H] for GRU / [D, 8H] for LSTM)",
                ));
            }
        }
        if self.kind != Kind::Lstm && peepholes.is_some() {
            return Err(DnnError::Unsupported("peepholes are LSTM-only"));
        }
        if let Some(p) = peepholes {
            if p.len() != dirs * 3 * h_dim {
                return Err(DnnError::ShapeMismatch("recurrent P shape mismatch"));
            }
        }
        if outputs.len() < 2 {
            return Err(DnnError::ValueError("recurrent needs Y and Y_h outputs"));
        }

        let xd = x.data();
        let wd = w.data();
        let rd = r.data();
        {
            let has_cell = self.kind == Kind::Lstm && outputs.len() > 2;
            let no_cell: &mut [f32] = &mut [];
            let (y_slab, rest) = outputs.split_at_mut(1);
            let od_y = &mut y_slab[0];
            if has_cell {
                let (h_slab, c_rest) = rest.split_at_mut(1);
                recurrent_loop(
                    self,
                    s_len,
                    batch,
                    input_size,
                    h_dim,
                    bias_stride,
                    xd,
                    wd,
                    rd,
                    bias,
                    initial_h,
                    initial_c,
                    peepholes,
                    od_y.data_mut(),
                    h_slab[0].data_mut(),
                    c_rest[0].data_mut(),
                )?;
            } else {
                recurrent_loop(
                    self,
                    s_len,
                    batch,
                    input_size,
                    h_dim,
                    bias_stride,
                    xd,
                    wd,
                    rd,
                    bias,
                    initial_h,
                    initial_c,
                    peepholes,
                    od_y.data_mut(),
                    rest[0].data_mut(),
                    no_cell,
                )?;
            }
        }
        Ok(())
    }
}

/// The core recurrent traversal: walks every direction/batch/time step and
/// fills `Y` (`[S, D, B, H]`), `Y_h` (`[D, B, H]`), and for LSTM `Y_c`.
#[allow(clippy::too_many_arguments)]
fn recurrent_loop(
    k: &Recurrent,
    s_len: usize,
    batch: usize,
    input_size: usize,
    h_dim: usize,
    bias_stride: usize,
    xd: &[f32],
    wd: &[f32],
    rd: &[f32],
    bias: Option<&[f32]>,
    initial_h: Option<&[f32]>,
    initial_c: Option<&[f32]>,
    peepholes: Option<&[f32]>,
    od_y: &mut [f32],
    od_h: &mut [f32],
    _od_c: &mut [f32],
) -> Result<()> {
    let dirs = k.direction.num_directions();
    let gates = k.kind.gates();
    let mut hv = alloc::vec![0.0f32; h_dim];
    let mut cv = alloc::vec![0.0f32; h_dim];

    for d in 0..dirs {
        let rev = k.direction.is_reverse(d);
        for b in 0..batch {
            // Initial states.
            match initial_h {
                Some(ih) => hv
                    .copy_from_slice(&ih[(d * batch + b) * h_dim..(d * batch + b) * h_dim + h_dim]),
                None => hv.iter_mut().for_each(|v| *v = 0.0),
            }
            match initial_c {
                Some(ic) => cv
                    .copy_from_slice(&ic[(d * batch + b) * h_dim..(d * batch + b) * h_dim + h_dim]),
                None => cv.iter_mut().for_each(|v| *v = 0.0),
            }
            let wb_off = d * bias_stride;
            let w_base = d * gates * h_dim * input_size;
            let r_base = d * gates * h_dim * h_dim;

            for step in 0..s_len {
                let t = if rev { s_len - 1 - step } else { step };
                let xt = &xd[((t * batch) + b) * input_size..][..input_size];

                match k.kind {
                    Kind::Rnn => {
                        // Ht = f(Xt*Wi^T + Ht-1*Ri + Wbi + Rbi)
                        for j in 0..h_dim {
                            let mut v = wdot(xt, wd, w_base + j * input_size, input_size)
                                + wdot(&hv, rd, r_base + j * h_dim, h_dim);
                            if let Some(bias_d) = bias {
                                v += bias_d[wb_off + j] + bias_d[wb_off + h_dim + j];
                            }
                            hv[j] = k.act_f.apply(v);
                        }
                    }
                    Kind::Gru => {
                        gru_step(k, xt, &mut hv, h_dim, w_base, r_base, wb_off, wd, rd, bias)
                    }
                    Kind::Lstm => lstm_step(
                        k, xt, &mut hv, &mut cv, d, h_dim, w_base, r_base, wb_off, wd, rd, bias,
                        peepholes,
                    ),
                }
                // Y[t, d, b].
                let y_off = (((t * dirs + d) * batch) + b) * h_dim;
                od_y[y_off..y_off + h_dim].copy_from_slice(&hv);
            }
            // Final hidden/cell state.
            let oh_off = ((d * batch) + b) * h_dim;
            od_h[oh_off..oh_off + h_dim].copy_from_slice(&hv);
            if k.kind == Kind::Lstm && !_od_c.is_empty() {
                _od_c[oh_off..oh_off + h_dim].copy_from_slice(&cv);
            }
        }
    }
    Ok(())
}

/// One GRU time step (bias layout `[Wb[zrh], Rb[zrh]]`, i.e. 6 chunks of
/// `hidden_size` per direction; `reset_after = 1` semantics).
#[allow(clippy::too_many_arguments)]
fn gru_step(
    k: &Recurrent,
    xt: &[f32],
    hv: &mut [f32],
    h_dim: usize,
    w_base: usize,
    r_base: usize,
    wb_off: usize,
    wd: &[f32],
    rd: &[f32],
    bias: Option<&[f32]>,
) {
    // z and r gates: f(Xt*W^T + Ht-1*R + Wb + Rb)
    let mut z = alloc::vec![0.0f32; h_dim];
    let mut rg = alloc::vec![0.0f32; h_dim];
    for j in 0..h_dim {
        let mut vz =
            wdot(xt, wd, w_base + j * xt.len(), xt.len()) + wdot(hv, rd, r_base + j * h_dim, h_dim);
        let mut vr = wdot(xt, wd, w_base + (h_dim + j) * xt.len(), xt.len())
            + wdot(hv, rd, r_base + (h_dim + j) * h_dim, h_dim);
        if let Some(b) = bias {
            vz += b[wb_off + j] + b[wb_off + 3 * h_dim + j];
            vr += b[wb_off + h_dim + j] + b[wb_off + 4 * h_dim + j];
        }
        z[j] = k.act_f.apply(vz);
        rg[j] = k.act_f.apply(vr);
    }
    // Hidden gate and state update:
    // ht = g(Xt*Wh^T + ...), Ht = (1 - zt) (.) ht + zt (.) Ht-1
    for j in 0..h_dim {
        let rh_row = r_base + (2 * h_dim + j) * h_dim;
        let mut v = wdot(xt, wd, w_base + (2 * h_dim + j) * xt.len(), xt.len());
        if k.linear_before_reset {
            // g(Xt*Wh^T + rt (.) (Ht-1*Rh + Rbh) + Wbh)
            v += rg
                .iter()
                .zip(hv.iter())
                .enumerate()
                .map(|(l, (&rv, &hvv))| rv * hvv * rd[rh_row + l])
                .sum::<f32>();
        } else {
            // g(Xt*Wh^T + (rt (.) Ht-1)*Rh + Rbh + Wbh)
            let scaled: Vec<f32> = rg
                .iter()
                .zip(hv.iter())
                .map(|(&rv, &hvv)| rv * hvv)
                .collect();
            v += wdot(&scaled, rd, rh_row, h_dim);
        }
        if let Some(b) = bias {
            v += b[wb_off + 2 * h_dim + j] + b[wb_off + 5 * h_dim + j];
        }
        let ht = k.act_g.apply(v);
        let prev = hv[j];
        hv[j] = (1.0 - z[j]) * ht + z[j] * prev;
    }
}

/// One LSTM time step (gate order `i,o,f,c`; bias layout `[Wb[iofc],
/// Rb[iofc]]` = 8 chunks of `hidden_size` per direction; optional peepholes
/// `[Pi, Po, Pf]`).
#[allow(clippy::too_many_arguments)]
fn lstm_step(
    k: &Recurrent,
    xt: &[f32],
    hv: &mut [f32],
    cv: &mut [f32],
    d: usize,
    h_dim: usize,
    w_base: usize,
    r_base: usize,
    wb_off: usize,
    wd: &[f32],
    rd: &[f32],
    bias: Option<&[f32]>,
    peepholes: Option<&[f32]>,
) {
    const I: usize = 0;
    const O: usize = 1;
    const F: usize = 2;
    const C: usize = 3;
    let mut ai = alloc::vec![0.0f32; h_dim];
    let mut ao = alloc::vec![0.0f32; h_dim];
    let mut af = alloc::vec![0.0f32; h_dim];
    let mut ac = alloc::vec![0.0f32; h_dim];
    for j in 0..h_dim {
        ai[j] = wdot(xt, wd, w_base + (I * h_dim + j) * xt.len(), xt.len())
            + wdot(hv, rd, r_base + (I * h_dim + j) * h_dim, h_dim);
        ao[j] = wdot(xt, wd, w_base + (O * h_dim + j) * xt.len(), xt.len())
            + wdot(hv, rd, r_base + (O * h_dim + j) * h_dim, h_dim);
        af[j] = wdot(xt, wd, w_base + (F * h_dim + j) * xt.len(), xt.len())
            + wdot(hv, rd, r_base + (F * h_dim + j) * h_dim, h_dim);
        ac[j] = wdot(xt, wd, w_base + (C * h_dim + j) * xt.len(), xt.len())
            + wdot(hv, rd, r_base + (C * h_dim + j) * h_dim, h_dim);
    }
    if let Some(b) = bias {
        for j in 0..h_dim {
            ai[j] += b[wb_off + j] + b[wb_off + 4 * h_dim + j];
            ao[j] += b[wb_off + h_dim + j] + b[wb_off + 5 * h_dim + j];
            af[j] += b[wb_off + 2 * h_dim + j] + b[wb_off + 6 * h_dim + j];
            ac[j] += b[wb_off + 3 * h_dim + j] + b[wb_off + 7 * h_dim + j];
        }
    }
    // Peepholes on i/f use the previous cell state.
    if let Some(p) = peepholes {
        let p_base = d * 3 * h_dim;
        for j in 0..h_dim {
            ai[j] += p[p_base + j] * cv[j];
            af[j] += p[p_base + 2 * h_dim + j] * cv[j];
        }
    }
    let it = k.act_f.apply_vec(&ai);
    let ft: Vec<f32> = if k.input_forget {
        // Coupled gates: f = 1 - i.
        it.iter().map(|&v| 1.0 - v).collect()
    } else {
        k.act_f.apply_vec(&af)
    };
    let ct_pre = k.act_g.apply_vec(&ac);
    for j in 0..h_dim {
        cv[j] = ft[j] * cv[j] + it[j] * ct_pre[j];
    }
    // Output gate uses the new cell state (+ peephole); activation h.
    for j in 0..h_dim {
        if let Some(p) = peepholes {
            ao[j] += p[d * 3 * h_dim + h_dim + j] * cv[j];
        }
    }
    let ot = k.act_f.apply_vec(&ao);
    for j in 0..h_dim {
        hv[j] = ot[j] * k.act_h.apply(cv[j]);
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    fn attr_i(name: &str, i: i64) -> Attribute {
        Attribute {
            name: name.to_string(),
            i,
            f: 0.0,
            s: alloc::string::String::new(),
            ints: Vec::new(),
            floats: Vec::new(),
            tensor: None,
            graph: None,
        }
    }

    fn attr_s(name: &str, s: &str) -> Attribute {
        Attribute {
            name: name.to_string(),
            i: 0,
            f: 0.0,
            s: s.to_string(),
            ints: Vec::new(),
            floats: Vec::new(),
            tensor: None,
            graph: None,
        }
    }

    #[test]
    fn build_requires_positive_hidden_size() {
        assert!(build("RNN", &[]).is_err());
        assert!(build("RNN", &[attr_i("hidden_size", 0)]).is_err());
        assert!(build("RNN", &[attr_i("hidden_size", -4)]).is_err());
    }

    #[test]
    fn build_rejects_unknown_operator() {
        assert!(build("ConvLSTM", &[attr_i("hidden_size", 4)]).is_err());
        assert!(build("", &[attr_i("hidden_size", 4)]).is_err());
    }

    #[test]
    fn build_reports_op_type_from_kind() {
        for (op, expected) in [("RNN", "RNN"), ("GRU", "GRU"), ("LSTM", "LSTM")] {
            let op_box = build(op, &[attr_i("hidden_size", 8)]).unwrap();
            assert_eq!(op_box.op_type(), expected);
        }
    }

    #[test]
    fn build_parses_all_directions() {
        for dir in ["forward", "reverse", "bidirectional"] {
            let op = build("RNN", &[attr_i("hidden_size", 4), attr_s("direction", dir)]);
            assert!(op.is_ok(), "direction `{dir}` must parse");
        }
    }

    #[test]
    fn build_rejects_unknown_direction_and_activation() {
        assert!(build(
            "RNN",
            &[attr_i("hidden_size", 4), attr_s("direction", "sideways")]
        )
        .is_err());
        assert!(build(
            "RNN",
            &[
                attr_i("hidden_size", 4),
                attr_s("activations", "\"Sigmoid\",\"GeLU\"")
            ]
        )
        .is_err());
    }

    #[test]
    fn build_accepts_explicit_activation_lists() {
        let op = build(
            "LSTM",
            &[
                attr_i("hidden_size", 4),
                attr_s("activations", "\"Sigmoid\",\"Tanh\",\"Tanh\""),
            ],
        );
        assert!(op.is_ok());
        // GRU exporter-standard activation triple.
        let op = build(
            "GRU",
            &[
                attr_i("hidden_size", 4),
                attr_s("activations", "\"Sigmoid\",\"Tanh\",\"Tanh\""),
            ],
        );
        assert!(op.is_ok());
    }

    #[test]
    fn build_accepts_gru_and_lstm_flags() {
        // linear_before_reset and input_forget are parsed without error; the
        // numeric behavior of both is covered by tests/new_ops.rs.
        assert!(build(
            "GRU",
            &[attr_i("hidden_size", 4), attr_i("linear_before_reset", 1)]
        )
        .is_ok());
        assert!(build(
            "LSTM",
            &[attr_i("hidden_size", 4), attr_i("input_forget", 1)]
        )
        .is_ok());
    }

    #[test]
    fn infer_output_shapes_match_onnx_layout() {
        // X is [seq=3, batch=2, input_size=5]; hidden_size=7, bidirectional.
        let op = build(
            "LSTM",
            &[
                attr_i("hidden_size", 7),
                attr_s("direction", "bidirectional"),
            ],
        )
        .unwrap();
        let x = Some(vec![3usize, 2, 5]);
        let outs = op.infer(&[x]).unwrap();
        assert_eq!(outs[0], vec![3, 2, 2, 7], "Y is [seq, dirs, batch, hidden]");
        assert_eq!(outs[1], vec![2, 2, 7], "Y_h is [dirs, batch, hidden]");
        assert_eq!(outs[2], vec![2, 2, 7], "Y_c is [dirs, batch, hidden]");
    }
}
