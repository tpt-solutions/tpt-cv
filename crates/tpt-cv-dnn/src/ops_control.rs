// SPDX-License-Identifier: MIT OR Apache-2.0

//! Control-flow operators: `If`, `Loop`, and `Scan`.
//!
//! These operators carry nested sub-graphs in their `then_branch` /
//! `else_branch` / `body` attributes. The sub-graphs are compiled to
//! [`Graph`]s at model-build time and executed on CPU at run time; their
//! output shapes depend on that execution, so they allocate their own
//! outputs via [`Operator::run_dynamic`] instead of relying on static
//! shape inference.

use crate::error::{DnnError, Result};
use crate::graph::Graph;
use crate::onnx::Attribute;
use crate::ops::Operator;
use crate::tensor::{validate_shape, Tensor};

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

fn subgraph<'a>(attrs: &'a [Attribute], name: &str) -> Result<&'a crate::onnx::GraphProto> {
    attrs
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.graph.as_ref())
        .ok_or(DnnError::Unsupported("control-flow sub-graph attribute"))
}

/// Scalar `f32` view of a single-element tensor.
fn scalar(t: &Tensor) -> f32 {
    t.data().first().copied().unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// If
// ---------------------------------------------------------------------------

/// `If` — executes one of two sub-graphs based on a boolean scalar input.
pub struct IfOp {
    then_graph: Graph,
    else_graph: Graph,
}

impl Operator for IfOp {
    fn op_type(&self) -> &'static str {
        "If"
    }
    fn allocates_outputs(&self) -> bool {
        true
    }
    fn run_dynamic(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        let cond = inputs
            .first()
            .ok_or(DnnError::ValueError("If needs a condition input"))?;
        let branch = if scalar(cond) != 0.0 {
            &self.then_graph
        } else {
            &self.else_graph
        };
        // An `If` body takes no runtime inputs.
        if !branch.inputs.is_empty() {
            return Err(DnnError::Graph("If body must not take inputs"));
        }
        branch.execute_cpu(&[])
    }
}

/// Build an `If` operator from parsed attributes.
pub fn build_if(attrs: &[Attribute]) -> Result<Box<dyn Operator>> {
    Ok(Box::new(IfOp {
        then_graph: Graph::from_proto(subgraph(attrs, "then_branch")?)?,
        else_graph: Graph::from_proto(subgraph(attrs, "else_branch")?)?,
    }))
}

// ---------------------------------------------------------------------------
// Loop
// ---------------------------------------------------------------------------

/// Hard cap on trip counts so malformed models cannot drive unbounded loops.
const MAX_LOOP_ITERS: usize = 1 << 20;

/// `Loop` — a general while-style loop.
///
/// Inputs: `max_trip_count` (scalar), `condition` (scalar), then the carried
/// loop variables. The body graph receives `(iteration_num, condition,
/// v0..vk)` and must return `(condition', carried'...)`; the operator outputs
/// the final values of the carried variables.
pub struct LoopOp {
    body: Graph,
}

impl Operator for LoopOp {
    fn op_type(&self) -> &'static str {
        "Loop"
    }
    fn allocates_outputs(&self) -> bool {
        true
    }
    fn run_dynamic(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        if inputs.is_empty() {
            return Err(DnnError::ValueError("Loop needs max_trip_count"));
        }
        let max_count = scalar(inputs[0]) as i64;
        let mut cond = inputs.get(1).map(|t| scalar(t) != 0.0).unwrap_or(true);
        let mut carried: Vec<Tensor> = inputs[2.min(inputs.len())..]
            .iter()
            .map(|t| (*t).clone())
            .collect();

        if self.body.inputs.len() < 2 + carried.len() {
            return Err(DnnError::Graph(
                "Loop body must accept iteration_num, condition and carried vars",
            ));
        }
        // Body outputs: [cond', carried'...] — only declared outputs flow
        // back to the outer graph.
        let out_carried = self.body.outputs.len().saturating_sub(1);
        if out_carried > carried.len() {
            return Err(DnnError::Graph("Loop body outputs exceed carried vars"));
        }

        for iter in 0..MAX_LOOP_ITERS {
            if !cond || (max_count >= 0 && (iter as i64) >= max_count) {
                break;
            }
            let it_tensor =
                Tensor::from_data(crate::tensor::DataType::Int64, &[], vec![iter as f32])?;
            let cond_tensor = Tensor::from_data(
                crate::tensor::DataType::Bool,
                &[],
                vec![if cond { 1.0 } else { 0.0 }],
            )?;
            let mut named: Vec<(alloc::string::String, Tensor)> =
                Vec::with_capacity(2 + carried.len());
            named.push((self.body.inputs[0].clone(), it_tensor));
            named.push((self.body.inputs[1].clone(), cond_tensor));
            for (name, value) in self.body.inputs[2..].iter().zip(carried.iter()) {
                named.push((name.clone(), value.clone()));
            }
            let outs = self.body.execute_cpu(&named)?;
            if outs.is_empty() {
                return Err(DnnError::Graph("Loop body must return a condition"));
            }
            cond = scalar(&outs[0]) != 0.0;
            for (i, out) in outs[1..].iter().enumerate() {
                carried[i] = out.clone();
            }
        }
        carried.truncate(out_carried.min(carried.len()));
        Ok(carried)
    }
}

/// Build a `Loop` operator from parsed attributes.
pub fn build_loop(attrs: &[Attribute]) -> Result<Box<dyn Operator>> {
    Ok(Box::new(LoopOp {
        body: Graph::from_proto(subgraph(attrs, "body")?)?,
    }))
}

// ---------------------------------------------------------------------------
// Scan
// ---------------------------------------------------------------------------

/// `Scan` — carries state over a sequence.
///
/// Inputs: initial state vars `s0..sk`, followed by `num_scan_inputs`
/// sequence tensors each with a leading sequence axis. The body receives
/// `(iteration_num, x_m, ..., x_1, s0..sk)` (scanned inputs in reverse order
/// per the ONNX spec) and returns `(scan_out..., s0'..sk')`. Outputs: the
/// scan-output sequences `[seq, ...]` followed by the final states.
pub struct ScanOp {
    body: Graph,
    num_scan_inputs: usize,
}

impl Operator for ScanOp {
    fn op_type(&self) -> &'static str {
        "Scan"
    }
    fn allocates_outputs(&self) -> bool {
        true
    }
    fn run_dynamic(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        if self.num_scan_inputs == 0 || inputs.len() < self.num_scan_inputs {
            return Err(DnnError::ValueError("Scan requires num_scan_inputs >= 1"));
        }
        let split = inputs.len() - self.num_scan_inputs;
        let states: Vec<&Tensor> = inputs[..split].to_vec();
        let seqs: Vec<&Tensor> = inputs[split..].to_vec();
        let seq_len = seqs[0].shape()[0];
        for s in &seqs {
            if s.rank() < 2 || s.shape()[0] != seq_len {
                return Err(DnnError::ShapeMismatch(
                    "Scan sequence inputs need matching leading seq axis",
                ));
            }
        }
        if self.body.inputs.len() < 1 + self.num_scan_inputs + states.len() {
            return Err(DnnError::Graph("Scan body signature mismatch"));
        }
        let num_scan_out = self.body.outputs.len().saturating_sub(states.len());
        if num_scan_out == 0 {
            return Err(DnnError::Graph("Scan body must return scan outputs"));
        }
        let mut cur_states: Vec<Tensor> = states.iter().map(|t| (*t).clone()).collect();
        let mut scan_outs: Vec<Vec<Tensor>> = vec![Vec::new(); num_scan_out];

        for step in 0..seq_len {
            let it_tensor =
                Tensor::from_data(crate::tensor::DataType::Int64, &[], vec![step as f32])?;
            let mut named: Vec<(alloc::string::String, Tensor)> =
                Vec::with_capacity(2 + self.num_scan_inputs + states.len());
            named.push((self.body.inputs[0].clone(), it_tensor));
            // Scanned inputs arrive in reverse order per the ONNX spec.
            for (m, seq) in seqs.iter().rev().enumerate() {
                named.push((
                    self.body.inputs[1 + m].clone(),
                    slice_first_axis(seq, step)?,
                ));
            }
            for (idx, st) in cur_states.iter().enumerate() {
                let slot = 1 + self.num_scan_inputs + idx;
                if slot < self.body.inputs.len() {
                    named.push((self.body.inputs[slot].clone(), st.clone()));
                }
            }
            let outs = self.body.execute_cpu(&named)?;
            if outs.len() != num_scan_out + states.len() {
                return Err(DnnError::Graph("Scan body output count mismatch"));
            }
            for m in 0..num_scan_out {
                scan_outs[m].push(outs[m].clone());
            }
            cur_states = outs[num_scan_out..].to_vec();
        }

        let mut result = Vec::with_capacity(num_scan_out + states.len());
        for elems in &scan_outs {
            result.push(concat_first_axis(elems)?);
        }
        result.extend(cur_states);
        validate_shape(
            &result
                .first()
                .map(|t| t.shape().to_vec())
                .unwrap_or_default(),
        )?;
        Ok(result)
    }
}

/// Build a `Scan` operator from parsed attributes.
pub fn build_scan(attrs: &[Attribute]) -> Result<Box<dyn Operator>> {
    let n = attrs
        .iter()
        .find(|a| a.name == "num_scan_inputs")
        .map(|a| a.i)
        .unwrap_or(0);
    if n <= 0 {
        return Err(DnnError::ValueError(
            "Scan requires a positive num_scan_inputs",
        ));
    }
    Ok(Box::new(ScanOp {
        body: Graph::from_proto(subgraph(attrs, "body")?)?,
        num_scan_inputs: n as usize,
    }))
}

/// Extract one slab along the first axis of `t`.
fn slice_first_axis(t: &Tensor, index: usize) -> Result<Tensor> {
    let shape = t.shape();
    let inner: usize = shape[1..].iter().product();
    let start = index * inner;
    let data = t.data()[start..start + inner].to_vec();
    Tensor::from_data(t.dtype(), &shape[1..], data)
}

/// Stack per-step tensors into a sequence: result shape is
/// `[num_steps, step_shape...]`.
fn concat_first_axis(ts: &[Tensor]) -> Result<Tensor> {
    let first = ts.first().ok_or(DnnError::ValueError("concat empty"))?;
    let shape = first.shape();
    let inner: usize = shape.iter().product();
    let mut data = Vec::with_capacity(inner * ts.len());
    for t in ts {
        if t.shape() != shape {
            return Err(DnnError::ShapeMismatch("concat shape mismatch"));
        }
        data.extend_from_slice(t.data());
    }
    let mut out_shape = alloc::vec![ts.len()];
    out_shape.extend_from_slice(shape);
    Tensor::from_data(first.dtype(), &out_shape, data)
}
