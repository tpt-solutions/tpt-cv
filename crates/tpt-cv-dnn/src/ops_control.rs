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

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::onnx::{Dim, GraphProto, NodeProto, TensorProto, ValueInfo};
    use crate::tensor::DataType;

    pub(crate) fn attr_i(name: &str, i: i64) -> Attribute {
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

    pub(crate) fn attr_g(name: &str, g: GraphProto) -> Attribute {
        Attribute {
            name: name.to_string(),
            i: 0,
            f: 0.0,
            s: alloc::string::String::new(),
            ints: Vec::new(),
            floats: Vec::new(),
            tensor: None,
            graph: Some(g),
        }
    }

    pub(crate) fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> NodeProto {
        NodeProto {
            input: inputs.iter().map(|s| s.to_string()).collect(),
            output: outputs.iter().map(|s| s.to_string()).collect(),
            name: alloc::string::String::new(),
            op_type: op.to_string(),
            attribute: Vec::new(),
            domain: alloc::string::String::new(),
        }
    }

    pub(crate) fn value(name: &str, dims: &[usize]) -> ValueInfo {
        ValueInfo {
            name: name.to_string(),
            dims: dims.iter().map(|d| Dim::Fixed(*d)).collect(),
        }
    }

    pub(crate) fn init_f32(name: &str, dims: &[usize], v: f32) -> TensorProto {
        TensorProto {
            name: name.to_string(),
            dims: dims.to_vec(),
            data_type: DataType::Float,
            raw: vec![v],
        }
    }

    pub(crate) fn f32_scalar(v: f32) -> Tensor {
        Tensor::from_data(DataType::Float, &[], vec![v]).unwrap()
    }

    fn scalar_graph(out_value: f32) -> GraphProto {
        // y = Identity(k) with k an initializer constant.
        GraphProto {
            name: "sub".to_string(),
            nodes: vec![node("Relu", &["k"], &["y"])],
            inputs: Vec::new(),
            outputs: vec![value("y", &[])],
            initializers: vec![init_f32("k", &[], out_value)],
        }
    }

    // ------------------------------------------------------------------
    // If
    // ------------------------------------------------------------------

    #[test]
    fn if_takes_then_branch_on_true_condition() {
        let op = build_if(&[
            attr_g("then_branch", scalar_graph(10.0)),
            attr_g("else_branch", scalar_graph(20.0)),
        ])
        .unwrap();
        let cond = f32_scalar(1.0);
        let outs = op.run_dynamic(&[&cond]).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].data()[0], 10.0);
    }

    #[test]
    fn if_takes_else_branch_on_false_condition() {
        let op = build_if(&[
            attr_g("then_branch", scalar_graph(10.0)),
            attr_g("else_branch", scalar_graph(20.0)),
        ])
        .unwrap();
        let cond = f32_scalar(0.0);
        let outs = op.run_dynamic(&[&cond]).unwrap();
        assert_eq!(outs[0].data()[0], 20.0);
    }

    #[test]
    fn if_without_subgraph_attributes_is_an_error() {
        assert!(build_if(&[]).is_err());
        // Only one branch present must also fail.
        assert!(build_if(&[attr_g("then_branch", scalar_graph(1.0))]).is_err());
    }

    #[test]
    fn if_missing_condition_input_is_an_error() {
        let op = build_if(&[
            attr_g("then_branch", scalar_graph(1.0)),
            attr_g("else_branch", scalar_graph(2.0)),
        ])
        .unwrap();
        assert!(op.run_dynamic(&[]).is_err());
    }

    #[test]
    fn if_body_with_runtime_inputs_is_rejected() {
        let mut body = scalar_graph(7.0);
        body.inputs = vec![value("x", &[])];
        let op = build_if(&[
            attr_g("then_branch", body),
            attr_g("else_branch", scalar_graph(2.0)),
        ])
        .unwrap();
        let cond = f32_scalar(1.0);
        assert!(op.run_dynamic(&[&cond]).is_err());
    }

    // ------------------------------------------------------------------
    // Loop
    // ------------------------------------------------------------------

    /// Body: `v' = v + 1`, condition stays true forever.
    fn counting_body() -> GraphProto {
        GraphProto {
            name: "loop-body".to_string(),
            nodes: vec![
                node("Add", &["v", "one"], &["v_new"]),
                node("Relu", &["cond_in"], &["cond_out"]),
            ],
            inputs: vec![
                value("iteration_num", &[]),
                value("cond_in", &[]),
                value("v", &[]),
            ],
            outputs: vec![value("cond_out", &[]), value("v_new", &[])],
            initializers: vec![init_f32("one", &[], 1.0)],
        }
    }

    #[test]
    fn loop_counts_to_max_trip_count() {
        let op = build_loop(&[attr_g("body", counting_body())]).unwrap();
        // max_trip_count = 5, condition = true, carried v = 0.
        let inputs = [f32_scalar(5.0), f32_scalar(1.0), f32_scalar(0.0)];
        let refs: Vec<&Tensor> = inputs.iter().collect();
        let outs = op.run_dynamic(&refs).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].data()[0], 5.0);
    }

    #[test]
    fn loop_condition_false_runs_zero_iterations() {
        let op = build_loop(&[attr_g("body", counting_body())]).unwrap();
        let inputs = [f32_scalar(100.0), f32_scalar(0.0), f32_scalar(9.0)];
        let refs: Vec<&Tensor> = inputs.iter().collect();
        let outs = op.run_dynamic(&refs).unwrap();
        assert_eq!(outs[0].data()[0], 9.0);
    }

    #[test]
    fn loop_negative_trip_count_hits_safety_cap() {
        // A negative max trip count means "unbounded" per the ONNX spec; the
        // operator must terminate via MAX_LOOP_ITERS instead of hanging.
        let op = build_loop(&[attr_g("body", counting_body())]).unwrap();
        let inputs = [f32_scalar(-1.0), f32_scalar(1.0), f32_scalar(0.0)];
        let refs: Vec<&Tensor> = inputs.iter().collect();
        let outs = op.run_dynamic(&refs).unwrap();
        assert_eq!(
            outs[0].data()[0],
            MAX_LOOP_ITERS as f32,
            "unbounded loop must stop at the safety cap"
        );
    }

    #[test]
    fn loop_without_max_trip_count_is_an_error() {
        let op = build_loop(&[attr_g("body", counting_body())]).unwrap();
        assert!(op.run_dynamic(&[]).is_err());
    }

    #[test]
    fn loop_without_body_attribute_is_an_error() {
        assert!(build_loop(&[]).is_err());
    }

    #[test]
    fn loop_body_without_inputs_is_rejected() {
        let mut body = counting_body();
        body.inputs.clear();
        let op = build_loop(&[attr_g("body", body)]).unwrap();
        let inputs = [f32_scalar(3.0), f32_scalar(1.0), f32_scalar(0.0)];
        let refs: Vec<&Tensor> = inputs.iter().collect();
        assert!(op.run_dynamic(&refs).is_err());
    }

    // ------------------------------------------------------------------
    // Scan
    // ------------------------------------------------------------------

    /// Body: scan-out doubles the scanned input; state passes through.
    fn double_body() -> GraphProto {
        GraphProto {
            name: "scan-body".to_string(),
            nodes: vec![
                node("Mul", &["x", "two"], &["y"]),
                node("Relu", &["s"], &["s_out"]),
            ],
            inputs: vec![
                value("iteration_num", &[]),
                value("x", &[]),
                value("s", &[]),
            ],
            outputs: vec![value("y", &[1]), value("s_out", &[])],
            initializers: vec![init_f32("two", &[1], 2.0)],
        }
    }

    #[test]
    fn scan_doubles_each_sequence_element() {
        let op =
            build_scan(&[attr_i("num_scan_inputs", 1), attr_g("body", double_body())]).unwrap();
        // Sequence [1, 2, 3] along axis 0 plus an initial scalar state.
        let seq = Tensor::from_data(DataType::Float, &[3, 1], vec![1.0, 2.0, 3.0]).unwrap();
        let state = f32_scalar(7.0);
        let outs = op.run_dynamic(&[&state, &seq]).unwrap();
        // One scan-output sequence + one final state.
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0].shape(), &[3, 1]);
        assert_eq!(outs[0].data(), &[2.0, 4.0, 6.0]);
        assert_eq!(outs[1].data()[0], 7.0);
    }

    #[test]
    fn scan_requires_positive_num_scan_inputs() {
        assert!(build_scan(&[attr_i("num_scan_inputs", 0)]).is_err());
        assert!(build_scan(&[]).is_err());
    }

    #[test]
    fn scan_without_body_attribute_is_an_error() {
        assert!(build_scan(&[attr_i("num_scan_inputs", 1)]).is_err());
    }

    #[test]
    fn scan_with_mismatched_sequence_lengths_is_an_error() {
        let op =
            build_scan(&[attr_i("num_scan_inputs", 2), attr_g("body", double_body())]).unwrap();
        let a = Tensor::from_data(DataType::Float, &[3, 1], vec![1.0, 2.0, 3.0]).unwrap();
        let b = Tensor::from_data(DataType::Float, &[2, 1], vec![1.0, 2.0]).unwrap();
        assert!(op.run_dynamic(&[&a, &b]).is_err());
    }

    #[test]
    fn scan_needs_enough_runtime_inputs() {
        let op =
            build_scan(&[attr_i("num_scan_inputs", 1), attr_g("body", double_body())]).unwrap();
        assert!(op.run_dynamic(&[]).is_err());
    }
}
