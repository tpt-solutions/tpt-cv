// SPDX-License-Identifier: MIT OR Apache-2.0

//! The graph IR: nodes (operators + I/O names), initializers, and a
//! topologically-ordered CPU executor used by the default backend.

use crate::error::{DnnError, Result};
use crate::onnx::{self, ModelProto};
use crate::ops::{self, Operator};
use crate::tensor::{validate_shape, Tensor};
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// A single graph node: a kernel plus its input/output value names.
pub struct GraphNode {
    /// The operator kernel to execute.
    pub op: Box<dyn Operator>,
    /// Names of the input values (tensors) consumed by this node.
    pub inputs: Vec<String>,
    /// Names of the output values (tensors) produced by this node.
    pub outputs: Vec<String>,
}

impl GraphNode {
    /// The operator type name (e.g. `"Conv"`, `"Relu"`).
    pub fn op_type(&self) -> &'static str {
        self.op.op_type()
    }
}

/// A compiled inference graph.
pub struct Graph {
    /// Topologically-ordered compute nodes.
    pub nodes: Vec<GraphNode>,
    /// Names of the graph's input values.
    pub inputs: Vec<String>,
    /// Names of the graph's output values.
    pub outputs: Vec<String>,
    /// Constant tensors (weights/biases) keyed by value name.
    pub initializers: BTreeMap<String, Tensor>,
}

impl Graph {
    /// Build a graph from a parsed ONNX model.
    pub fn from_model(model: &ModelProto) -> Result<Graph> {
        Self::from_proto(&model.graph)
    }

    /// Build a graph from a parsed `GraphProto` (top-level or nested inside
    /// control-flow operator attributes).
    pub fn from_proto(g: &crate::onnx::GraphProto) -> Result<Graph> {
        let mut initializers = BTreeMap::new();
        for proto in &g.initializers {
            let tensor = onnx::tensor_from_proto(proto)?;
            validate_shape(tensor.shape())?;
            initializers.insert(proto.name.clone(), tensor);
        }
        let mut nodes = Vec::with_capacity(g.nodes.len());
        for node in &g.nodes {
            let op = ops::build(&node.op_type, &node.attribute)?;
            nodes.push(GraphNode {
                op,
                inputs: node.input.clone(),
                outputs: node.output.clone(),
            });
        }
        let inputs = g
            .inputs
            .iter()
            .map(|v| v.name.clone())
            .filter(|n| !initializers.contains_key(n))
            .collect();
        let outputs = g.outputs.iter().map(|v| v.name.clone()).collect();
        Ok(Graph {
            nodes,
            inputs,
            outputs,
            initializers,
        })
    }

    /// Topologically order node indices (Kahn). Produced-value names are
    /// tracked so dependencies resolve regardless of input order.
    fn topo_order(&self) -> Result<Vec<usize>> {
        let mut produced = BTreeMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            for o in &n.outputs {
                produced.insert(o.clone(), i);
            }
        }
        let mut indeg = alloc::vec![0usize; self.nodes.len()];
        let mut deps: Vec<Vec<usize>> = alloc::vec![Vec::new(); self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate() {
            for inp in &n.inputs {
                if let Some(&src) = produced.get(inp) {
                    if src != i {
                        deps[i].push(src);
                        indeg[i] += 1;
                    }
                }
            }
        }
        // Stable queue of ready nodes.
        let mut ready: Vec<usize> = (0..self.nodes.len()).filter(|&i| indeg[i] == 0).collect();
        let mut order = Vec::new();
        while let Some(i) = ready.pop() {
            order.push(i);
            // Releasing deps isn't needed: we only need a valid order, so we
            // re-scan for newly-ready nodes each iteration.
            for j in 0..self.nodes.len() {
                if indeg[j] > 0 && !order.contains(&j) {
                    let mut ok = true;
                    for &d in &deps[j] {
                        if !order.contains(&d) {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        indeg[j] = 0;
                        ready.push(j);
                    }
                }
            }
        }
        if order.len() != self.nodes.len() {
            return Err(DnnError::Graph("cycle or unresolved dependency"));
        }
        Ok(order)
    }

    /// Compute the output shapes of `node` given its concrete input tensors.
    ///
    /// Callers must have checked the operator's arity
    /// ([`ops::min_inputs`]) first; the dynamic-shape branches below rely on
    /// their mandatory inputs being present.
    fn node_shapes(node: &GraphNode, inputs: &[&Tensor]) -> Result<Vec<Vec<usize>>> {
        let shapes: Vec<Option<Vec<usize>>> =
            inputs.iter().map(|t| Some(t.shape().to_vec())).collect();
        match node.op.op_type() {
            "Reshape" => {
                // The shape operand is a runtime tensor of int values; `-1`
                // means "infer this dimension from the element count".
                let raw: Vec<isize> = inputs[1].data().iter().map(|v| *v as isize).collect();
                let neg = raw.iter().filter(|&&d| d < 0).count();
                if neg > 1 {
                    return Err(DnnError::ShapeMismatch("Reshape: multiple -1 dims"));
                }
                let total = inputs[0].numel();
                let known: usize = raw
                    .iter()
                    .filter_map(|&d| if d >= 0 { Some(d as usize) } else { None })
                    .product();
                if neg == 1 && known == 0 {
                    return Err(DnnError::ShapeMismatch("Reshape: divide by zero"));
                }
                let mut out: Vec<usize> = raw
                    .iter()
                    .map(|&d| if d < 0 { 0 } else { d as usize })
                    .collect();
                if neg == 1 {
                    let slot = raw
                        .iter()
                        .position(|&d| d < 0)
                        .ok_or(DnnError::ShapeMismatch("Reshape: missing -1 dim"))?;
                    out[slot] = total / known;
                }
                validate_shape(&out)?;
                Ok(vec![out])
            }
            "Slice" => {
                // Shared with the kernel so the preallocated output shape and
                // the indices the kernel walks can never disagree.
                let ranges = ops::resolve_slice(inputs)?;
                let out = ops::slice_out_shape(&ranges);
                validate_shape(&out)?;
                Ok(vec![out])
            }
            "Resize" => {
                if inputs.len() > 3 && inputs[3].numel() > 0 {
                    let out: Vec<usize> = inputs[3]
                        .data()
                        .iter()
                        .map(|v| *v as isize)
                        .filter(|&v| v >= 0)
                        .map(|v| v as usize)
                        .collect();
                    validate_shape(&out)?;
                    Ok(vec![out])
                } else if inputs.len() > 2 && inputs[2].numel() > 0 {
                    let s = inputs[0].shape();
                    let out: Vec<usize> = s
                        .iter()
                        .zip(inputs[2].data().iter())
                        .map(|(a, sc)| {
                            if !sc.is_finite() {
                                return 0usize;
                            }
                            libm::round(*a as f64 * *sc as f64) as usize
                        })
                        .collect();
                    validate_shape(&out)?;
                    Ok(vec![out])
                } else {
                    Err(DnnError::Infer("Resize missing scales/sizes"))
                }
            }
            "Tile" => {
                let repeats: Vec<usize> = inputs[1]
                    .data()
                    .iter()
                    .map(|&v| v.max(0.0) as usize)
                    .collect();
                let mut out: Vec<usize> = inputs[0].shape().to_vec();
                out.resize(repeats.len().max(out.len()), 1);
                for (o, &r) in out.iter_mut().zip(repeats.iter()) {
                    *o = o.saturating_mul(r);
                }
                validate_shape(&out)?;
                Ok(vec![out])
            }
            "Expand" => {
                let target: Vec<usize> = inputs[1]
                    .data()
                    .iter()
                    .map(|&v| v.max(0.0) as usize)
                    .collect();
                // ONNX `Expand` follows multidirectional broadcasting: the
                // output rank is `max(input rank, target rank)`, so a target
                // shorter than the input keeps the input's leading dims.
                let out = ops::broadcast_shapes(inputs[0].shape(), &target)?;
                validate_shape(&out)?;
                Ok(vec![out])
            }
            "ConstantOfShape" => {
                let out: Vec<usize> = inputs[0]
                    .data()
                    .iter()
                    .map(|&v| v.max(0.0) as usize)
                    .collect();
                validate_shape(&out)?;
                Ok(vec![out])
            }
            "Range" => {
                if inputs.len() < 3 {
                    return Err(DnnError::Graph("Range needs start/limit/delta"));
                }
                let start = ops::scalar_operand(inputs[0], "Range: empty start")?;
                let limit = ops::scalar_operand(inputs[1], "Range: empty limit")?;
                let delta = ops::scalar_operand(inputs[2], "Range: empty delta")?;
                if delta == 0.0 {
                    return Err(DnnError::ValueError("Range: delta must be non-zero"));
                }
                let count = (libm::ceilf((limit - start) / delta).max(0.0)) as usize;
                validate_shape(&[count])?;
                Ok(vec![vec![count]])
            }
            _ => {
                let out = node.op.infer(&shapes)?;
                for s in &out {
                    validate_shape(s)?;
                }
                Ok(out)
            }
        }
    }

    /// Execute the graph with a caller-supplied per-node executor. The closure
    /// receives the node index, its input tensors, and preallocated output
    /// tensors (sized by shape inference, including dynamic Reshape/Slice/
    /// Resize). This lets the CPU and GPU backends share topo-ordering and
    /// allocation while differing only in how each node is computed.
    pub fn execute_with(
        &self,
        named_inputs: &[(String, Tensor)],
        mut run_node: impl FnMut(usize, &[&Tensor], &mut [Tensor]) -> Result<()>,
    ) -> Result<Vec<Tensor>> {
        let order = self.topo_order()?;
        let mut store: BTreeMap<String, Tensor> = BTreeMap::new();
        for (k, v) in &self.initializers {
            store.insert(k.clone(), v.clone());
        }
        for (k, v) in named_inputs {
            store.insert(k.clone(), v.clone());
        }

        for &i in &order {
            let node = &self.nodes[i];
            let mut ins: Vec<&Tensor> = Vec::new();
            for name in &node.inputs {
                if name.is_empty() {
                    continue;
                }
                match store.get(name) {
                    Some(t) => ins.push(t),
                    None => return Err(DnnError::Graph("missing input value")),
                }
            }
            // Kernels index their mandatory inputs positionally, so reject a
            // malformed model that supplies too few of them before any kernel
            // (or shape inference) can index out of bounds.
            if ins.len() < ops::min_inputs(node.op.op_type()) {
                return Err(DnnError::Graph("operator is missing required inputs"));
            }
            // Control-flow operators allocate their own outputs (their shapes
            // depend on sub-graph execution), so shape inference is skipped.
            if node.op.allocates_outputs() {
                let outputs = node.op.run_dynamic(&ins)?;
                for (name, out) in node.outputs.iter().zip(outputs) {
                    store.insert(name.clone(), out);
                }
                continue;
            }
            let shapes = Self::node_shapes(node, &ins)?;
            let dtype = ins
                .first()
                .map(|t| t.dtype())
                .unwrap_or(crate::tensor::DataType::Float);
            let mut outputs: Vec<Tensor> = shapes.iter().map(|s| Tensor::new(dtype, s)).collect();
            run_node(i, &ins, &mut outputs)?;
            for (name, out) in node.outputs.iter().zip(outputs) {
                store.insert(name.clone(), out);
            }
        }

        let mut result = Vec::with_capacity(self.outputs.len());
        for name in &self.outputs {
            match store.get(name) {
                Some(t) => result.push(t.clone()),
                None => return Err(DnnError::Graph("missing graph output")),
            }
        }
        Ok(result)
    }

    /// Execute the whole graph on CPU, returning the graph outputs in declared
    /// order. `named_inputs` (graph input name -> tensor) overrides any
    /// matching initializer.
    pub fn execute_cpu(&self, named_inputs: &[(String, Tensor)]) -> Result<Vec<Tensor>> {
        self.execute_with(named_inputs, |i, ins, outs| self.nodes[i].op.run(ins, outs))
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::tensor::DataType;

    /// y = x + w, with `w` an initializer and `x` a runtime input.
    fn add_graph() -> Graph {
        let w = Tensor::from_data(DataType::Float, &[2], vec![10.0, 20.0]).unwrap();
        let mut initializers = BTreeMap::new();
        initializers.insert("w".to_string(), w);
        Graph {
            nodes: vec![GraphNode {
                op: ops::build("Add", &[]).unwrap(),
                inputs: vec!["x".to_string(), "w".to_string()],
                outputs: vec!["y".to_string()],
            }],
            inputs: vec!["x".to_string()],
            outputs: vec!["y".to_string()],
            initializers,
        }
    }

    #[test]
    fn topological_order_handles_out_of_order_declaration() {
        // Node 0 consumes `z` before node 1 produces it; execution must still
        // respect data dependencies, not declaration order.
        let w = Tensor::from_data(DataType::Float, &[1], vec![1.0]).unwrap();
        let mut initializers = BTreeMap::new();
        initializers.insert("w".to_string(), w.clone());
        let graph = Graph {
            nodes: vec![
                GraphNode {
                    op: ops::build("Add", &[]).unwrap(),
                    inputs: vec!["z".to_string(), "w".to_string()],
                    outputs: vec!["y".to_string()],
                },
                GraphNode {
                    op: ops::build("Add", &[]).unwrap(),
                    inputs: vec!["x".to_string(), "w".to_string()],
                    outputs: vec!["z".to_string()],
                },
            ],
            inputs: vec!["x".to_string()],
            outputs: vec!["y".to_string()],
            initializers,
        };

        let x = Tensor::from_data(DataType::Float, &[1], vec![5.0]).unwrap();
        let outs = graph.execute_cpu(&[("x".to_string(), x)]).unwrap();
        assert_eq!(outs.len(), 1);
        // z = x + 1 = 6; y = z + 1 = 7 — only correct if node 1 runs first.
        assert_eq!(outs[0].data(), &[7.0]);
    }

    #[test]
    fn missing_input_value_is_an_error() {
        let g = add_graph();
        let wrong = Tensor::from_data(DataType::Float, &[3], vec![0.0, 0.0, 0.0]).unwrap();
        let err = g.execute_cpu(&[("not-x".to_string(), wrong)]);
        match err {
            Err(DnnError::Graph(_)) => {}
            other => panic!("expected Graph error for missing input, got {other:?}"),
        }
    }

    #[test]
    fn missing_graph_output_is_an_error() {
        let mut g = add_graph();
        g.outputs = vec!["never-produced".to_string()];
        let x = Tensor::from_data(DataType::Float, &[2], vec![1.0, 2.0]).unwrap();
        let err = g.execute_cpu(&[("x".to_string(), x)]);
        assert!(
            matches!(err, Err(DnnError::Graph(_))),
            "undeclared output value must fail"
        );
    }

    #[test]
    fn input_overrides_matching_initializer() {
        // Same name as the initializer: runtime input must win.
        let mut g = add_graph();
        g.inputs.push("w".to_string());
        let x = Tensor::from_data(DataType::Float, &[2], vec![1.0, 1.0]).unwrap();
        let w = Tensor::from_data(DataType::Float, &[2], vec![100.0, 200.0]).unwrap();
        let outs = g
            .execute_cpu(&[("x".to_string(), x), ("w".to_string(), w)])
            .unwrap();
        assert_eq!(outs[0].data(), &[101.0, 201.0]);
    }

    #[test]
    fn operator_with_too_few_inputs_is_an_error() {
        // A malformed model can declare any arity; kernels index their
        // mandatory inputs positionally, so the executor must reject this
        // (regression: `Slice` with no operands panicked in shape inference).
        for (op, inputs) in [
            ("Slice", vec!["x".to_string()]),
            ("Add", Vec::new()),
            ("BatchNormalization", vec!["x".to_string()]),
        ] {
            let g = Graph {
                nodes: vec![GraphNode {
                    op: ops::build(op, &[]).unwrap(),
                    inputs,
                    outputs: vec!["y".to_string()],
                }],
                inputs: vec!["x".to_string()],
                outputs: vec!["y".to_string()],
                initializers: BTreeMap::new(),
            };
            let x = Tensor::from_data(DataType::Float, &[2], vec![1.0, 2.0]).unwrap();
            let err = g.execute_cpu(&[("x".to_string(), x)]);
            assert!(
                matches!(err, Err(DnnError::Graph(_))),
                "{op} with too few inputs must error, got {err:?}"
            );
        }
    }

    #[test]
    fn slice_node_shape_inference_matches_the_kernel() {
        // The executor preallocates from `node_shapes` while the kernel
        // resolves its own ranges; both must agree for every step direction.
        let x = Tensor::from_data(
            DataType::Float,
            &[2, 4],
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        )
        .unwrap();
        let idx = |v: f32| Tensor::from_data(DataType::Int64, &[1], vec![v]).unwrap();
        for (starts, ends, steps, want_shape, want) in [
            (
                1.0,
                4.0,
                1.0,
                vec![2, 3],
                vec![1.0, 2.0, 3.0, 5.0, 6.0, 7.0],
            ),
            (0.0, 4.0, 2.0, vec![2, 2], vec![0.0, 2.0, 4.0, 6.0]),
            (
                3.0,
                0.0,
                -1.0,
                vec![2, 3],
                vec![3.0, 2.0, 1.0, 7.0, 6.0, 5.0],
            ),
        ] {
            let mut initializers = BTreeMap::new();
            initializers.insert("starts".to_string(), idx(starts));
            initializers.insert("ends".to_string(), idx(ends));
            initializers.insert("axes".to_string(), idx(1.0));
            initializers.insert("steps".to_string(), idx(steps));
            let g = Graph {
                nodes: vec![GraphNode {
                    op: ops::build("Slice", &[]).unwrap(),
                    inputs: vec![
                        "x".to_string(),
                        "starts".to_string(),
                        "ends".to_string(),
                        "axes".to_string(),
                        "steps".to_string(),
                    ],
                    outputs: vec!["y".to_string()],
                }],
                inputs: vec!["x".to_string()],
                outputs: vec!["y".to_string()],
                initializers,
            };
            let outs = g.execute_cpu(&[("x".to_string(), x.clone())]).unwrap();
            assert_eq!(outs[0].shape(), want_shape.as_slice());
            assert_eq!(outs[0].data(), want.as_slice());
        }
    }
}
