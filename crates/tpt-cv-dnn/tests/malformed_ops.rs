// SPDX-License-Identifier: MIT OR Apache-2.0

//! Malformed-graph robustness tests.
//!
//! Model bytes are untrusted input (`Session::from_bytes`), so every operator
//! must reject a graph whose node arity, operand ranks/lengths, operand
//! values, or attributes are nonsense with a [`tpt_cv_dnn::DnnError`] — never
//! a panic. Kernels index their mandatory inputs positionally and read shapes
//! from model data, so this sweeps every registered operator across arities
//! `0..=6`, several operand profiles, and a hostile attribute set, and
//! requires that execution merely *returns*.

use std::collections::BTreeMap;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

use tpt_cv_dnn::graph::{Graph, GraphNode};
use tpt_cv_dnn::onnx::Attribute;
use tpt_cv_dnn::{DataType, Tensor};

/// Every operator name accepted by `ops::build`. Control-flow operators are
/// omitted: they need sub-graph attributes to build at all, and their own
/// tests cover malformed input.
const OP_NAMES: &[&str] = &[
    "Relu",
    "LeakyRelu",
    "Sigmoid",
    "Conv",
    "ConvTranspose",
    "MaxPool",
    "AveragePool",
    "GlobalAveragePool",
    "BatchNormalization",
    "Gemm",
    "MatMul",
    "MatMulInteger",
    "Softmax",
    "Reshape",
    "Transpose",
    "Concat",
    "Slice",
    "Resize",
    "NonMaxSuppression",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Min",
    "Max",
    "Pow",
    "Clip",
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
    "ReduceSum",
    "ReduceMean",
    "ReduceMax",
    "ReduceMin",
    "ReduceProd",
    "Shape",
    "Gather",
    "Squeeze",
    "Unsqueeze",
    "Flatten",
    "Split",
    "Cast",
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
    "QuantizeLinear",
    "DequantizeLinear",
    "QLinearConv",
    "RNN",
    "GRU",
    "LSTM",
];

fn ints(name: &str, v: &[i64]) -> Attribute {
    Attribute {
        name: name.to_string(),
        i: if v.len() == 1 { v[0] } else { 0 },
        f: 0.0,
        s: String::new(),
        ints: v.to_vec(),
        floats: Vec::new(),
        tensor: None,
        graph: None,
    }
}

/// Attributes just valid enough for each kernel to build (`Conv`, `Pool`, and
/// the recurrent ops refuse to build without them).
fn minimal_attrs(op: &str) -> Vec<Attribute> {
    match op {
        "Conv" | "ConvTranspose" | "MaxPool" | "AveragePool" | "QLinearConv" => {
            vec![ints("kernel_shape", &[1, 1])]
        }
        "RNN" | "GRU" | "LSTM" => vec![ints("hidden_size", &[2])],
        _ => Vec::new(),
    }
}

/// Out-of-range / inconsistent attribute values that a malformed model can
/// carry. Unknown attributes are ignored by each kernel, so one hostile set
/// can be applied to every operator.
fn hostile_attrs(op: &str) -> Vec<Attribute> {
    let mut attrs = minimal_attrs(op);
    attrs.extend([
        ints("axis", &[9]),
        ints("axes", &[9, -9]),
        ints("perm", &[3, 2, 1]),
        ints("num_groups", &[7]),
        ints("split", &[5, 5]),
        ints("starts", &[-9]),
        ints("ends", &[9]),
        ints("size", &[0]),
        ints("ceil_mode", &[1]),
        ints("group", &[3]),
    ]);
    attrs
}

/// Operand tensors covering the shapes and lengths malformed models produce.
fn operand_profiles() -> Vec<Tensor> {
    vec![
        // A plausible NCHW activation.
        Tensor::new(DataType::Float, &[1, 2, 2, 2]),
        // Short int64 operand vector (`starts`, `axes`, `repeats`, ...).
        Tensor::from_data(DataType::Int64, &[2], vec![-9.0, 3.0]).unwrap(),
        // Empty operand (an omitted optional input serialized as a tensor).
        Tensor::new(DataType::Float, &[0]),
        // Scalar with an extreme value.
        Tensor::from_data(DataType::Float, &[1], vec![f32::MAX]).unwrap(),
        // Non-finite values.
        Tensor::from_data(DataType::Float, &[2], vec![f32::NAN, f32::NEG_INFINITY]).unwrap(),
        // Rank 0 (true scalar).
        Tensor::from_data(DataType::Float, &[], vec![1.0]).unwrap(),
        // Rank 3 with a zero-sized axis.
        Tensor::new(DataType::Float, &[2, 0, 3]),
        // Rank 5 (NCDHW).
        Tensor::new(DataType::Float, &[1, 1, 2, 2, 2]),
    ]
}

#[test]
fn every_operator_survives_malformed_arity_and_operands() {
    let profiles = operand_profiles();
    // Collect every panicking case instead of aborting on the first, so a
    // regression report lists all affected operators at once.
    let panics: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let location: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let sink = Arc::clone(&location);
    let previous = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        *sink.lock().unwrap() = info.to_string();
    }));

    for op_name in OP_NAMES {
        for (ai, attrs) in [minimal_attrs(op_name), hostile_attrs(op_name)]
            .into_iter()
            .enumerate()
        {
            if tpt_cv_dnn::ops::build(op_name, &attrs).is_err() {
                // Operators that reject these attributes cannot be reached
                // from a graph either; their build path already errors.
                continue;
            }
            for arity in 0..=6usize {
                for (pi, profile) in profiles.iter().enumerate() {
                    // Pass 0: every input uses the same profile.
                    // Pass 1: input 0 is a plausible activation and the
                    // remaining (parameter) inputs use the profile.
                    for pass in 0..2 {
                        let mut initializers = BTreeMap::new();
                        let mut inputs = Vec::new();
                        for i in 0..arity {
                            let name = format!("in{i}");
                            let operand = if pass == 1 && i == 0 {
                                &profiles[0]
                            } else {
                                profile
                            };
                            initializers.insert(name.clone(), operand.clone());
                            inputs.push(name);
                        }
                        let graph = Graph {
                            nodes: vec![GraphNode {
                                // Rebuilt per case: `GraphNode` owns its kernel.
                                op: tpt_cv_dnn::ops::build(op_name, &attrs).unwrap(),
                                inputs,
                                outputs: vec!["out".to_string()],
                            }],
                            inputs: Vec::new(),
                            outputs: vec!["out".to_string()],
                            initializers,
                        };
                        // Only requirement: this returns instead of panicking.
                        let run = panic::catch_unwind(AssertUnwindSafe(|| graph.execute_cpu(&[])));
                        if run.is_err() {
                            let where_ = location.lock().unwrap().clone();
                            panics.lock().unwrap().push(format!(
                                "{op_name} attrs={ai} arity={arity} profile={pi} pass={pass}: {where_}"
                            ));
                        }
                    }
                }
            }
        }
    }

    panic::set_hook(previous);
    let found = panics.into_inner().unwrap();
    assert!(
        found.is_empty(),
        "{} malformed-graph cases panicked instead of returning an error:\n{}",
        found.len(),
        found.join("\n")
    );
}
