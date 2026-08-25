// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end tests that build a small in-memory ONNX `ModelProto` (no file
//! needed) and run it through the full [`Session`] pipeline: parser → graph
//! IR → topological execution. These validate the operator subset and the
//! executor together on hand-computed reference outputs.

use tpt_cv_dnn::onnx::{Attribute, Dim, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfo};
use tpt_cv_dnn::{DataType, Session, Tensor};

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

fn empty_attr() -> Vec<Attribute> {
    Vec::new()
}

#[test]
fn conv_then_relu_end_to_end() {
    let model = ModelProto {
        ir_version: 8,
        producer_name: "tpt-cv-test".to_string(),
        graph: GraphProto {
            name: "g".to_string(),
            nodes: vec![
                NodeProto {
                    input: vec!["X".to_string(), "W".to_string(), "B".to_string()],
                    output: vec!["C".to_string()],
                    name: String::new(),
                    op_type: "Conv".to_string(),
                    attribute: vec![attr("kernel_shape", &[1, 1])],
                    domain: String::new(),
                },
                NodeProto {
                    input: vec!["C".to_string()],
                    output: vec!["Y".to_string()],
                    name: String::new(),
                    op_type: "Relu".to_string(),
                    attribute: empty_attr(),
                    domain: String::new(),
                },
            ],
            inputs: vec![ValueInfo {
                name: "X".to_string(),
                dims: vec![Dim::Fixed(1), Dim::Fixed(1), Dim::Fixed(1), Dim::Fixed(1)],
            }],
            outputs: vec![ValueInfo {
                name: "Y".to_string(),
                dims: vec![Dim::Fixed(1), Dim::Fixed(1), Dim::Fixed(1), Dim::Fixed(1)],
            }],
            initializers: vec![
                TensorProto {
                    name: "W".to_string(),
                    dims: vec![1, 1, 1, 1],
                    data_type: DataType::Float,
                    raw: vec![3.0],
                },
                TensorProto {
                    name: "B".to_string(),
                    dims: vec![1],
                    data_type: DataType::Float,
                    raw: vec![1.0],
                },
            ],
        },
        opset_import: Vec::new(),
    };

    let session = Session::from_model(model).expect("build session");
    let x = Tensor::from_data(DataType::Float, &[1, 1, 1, 1], vec![2.0]).unwrap();
    let out = session.run(&[("X".to_string(), x)]).expect("run");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].shape(), &[1, 1, 1, 1]);
    // 2.0 * 3.0 + 1.0 = 7.0, unchanged by ReLU.
    assert!((out[0].data()[0] - 7.0).abs() < 1e-6);
}

#[test]
fn conv_relu_maxpool_end_to_end() {
    // 1x1x2x2 input, 2x2 conv of ones (no bias) -> 1x1x1x1 sum, ReLU, 1x1 maxpool.
    let model = ModelProto {
        ir_version: 8,
        producer_name: "tpt-cv-test".to_string(),
        graph: GraphProto {
            name: "g".to_string(),
            nodes: vec![
                NodeProto {
                    input: vec!["X".to_string(), "W".to_string()],
                    output: vec!["C".to_string()],
                    name: String::new(),
                    op_type: "Conv".to_string(),
                    attribute: vec![attr("kernel_shape", &[2, 2])],
                    domain: String::new(),
                },
                NodeProto {
                    input: vec!["C".to_string()],
                    output: vec!["R".to_string()],
                    name: String::new(),
                    op_type: "Relu".to_string(),
                    attribute: empty_attr(),
                    domain: String::new(),
                },
                NodeProto {
                    input: vec!["R".to_string()],
                    output: vec!["Y".to_string()],
                    name: String::new(),
                    op_type: "MaxPool".to_string(),
                    attribute: vec![attr("kernel_shape", &[1, 1])],
                    domain: String::new(),
                },
            ],
            inputs: vec![ValueInfo {
                name: "X".to_string(),
                dims: vec![Dim::Fixed(1), Dim::Fixed(1), Dim::Fixed(2), Dim::Fixed(2)],
            }],
            outputs: vec![ValueInfo {
                name: "Y".to_string(),
                dims: vec![Dim::Fixed(1), Dim::Fixed(1), Dim::Fixed(1), Dim::Fixed(1)],
            }],
            initializers: vec![TensorProto {
                name: "W".to_string(),
                dims: vec![1, 1, 2, 2],
                data_type: DataType::Float,
                raw: vec![1.0, 1.0, 1.0, 1.0],
            }],
        },
        opset_import: Vec::new(),
    };

    let session = Session::from_model(model).expect("build session");
    let x = Tensor::from_data(DataType::Float, &[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let out = session.run(&[("X".to_string(), x)]).expect("run");
    assert!((out[0].data()[0] - 10.0).abs() < 1e-6);
}
