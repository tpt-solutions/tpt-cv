// SPDX-License-Identifier: MIT OR Apache-2.0

//! End-to-end tests for the newly supported ONNX operator groups:
//! `RNN`/`GRU`/`LSTM`, `If`/`Loop`/`Scan`, and 3-D convolution. Models are
//! built in memory as `ModelProto`s and run through the full [`Session`]
//! pipeline; expected values are hand-derived from the ONNX equations.

use tpt_cv_dnn::onnx::{Attribute, Dim, GraphProto, ModelProto, NodeProto, TensorProto, ValueInfo};
use tpt_cv_dnn::{DataType, Session, Tensor};

fn attr_i(name: &str, i: i64) -> Attribute {
    Attribute {
        name: name.to_string(),
        i,
        f: 0.0,
        s: String::new(),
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

fn attr_graph(name: &str, g: GraphProto) -> Attribute {
    Attribute {
        name: name.to_string(),
        i: 0,
        f: 0.0,
        s: String::new(),
        ints: Vec::new(),
        floats: Vec::new(),
        tensor: None,
        graph: Some(g),
    }
}

fn attr_ints(name: &str, ints: &[i64]) -> Attribute {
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

fn node(op: &str, inputs: &[&str], outputs: &[&str], attrs: Vec<Attribute>) -> NodeProto {
    NodeProto {
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        name: String::new(),
        op_type: op.to_string(),
        attribute: attrs,
        domain: String::new(),
    }
}

fn value(name: &str, dims: &[usize]) -> ValueInfo {
    ValueInfo {
        name: name.to_string(),
        dims: dims.iter().map(|d| Dim::Fixed(*d)).collect(),
    }
}

fn init(name: &str, dims: &[i64], data: Vec<f32>) -> TensorProto {
    TensorProto {
        name: name.to_string(),
        dims: dims.iter().map(|d| *d as usize).collect(),
        data_type: DataType::Float,
        raw: data,
    }
}

fn model(graph: GraphProto) -> ModelProto {
    ModelProto {
        ir_version: 8,
        producer_name: "tpt-cv-test".to_string(),
        graph,
        opset_import: Vec::new(),
    }
}

#[test]
fn conv3d_volume() {
    let g = GraphProto {
        name: "g".to_string(),
        nodes: vec![node(
            "Conv",
            &["X", "W"],
            &["Y"],
            vec![attr_ints("kernel_shape", &[1, 1, 1])],
        )],
        inputs: vec![value("X", &[1, 1, 2, 2, 2])],
        outputs: vec![value("Y", &[1, 1, 2, 2, 2])],
        initializers: vec![init("W", &[1, 1, 1, 1, 1], vec![3.0])],
    };
    let session = Session::from_model(model(g)).unwrap();
    let x = Tensor::from_data(
        DataType::Float,
        &[1, 1, 2, 2, 2],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    )
    .unwrap();
    let out = session.run(&[("X".to_string(), x)]).unwrap();
    assert_eq!(out[0].shape(), &[1, 1, 2, 2, 2]);
    for (o, e) in out[0]
        .data()
        .iter()
        .zip([3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0])
    {
        assert_eq!(*o, e);
    }
}

/// RNN with hidden_size=1: `h_t = tanh(x_t*w + h_{t-1}*r + wb + rb)`.
#[test]
fn rnn_forward_hand_computed() {
    let g = GraphProto {
        name: "g".to_string(),
        nodes: vec![node(
            "RNN",
            &["X", "W", "R", "B"],
            &["Y", "Yh"],
            vec![attr_i("hidden_size", 1), attr_s("direction", "forward")],
        )],
        inputs: vec![value("X", &[2, 1, 1])],
        outputs: vec![value("Y", &[2, 1, 1, 1]), value("Yh", &[1, 1, 1])],
        initializers: vec![
            init("W", &[1, 1, 1], vec![0.5]),
            init("R", &[1, 1, 1], vec![0.3]),
            // B = [wb, rb]
            init("B", &[1, 2], vec![0.1, 0.2]),
        ],
    };
    let session = Session::from_model(model(g)).unwrap();
    let x = Tensor::from_data(DataType::Float, &[2, 1, 1], vec![1.0, 2.0]).unwrap();
    let out = session.run(&[("X".to_string(), x)]).unwrap();
    let h0 = (1.0f32 * 0.5 + 0.0 + 0.1 + 0.2).tanh();
    let h1 = (2.0f32 * 0.5 + h0 * 0.3 + 0.1 + 0.2).tanh();
    assert_eq!(out[0].shape(), &[2, 1, 1, 1]);
    assert!((out[0].data()[0] - h0).abs() < 1e-6);
    assert!((out[0].data()[1] - h1).abs() < 1e-6);
    assert!((out[1].data()[0] - h1).abs() < 1e-6);
}

/// LSTM with hidden_size=1 and unit weights / zero biases.
#[test]
fn lstm_one_step_hand_computed() {
    let g = GraphProto {
        name: "g".to_string(),
        nodes: vec![node(
            "LSTM",
            &["X", "W", "R"],
            &["Y", "Yh", "Yc"],
            vec![attr_i("hidden_size", 1)],
        )],
        inputs: vec![value("X", &[1, 1, 1])],
        outputs: vec![
            value("Y", &[1, 1, 1, 1]),
            value("Yh", &[1, 1, 1]),
            value("Yc", &[1, 1, 1]),
        ],
        // Gate order i,o,f,c — all weights are 1.
        initializers: vec![
            init("W", &[1, 4, 1], vec![1.0, 1.0, 1.0, 1.0]),
            init("R", &[1, 4, 1], vec![0.0, 0.0, 0.0, 0.0]),
        ],
    };
    let session = Session::from_model(model(g)).unwrap();
    let x = Tensor::from_data(DataType::Float, &[1, 1, 1], vec![1.0]).unwrap();
    let out = session.run(&[("X".to_string(), x)]).unwrap();
    let s = 1.0f32 / (1.0 + (-1.0f32).exp()); // sigmoid(1)
    let t = 1.0f32.tanh();
    let c = s * t; // f*0 + i*g
    let h = s * c.tanh(); // o * tanh(c)
    assert!((out[1].data()[0] - h).abs() < 1e-6);
    assert!((out[2].data()[0] - c).abs() < 1e-6);
}

/// GRU with hidden_size=1 and unit weights / zero biases.
#[test]
fn gru_one_step_hand_computed() {
    let g = GraphProto {
        name: "g".to_string(),
        nodes: vec![node(
            "GRU",
            &["X", "W", "R", "B"],
            &["Y", "Yh"],
            vec![attr_i("hidden_size", 1)],
        )],
        inputs: vec![value("X", &[1, 1, 1])],
        outputs: vec![value("Y", &[1, 1, 1, 1]), value("Yh", &[1, 1, 1])],
        // B = [Wbz, Wbr, Wbh, Rbz, Rbr, Rbh] — all zero.
        initializers: vec![
            init("W", &[1, 3, 1], vec![1.0, 1.0, 1.0]),
            init("R", &[1, 3, 1], vec![1.0, 1.0, 1.0]),
            init("B", &[1, 6], vec![0.0; 6]),
        ],
    };
    let session = Session::from_model(model(g)).unwrap();
    let x = Tensor::from_data(DataType::Float, &[1, 1, 1], vec![1.0]).unwrap();
    let out = session.run(&[("X".to_string(), x)]).unwrap();
    let s = 1.0f32 / (1.0 + (-1.0f32).exp()); // z = r = sigmoid(1)
    let ht = 1.0f32.tanh(); // hidden gate on x alone (h_prev = 0)
    let expected = (1.0 - s) * ht;
    assert!((out[1].data()[0] - expected).abs() < 1e-6);
}

/// Loop that increments a carried counter a fixed number of trips.
#[test]
fn loop_counts_trips() {
    // Body: inputs [iter, cond, v]; outputs [cond' (= cond+1, truthy), v' (= v+1)].
    let body = GraphProto {
        name: "body".to_string(),
        nodes: vec![
            node("Add", &["cond", "one"], &["cond_out"], vec![]),
            node("Add", &["v", "one"], &["v_out"], vec![]),
        ],
        inputs: vec![value("iter", &[]), value("cond", &[]), value("v", &[])],
        outputs: vec![value("cond_out", &[]), value("v_out", &[])],
        initializers: vec![init("one", &[], vec![1.0])],
    };
    let g = GraphProto {
        name: "g".to_string(),
        nodes: vec![node(
            "Loop",
            &["trip_count", "cond_in", "v0"],
            &["vf"],
            vec![attr_graph("body", body)],
        )],
        inputs: vec![value("v0", &[])],
        outputs: vec![value("vf", &[])],
        initializers: vec![
            init("trip_count", &[], vec![3.0]),
            init("cond_in", &[], vec![1.0]),
        ],
    };
    let session = Session::from_model(model(g)).unwrap();
    let v0 = Tensor::from_data(DataType::Float, &[], vec![0.0]).unwrap();
    let out = session.run(&[("v0".to_string(), v0)]).unwrap();
    assert!((out[0].data()[0] - 3.0).abs() < 1e-6);
}

/// Scan multiplying each sequence element by two via its body graph.
#[test]
fn scan_maps_sequence() {
    // Body: inputs [iter, x]; outputs [y = 2*x].
    let body = GraphProto {
        name: "body".to_string(),
        nodes: vec![node("Mul", &["x", "two"], &["y"], vec![])],
        inputs: vec![value("iter", &[]), value("x", &[1])],
        outputs: vec![value("y", &[1])],
        initializers: vec![init("two", &[1], vec![2.0])],
    };
    let g = GraphProto {
        name: "g".to_string(),
        nodes: vec![node(
            "Scan",
            &["X"],
            &["Y"],
            vec![attr_graph("body", body), attr_i("num_scan_inputs", 1)],
        )],
        inputs: vec![value("X", &[3, 1])],
        outputs: vec![value("Y", &[3, 1])],
        initializers: Vec::new(),
    };
    let session = Session::from_model(model(g)).unwrap();
    let x = Tensor::from_data(DataType::Float, &[3, 1], vec![1.0, 2.0, 3.0]).unwrap();
    let out = session.run(&[("X".to_string(), x)]).unwrap();
    assert_eq!(out[0].shape(), &[3, 1]);
    assert_eq!(out[0].data(), &[2.0, 4.0, 6.0]);
}

/// If selecting between two constant branches.
#[test]
fn if_picks_branch() {
    fn branch(v: f32) -> GraphProto {
        GraphProto {
            name: "b".to_string(),
            nodes: vec![],
            inputs: vec![],
            outputs: vec![value("r", &[1])],
            initializers: vec![init("r", &[1], vec![v])],
        }
    }
    for (cond, expected) in [(1.0f32, 5.0f32), (0.0, 7.0)] {
        let g = GraphProto {
            name: "g".to_string(),
            nodes: vec![node(
                "If",
                &["c"],
                &["Y"],
                vec![
                    attr_graph("then_branch", branch(5.0)),
                    attr_graph("else_branch", branch(7.0)),
                ],
            )],
            inputs: vec![value("c", &[])],
            outputs: vec![value("Y", &[1])],
            initializers: vec![],
        };
        let session = Session::from_model(model(g)).unwrap();
        let c = Tensor::from_data(DataType::Bool, &[], vec![cond]).unwrap();
        let out = session.run(&[("c".to_string(), c)]).unwrap();
        assert_eq!(out[0].data()[0], expected);
    }
}
