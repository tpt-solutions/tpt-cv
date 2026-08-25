// SPDX-License-Identifier: MIT OR Apache-2.0

//! Model-zoo tests for INT8 quantization support.
//!
//! Builds tiny known-answer ONNX models in memory (QuantizeLinear /
//! DequantizeLinear roundtrip, and an INT8 QLinearConv chain) and runs them
//! through the full [`Session`] pipeline. These are the executable companions
//! of the checked-in model zoo (see `docs/model-zoo.md`): adopters can copy
//! these graph definitions as compatibility templates.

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

fn init(name: &str, dims: Vec<i64>, dtype: DataType, data: Vec<f32>) -> TensorProto {
    TensorProto {
        name: name.to_string(),
        dims: dims.into_iter().map(|d| d as usize).collect(),
        data_type: dtype,
        raw: data,
    }
}

fn value_info(name: &str, dims: &[i64]) -> ValueInfo {
    ValueInfo {
        name: name.to_string(),
        dims: dims.iter().map(|&d| Dim::Fixed(d as usize)).collect(),
    }
}

#[test]
fn quantize_dequantize_roundtrip_end_to_end() {
    // X(float) -> QuantizeLinear(scale=0.01, zp=128) -> DequantizeLinear -> Y.
    let model = ModelProto {
        ir_version: 8,
        producer_name: "tpt-cv-model-zoo".to_string(),
        graph: GraphProto {
            name: "quant_roundtrip".to_string(),
            nodes: vec![
                NodeProto {
                    input: vec!["X".into(), "scale".into(), "zp".into()],
                    output: vec!["Q".to_string()],
                    name: String::new(),
                    op_type: "QuantizeLinear".to_string(),
                    attribute: Vec::new(),
                    domain: String::new(),
                },
                NodeProto {
                    input: vec!["Q".into(), "scale".into(), "zp".into()],
                    output: vec!["Y".to_string()],
                    name: String::new(),
                    op_type: "DequantizeLinear".to_string(),
                    attribute: Vec::new(),
                    domain: String::new(),
                },
            ],
            inputs: vec![value_info("X", &[1, 4])],
            outputs: vec![value_info("Y", &[1, 4])],
            initializers: vec![
                init("scale", vec![1], DataType::Float, vec![0.01]),
                init("zp", vec![1], DataType::Uint8, vec![128.0]),
            ],
        },
        opset_import: Vec::new(),
    };

    let session = Session::from_model(model).expect("build session");
    let x = Tensor::from_data(DataType::Float, &[1, 4], vec![0.5, -0.25, 1.2, 0.0]).unwrap();
    let out = session.run(&[("X".to_string(), x)]).expect("run");
    // Every output must be an exact multiple of the scale within u8 range,
    // and within one step of the original values.
    let step = 0.01f32;
    let orig = [0.5f32, -0.25, 1.2, 0.0];
    for (o, &e) in out[0].data().iter().zip(orig.iter()) {
        let k = (o / step).round();
        assert!((k * step - o).abs() < 1e-6, "not on quantization grid: {o}");
        assert!(
            (-128.0..=127.0).contains(&k),
            "deviation out of u8 span: {k}"
        );

        assert!((o - e).abs() <= step / 2.0 + 1e-6, "{o} vs {e}");
    }
}

#[test]
fn qlinear_conv_end_to_end() {
    // INT8 QLinearConv with a 2x2 ones kernel over a known 2x2 input,
    // followed by DequantizeLinear so the output is float.
    //
    // x_q (u8, zp=128): [[129, 131], [133, 135]] -> deviations [1,3,5,7]
    // w_q (i8, zp=0):   all 1
    // acc per output cell = sum of the 2x2 deviation window; scales chosen so
    // requantization is exact: x_scale = w_scale = y_scale / 4 ... use
    // x_scale=wscale=yscale => y_deviation == acc, then + y_zp.
    let model = ModelProto {
        ir_version: 8,
        producer_name: "tpt-cv-model-zoo".to_string(),
        graph: GraphProto {
            name: "qlinear_conv".to_string(),
            nodes: vec![NodeProto {
                input: vec![
                    "X".into(),
                    "xs".into(),
                    "xzp".into(),
                    "W".into(),
                    "ws".into(),
                    "wzp".into(),
                    "ys".into(),
                    "yzp".into(),
                ],
                output: vec!["Q".to_string()],
                name: String::new(),
                op_type: "QLinearConv".to_string(),
                attribute: vec![
                    attr("kernel_shape", &[2, 2]),
                    attr("strides", &[1, 1]),
                    attr("pads", &[0, 0, 0, 0]),
                ],
                domain: String::new(),
            }],
            inputs: vec![value_info("X", &[1, 1, 2, 2])],
            outputs: vec![value_info("Q", &[1, 1, 1, 1])],
            initializers: vec![
                init("xs", vec![1], DataType::Float, vec![1.0]),
                init("xzp", vec![1], DataType::Uint8, vec![128.0]),
                init("W", vec![1, 1, 2, 2], DataType::Int8, vec![1.0; 4]),
                init("ws", vec![1], DataType::Float, vec![1.0]),
                init("wzp", vec![1], DataType::Int8, vec![0.0]),
                init("ys", vec![1], DataType::Float, vec![1.0]),
                init("yzp", vec![1], DataType::Uint8, vec![128.0]),
            ],
        },
        opset_import: Vec::new(),
    };

    let session = Session::from_model(model).expect("build session");
    let x = Tensor::from_data(
        DataType::Uint8,
        &[1, 1, 2, 2],
        vec![129.0, 131.0, 133.0, 135.0],
    )
    .unwrap();
    let out = session.run(&[("X".to_string(), x)]).expect("run");
    // Deviations sum: 1+3+5+7 = 16 -> y = 128 + 16 = 144.
    assert_eq!(out[0].data(), &[144.0]);
}
