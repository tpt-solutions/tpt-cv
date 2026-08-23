// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: load a real exported ONNX file and run it end-to-end through
//! `Session` (parse -> shape-infer -> topologically execute), the same path
//! an adopter uses for their own exported model.
//!
//! Uses the repo's own test fixture (`tests/models/tiny_cnn.onnx`, a
//! Conv/BatchNorm/Relu/MaxPool/.../Softmax classifier produced by
//! `tools/generate_onnx_fixtures.py`) so the example is self-contained.
//!
//! Run with: `cargo run -p tpt-cv-dnn --example run_model`

use tpt_cv_dnn::{DataType, Session, Tensor};

fn main() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/models/tiny_cnn.onnx");
    let session = Session::from_file(path).expect("load + compile session");

    println!("backend:  {}", session.backend_name());
    println!("inputs:   {:?}", session.input_names());
    println!("outputs:  {:?}", session.output_names());

    // A single NCHW=[1,3,32,32] input; the fixture doesn't care about pixel
    // content beyond that shape, so a flat mid-gray image is enough to
    // exercise the full graph.
    let input_name = session.input_names()[0].clone();
    let input =
        Tensor::from_data(DataType::Float, &[1, 3, 32, 32], vec![0.5f32; 3 * 32 * 32]).unwrap();

    let outputs = session.run(&[(input_name, input)]).expect("run");
    println!("logits:   {:?}", outputs[0].data());
}
