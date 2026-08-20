// SPDX-License-Identifier: MIT OR Apache-2.0

//! Example: run a single operator directly through the kernel builder.
//!
//! This shows the lowest-level path of the runtime (no ONNX file needed):
//! build an operator, allocate its outputs, and execute it. The full
//! `Session`/`Graph` path is the same idea, just orchestrated from a parsed
//! model.
//!
//! Run with: `cargo run -p tpt-cv-dnn --example matmul`

use tpt_cv_dnn::ops;
use tpt_cv_dnn::tensor::{DataType, Tensor};

fn main() {
    // A = [[1,2,3],[4,5,6]], B = [[7,8],[9,10],[11,12]].
    let a =
        Tensor::from_data(DataType::Float, &[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = Tensor::from_data(
        DataType::Float,
        &[3, 2],
        vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    )
    .unwrap();

    // Build the MatMul kernel and pre-allocated output.
    let op = ops::build("MatMul", &[]).unwrap();
    let mut out = [Tensor::new(DataType::Float, &[2, 2])];

    op.run(&[&a, &b], &mut out).unwrap();

    // Expected: [[58,64],[139,154]].
    println!("A * B = {:?}", out[0].data());
    assert_eq!(out[0].data(), &[58.0, 64.0, 139.0, 154.0]);
}
