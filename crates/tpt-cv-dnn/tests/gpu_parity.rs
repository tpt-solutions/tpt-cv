// SPDX-License-Identifier: MIT OR Apache-2.0

//! Real-GPU parity test. Only compiled with `--features real-gpu`, where
//! `TptMatrixBackend` dispatches real tpt-matrix compute-shader kernels. Verifies the GPU
//! path produces outputs matching the CPU/SIMD path on the actual adapter.

#![cfg(feature = "real-gpu")]

use tpt_cv_dnn::backend::{Backend, CpuBackend, TptMatrixBackend};
use tpt_cv_dnn::graph::{Graph, GraphNode};
use tpt_cv_dnn::onnx::Attribute;
use tpt_cv_dnn::ops::{Conv, Operator};
use tpt_cv_dnn::tensor::Tensor;
use tpt_cv_dnn::DataType;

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

/// Build a single-op graph and run it on the CPU and GPU backends.
fn run_single(
    op: Box<dyn Operator>,
    inputs_data: &[(String, Tensor)],
) -> (Vec<Tensor>, Vec<Tensor>) {
    let node = GraphNode {
        op,
        inputs: inputs_data.iter().map(|(n, _)| n.clone()).collect(),
        outputs: vec!["Y".to_string()],
    };
    let graph = Graph {
        nodes: vec![node],
        inputs: inputs_data.iter().map(|(n, _)| n.clone()).collect(),
        outputs: vec!["Y".to_string()],
        initializers: std::collections::BTreeMap::new(),
    };
    let cpu = CpuBackend::new();
    let cpu_out = cpu.execute(&graph, inputs_data).expect("cpu run");
    let gpu = TptMatrixBackend::try_new().expect("GPU adapter must be available");
    eprintln!("gpu adapter: {}", gpu.adapter_name());
    let gpu_out = gpu.execute(&graph, inputs_data).expect("gpu run");
    (cpu_out, gpu_out)
}

fn check(name: &str, cpu: &[Tensor], gpu: &[Tensor]) {
    assert_eq!(cpu.len(), gpu.len(), "{name}: output count");
    for (c, g) in cpu.iter().zip(gpu.iter()) {
        assert_eq!(c.shape(), g.shape(), "{name}: shape");
        let diff = c.max_abs_diff(g);
        assert!(
            diff < 1e-3,
            "{name}: max abs diff {diff} exceeds tolerance (cpu[0]={}, gpu[0]={})",
            c.data()[0],
            g.data()[0]
        );
    }
}

#[test]
fn gpu_conv_parity() {
    let x = Tensor::from_data(
        DataType::Float,
        &[1, 1, 8, 8],
        (0..64).map(|v| v as f32).collect(),
    )
    .unwrap();
    let w = Tensor::from_data(DataType::Float, &[1, 1, 3, 3], vec![0.1; 9]).unwrap();
    let conv = Conv::new(&[
        attr("kernel_shape", &[3, 3]),
        attr("strides", &[1, 1]),
        attr("pads", &[1, 1, 1, 1]),
    ])
    .unwrap();
    let (cpu, gpu) = run_single(Box::new(conv), &[("X".into(), x), ("W".into(), w)]);
    check("conv", &cpu, &gpu);
}

#[test]
fn gpu_matmul_parity() {
    let a = Tensor::from_data(
        DataType::Float,
        &[4, 8],
        (0..32).map(|v| v as f32).collect(),
    )
    .unwrap();
    let b = Tensor::from_data(
        DataType::Float,
        &[8, 3],
        (0..24).map(|v| (v % 5) as f32).collect(),
    )
    .unwrap();
    let matmul = tpt_cv_dnn::ops::MatMul;
    let (cpu, gpu) = run_single(Box::new(matmul), &[("A".into(), a), ("B".into(), b)]);
    check("matmul", &cpu, &gpu);
}

#[test]
fn gpu_relu_parity() {
    let x = Tensor::from_data(
        DataType::Float,
        &[16],
        (0..16).map(|v| (v as f32) - 8.0).collect(),
    )
    .unwrap();
    let relu = tpt_cv_dnn::ops::Relu;
    let (cpu, gpu) = run_single(Box::new(relu), &[("X".into(), x)]);
    check("relu", &cpu, &gpu);
}

fn attr_f(name: &str, f: f32) -> Attribute {
    Attribute {
        name: name.to_string(),
        i: 0,
        f,
        s: String::new(),
        ints: Vec::new(),
        floats: Vec::new(),
        tensor: None,
        graph: None,
    }
}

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

fn ramp(shape: &[usize], scale: f32, shift: f32) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_data(
        DataType::Float,
        shape,
        (0..n).map(|v| (v as f32) * scale - shift).collect(),
    )
    .unwrap()
}

#[test]
fn gpu_sigmoid_and_leaky_relu_parity() {
    let x = ramp(&[32], 0.5, 8.0);
    let (cpu, gpu) = run_single(
        Box::new(tpt_cv_dnn::ops::Sigmoid),
        &[("X".into(), x.clone())],
    );
    check("sigmoid", &cpu, &gpu);

    let leaky = tpt_cv_dnn::ops::LeakyRelu::new(&[attr_f("alpha", 0.1)]);
    let (cpu, gpu) = run_single(Box::new(leaky), &[("X".into(), x)]);
    check("leaky_relu", &cpu, &gpu);
}

#[test]
fn gpu_max_and_average_pool_parity() {
    let x = ramp(&[1, 2, 6, 6], 0.25, 3.0);
    let pool = |kind| {
        tpt_cv_dnn::ops::Pool::new(
            kind,
            &[attr("kernel_shape", &[2, 2]), attr("strides", &[2, 2])],
        )
        .unwrap()
    };
    let (cpu, gpu) = run_single(
        Box::new(pool(tpt_cv_dnn::ops::PoolKind::Max)),
        &[("X".into(), x.clone())],
    );
    check("max_pool", &cpu, &gpu);

    let (cpu, gpu) = run_single(
        Box::new(pool(tpt_cv_dnn::ops::PoolKind::Average)),
        &[("X".into(), x)],
    );
    check("average_pool", &cpu, &gpu);
}

#[test]
fn gpu_batch_norm_parity() {
    let x = ramp(&[2, 3, 4, 4], 0.1, 2.0);
    let scale = Tensor::from_data(DataType::Float, &[3], vec![1.0, 0.5, 2.0]).unwrap();
    let bias = Tensor::from_data(DataType::Float, &[3], vec![0.0, 0.1, -0.2]).unwrap();
    let mean = Tensor::from_data(DataType::Float, &[3], vec![0.3, -0.4, 1.0]).unwrap();
    let var = Tensor::from_data(DataType::Float, &[3], vec![1.0, 0.25, 4.0]).unwrap();
    let bn = tpt_cv_dnn::ops::BatchNorm::new(&[attr_f("epsilon", 1e-5)]);
    let (cpu, gpu) = run_single(
        Box::new(bn),
        &[
            ("X".into(), x),
            ("S".into(), scale),
            ("B".into(), bias),
            ("M".into(), mean),
            ("V".into(), var),
        ],
    );
    check("batch_norm", &cpu, &gpu);
}

#[test]
fn gpu_softmax_parity() {
    let x = ramp(&[2, 5, 3], 0.2, 1.5);
    let softmax = tpt_cv_dnn::ops::Softmax::new(&[attr_i("axis", 1)]);
    let (cpu, gpu) = run_single(Box::new(softmax), &[("X".into(), x)]);
    check("softmax", &cpu, &gpu);
}
