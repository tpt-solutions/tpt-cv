// SPDX-License-Identifier: MIT OR Apache-2.0

//! Throughput benchmark for the DNN convolution operator, plus an optional
//! CPU-vs-GPU comparison when the `gpu` feature is enabled.
//!
//! Run with `cargo bench --bench conv -p tpt-cv-dnn`.

use std::hint::black_box;
use std::time::Instant;

use tpt_cv_dnn::ops::{Conv, Operator};
use tpt_cv_dnn::tensor::{DataType, Tensor};

const N: usize = 1;
const C_IN: usize = 3;
const C_OUT: usize = 8;
const H: usize = 224;
const W: usize = 224;
const K: usize = 3;
const REPEAT: u32 = 10;

fn build_conv() -> Conv {
    let attrs = vec![tpt_cv_dnn::onnx::Attribute {
        name: "kernel_shape".into(),
        i: 0,
        f: 0.0,
        s: String::new(),
        ints: vec![K as i64, K as i64],
        floats: vec![],
        tensor: None,
        graph: None,
    }];
    Conv::new(&attrs).expect("conv attrs")
}

fn main() {
    let conv = build_conv();
    let mut x = Tensor::new(DataType::Float, &[N, C_IN, H, W]);
    for v in x.data_mut().iter_mut() {
        *v = (fastrand() - 0.5) * 2.0;
    }
    let mut w = Tensor::new(DataType::Float, &[C_OUT, C_IN, K, K]);
    for v in w.data_mut().iter_mut() {
        *v = (fastrand() - 0.5) * 2.0;
    }
    let out = Tensor::new(DataType::Float, &[N, C_OUT, H - K + 1, W - K + 1]);

    let start = Instant::now();
    for _ in 0..REPEAT {
        let r = conv.run(&[&x, &w], &mut [out.clone()]);
        black_box(r).expect("conv run");
    }
    let elapsed = start.elapsed();
    let ms = elapsed.as_secs_f64() * 1000.0 / REPEAT as f64;
    let mpx = (N * C_OUT * (H - K + 1) * (W - K + 1)) as f64 / 1e6;
    let mpps = mpx / (ms / 1000.0);
    println!("conv (CPU): {ms:.2} ms / call  ({mpps:.1} Mpixels/s)");

    #[cfg(feature = "gpu")]
    {
        // CPU-vs-GPU comparison through the session/backend harness.
        let (adapter, first_ms, steady_ms) = gpu_timings(&x, &w, conv.clone());
        let report =
            tpt_cv_dnn::benchmark::compare_backends_conv(&x, &w, conv).expect("gpu compare");
        println!(
            "conv (GPU {adapter}): first call {first_ms:.2} ms, steady median {steady_ms:.2} ms / call  max|CPU-GPU| = {:.2e}",
            report.max_diff
        );
    }
}

/// Times one conv graph on a fresh GPU backend. Returns the adapter name, the first call (which
/// includes pipeline setup) and the median of the following calls, in milliseconds.
#[cfg(feature = "gpu")]
fn gpu_timings(x: &Tensor, w: &Tensor, conv: Conv) -> (String, f64, f64) {
    use tpt_cv_dnn::backend::Backend;
    use tpt_cv_dnn::graph::{Graph, GraphNode};
    use tpt_cv_dnn::TptMatrixBackend;

    const CALLS: usize = 12;
    let graph = Graph {
        nodes: vec![GraphNode {
            op: Box::new(conv),
            inputs: vec!["X".into(), "W".into()],
            outputs: vec!["Y".into()],
        }],
        inputs: vec!["X".into()],
        outputs: vec!["Y".into()],
        initializers: Default::default(),
    };
    let gpu = TptMatrixBackend::try_new().expect("gpu backend");
    let inputs = [("X".to_string(), x.clone()), ("W".to_string(), w.clone())];
    let mut times = Vec::with_capacity(CALLS);
    for _ in 0..CALLS {
        let t = std::time::Instant::now();
        black_box(gpu.execute(&graph, &inputs).expect("gpu conv"));
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let first = times[0];
    let mut steady = times[2..].to_vec();
    steady.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
    (
        gpu.adapter_name().to_string(),
        first,
        steady[steady.len() / 2],
    )
}

/// Tiny deterministic PRNG so the bench needs no external crate.
fn fastrand() -> f32 {
    use std::cell::Cell;
    thread_local! {
        static S: Cell<u64> = const { Cell::new(0x9E3779B97F4A7C15) };
    }
    S.with(|s| {
        let mut x = s.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.set(x);
        ((x >> 40) as f32) / (1u64 << 24) as f32
    })
}
