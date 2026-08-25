# tpt-cv-dnn

A clean-room ONNX inference runtime for the
[`tpt-cv`](https://github.com/tpt-solutions/tpt-cv) computer-vision framework.

`100% pure Rust`, `no_std`-capable, **zero** `protobuf` / `onnx` FFI, MIT **or**
Apache-2.0. Runs a pragmatic subset of the ONNX operator set with a CPU/SIMD
kernel backend and an optional `wgpu` GPU compute backend. Built on
[`tpt-cv-core`](../tpt-cv-core).

## Why

Running neural networks shouldn't mean linking a multi-megabyte C++ runtime.
`tpt-cv-dnn` parses the ONNX wire format by hand (varint + length-delimited
fields, no `protobuf` dependency) and executes a small, well-defined operator
subset through a pluggable backend trait — so the same model runs on a server
(CPU/SIMD) or in the browser (`wgpu`).

## Features

| Feature     | Default | Description                                                        |
|-------------|---------|--------------------------------------------------------------------|
| `std`       | yes     | `Session::from_file` and `std::error::Error` support.              |
| `alloc`     | yes     | Owned model/compute buffers.                                       |
| `cpu`       | yes     | CPU/SIMD inference kernels.                                        |
| `portable-simd` | no  | Nightly-only SIMD fast path; scalar fallback always present.       |
| `gpu`       | no      | Enables the uniform `WgpuBackend` selection API.                   |
| `real-gpu`  | no      | Links `wgpu` + `pollster` and dispatches real compute-shader kernels. |

## Quick start

```rust
use tpt_cv_dnn::{Session, Tensor, DataType};

// Construct a tensor directly (the runtime stores activations as f32).
let input = Tensor::from_data(DataType::Float, &[1, 3, 224, 224], {
    let mut v = vec![0.0f32; 1 * 3 * 224 * 224];
    v[0] = 1.0;
    v
}).unwrap();
assert_eq!(input.numel(), 1 * 3 * 224 * 224);

// Load and run an ONNX model (requires the `std` feature for file I/O).
#[cfg(feature = "std")]
fn run_model(path: &str) -> tpt_cv_dnn::Result<Vec<Tensor>> {
    let session = Session::from_file(path)?;
    let name = session.input_names()[0].clone();
    let outputs = session.run(&[(name, input.clone())])?;
    Ok(outputs)
}
```

## What's inside

### `onnx` — clean-room protobuf decoder

A dependency-free decoder for the `ModelProto` / `GraphProto` / `NodeProto` /
`TensorProto` / `AttributeProto` messages this runtime needs. Only `raw_data`
(little-endian) and `float_data` tensor payloads are materialized; weights are
almost always stored that way by exporters. Adversarial/truncated bytes surface
as `Err`, never as a panic or UB.

### `tensor` — N-dimensional tensors

Dense, C-contiguous `f32` tensors with an explicit shape and an ONNX element
type tag (`DataType`). Supports `reshape` (with `-1` inference), `transpose`,
NCHW↔NHWC layout conversion, and `max_abs_diff` for parity testing.

### `ops` — operator kernels

A pragmatic ONNX subset, implemented CPU-first with an optional `portable-simd`
fast path: activations (`Relu`, `LeakyRelu`, `Sigmoid`, plus a shared unary
kernel for `Neg`, `Abs`, `Tanh`, `Elu`, `Selu`, `Celu`, `HardSigmoid`,
`Softplus`, `Softsign`, `ThresholdedRelu`, `Gelu`; `PRelu` with broadcastable
slopes), `Conv` (groups, dilation, pads, `auto_pad`), `MaxPool` /
`AveragePool`, `BatchNormalization` / `LayerNormalization` /
`InstanceNormalization` / `GroupNormalization` / `LRN`, `Gemm`, `MatMul`,
`MatMulInteger`, `Softmax`, `Pow`, reductions (`ReduceSum`/`Mean`/`Max`/`Min`/
`Prod` with `axes`/`keepdims`/`noop_with_empty_axes`), shape/tensor ops
(`Reshape`, `Transpose`, `Concat`, `Slice`, `Tile`, `Expand`,
`ConstantOfShape`, `Range`, `ScatterElements`, `Gather`), `Resize`
(nearest/linear), `NonMaxSuppression`, INT8 quantization ops, control flow
(`If`/`Loop`/`Scan`), and recurrent ops (`RNN`/`GRU`/`LSTM`). Each kernel implements the `Operator`
trait (compute + static shape inference; runtime-shaped nodes resolve outputs
per node in the executor) so the graph executor treats them uniformly.

### `ops_control` / `ops_recurrent` — control flow & recurrence

`If`, `Loop`, and `Scan` carry nested sub-graphs in their attributes; these are
compiled to `Graph`s at model-build time and executed on CPU at run time via a
dynamic-output path (loop trip counts are capped so malformed models surface as
errors rather than hangs or panics). `RNN`, `GRU`, and `LSTM` implement the
ONNX recurrent family over `[seq_length, batch_size, ...]` inputs with forward,
reverse, and bidirectional traversal, ONNX-default gate activations, GRU
`reset_after` bias layouts, both `linear_before_reset` variants, and optional
LSTM peepholes.

### `attention` — transformer primitives

`scaled_dot_product_attention` (batched, numerically stable row softmax) and
`multi_head_attention` (QKV/output projections with optional biases) built from
the runtime's own kernels — a CPU reference path for ViT/DETR-class graphs that
decompose attention into primitive ops.

### `graph` — the inference graph

`Graph` holds nodes, initializers, and I/O names, topologically orders them
(Kahn), and executes on CPU via a shared `execute_with` driver that the GPU
backend reuses (differing only in how each node is computed).

### `backend` — compute backends

`Backend` is a `Send + Sync` trait; `CpuBackend` runs the graph directly, and
`WgpuBackend` (feature `gpu`) dispatches compute-shader kernels, falling back
to CPU for unsupported operators. `select_backend` picks the best available
device.

```rust
use tpt_cv_dnn::{Session, CpuBackend};

// Force a specific backend instead of letting `select_backend` decide.
let bytes: &[u8] = &[]; // real model bytes go here
# let _ = (bytes, CpuBackend::new());
// let session = Session::from_bytes_with_backend(bytes, Box::new(CpuBackend::new()))?;
```

### `error` — `DnnError`

A single error enum covering invalid models, unsupported operators,
shape mismatches, inference failures, and device errors — implements
`std::error::Error` under the `std` feature.

## Supported operators

| Op                  | Notes                                              |
|---------------------|----------------------------------------------------|
| `Relu` / `LeakyRelu` / `Sigmoid` + unary activations | `Tanh`, `Elu`, `Selu`, `Celu`, `HardSigmoid`, `Softplus`, `Softsign`, `ThresholdedRelu`, `Gelu`; `PRelu` |
| `Conv`              | NCHW, groups, dilation, `auto_pad`, optional bias |
| `ConvTranspose`     | NCHW, strides/pads/output-shape variants           |
| `MaxPool` / `AveragePool` | NCHW, `ceil_mode`                      |
| `BatchNormalization` / `LayerNormalization` / `InstanceNormalization` / `GroupNormalization` / `LRN` | inference mode |
| `Gemm` / `MatMul` / `MatMulInteger` | `transA/B`, numpy broadcast; integer matmul with per-row/column zero points |
| `Softmax`           | axis-aware                                         |
| `Reshape` / `Transpose` / `Concat` / `Slice` / `Tile` / `Expand` / `ConstantOfShape` / `Range` / `ScatterElements` / `Gather` | shape & tensor manipulation |
| `ReduceSum` / `ReduceMean` / `ReduceMax` / `ReduceMin` / `ReduceProd` | axes/`keepdims`/`noop_with_empty_axes` |
| `If` / `Loop` / `Scan` | nested sub-graphs, dynamic-output execution      |
| `RNN` / `GRU` / `LSTM` | forward/reverse/bidirectional, peepholes (LSTM) |
| `QuantizeLinear` / `DequantizeLinear` / `QLinearConv` | INT8, per-axis scales, groups |
| `Resize`            | nearest / linear, `scales` or `sizes`              |
| `NonMaxSuppression` | detection post-processing                          |

## `no_std` / embedded: GPU-free INT8 inference

The CPU kernel backend builds `no_std` (`alloc` + `cpu`, no `std`, no `wgpu`),
verified on `thumbv7em-none-eabihf` (ARM Cortex-M4F):

```sh
cargo build -p tpt-cv-dnn --no-default-features --features alloc,cpu \
    --target thumbv7em-none-eabihf
```

Combined with `QuantizeLinear` / `DequantizeLinear` / `QLinearConv`, this gives
a fully-quantized INT8 model an inference path that never links `wgpu` or
`std` — the same operator subset that runs on a server or in the browser also
runs on a microcontroller. `f32::sqrt`/`exp`/`tanh`/`powf`/etc., which need
`std` on this target, are routed through the `no_std`-compatible `libm` crate.

## License

Dual-licensed under MIT OR Apache-2.0. Copyright (c) 2026 TPT Solutions.
See [LICENSE-MIT](../LICENSE-MIT) and [LICENSE-APACHE](../LICENSE-APACHE).
