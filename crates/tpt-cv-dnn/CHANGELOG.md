# Changelog

All notable changes to `tpt-cv-dnn` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-08-26

### Added
- `ops`: 3-D convolution — `Conv` accepts rank-5 NCDHW inputs with 3-D
  kernels/strides/pads/dilations and groups; the GPU backend falls back to
  CPU for rank-5 tensors.
- `ops_recurrent`: `RNN`, `GRU`, and `LSTM` over `[seq, batch, ...]` with
  forward/reverse/bidirectional traversal, LSTM peepholes + `input_forget`,
  and GRU `linear_before_reset` (exporter-standard `[D, 6H]` bias layout).
- `ops_control`: `If`, `Loop`, and `Scan` control flow, compiling nested
  sub-graphs at build time and executing them via a dynamic-output path in
  the graph executor; `Loop` trip counts are capped for malformed-model
  safety. The ONNX attribute parser now decodes nested graph attributes
  (`g`/`graphs`) needed by these operators.
- `ops`: `MatMulInteger` (scalar/per-row/per-column zero points), per-axis
  (channel-wise) scales/zero points for `QuantizeLinear`/`DequantizeLinear`,
  and grouped `QLinearConv` with per-axis output scales.

### Fixed
- `backend::wgpu_real::WgpuBackend` cache locks now use poison-tolerant
  `unwrap_or_else(|e| e.into_inner())` instead of `.unwrap()`/`.expect()`,
  and `dispatch_cached` returns `Result` propagated through `run_node`, so a
  prior GPU dispatch panic can no longer poison-panic subsequent runs.

### Added
- `attention`: transformer attention primitives — `scaled_dot_product_attention`
  (batched, numerically stable row softmax, `softmax(QK^T/sqrt(d_k))V`) and
  `multi_head_attention` (QKV/output projections with optional biases, head
  split/merge), giving ViT/DETR-class models a CPU reference path built from
  the runtime's own kernels.
- `ops`: `LayerNormalization` (opset-17 semantics: `axis`, `epsilon`, optional
  bias), `InstanceNormalization`, `GroupNormalization` (`num_groups`), and
  `LRN` (across-channels).
- `ops`: broadcasted elementwise `Pow`; unary elementwise ops and activations
  `Neg`, `Abs`, `Tanh`, `Elu`, `Selu`, `Celu`, `HardSigmoid`, `Softplus`,
  `Softsign`, `ThresholdedRelu`, `Gelu` (tanh approximation) via a shared
  parameterized unary kernel; `PRelu` with a broadcastable per-channel slope.
- `ops`: reductions `ReduceMax`/`ReduceMin`/`ReduceProd` sharing the existing
  axes/`keepdims`/`noop_with_empty_axes` machinery.
- `ops`: shape/tensor-manipulation ops `Tile`, `Expand`, `ConstantOfShape`
  (tensor or float attribute value), `Range`, and `ScatterElements` (legacy
  `Scatter` alias; any-rank indices, negative indices, `reduction`
  none/add/mul). Their runtime-dependent output shapes are resolved per node by
  the graph executor like `Reshape`/`Slice`/`Resize`.
- `no_std`, GPU-free INT8 inference path: `cargo build -p tpt-cv-dnn
  --no-default-features --features alloc,cpu` now builds for
  `thumbv7em-none-eabihf`, so `QuantizeLinear`/`DequantizeLinear`/`QLinearConv`
  models can run on microcontrollers without `wgpu`. CPU kernels' std-only
  float methods now route through `libm`.
- `onnx`: clean-room, dependency-free ONNX protobuf decoder (`parse_model`)
  for the model/graph/node/tensor/attribute messages needed by the runtime.
- `tensor`: dense C-contiguous `f32` `Tensor` with `reshape`, `transpose`,
  NCHW↔NHWC conversion, and `DataType` tagging.
- `ops`: operator kernels for `Relu`, `LeakyRelu`, `Sigmoid`, `Conv`,
  `MaxPool`/`AveragePool`, `BatchNormalization`, `Gemm`, `MatMul`, `Softmax`,
  `Reshape`, `Transpose`, `Concat`, `Slice`, `Resize`, `NonMaxSuppression`,
  each implementing the `Operator` trait.
- `graph`: compiled `Graph` with Kahn topological ordering and a shared
  `execute_with` driver used by every backend.
- `backend`: `Backend` trait, `CpuBackend`, and `WgpuBackend` (feature `gpu`,
  real dispatch under `real-gpu`) with `select_backend` auto-selection.
- `session`: `Session` loader (`from_bytes`, `from_file`, `from_model`) and
  name-keyed `run`.
- `error`: `DnnError` covering invalid models, unsupported ops, shape
  mismatches, and device errors.
- `no_std` support (default `std` + `alloc` + `cpu`); scalar fallback for the
  `portable-simd` feature.
- `bridge`: `Image<T>` (from `tpt-cv-core`) ↔ NCHW/NHWC `Tensor` conversion,
  zero-copy where layout permits.
- `benchmark`: CPU-vs-GPU backend timing harness, plus a `conv` bench.
- `ops`: standalone elementwise `Add`/`Sub`/`Mul`/`Div`/`Min`/`Max` with
  multidirectional broadcasting, and standalone `Clip`.
- `ops`: `ConvTranspose` (2-D transposed convolution: strides/pads/dilations/
  groups/`output_padding`, scatter-accumulation kernel).
- `ops`: reduction ops `ReduceMean`/`ReduceSum` and a dedicated NCHW
  `GlobalAveragePool`.
- `ops`: shape/tensor-manipulation ops `Gather`, `Squeeze`/`Unsqueeze`,
  `Flatten`, `Split`, `Cast`, `Shape`.
- `ops`: quantization — `QuantizeLinear`/`DequantizeLinear` (scalar-scale u8/
  i8) and `QLinearConv` (NCHW rank-4, 2-D kernels, integer accumulation with
  round-ties-even requantization); the ONNX parser now decodes `raw_data` per
  declared dtype (u8/i8/i16/i32/i64/double/f16) instead of assuming f32.
- `examples/run_model.rs`: load a real exported ONNX file (`tiny_cnn.onnx`)
  through `Session` end-to-end.
