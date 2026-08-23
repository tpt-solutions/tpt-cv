# ONNX Operator / Opset Coverage & Gaps

This document tracks the operator subset implemented by the clean-room
`tpt-cv-dnn` ONNX runtime (`crates/tpt-cv-dnn`), and the known gaps versus the
full ONNX operator set. It is the "document known operator/opset gaps" item
from `todo.md` Phase 3.

Scope note: per `docs/adr/0001-spec-clarifications.md`, the runtime is
**clean-room** (no `onnxruntime` FFI) and scoped to a *pragmatic operator
subset* — enough for common detection/segmentation/lightweight-classification
model parity — not the full ONNX opset. Coverage is validated against
hand-computed reference outputs (`crates/tpt-cv-dnn/src/ops.rs` `tests` module)
and end-to-end constructed graphs (`crates/tpt-cv-dnn/tests/end_to_end.rs`).

## Supported operators

| Operator | Notes |
| --- | --- |
| `Conv` | Strided/dilated/grouped convolution; auto-padding. |
| `Gemm` / `MatMul` | GEMM with optional transposes/bias; batched MatMul. |
| `Relu` | |
| `LeakyRelu` | |
| `Sigmoid` | |
| `BatchNormalization` | Inference-mode (uses computed running stats). |
| `MaxPool` / `AveragePool` | With strides/pads; global pooling via full-kernel shapes. |
| `Concat` | Axis concat. |
| `Reshape` | |
| `Transpose` | Perm-based. |
| `Slice` | Starts/ends/axes/steps. |
| `Softmax` | Axis softmax. |
| `Resize` | Nearest / linear up/down sampling. |
| `NonMaxSuppression` | Post-processing for detection heads. |
| `ConvTranspose` | 2-D transposed convolution; strides/pads/dilations/groups/output_padding. |
| `Add` / `Sub` / `Mul` / `Div` | Standalone broadcasted elementwise ops. |
| `Min` / `Max` | Standalone broadcasted elementwise ops. |
| `Clip` | Runtime min/max inputs (opset 11+) or attributes (older opsets). |
| `ReduceSum` / `ReduceMean` | Axes input (opset 13) or attribute; `keepdims`, `noop_with_empty_axes`. |
| `GlobalAveragePool` | NCHW spatial mean. |
| `Shape` | Dims as a 1-D tensor. |
| `Gather` | 1-D index tensors, negative indices, any axis. |
| `Squeeze` / `Unsqueeze` | Axes input (opset 13) or attribute; negative axes. |
| `Flatten` | Axis-based 2-D reshape. |
| `Split` | Equal parts via `num_outputs`, or explicit sizes (`split` input/attr). |
| `Cast` | Dtype retag; truncation for integer targets. |
| `QuantizeLinear` / `DequantizeLinear` | Scalar scale; u8/i8 zero points. CPU backend only. |
| `QLinearConv` | INT8 conv: NCHW rank-4, 2-D kernels, explicit pads, dilation, optional bias; i64 accumulation + round-ties-even requantization. `group = 1`, `auto_pad` NOTSET only. CPU backend only. |


All of the above have CPU/SIMD kernels; a subset
(`Conv`, `MatMul`/`Gemm`, `Relu`/`LeakyRelu`/`Sigmoid`, `MaxPool`/`AveragePool`,
`BatchNormalization`, `Softmax`) additionally have `wgpu` WGSL compute
implementations. Operators without a GPU kernel fall back to CPU and re-upload
so the GPU path always agrees with CPU.

Shape inference (`Operator::infer` + `Graph::node_shapes`) is implemented across
the supported subset, and graph execution uses a Kahn topological sort
(`crates/tpt-cv-dnn/src/graph.rs`).

## Known gaps (not yet implemented)

These are common in modern detection/segmentation/classification backbones and
are the most likely to block a real exported model:

**Element-wise / arithmetic**
- `Pow`, `Neg`, `Abs` (`Add`, `Sub`, `Mul`, `Div`, `Clip`, `Min`, `Max` are now
  implemented as standalone broadcasted nodes).

**Reductions**
- `ReduceMax`, `ReduceMin`, `ReduceProd` (`ReduceMean`, `ReduceSum`,
  `GlobalAveragePool` are now implemented).

**Shape / tensor manipulation**
- `Scatter`/`ScatterElements`, `Tile`, `Expand`, `ConstantOfShape`, `Range`
  (`Gather`, `Unsqueeze`, `Squeeze`, `Flatten`, `Split`, `Cast`, `Shape` are
  now implemented).

**Normalization**
- `InstanceNormalization`, `LayerNormalization`, `GroupNormalization`,
  `LRN`.

**Activations**
- `Tanh`, `HardSigmoid`, `Elu`, `Selu`, `Celu`, `Gelu`, `Softplus`,
  `Softsign`, `ThresholdedRelu`, `PRelu` (channel-wise).

**Convolution family**
- `DepthwiseConv` (expressible via `Conv` `group`, so partially covered),
- 3D convolutions.


**Pooling / sampling**
- `ROIPool`, `MaxRoiPool`, `AveragePool` with `ceil_mode` corner cases,
- `Upsample` alias of `Resize` (aliasing not yet recognised by the parser).

**Recurrent / dynamic**
- `LSTM`, `GRU`, `RNN` — no recurrent support; models with control flow are
  out of scope for the MVP runtime.

**Control flow / higher-order**
- `If`, `Loop`, `Scan`, `Sequence*` ops — no dynamic control flow.

**Quantization**
- `MatMulInteger`, `ConvInteger`; per-axis (channel-wise) scales for
  `QuantizeLinear`/`DequantizeLinear`; grouped `QLinearConv`; `auto_pad`
  modes other than NOTSET for `QLinearConv`. (`QLinearConv`,
  `DequantizeLinear`, `QuantizeLinear` with scalar scales are now
  implemented — see `crates/tpt-cv-dnn/tests/model_zoo.rs`.)


**Opset versions**
- Coverage targets opset **~7–13** shape/semantics. Newer per-op attribute
  variants (e.g. `Resize` coordinate_transformation_mode choices, `Slice`
  clamping semantics, `BatchNormalization` training mode) are only partially
  honoured. Unknown attribute values are currently ignored or defaulted rather
  than rejected.

## How gaps are surfaced

An unsupported operator type causes the parser/graph builder to return an
`Error::UnsupportedOperator` rather than panic. Malformed protobuf input is
guaranteed non-panicking (see `fuzz/` targets `onnx_parser` and `onnx_session`).

## What would close the remaining parity items in `todo.md`

The "side-by-side parity vs. OpenCV/`onnxruntime`" milestone and the
"export a real ONNX model" items are blocked only on **external artifacts** (a
real exported `.onnx` model + a reference runtime), not on runtime mechanics —
`Session::from_bytes` → parse → build → execute is implemented and fuzz-tested.
Once a real model is available, the gap list above is the triage checklist for
getting it to run: most common YOLO-tiny / MobileNet-SSD variants need only
`Conv`, `BatchNormalization`, `Relu`/Leaky, `MaxPool`, `Concat`, `Reshape`,
`Transpose`, `Slice`, `Softmax`, and `NonMaxSuppression` — all already present —
so a first real parity run is expected to need only `Resize`/elementwise glue
and possibly `ConvTranspose` for fully-convolutional decoders.
