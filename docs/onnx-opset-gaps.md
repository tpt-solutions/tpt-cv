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
| `Conv` | Strided/dilated/grouped convolution; auto-padding; **2-D (NCHW) and 3-D (NCDHW, rank-5)**. |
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
| `Pow` | Broadcasted elementwise power. |
| `Neg` / `Abs` | Unary elementwise ops. |
| `Tanh` / `Elu` / `Selu` / `Celu` / `HardSigmoid` / `Softplus` / `Softsign` / `ThresholdedRelu` / `Gelu` / `PRelu` | Activation set (`Gelu` uses the tanh approximation; `PRelu` takes a broadcastable per-channel slope input). |
| `Clip` | Runtime min/max inputs (opset 11+) or attributes (older opsets). |
| `ReduceSum` / `ReduceMean` / `ReduceMax` / `ReduceMin` / `ReduceProd` | Axes input (opset 13) or attribute; `keepdims`, `noop_with_empty_axes`. |
| `GlobalAveragePool` | NCHW spatial mean. |
| `LayerNormalization` | Opset-17 semantics: `axis`, `epsilon`, optional bias. |
| `InstanceNormalization` / `GroupNormalization` / `LRN` | NCHW normalization ops (`GroupNormalization` via `num_groups`; `LRN` across-channels). |
| `Shape` | Dims as a 1-D tensor. |
| `Gather` | 1-D index tensors, negative indices, any axis. |
| `Squeeze` / `Unsqueeze` | Axes input (opset 13) or attribute; negative axes. |
| `Flatten` | Axis-based 2-D reshape. |
| `Split` | Equal parts via `num_outputs`, or explicit sizes (`split` input/attr). |
| `Cast` | Dtype retag; truncation for integer targets. |
| `Tile` / `Expand` / `ConstantOfShape` / `Range` | Shape-dependent outputs resolved from runtime inputs by the graph executor. |
| `ScatterElements` (alias `Scatter`) | Any-rank indices along `axis`; negative indices; `reduction` none/add/mul. |
| `QuantizeLinear` / `DequantizeLinear` | Scalar or per-axis (channel-wise) scales (`axis`, default 1); u8/i8 zero points. CPU backend only. |
| `QLinearConv` | INT8 conv: NCHW rank-4, 2-D kernels, explicit pads, dilation, optional bias, **grouped conv**, **per-axis `y_scale`/`y_zero_point`**; i64 accumulation + round-ties-even requantization. `auto_pad` NOTSET only. CPU backend only. |
| `MatMulInteger` | u8/i8 integer matrix multiply with scalar or per-row/per-column zero points; i32 result stored in the f32 activation buffer. CPU backend only. |
| `RNN` / `GRU` / `LSTM` | Forward/reverse/bidirectional over `[seq, batch, ...]`; `Sigmoid`/`Tanh`/`Relu` gate activations; GRU bias `[D, 6H]` (`reset_after = 1`) with both `linear_before_reset` values; LSTM bias `[D, 8H]`, optional peepholes `P`, `input_forget`. CPU backend only. |
| `If` / `Loop` / `Scan` | Control flow via nested sub-graphs (`then_branch`/`else_branch`/`body`). Sub-graphs are compiled at build time and executed on CPU at run time; output shapes are resolved dynamically. `Loop` trip counts are capped to guard against malformed models. CPU backend only. |


All of the above have CPU/SIMD kernels; a subset
(`Conv`, `MatMul`/`Gemm`, `Relu`/`LeakyRelu`/`Sigmoid`, `MaxPool`/`AveragePool`,
`BatchNormalization`, `Softmax`) additionally have `wgpu` WGSL compute
implementations. Operators without a GPU kernel fall back to CPU and re-upload
so the GPU path always agrees with CPU.

Shape inference (`Operator::infer` + `Graph::node_shapes`) is implemented across
the supported subset, and graph execution uses a Kahn topological sort
(`crates/tpt-cv-dnn/src/graph.rs`). Operators whose output shape depends on
runtime integer tensors (`Reshape`, `Slice`, `Resize`, `Tile`, `Expand`,
`ConstantOfShape`, `Range`) are resolved per-node by the executor.

Transformer support: beyond the graph operators above, the
`attention` module (`crates/tpt-cv-dnn/src/attention.rs`) provides
`scaled_dot_product_attention` (batched, numerically stable row softmax) and a
conventional `multi_head_attention` block (QKV/output projections with optional
biases, head split/merge), giving ViT/DETR-class models an independent CPU
reference path built from the runtime's own kernels.

## Known gaps (not yet implemented)

These are common in modern detection/segmentation/classification backbones and
are the most likely to block a real exported model:

**Element-wise / arithmetic**
- (none remaining in the pragmatic subset; `Add`/`Sub`/`Mul`/`Div`/`Min`/`Max`
  `Pow`/`Neg`/`Abs` are implemented.)

**Reductions**
- (none remaining; `ReduceSum`/`ReduceMean`/`ReduceMax`/`ReduceMin`/`ReduceProd`
  and `GlobalAveragePool` are implemented.)

**Shape / tensor manipulation**
- `ScatterND`; `GatherElements`/`GatherND`; `NonZero`; `TopK`
  (`Tile`, `Expand`, `ConstantOfShape`, `Range`, `ScatterElements`,
  `Gather`, `Unsqueeze`, `Squeeze`, `Flatten`, `Split`, `Cast`, `Shape` are
  now implemented).

**Normalization**
- (none remaining; `BatchNormalization`, `InstanceNormalization`,
  `LayerNormalization`, `GroupNormalization`, `LRN` are implemented.)

**Activations**
- `Erf`-based exact `Gelu` variant (`Gelu` currently uses the tanh
  approximation); `HardSwish`, `Mish`, `LeakyRelu` parameter validation.
  (`Tanh`, `Elu`, `Selu`, `Celu`, `HardSigmoid`, `Softplus`, `Softsign`,
  `ThresholdedRelu`, `PRelu` are now implemented.)

**Convolution family**
- `DepthwiseConv` (expressible via `Conv` `group`, so partially covered).
  (3-D convolutions are now implemented — `Conv` accepts rank-5 NCDHW
  inputs with 3-D kernels/strides/pads/dilations.)


**Pooling / sampling**
- `ROIPool`, `MaxRoiPool`, `AveragePool` with `ceil_mode` corner cases,
- `Upsample` alias of `Resize` (aliasing not yet recognised by the parser).

**Recurrent / dynamic**
- (`RNN`, `GRU`, `LSTM` are now implemented — see
  `crates/tpt-cv-dnn/tests/new_ops.rs`. Not yet supported: custom activation
  variants beyond `Sigmoid`/`Tanh`/`Relu`, `sequence_lens` trimming, GRU
  `reset_after = 0` bias layouts.)

**Control flow / higher-order**
- (`If`, `Loop`, `Scan` are now implemented via nested sub-graphs — see
  `crates/tpt-cv-dnn/tests/new_ops.rs`. Still missing: `Sequence*` ops,
  optional-input bodies that omit carried variables.)

**Quantization**
- `ConvInteger`; per-axis scales for the `QLinearConv` weight operand;
  `auto_pad` modes other than NOTSET for `QLinearConv`.
  (`MatMulInteger`, per-axis `QuantizeLinear`/`DequantizeLinear` scales, and
  grouped `QLinearConv` with per-axis `y_scale`/`y_zero_point` are now
  implemented.)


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
