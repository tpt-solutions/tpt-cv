# Changelog

All notable changes to `tpt-cv-dnn` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0]

### Added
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
