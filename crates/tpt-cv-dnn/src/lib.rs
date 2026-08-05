// SPDX-License-Identifier: MIT OR Apache-2.0

//! `tpt-cv-dnn` — a clean-room ONNX inference runtime.
//!
//! Implements a pragmatic subset of the ONNX operator set with a CPU/SIMD kernel
//! backend and an optional `wgpu` GPU compute backend. See
//! `docs/adr/0001-spec-clarifications.md`.

#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;
