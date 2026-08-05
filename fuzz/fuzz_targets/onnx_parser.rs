// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

//! Fuzz target for the clean-room ONNX protobuf parser. Malformed or
//! adversarial model bytes must surface as a `DnnError`, never panic, UB, or
//! read out of bounds. This guards the trust boundary where untrusted `.onnx`
//! files enter `tpt-cv-dnn`.

use libfuzzer_sys::fuzz_target;
use tpt_cv_dnn::onnx::parse_model;

fuzz_target!(|data: &[u8]| {
    // parse_model must always return a Result; it must never panic.
    let _ = parse_model(data);
});
