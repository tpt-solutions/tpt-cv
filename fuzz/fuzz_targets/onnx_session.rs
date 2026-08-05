// SPDX-License-Identifier: MIT OR Apache-2.0

#![no_main]

//! Fuzz target for full `Session` construction from raw bytes. Exercises the
//! parser -> graph IR -> shape inference path against adversarial input. The
//! `Session` API is the primary untrusted-input boundary for `tpt-cv-dnn`
//! (the WASM demo feeds it model bytes loaded from disk/network).
//!
//! Note: this target requires the `std` feature because `Session` owns
//! allocations. The MVP1 WASM-facing *frame-decode* boundary is a separate
//! concern (see `demos/document-scanner-wasm`); a tailored fuzz target for it
//! should be added once its decode entry point is factored into a `#[no_std]`
//! pure function.

use libfuzzer_sys::fuzz_target;
use tpt_cv_dnn::Session;

fuzz_target!(|data: &[u8]| {
    if let Ok(session) = Session::from_bytes(data) {
        // Even a successfully-parsed model must not panic on shape queries.
        let _ = session.input_names();
        let _ = session.output_names();
    }
});
