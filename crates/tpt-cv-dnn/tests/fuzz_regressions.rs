// SPDX-License-Identifier: MIT OR Apache-2.0

//! Regression tests that replay the committed `fuzz/artifacts/` crash inputs
//! through the same code path as the `onnx_session` / `onnx_parser` fuzz
//! targets. These keep previously-fixed panics fixed without needing a
//! nightly toolchain or `cargo fuzz`.
//!
//! The contract under test: **arbitrary bytes must never panic**. Malformed
//! models must surface as `Err(DnnError)` from `Session::from_bytes` or
//! `Session::run`.

use std::path::{Path, PathBuf};

use tpt_cv_dnn::{DataType, Session, Tensor};

/// Directory holding a fuzz target's saved crash artifacts.
fn artifact_dir(target: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fuzz/artifacts")
        .join(target)
}

/// Every regular file in `dir` (crash artifacts are raw input bytes).
fn artifacts(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    files
}

/// The body of the `onnx_session` fuzz target, verbatim in behaviour.
fn replay_session(data: &[u8]) {
    if let Ok(session) = Session::from_bytes(data) {
        let _ = session.input_names();
        let _ = session.output_names();
        let inputs: Vec<(String, Tensor)> = session
            .input_names()
            .iter()
            .map(|name| (name.clone(), Tensor::new(DataType::Float, &[1, 3, 32, 32])))
            .collect();
        let _ = session.run(&inputs);
    }
}

#[test]
fn onnx_session_crash_artifacts_do_not_panic() {
    let dir = artifact_dir("onnx_session");
    for path in artifacts(&dir) {
        let data = std::fs::read(&path).expect("read artifact");
        replay_session(&data);
    }
}

#[test]
fn onnx_parser_crash_artifacts_do_not_panic() {
    let dir = artifact_dir("onnx_parser");
    for path in artifacts(&dir) {
        let data = std::fs::read(&path).expect("read artifact");
        let _ = tpt_cv_dnn::onnx::parse_model(&data);
    }
}
