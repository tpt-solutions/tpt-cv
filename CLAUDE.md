# CLAUDE.md

Project-specific context for Claude Code sessions.

## Repository layout

```
Cargo.toml            # Cargo workspace (5 published crates + 2 demos)
crates/               # tpt-cv-core, -filter, -feature, -geo, -dnn
demos/                # document-scanner-wasm (MVP1), defect-inspector (MVP2)
docs/adr/             # Architecture Decision Records
todo.md               # Phased task list (source of truth for progress)
spec.txt              # Original design document
```

## Key context

- Dual-licensed MIT OR Apache-2.0, copyright TPT Solutions. Zero GPL.
- This is a pure-Rust, no-FFI project. No `onnxruntime`, no OpenCV bindings.
- `tpt-cv-dnn` talks directly to `wgpu`; there is no `spark` dependency.
- MVP2 runs against simulated/recorded image streams, not real camera SDKs.

## Progress tracking

`tpt-cv` is feature-complete: all five core crates and both demos are implemented and
pass `cargo test` / `cargo clippy` / `cargo doc`. Remaining work is external/publishing
(crates.io release, `v1.0.0` tag, Pages deploys) — see `todo.md` Phase 4 blocked items.

Update `todo.md` as items are completed (mark `[x]`). Keep the Changelog in sync with
user-visible changes.

## Building & verification

See `AGENTS.md` for the full command list. The essentials:

```sh
cargo build --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo doc --no-deps --workspace
```

`tpt-cv-dnn`'s ONNX parser must stay panic-free on malformed input; run
`cargo +nightly fuzz run onnx_parser` after parser changes.

## Git

Commit messages are written as if authored by the user. Never add AI-attribution
trailers such as `Co-Authored-By`.
