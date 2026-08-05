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

## Commands

See `AGENTS.md` for the full command list. The essentials:

```sh
cargo build --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
```

## Progress tracking

Update `todo.md` as items are completed (mark `[x]`). Keep the Changelog in sync with
user-visible changes.

## Git

Commit messages are written as if authored by the user. Never add AI-attribution
trailers such as `Co-Authored-By`.
