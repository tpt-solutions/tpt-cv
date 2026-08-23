---
name: Bug report
about: Report a correctness bug, build failure, or documentation error
title: ''
labels: ['bug']
assignees: []
---

**Summary**
A clear, concise description of the problem.

**Reproduction**
Minimal code, command line, or ONNX fixture that triggers the issue:

```rust
// minimal reproducer
```

**Expected vs. actual**
What you expected to happen, and what actually happened (include panics,
wrong numeric outputs with tolerances, or error messages).

**Environment**
- OS / target (native, wasm32-unknown-unknown, thumbv7em-none-eabihf, ...):
- Rust version (`rustc -V`):
- Crate versions (`cargo tree -p tpt-cv-core | head -3`):
- Feature flags enabled:

**Additional context**
Logs, screenshots, or links to related issues.
