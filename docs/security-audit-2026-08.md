# Security Audit — 2026-08

**Scope.** A single-pass review of the `tpt-cv` workspace focused on the areas
called out in the Phase 5 stub-fix/audit follow-up: `unsafe` blocks, ONNX
operator/shape-inference behaviour on malformed input, the `wasm32` frame-size
check in the document-scanner demo, and wgpu buffer allocation inheriting
unvalidated shapes.

**Method.** Static reading of `tpt-cv-core/src/image.rs`,
`tpt-cv-dnn/src/ops.rs`, `tpt-cv-dnn/src/graph.rs`,
`tpt-cv-dnn/src/backend/wgpu_real.rs`, and
`demos/document-scanner-wasm/src/lib.rs`, cross-checked against the fuzz targets
in `fuzz/`. Build profile and `overflow-checks` defaults were read from the
workspace `Cargo.toml`.

**This document reports findings only.** Hardening `tpt-cv-dnn`/`tpt-cv-core`
internals and extending the `onnx_session` fuzz target to call `Session::run`
are tracked as follow-up recommendations in §6, not performed here.

---

## 1. `unsafe` block review

### 1.1 `tpt-cv-core::image::ImageBuf::as_bytes` — `image.rs:729`

```rust
let (prefix, bytes, suffix) = unsafe { self.data.align_to::<u8>() };
debug_assert!(prefix.is_empty() && suffix.is_empty());
bytes
```

`align_to::<u8>()` is sound only because `u8` has alignment 1, so the middle
slice always covers the whole allocation. The `debug_assert!` would catch a
non-empty `prefix`/`suffix` in debug builds, but in release builds a call with a
non-`u8` element type (the bound is `T: Sample`, not `T == u8`) would silently
return a truncated/shifted byte view with **no** panic.

- **Risk:** Low in practice (only ever called for `u8` buffers), but the API
  contract ("for u8-backed buffers") is not enforced by the type system. A
  future caller with `u16`/`f32` data would get a wrong slice.
- **Finding:** Latent soundness gap gated only by a `debug_assert!`.

### 1.2 `tpt-cv-dnn::backend::wgpu_real` — `wgpu_real.rs:82`, `wgpu_real.rs:109`

```rust
let bytes = unsafe { core::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
```

Both sites re-interpret an `f32` slice as raw bytes for `queue.write_buffer`.
`f32` has alignment 4 ≥ `u8` alignment 1, so the pointer/length are valid for a
`u8` view, and `len * 4` is the correct byte count. The cast itself is sound.

- **Finding:** Sound for the current call sites, but **undocumented** — the
  "this is safe because `f32` is 4 bytes and 4-aligned" assumption is implicit.
  `data.len() * 4` can also overflow `usize` on 32-bit targets for very large
  tensors; nothing guards against that.

---

## 2. ONNX operator / shape-inference on malformed input

The ONNX parser itself is hardened (no panics on malformed protobuf; see
`fuzz/onnx_parser`), but **shape inference and kernel execution are not
panic-free on adversarial or malformed models/inputs.**

### 2.1 `ops.rs` — `Conv` / `Pool` arithmetic

`Conv::infer` (`ops.rs:260`) and `Conv::run` (`ops.rs:273`) compute

```rust
let out_h = (hin + pt + pb - self.dilations[0] * (k_h - 1) - 1) / self.strides[0] + 1;
```

- **Underflow:** the subtracted term can exceed `hin + pt + pb`, producing a
  negative `usize` (panic / wraps under `overflow-checks = off`).
- **Division by zero:** `self.strides[0]` is taken from the parsed `strides`
  attribute (default `[1, 1]`). A model that exports `strides = [0, 0]` yields a
  `panic!("attempt to divide by zero")`.
- **Overflow:** `hin * c_in * ...` style products and `numel()` use default
  `usize` arithmetic. In the release profile `overflow-checks` is **not** set,
  so a shape product can wrap and produce a tiny buffer that is then indexed
  out-of-bounds, or a huge `Vec` allocation (OOM / DoS).

`Pool::infer` (`ops.rs:395`) has the same `out_h`/`out_w` division and
subtraction pattern with the same gaps.

### 2.2 `graph.rs::node_shapes` — unchecked indexing & `as usize` casts

`node_shapes` (`graph.rs:128`) builds output shapes from input tensors. In the
`Slice` branch it indexes `inputs[1]`, `inputs[2]`, `inputs[3]` guarded by
`inputs.len()` checks, but:

- `Resize` (`graph.rs:179`) and `Slice` (`graph.rs:133`, `:176`) convert model
  values with `(*a as f64 * *sc as f64).round() as usize` and `*v as usize`.
  Negative or `NaN`/`inf` floats (malformed model data) cast to `usize` become
  `0` or `usize::MAX`, producing degenerate or enormous shapes fed straight
  into allocation.
- `node_shapes` is recomputed from already-computed tensors; a single bad
  upstream shape propagates downstream unchecked.

### 2.3 Workspace `overflow-checks`

`Cargo.toml` defines `[profile.release]` with `lto`/`opt-level` but **no**
`overflow-checks = true`. So the arithmetic in §2.1–§2.2 is unchecked in the
shipped binary. (Debug builds catch overflows, which is why the fuzz corpus
mostly surfaces panics there rather than in release.)

---

## 3. `wasm32` frame-size check in the document-scanner demo

`demos/document-scanner-wasm/src/lib.rs:29` and `:211`:

```rust
if rgba_data.len() != width * height * 4 { ... }   // line 29 (guard)
let mut rgba = vec![0u8; width * height * 4];        // line 211 (alloc)
```

`width`/`height` originate from `getUserMedia` / the JS caller and are
`usize`. The multiplication `width * height * 4` is itself **unchecked**; if it
overflows, the comparison at line 29 cannot detect the mismatch (both sides wrap
identically) and the allocation at line 211 either OOMs or allocates a
wrong-sized buffer that is then written through the same unchecked product.
This is the exact boundary the fuzz work identified as needing a factored,
pure `#[no_std]` entry point before it can be fuzzed in isolation.

---

## 4. wgpu buffer allocation inheriting unvalidated shapes

In `wgpu_real.rs`, buffer sizes are derived from tensor `numel()` and shapes
that flow from (a) the parsed model and (b) caller-supplied inputs:

- `create_buffer` sizes come from `tensor.numel() * 4` style products — same
  overflow exposure as §2.1.
- A malformed/attacker-shaped model or input can therefore drive large GPU
  buffer allocations (`wgpu` device memory), an availability/DoS vector on the
  host GPU. There is no cap on maximum tensor dimensionality or element count
  before allocation.

---

## 5. Summary table

| # | Location | Issue | Severity |
|---|----------|-------|----------|
| 1.1 | `image.rs:729` | `as_bytes` soundness only enforced by `debug_assert!`; bound is `T: Sample` not `u8` | Low |
| 1.2 | `wgpu_real.rs:82,109` | Undocumented `from_raw_parts`; `len * 4` overflow on 32-bit | Low |
| 2.1 | `ops.rs:260,273,395` | `usize` underflow, div-by-zero on `strides=0`, product overflow | Medium |
| 2.2 | `graph.rs:128` | `as usize` casts of malformed floats → huge/zero shapes | Medium |
| 2.3 | `Cargo.toml` `[profile.release]` | `overflow-checks` not enabled → §2.1–§2.2 silently wrap in release | Medium |
| 3 | `document-scanner-wasm/src/lib.rs:29,211` | `width*height*4` unchecked; can't validate or allocates wrong size | Medium |
| 4 | `wgpu_real.rs` | Buffer sizes inherit unvalidated/overflowing shapes → GPU OOM | Medium |

---

## 6. Recommendations (not applied in this pass)

1. **Enable `overflow-checks = true`** in `[profile.release]` (or at least in
   CI release builds) so §2.1/§2.2/§4 overflows trap instead of wrapping.
2. **Replace raw `usize` arithmetic** in `ops.rs` (Conv/Pool `infer`/`run`) and
   `graph.rs::node_shapes` with `checked_*`/`saturating_*` and explicit
   validation (positive strides, `kernel ≤ dim + pad`, finite float shapes).
   Return `Err(DnnError::ShapeMismatch)` instead of panicking/dividing by zero.
3. **Cap tensor dimensionality** (e.g. max rank, max element count) at
   `Session`/`Graph` build time so malformed shapes cannot drive unbounded
   allocations on CPU **or** GPU.
4. **Tighten `as_bytes`** to a `u8`-only bound (marker/sealed trait) so the
   `align_to::<u8>()` soundness does not rest on a `debug_assert!`.
5. **Document the `wgpu_real.rs` casts** (why `f32 → u8` byte view is sound)
   and guard `len * 4` against overflow.
6. **Fix the `wasm32` size check** to validate `width`/`height` and use
   checked multiplication before allocating; factor the decode into a pure
   `#[no_std]` function and **extend the `onnx_session` fuzz target to call
   `Session::run`**, closing the gap noted in the Phase 5 audit item.

---

## 7. Status — recommendations applied (2026-08 hardening pass)

All six recommendations above were implemented and verified (`cargo build`,
`cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`,
`cargo fmt --all --check`, `cargo doc --no-deps --workspace`, and the
`wasm32-unknown-unknown` core/filter/geo build all pass):

1. `overflow-checks = true` added to `[profile.release]` in the workspace
   `Cargo.toml`.
2. `Conv`/`Pool` `infer`/`run` (`ops.rs`) now validate operator attributes at
   `build` time (kernel/strides/dilations > 0, `group` divides channels, weight
   shape matches, step ≠ 0) and compute output extents with `checked_*`
   arithmetic, returning `Err(DnnError::ShapeMismatch/ValueError)` on underflow,
   div-by-zero, or mismatch instead of panicking. `graph.rs::node_shapes`
   likewise validates `Reshape`/`Slice`/`Resize` casts (finite scales, step ≠ 0,
   resolved `-1` in `Reshape`) and rejects bad shapes.
3. `tensor.rs` adds `MAX_TENSOR_RANK` (16) and `MAX_TENSOR_ELEMENTS` (2²⁸)
   caps with a `validate_shape` helper; shapes are validated at
   `Graph::from_model` (initializers) and in every `node_shapes` output and
   operator `infer`. `MAX_TENSOR_ELEMENTS * 4` stays within `usize` even on
   32-bit targets.
4. `as_bytes` in `tpt-cv-core` is now bounded on a sealed `ByteRepr` marker
   trait implemented only for `u8` (`pixel.rs`), so non-byte element types
   cannot reach the `align_to::<u8>()` view.
5. `wgpu_real.rs` gained a module-level SAFETY note explaining the `f32 → u8`
   byte view, and every `len * 4` byte-size computation now uses
   `checked_mul(4)` (guarded by the §3 tensor-size caps).
6. `demos/document-scanner-wasm` validates `width`/`height` against a
   `MAX_FRAME_DIM` cap and uses checked multiplication before allocating, and
   the RGBA→grayscale path is factored into a pure, testable
   `decode_rgba_to_gray` function (with a unit test). The `onnx_session` fuzz
   target now drives `Session::run` with small well-formed inputs, exercising
   the executor on adversarial models (shape mismatches return `Err`, never
   panic).

**Residual note (now resolved):** the documented
`cargo build -p tpt-cv-filter --no-default-features --target
thumbv7em-none-eabihf` CI command originally failed to compile `tpt-cv-core`
for the bare-metal target because the filter's `tpt-cv-core` dependency pulled
in default (`std`) features (`default-features` cannot be overridden on a
workspace-inherited dependency — Cargo ignores the local override). This was
fixed separately from the hardening pass: `tpt-cv-filter`'s `tpt-cv-core`
dependency is now declared inline with `default-features = false`, and the
filter's bare-metal `no_std` path uses the pure-Rust `libm` crate
(`sqrtf`/`atan2f`/`expf`/`floorf`) for float math that `std`'s libm-backed
methods do not provide. The `build (no_std filter)` CI job now passes.
