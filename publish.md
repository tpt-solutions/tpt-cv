# crates.io Publish Tracker

Tracks the crates.io publish status of `tpt-cv`'s five published crates.
Demo crates (`demos/*`) are `publish = false` and never published.

Publish order matters: `tpt-cv-core` has no workspace dependents among the
published crates, but `tpt-cv-filter`/`tpt-cv-feature`/`tpt-cv-geo`/`tpt-cv-dnn`
all depend on it, so `tpt-cv-core` must land on crates.io first.

| Crate | Version | Status | Published (UTC) | Notes |
|---|---|---|---|---|
| `tpt-cv-core` | 0.1.0 | published | 2026-08-26 | https://crates.io/crates/tpt-cv-core |
| `tpt-cv-filter` | 0.1.0 | published | 2026-08-26 | https://crates.io/crates/tpt-cv-filter |
| `tpt-cv-feature` | 0.1.0 | published | 2026-08-26 | https://crates.io/crates/tpt-cv-feature |
| `tpt-cv-geo` | 0.1.0 | published | 2026-08-26 | https://crates.io/crates/tpt-cv-geo |
| `tpt-cv-dnn` | 0.1.0 | published | 2026-08-26 | https://crates.io/crates/tpt-cv-dnn |

## Status values

- `pending` — not yet published.
- `published` — live on crates.io at the listed version.
- `yanked` — published then yanked (see Notes for why); a new patch version
  must be published separately, crates.io never lets a yanked version un-yank
  into a fix.

## Process

1. `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
   `cargo test --workspace`, `cargo doc --no-deps --workspace` all green.
2. `cargo publish --dry-run -p <crate>` for each crate, in the order above.
3. `cargo publish -p <crate>`, in the order above (crates.io indexes each
   publish before the next crate's dependency on it can resolve).
4. Update this table's Status/Published columns after each successful publish.
5. Once all five are `published`, tag `v1.0.0` per `todo.md` Phase 4.

## History

- 2026-08-26: table created ahead of the first publish attempt.
- 2026-08-26: all five crates (`tpt-cv-core`, `tpt-cv-filter`, `tpt-cv-feature`,
  `tpt-cv-geo`, `tpt-cv-dnn`) published to crates.io at 0.1.0, in that order.
