# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

A pure-Rust (**not** FFI bindings, **not** a `c2rust` port) **1:1 reimplementation of OpenCV
4.10.0**'s C++ implementation. The official `opencv/opencv` repository (tag `4.10.0`) is the
only reference; the target is all **15 `main` modules**. The project is currently at the
**M0 foundations** stage, with only the `opencv-core` crate, covering the error system /
saturate_cast / SIMD abstraction / parallelism / base types / minimal `Mat` (28 unit tests
passing).

`docs/` (P0–P7) is the **single source of truth**: `docs/README.md` is the index; "how to do
it" is `P3-architecture.md`; "what to do / how far along" is `P4-milestones-and-progress.md`
and `P7-task-backlog.md`.

## Language and attribution (project rules)

- **Everything in the repository is written in English**: documentation, `README`, code
  comments, doc comments, and commit messages.
- **Do not add AI attribution to commits or PRs.** Omit `Co-Authored-By: Claude Code` /
  `Generated with Claude Code` lines — the user wants the project attributed to themselves
  only.

## Build & test

The toolchain is pinned by the root `rust-toolchain.toml`: `nightly` +
`x86_64-pc-windows-gnu` (`profile = "minimal"`). `#![feature(portable_simd)]` in `lib.rs`
depends on nightly `std::simd` — **do not downgrade to stable**.

```sh
cargo build                              # build the workspace
cargo build --release                    # release build (opt-level=3, lto=thin)
cargo test                               # run all tests (currently 28 unit tests)
cargo test -p opencv-core                # test opencv-core only
cargo test -p opencv-core <keyword>      # filter by test name, e.g. mat_type_encoding
```

The DoD (`P1` acceptance gate) requires `fmt` + `clippy` + tests to be green, but the
**clippy / rustfmt components are not installed yet** (minimal profile); install them once:

```sh
rustup component add clippy rustfmt
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

## Key environment constraints (P3 §10, P5 D-006/D-008)

- **Linker**: the `x86_64-pc-windows-gnu` target uses rustc's **self-contained linker**
  (`rust-lld` + the `rust-mingw` component's bundled libs), configured in
  `.cargo/config.toml` (`-C link-self-contained=yes`). Do not switch back to the external
  Octave MinGW gcc — its MXE-built CRT fails to link rustc's `-nodefaultlibs` flags
  (undefined `vfprintf`/`abort`/`signal`/…), and its `libpthread.a` is only a DLL import
  alias. The `rust-mingw` rustup component must be installed (`rustup component add
  rust-mingw`).
- **Paths must be pure ASCII**: GNU ld cannot handle CJK paths; the project directory and any
  future C++ oracle build directory must not contain CJK characters.
- The official OpenCV C++ source has not been pulled yet (T-010 pending); the
  `tools/oracle_gen/` and `tests/` directories do not exist yet.

## Architecture essentials

**Crate layout**: one crate = one OpenCV module (`crates/opencv-core` ↔ `modules/core`). A
module's internal file structure mirrors OpenCV headers: `src/mat.rs` ↔
`core/include/opencv2/core/mat.hpp`. New crates (`opencv-imgproc`, …) must be registered in
P2 before entering the P7 backlog.

**Naming**: type/function names align with OpenCV (`Mat`, `GaussianBlur`, `cvtColor`); Rust
types CamelCase, functions snake_case; doc comments link to the OpenCV docs.

**`Mat` memory model** (P3 §2, the hard part): `Mat` is a lightweight header +
`Arc<Vec<u8>>` shared buffer; header fields (rows/cols/type/step) live on the outside. Data
is shared by default; `clone()` is the deep copy; `at_mut`/`at2_mut` use `Arc::make_mut` for
copy-on-write. ROI and arithmetic ops are deferred to M1.

**Error system** (`error.rs`): `enum Status` (`#[repr(i32)]`, values bit-for-bit aligned to
`cv::Error::Code`) → `CvError { code, err, func, file, line }` → `CvResult<T>`. Assertions use
the exported `cv_assert!` macro (returns `Err(StsAssert)`), not a bare `assert!`.

**saturate_cast** (`saturate.rs`): blanket `SaturateCast` trait + per-(source,target)
`CastInto` impls; integer targets round (away from zero) then clamp via i128; float targets
cast directly with `as`.

**SIMD abstraction** (`intrin.rs`): the algorithm layer may only use abstract vectors
(`VU8x16`/`VF32x4`, …) and `v_setall_*`, and must **not** write `#[cfg(target_feature)]`
inline code; the backend is `portable_simd` (`std::simd`). New instructions mirror OpenCV's
`v_*` naming in the intrin layer.

**Parallelism** (`parallel.rs`): `parallel_for_` is rayon-backed (first version), with a
reserved self-built work-stealing-pool interface; thread count via
`set_num_threads`/`get_num_threads`.

## Acceptance & golden tests (P1)

Correctness is anchored to the official C++ OpenCV: integers must be **bit-exact**; floats use
relative tolerance `1e-5` + absolute tolerance `1e-6`. The test spec (`tests/specs/*.json`) is
the single source of truth shared by both the C++ and Rust sides; the C++ side is generated by
`tools/oracle_gen/` and its golden output is committed, so Rust tests compare only against
in-repo files (CI is self-contained). A feature is "done" = implementation + golden pass +
unit tests + green fmt/clippy.

## Documentation & progress update rules (mandatory after each increment)

1. Spec/architecture change → record an ADR in `P5-decision-log.md` first, then edit the
   relevant static document (P0–P3).
2. Task/milestone completed → sync the `P4` status table + check it off in `P7`.
3. New module/feature → register it in `P2`, then add it to the `P7` backlog.
