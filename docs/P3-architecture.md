# P3 · Technical Architecture Spec

## 1. Workspace & crate layout

```
opencv-rust/
├── Cargo.toml            # workspace root
├── docs/                 # P-series documents
├── crates/
│   ├── opencv-core/
│   ├── opencv-imgproc/
│   └── ...               # one crate = one module
├── tools/
│   └── oracle_gen/       # C++ golden generator
└── tests/
    ├── specs/            # test specs (single source of truth)
    └── golden/           # committed expected outputs
```

- Crate naming: `opencv-core`, `opencv-imgproc`, …
- A module's internal file structure mirrors OpenCV's headers:
  `crates/core/src/mat.rs` ↔ `core/include/opencv2/core/mat.hpp`.

## 2. `Mat` memory model (the hard part)

- OpenCV's `Mat` = a lightweight header + a pointer to shared data; copying a header is a
  shallow copy that shares the data.
- Rust translation (D-009): `Mat` holds `Arc<Vec<u8>>` (the full allocation) plus header
  fields `rows` / `cols` / `mat_type` / `step` / `data_offset`. `step` is the full row stride
  of the allocation (the parent stride for a view); `data_offset` is the byte offset from the
  buffer start to this header's `(0,0)` element. A submatrix view (`roi` / `row` / `col` /
  `row_range` / `col_range` / `reshape` / `adjust_roi`) shares the `Arc` and differs only in
  `rows` / `cols` / `data_offset`, mirroring how `cv::Mat` shares `datastart`/`datalimit` and
  moves its `data` pointer.
- `clone()` is the deep copy; it copies only the header's own region (so the result is always
  contiguous). `at_mut`/`at2_mut` use `Arc::make_mut` for copy-on-write.
- When an "external memory view" is needed (e.g. from a decoder), use
  `Mat::from_external_ptr` with controlled `unsafe` and documented lifetime constraints.
- Copy-on-write (COW) is implemented only inside operators where it has clear benefit; the
  default is sharing + explicit `clone()`.

## 3. Type-system mapping

| OpenCV | Rust |
|---|---|
| `Scalar` | `Scalar([f64; 4])` (or generic `Scalar_<T>`) |
| `Point_<T>` / `Rect_<T>` / `Size_<T>` | `Point<T>` / `Rect<T>` / `Size<T>` |
| `Vec<T,N>` / `Matx<T,m,n>` | `Vec<T, const N: usize>` / `Matx<T, const M: usize, const N: usize>` |
| `Range` | `Range { start, end }` |
| `Ptr<T>` / `Algorithm` | `Box<dyn Algorithm>` / enum dispatch |

## 4. InputArray / OutputArray proxy pattern

- OpenCV uses `_InputArray/_OutputArray` to accept `Mat/UMat/MatExpr/scalar/array` and resolve
  lazily.
- Rust translation: `enum InputArray { Mat(Mat), MatExpr(MatExpr), Scalar(Scalar), ... }` plus
  `Into<InputArray>`, combined with builders to eliminate the "default argument" pain point.

## 5. Error system

- `enum CvError` corresponds to `cv::Exception` error codes (`StsError` / `StsBadArg` /
  `StsOutOfRange` / `StsAssert` …).
- Public APIs return `Result<T, CvError>`; internal hot paths use `debug_assert` / `expect`
  to mirror `CV_Assert`.

## 6. `saturate_cast` spec

- Provide a `saturate_cast!` macro + a `SaturateCast` trait with behavior identical to
  OpenCV's `saturate_cast<T>` (overflow clamping and matching rounding rules).

## 7. SIMD abstraction layer (mirroring universal intrinsics)

```
algorithm layer (only abstract vectors like VU8x16 / VF32x8; inline asm forbidden)
   └─ core::intrin layer (traits + backends)
        ├─ portable_simd (nightly, std::simd)
        └─ std::arch (stable, runtime is_x86_feature_detected! dispatch)
```

- Mirror OpenCV's `v_uint8x16` naming family; backend switches must not affect the algorithm
  layer.
- Hard constraint: the algorithm layer must not write `#[cfg(target_feature)]` inline code.

## 8. Parallelism

- `parallel_for_` abstraction (mirroring OpenCV semantics); first version backed by `rayon`,
  with a reserved interface for a self-built work-stealing pool.

## 9. Naming & code conventions

- Function / type names align with OpenCV (`GaussianBlur`, `Mat`, `cvtColor`).
- Rust style: types CamelCase, functions snake_case; doc comments link to the OpenCV docs.
- `clippy` fully green; every `unsafe` block must document its justification and safety
  invariant.

## 10. Toolchain & environment

- Toolchain: `nightly` + `x86_64-pc-windows-gnu` (D-006); the project root
  `rust-toolchain.toml` pins `nightly`.
- SIMD: `portable_simd` (`std::simd`, nightly feature gate).
- Linker: the `x86_64-pc-windows-gnu` target builds with rustc's **self-contained linker**
  (`rust-lld` + the bundled mingw-w64 libs from the `rust-mingw` rustup component), configured
  in `.cargo/config.toml` (`-C link-self-contained=yes`).
  - Why: the external MinGW-w64 gcc bundled with Octave (`D:\Octave-11.1.0\mingw64\bin`,
    GCC 15.2.0) cannot link rustc's `-nodefaultlibs` flag set — its MXE-built `libmingw32.a`
    yields undefined references (`vfprintf`/`abort`/`signal`/…) — and it lacks a static
    `libpthread.a` (only a `libpthread.dll.a` → `libpthread.a` alias exists, which is not
    sufficient for a full link). The `rust-mingw` component ships a complete, correct
    `libpthread.a` and CRT, so self-contained linking is the reliable path.
- Project path: relocated to pure-ASCII `C:\Users\30353\opencv-rust`.
  - ⚠️ GNU ld cannot handle paths containing CJK characters (link stage reports
    `cannot open output file`); the project directory must remain pure ASCII;
  - the future cmake + MinGW build of the C++ oracle also requires ASCII paths.
