# P7 · Task Backlog (living document)

Status legend: ⬜ not started / 🟡 in progress / 🟢 done

## M0 · Phase 0 foundations

- 🟢 T-001 Initialize Cargo workspace (root `Cargo.toml` + `crates/` directory)
- 🟢 T-002 Create `opencv-core` crate skeleton (`lib.rs` + module placeholders)
- 🟢 T-003 Implement the `CvError` error system (matching `cv::Exception` codes)
- 🟢 T-004 Implement `saturate_cast` + `SaturateCast`/`CastInto` traits
- 🟢 T-005 Implement the SIMD abstraction skeleton (`core::intrin`, `portable_simd`)
- 🟢 T-006 Implement the `parallel_for_` abstraction (rayon first version)
- 🟢 T-007 Implement base types `Scalar`/`Point`/`Rect`/`Size`/`Vec`/`Range`
- 🟢 T-008 Implement minimal `Mat` (creation / access / stride / channels)
- 🟢 T-009 Golden test framework: spec loader + comparator + minimal `core::add` sample
- 🟢 T-010 Pull the official C++ source (tag 4.10.0, commit `71d3237`) into `third_party/opencv`
- ⬜ T-010b Pull `opencv_extra` testdata (image/param goldens for `imgcodecs`/`videoio`/`dnn` etc.)
- 🟢 T-011 CI: fmt + clippy + tests

## M1 · core (in progress)

- 🟢 T-101 Element-wise arithmetic: `add` / `subtract` / `absdiff` / `multiply` / `divide` /
  `addWeighted` (saturating, per-depth dispatch)
- 🟢 T-102 Comparison (`compare` + `CmpOp`) producing `CV_8U` masks
- 🟢 T-103 Bitwise ops (`bitwise_and`/`or`/`xor`/`not`, integer types only) + element-wise
  `min`/`max`
- 🟢 T-104 `Mat` ROI / row / col / reshape / `set_to` / `convert_to`
- 🟢 T-105 Reductions: `sum` / `mean` / `countNonZero` / `minMaxLoc` / `norm` / `meanStdDev`
- ⬜ T-106 Scalar overloads (`add`/`subtract`/… with a `Scalar` operand) + `InputArray`/`OutputArray` proxy
- 🟢 T-107 Matrix ops (part 1): `transpose` / `setIdentity` / `trace` / `completeSymm` /
  `determinant` / `invert` / `solve` (LU + Cholesky, small-matrix closed forms)
- 🟢 T-107b Matrix ops (part 2): `gemm` / `mul_transposed` (real 32F/64F; complex deferred)
- 🟢 T-108 Element-wise math: `exp` / `log` / `sqrt` / `pow` / `abs` / `magnitude` / `phase` / `cart_to_polar` / `polar_to_cart`
- 🟢 T-109 Channel + geometric data movement: `split` / `merge` / `mixChannels` / `flip` /
  `rotate` / `repeat`
- 🟢 T-110 `normalize` / `reduce` (scale-shift and dimension reductions)
- 🟢 T-111 `dot` (dot product, integer `i64` accumulation / float `f64` accumulation)
- 🟢 T-112 `in_range` (scalar/array bounds mask) + `RangeBound` bound enum
- 🟢 T-113 `lut` (8-bit look-up table, single-/per-channel, any LUT depth)
- 🟢 T-114 `sort` / `sort_idx` (per-row/per-column, ascending/descending)

## M2 · imgproc (placeholder)

## Later milestones (placeholder)

## Update rules

- New task: classify by milestone, assign a unique ID.
- Start / complete: change the status glyph, and sync the P4 status table.
