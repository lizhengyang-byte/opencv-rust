# P4 · Milestones & Progress Tracking (living document)

## Milestone definitions

| Milestone | Phase | Deliverable | DoD acceptance gate | Status |
|---|---|---|---|---|
| M0 | Phase 0 | Workspace skeleton + golden framework + SIMD skeleton | Compiles, `core::add` golden passes | 🟢 |
| M1 | Phase 1 | Full `core` | All `core` functions pass golden | ⬜ |
| M2 | Phase 2 | Full `imgproc` | `imgproc` functions pass golden | ⬜ |
| M3 | Phase 3 | `features2d` + `calib3d` + `video` | Golden passes | ⬜ |
| M4 | Phase 4 | `objdetect` + `photo` + `ml` + `flann` | Golden passes | ⬜ |
| M5 | Phase 5 | `stitching` + `dnn` | Golden passes | ⬜ |
| M6 | Phase 6 | `imgcodecs` + `videoio` + `highgui` + `gapi` | Golden passes | ⬜ |

Status legend: ⬜ not started / 🟡 in progress / 🟢 done

## Current activity

- Current milestone: **M1 (core)**
- Current status: 🟡 in progress (M0 foundations complete; arithmetic/compare/bitwise/min/max,
  `Mat` ROI + `set_to`/`convert_to`, reductions, element-wise math, matrix ops (LU/Cholesky),
  channel/geometric ops (`split`/`merge`/`mixChannels`/`flip`/`rotate`/`repeat`),
  `normalize`/`reduce`, `in_range`/`lut`, `sort`/`sort_idx`/`dot`, and `gemm`/`mul_transposed`
  added; 143 unit tests + 59 golden specs passing)

## Module-level progress status table (living document)

| Module | Feature | Status | Acceptance |
|---|---|---|---|
| core | Error system `CvError` | 🟢 | Unit tests pass |
| core | `saturate_cast` / `cv_round` | 🟢 | Unit tests pass |
| core | SIMD abstraction `intrin` | 🟢 | Unit tests pass |
| core | Parallel `parallel_for_` | 🟢 | Unit tests pass |
| core | Base types `Point`/`Rect`/`Size`/`Vec`/`Scalar`/`Range` | 🟢 | Unit tests pass |
| core | `Mat` (minimal) | 🟢 | Unit tests pass |
| core | Arithmetic `add`/`subtract`/`absdiff`/`multiply`/`divide`/`addWeighted` | 🟢 | Unit + golden tests pass |
| core | `compare` (masks) + `bitwise_and`/`or`/`xor`/`not` + element-wise `min`/`max` | 🟢 | Unit + golden tests pass |
| core | `in_range` (scalar/array bounds mask) + `RangeBound` | 🟢 | Unit + golden tests pass |
| core | `Mat` ROI / `row` / `col` / `row_range` / `col_range` / `adjust_roi` / `reshape` | 🟢 | Unit tests pass |
| core | `Mat::set_to` / `Mat::convert_to` (saturating, OpenCV work-type exact) | 🟢 | Unit + golden tests pass |
| core | `lut` (per-channel lookup table) | 🟢 | Unit + golden tests pass |
| core | Reductions `sum`/`mean`/`countNonZero`/`minMaxLoc`/`norm`/`meanStdDev` | 🟢 | Unit tests pass |
| core | Element-wise math `exp`/`log`/`sqrt`/`pow`/`abs`/`magnitude`/`phase`/`cart_to_polar`/`polar_to_cart` | 🟢 | Unit + golden tests pass |
| core | Matrix ops `transpose`/`setIdentity`/`trace`/`completeSymm`/`determinant`/`invert`/`solve` (LU + Cholesky) | 🟢 | Unit + golden tests pass |
| core | `sort` / `sort_idx` (per-row/per-column, ascending/descending) | 🟢 | Unit + golden tests pass |
| core | `gemm` / `mul_transposed` / `dot` (real 32F/64F, bit-exact small-matrix kernels) | 🟢 | Unit + golden tests pass |
| core | Channel + geometric `split`/`merge`/`mixChannels`/`flip`/`rotate`/`repeat` | 🟢 | Unit + golden tests pass |
| core | `normalize` (MINMAX/L1/L2/INF) + `reduce` (SUM/AVG/MAX/MIN/SUM2) + `minMaxIdx` | 🟢 | Unit + golden tests pass |
| core | Golden test harness (spec loader + comparator) | 🟢 | `add`/`min`/`max`/`convert_to` + math + matrix goldens pass |
| core | CI (fmt + clippy + test) | 🟢 | Workflow defined |
| … (updated row-by-row as work proceeds) | | | |

## Update rules

- After each task completed: update this table's status + check it off in P7.
- After each milestone completed: update the M-table status and run a full golden regression.
