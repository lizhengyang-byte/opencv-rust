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
- ⬜ T-010 Pull the official C++ source (tag 4.10) + `opencv_extra/testdata` script
- 🟢 T-011 CI: fmt + clippy + tests

## M1 · core (in progress)

- 🟢 T-101 Element-wise arithmetic: `add` / `subtract` / `absdiff` / `multiply` / `divide` /
  `addWeighted` (saturating, per-depth dispatch)
- 🟢 T-102 Comparison (`compare` + `CmpOp`) producing `CV_8U` masks
- 🟢 T-103 Bitwise ops (`bitwise_and`/`or`/`xor`/`not`, integer types only)
- ⬜ T-104 `Mat` ROI / row / col / reshape / `set_to` / `convert_to`
- ⬜ T-105 Remaining `core` arithmetic (`min`/`max`/`mean`/`sum`/`norm`/reductions)

## M2 · imgproc (placeholder)

## Later milestones (placeholder)

## Update rules

- New task: classify by milestone, assign a unique ID.
- Start / complete: change the status glyph, and sync the P4 status table.
