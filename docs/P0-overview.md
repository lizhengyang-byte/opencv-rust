# P0 · Project Overview

## Goal

Reimplement OpenCV's C++ implementation **1:1 in Rust** (the official `opencv/opencv`
repository is the only reference), covering all **15 `main` modules**.

## Frozen decisions (see P5)

| ID | Decision | Outcome |
|---|---|---|
| D-001 | Numerical acceptance | Agreement within tolerance (integers bit-exact; floats relative + absolute tolerance) |
| D-002 | Scope | All `main` modules (15 modules) |
| D-003 | Dependency strategy | Everything self-built (codecs / video / GUI) |
| D-004 | Performance | SIMD parity required (via an abstraction layer) |

## Overall strategy

1. **Pure-Rust rewrite** (not FFI bindings, not a `c2rust` port).
2. **Correctness first, performance second**; SIMD is isolated behind an abstraction layer so
   the algorithm layer never touches specific instructions.
3. **Golden anchor**: the official C++ OpenCV is the oracle; outputs are committed and the
   Rust side continuously regresses against them.
4. **Three self-built tracks**: codecs / video / GUI proceed in parallel and do not block the
   core vision algorithms.

## Scope

- **In scope**: all `main` modules — `core` / `imgproc` / `imgcodecs` / `videoio` / `highgui` /
  `video` / `calib3d` / `features2d` / `objdetect` / `dnn` / `ml` / `flann` / `photo` /
  `stitching` / `gapi`.
- **Out of scope (for now)**: language bindings (Java / Python / JS), `opencv_contrib`, and
  CUDA / OpenCL GPU backends.

## Version anchor

- Official reference: the `opencv/opencv` repository, anchored to tag `4.10.0` (D-005).

## Milestone roadmap

`M0 foundations → M1 core → M2 imgproc → M3 features2d/calib3d/video → M4 objdetect/photo/ml/flann
→ M5 stitching/dnn → M6 imgcodecs/videoio/highgui/gapi`. See P4.

## Related documents

P1 acceptance / P2 modules / P3 architecture / P4 progress / P5 decisions / P6 risks / P7 tasks
