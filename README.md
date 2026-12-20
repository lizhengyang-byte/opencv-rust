# opencv-rust

A from-scratch, **pure-Rust** reimplementation of [OpenCV](https://opencv.org/) — no FFI
bindings, no `c2rust` translation. The goal is a **1:1 behavioral clone** of OpenCV's C++
`main` modules, verified against the official C++ library to within bit-exact (integer) or
strict-tolerance (floating-point) agreement.

> **Status: M0 complete — M1 (`core`) in progress.** The workspace, golden-test
> framework, and `core` foundations are in place and tested. This is an active,
> long-horizon project; see the [roadmap](#roadmap) and [`docs/`](docs/).

## Why

- One memory-safe, self-contained implementation of a computer-vision toolkit — no C++
  toolchain required downstream.
- OpenCV's API is the de-facto standard; mirroring it keeps the learning curve near zero and
  makes migration trivial.

## Design principles

- **Pure Rust.** Algorithms are reimplemented directly; no `unsafe`-heavy FFI wrappers.
- **Correctness first, then performance.** SIMD lives behind an abstraction layer so
  algorithm code never touches raw intrinsics.
- **Golden tests.** The official OpenCV C++ build is the oracle. A JSON test spec is the
  single source of truth shared by both the C++ generator and the Rust implementation, and
  expected outputs are committed so CI stays self-contained (no C++ runtime needed).

## Roadmap

The 15 `main` modules, in dependency order:

```
core → imgproc → { video, calib3d, features2d, objdetect, photo }
core → { ml, flann, dnn, gapi }
stitching → { features2d, calib3d }
imgcodecs / videoio / highgui → core        (three self-contained tracks)
```

See [`docs/`](docs/) for the full plan, architecture spec, decision log, risk register, and
progress tracking.

## Current progress (M0)

Implemented and unit-tested in `opencv-core`:

- `CvError` error system — `Status` codes match `cv::Error::Code` bit-for-bit
- `saturate_cast` — round-half-away-from-zero plus clamping, matching `cv::saturate_cast<T>`
- SIMD abstraction layer (`core::intrin`) built on `std::simd` (`portable_simd`)
- `parallel_for_` parallelism (rayon-backed)
- Core types: `Point` / `Size` / `Rect` / `Vec_` / `Scalar` / `Range`
- `Mat` (minimal): allocation, element access, strides, channels
- Element-wise arithmetic: `add` / `subtract` / `absdiff` / `multiply` / `divide` /
  `addWeighted` (saturating, per-depth)
- `compare` masks and integer `bitwise_and` / `or` / `xor` / `not`
- Golden-test harness (JSON specs + committed goldens, tolerance comparison)

## Building

```sh
cargo test      # run the test suite
cargo build     # build the workspace
```

Requires a **nightly** Rust toolchain (`std::simd`). The pinned toolchain is declared in
[`rust-toolchain.toml`](rust-toolchain.toml).

## License

[Apache-2.0](LICENSE), matching upstream OpenCV's license.
