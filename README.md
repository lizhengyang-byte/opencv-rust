# opencv-rust

A pure-Rust, high-fidelity reimplementation of the OpenCV C++ API. No C++, no
CMake, no native bindings — just `cargo add opencv-rust`.

[![CI](https://github.com/lizhengyang-byte/opencv-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/lizhengyang-byte/opencv-rust/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://www.rust-lang.org)

## What this is

`opencv-rust` is a from-scratch Rust port that mirrors OpenCV 4.x module by
module. Every filter, transform, detector, solver and statistical routine is
implemented in safe Rust and unit-tested against the documented OpenCV
semantics. The API matches OpenCV on three axes:

- **Module alignment** — the major modules are present: `core`, `imgproc`,
  `imgcodecs`, `videoio`, `highgui`, `video`, `objdetect`, `features2d`,
  `calib3d`, `photo`, `ml`, `flann`, `stitching` and `dnn`.
- **API alignment** — function names, argument order and defaults follow
  OpenCV; enum and flag discriminants are bit-for-bit identical
  (`#[repr(i32)]` with `as_i32()`).
- **Algorithm fidelity** — kernels are ported from the OpenCV 4.x reference
  sources and verified against known outputs.

| Module        | Crate                | What it provides                                                                  |
|---------------|----------------------|-----------------------------------------------------------------------------------|
| **core**      | `opencv-core`        | `Mat<T>`, value types, `TermCriteria`, `RotatedRect`, arithmetic, statistics       |
| **imgproc**   | `opencv-imgproc`     | Color, filtering, geometry, drawing, morphology, thresholding, contours, Hough    |
| **imgcodecs** | `opencv-imgcodecs`   | `imread` / `imwrite` / `imencode` / `imdecode` for PNG, JPEG, BMP, GIF, TIFF, WebP |
| **videoio**   | `opencv-videoio`     | Image-sequence and MJPEG-AVI `VideoCapture` / `VideoWriter`, `fourcc`              |
| **highgui**   | `opencv-highgui`     | Headless window / trackbar registry, `imshow`, `wait_key`                         |
| **video**     | `opencv-video`       | Sparse/dense optical flow, background subtraction, CamShift, `KalmanFilter`       |
| **objdetect** | `opencv-objdetect`   | HOG, cascade classifier, Haar feature family, `QRCodeDetector`                    |
| **features2d**| `opencv-features2d`  | ORB keypoints and descriptors, `BFMatcher`, `DMatch`, drawing helpers              |
| **calib3d**   | `opencv-calib3d`     | Homography, fundamental/essential matrix, `solve_pnp`, `stereo_rectify`           |
| **photo**     | `opencv-photo`       | Inpainting, seamless cloning, NL-Means denoising, tone adjustment                 |
| **ml**        | `opencv-ml`          | SVM, k-NN, normal Bayes, decision trees / random forest, logistic regression      |
| **flann**     | `opencv-flann`       | Linear / KD-tree / k-means nearest-neighbour indexes                              |
| **stitching** | `opencv-stitching`   | `Stitcher`, plane/cylindrical/spherical warpers, gain + multi-band blending       |
| **dnn**       | `opencv-dnn`         | JSON-described layer runtime: conv, pool, FC, softmax, batch-norm, ReLU           |

The umbrella crate `opencv-rust` re-exports everything under one namespace.

## Design goals

- **Pure Rust, zero native dependencies.** The only external crate in the
  dependency tree is `image`, used by `opencv-imgcodecs` for file I/O.
- **Memory safe by construction.** Matrices own their buffers; no raw pointer
  juggling, no unchecked reads.
- **OpenCV-compatible API.** Function and parameter names, argument order and
  defaults mirror `cv::` so porting existing code is mechanical.
- **Exact enum values.** Every `#[repr(i32)]` discriminant is the literal
  OpenCV constant; see [`docs/OPENCV_CONSTANTS.md`](docs/OPENCV_CONSTANTS.md).
- **Saturating arithmetic.** Integer operations saturate exactly like OpenCV's
  `saturate_cast`.

## Quick start

Add the umbrella crate to your project:

```toml
[dependencies]
opencv-rust = "0.1"
```

Load an image, blur it, detect edges and save the result:

```rust
use opencv_rust::prelude::*;
use opencv_rust::{imread, imwrite, ImreadModes, cvt_color, ColorConversion, gaussian_blur, canny};

fn main() -> CvResult<()> {
    let src = imread("input.jpg", ImreadModes::Color)?;
    let gray = cvt_color(&src, ColorConversion::BGR2GRAY)?;
    let smooth = gaussian_blur(&gray, Size::new(5, 5), 1.4, 1.4, BorderType::Reflect101)?;
    let edges = canny(&smooth, 50.0, 150.0, 3, false)?;
    imwrite("edges.png", &edges)?;
    Ok(())
}
```

## Building and testing

```bash
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets
```

Run the examples:

```bash
cargo run --release --example edges
cargo run --release --example orb_match
cargo run --release --example homography
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — crate layout and data model.
- [API overview](docs/API.md) — exported symbols per module.
- [Constant table](docs/OPENCV_CONSTANTS.md) — exact enum/flag numeric values.
- [Roadmap](docs/ROADMAP.md) — fidelity boundaries and planned work.

Rustdoc for the workspace is generated with:

```bash
cargo doc --workspace --no-deps
```

## Fidelity boundaries

This is an independent, algorithmically faithful reimplementation, not a
binding to the native library. A few capabilities require platform or
third-party backends and are therefore out of scope for a pure-std crate; each
is declared in its module documentation and returns
`ErrorCode::NotImplemented` where applicable:

- `highgui` is a headless registry (no native windows or event loop).
- `videoio` reads image sequences and MJPEG AVI; live camera capture and the
  FFmpeg/GStreamer/DirectShow backends are not available.
- `dnn` runs a documented JSON layer format; ONNX/Caffe/TensorFlow import is
  not implemented.
- `objdetect` cascade models use a documented JSON format rather than the
  OpenCV XML `<opencv_storage>` format; `QRCodeDetector` supports Version-1
  byte mode.
- `features2d` provides ORB; SIFT/SURF are not implemented.
- `calib3d` `solve_pnp` implements Iterative/EPnP-style Gauss–Newton and flags
  the remaining `SolvePnpMethod` variants as not implemented; the essential
  matrix uses the 8-point pipeline.

## Requirements

- Rust 1.100 or newer (edition 2021).

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
