# opencv-rust

A pure-Rust computer vision library with an OpenCV-style API. No C++, no CMake,
no native bindings — just `cargo add opencv-rust` and you are done.

[![CI](https://github.com/lizhengyang-byte/opencv-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/lizhengyang-byte/opencv-rust/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://www.rust-lang.org)

## What this is

`opencv-rust` reimplements the most-used parts of OpenCV's core C++ API in
safe, idiomatic Rust. It is a from-scratch implementation: every filter,
transform, contour tracer and solver is written in Rust and unit-tested against
the documented OpenCV semantics.

| Module        | Crate                | What it provides                                                                 |
|---------------|----------------------|----------------------------------------------------------------------------------|
| **core**      | `opencv-core`        | `Mat<T>`, `Scalar`, `Point`/`Size`/`Rect`/`ScalarVal`, arithmetic, statistics     |
| **imgproc**   | `opencv-imgproc`     | Color conversion, filtering, geometry, morphology, thresholding, contours, Hough |
| **imgcodecs** | `opencv-imgcodecs`   | `imread` / `imwrite` / `imencode` / `imdecode` for PNG, JPEG, BMP, GIF, TIFF, WebP |
| **features2d**| `opencv-features2d`  | ORB keypoint detection and rBRIEF descriptors, brute-force matching               |
| **calib3d**   | `opencv-calib3d`     | Homography, fundamental matrix, triangulation, camera undistortion               |
| **photo**     | `opencv-photo`       | Brightness/contrast, gamma, white balance, denoising, inpainting                 |

The umbrella crate `opencv-rust` re-exports everything under one namespace.

## Design goals

- **Pure Rust, zero native dependencies.** The only external crate in the
  dependency tree is `image`, used by `opencv-imgcodecs` for file I/O.
- **Memory safe by construction.** Matrices own their buffers; no raw pointer
  juggling, no unchecked reads.
- **OpenCV-familiar API.** Function and parameter names mirror `cv::` so that
  porting existing code is straightforward.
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

## Supported operations

- **core** — `Mat` construction and access, ROI, `split`/`merge`, type
  conversion, element-wise arithmetic and bitwise logic, comparison, `sum`,
  `mean`, `mean_std_dev`, `min_max_loc`, `normalize`, `reduce`, `transpose`,
  `flip`, `rotate`, `repeat`.
- **imgproc** — `cvt_color` (BGR/GRAY/RGB/HSV/YCrCb), `blur`, `box_filter`,
  `gaussian_blur`, `median_blur`, `sobel`, `scharr`, `laplacian`, `canny`,
  `pyr_down`, `pyr_up`, `filter_2d`, `resize`, `warp_affine`,
  `warp_perspective`, `get_rotation_matrix_2d`, `get_affine_transform`,
  `get_perspective_transform`, `erode`, `dilate`, `morphology_ex`,
  `get_structuring_element`, `threshold`, `adaptive_threshold`,
  `equalize_hist`, `calc_hist`, `find_contours`, `draw_contours`,
  `contour_area`, `arc_length`, `bounding_rect`, `approx_poly_dp`,
  `convex_hull`, `connected_components`, `moments`, `hu_moments`,
  `match_template`, `integral`, `flood_fill`, `distance_transform`,
  `hough_lines`, `hough_lines_p`, `hough_circles`.
- **features2d** — ORB `detect`, `compute`, `detect_and_compute`,
  `match_features`, `hamming`.
- **calib3d** — `find_homography`, `find_fundamental_mat`,
  `triangulate_points`, `undistort_points`, `undistort_image`,
  `decompose_essential_mat`.
- **photo** — `brightness_contrast`, `gamma_correction`,
  `white_balance_gray_world`, `denoise_box`, `denoise_gaussian`,
  `denoise_median`, `inpaint`.

## Building and testing

```bash
cargo build --release
cargo test --workspace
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
- [Roadmap](docs/ROADMAP.md) — what is implemented and what is planned.

Rustdoc for the workspace is generated with:

```bash
cargo doc --workspace --no-deps
```

## Requirements

- Rust 1.100 or newer (edition 2021).

## Current scope and roadmap

This project targets the high-value core of OpenCV first. `dnn`, `video`,
`highgui` (GUI windows), `objdetect`, `stitching` and GPU acceleration are not
yet implemented; see [docs/ROADMAP.md](docs/ROADMAP.md) for the plan. The
implemented functions follow OpenCV's behavior closely, but this is an
independent reimplementation, not a line-by-line port.

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
