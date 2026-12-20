# Architecture

`opencv-rust` is a Cargo workspace of seven crates layered as follows.

```
opencv-rust/                  umbrella facade crate (re-exports everything)
├── opencv-core               Mat<T>, Scalar, value types, arithmetic, stats
├── opencv-imgproc            color, filtering, geometry, morphology, contours
├── opencv-imgcodecs          image file I/O (depends on `image`)
├── opencv-features2d         ORB features and matching
├── opencv-calib3d            multi-view geometry
└── opencv-photo              computational photography
```

Dependencies are strictly top-down: every module crate depends only on
`opencv-core`. `opencv-imgcodecs` additionally depends on the `image` crate for
codec support. Nothing else depends on third-party crates.

## The `Mat<T>` type

`opencv-core::Mat<T>` is the central data structure. It stores a dense,
row-major, channel-interleaved buffer of `T` where `T: Scalar`. The `Scalar`
trait is sealed and implemented for `u8`, `u16`, `i16`, `i32`, `f32` and `f64`.

Element `(row, col, channel)` lives at linear index
`(row * cols + col) * channels + channel`, the same layout OpenCV uses for a
continuous `Mat`. All matrices produced by this library are continuous.

Integer operations go through `Scalar`'s saturating arithmetic (`from_f64`,
`saturating_add/sub/mul`, `div_safe`, `abs_diff`), which reproduce OpenCV's
`saturate_cast` semantics and guarantee that no arithmetic operation panics.

## Conventions

- **Channel order** is BGR for color images, matching OpenCV.
- **Border handling** uses `BorderType` with the same semantics as
  `cv::BorderTypes`; `BorderType::map` resolves out-of-bounds coordinates.
- **Return types** — functions that can reject invalid input return
  `CvResult<T>`; pure data transforms that cannot fail return `Mat<T>` directly.
- **Errors** use `CvError` / `ErrorCode`, modeled after `cv::Error::Code`.
- **Testing** — every public function has `#[cfg(test)]` unit tests in its own
  module file. The umbrella crate has additional integration examples.

## Key algorithms

| Area        | Approach                                                                   |
|-------------|----------------------------------------------------------------------------|
| Canny       | Gaussian smoothing, Sobel gradients, orientation-quantized NMS, iterative hysteresis |
| Contours    | Suzuki–Abe border following with `ChainApproxNone`/`ChainApproxSimple`      |
| Hough lines | Standard `(rho, theta)` accumulator plus probabilistic segment clustering   |
| Hough circles | Gradient-based center voting over the radius range                        |
| ORB         | FAST-9 corners, Harris scoring, intensity-centroid orientation, rotated BRIEF |
| Homography  | DLT solved via normal equations + Gaussian elimination, RANSAC refinement   |
| Fundamental | 8-point algorithm with rank-2 enforcement                                  |
| Triangulation | Linear DLT (4x4 homogeneous null-space)                                   |

## Adding a new module

1. Add a new workspace member under `crates/`.
2. Depend on `opencv-core` only (unless codec/system access is required).
3. Implement with English doc comments on every public item and unit tests.
4. Re-export the module's API from `crates/opencv-rust/src/lib.rs`.
5. Update `docs/API.md` and `README.md`.
