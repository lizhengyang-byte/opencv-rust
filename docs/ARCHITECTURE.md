# Architecture

`opencv-rust` is a Cargo workspace of fifteen crates layered as follows.

```
opencv-rust/                  umbrella facade crate (re-exports everything)
├── opencv-core               Mat<T>, Scalar, value types, arithmetic, stats
├── opencv-imgproc            color, filtering, geometry, drawing, morphology, contours
├── opencv-imgcodecs          image file I/O (depends on `image`)
├── opencv-videoio            image-sequence / MJPEG-AVI capture and writing
├── opencv-highgui            headless window / trackbar registry
├── opencv-video              optical flow, background subtraction, tracking, Kalman
├── opencv-objdetect          HOG, cascade classifiers, QR detection
├── opencv-features2d         ORB features, descriptors, matching
├── opencv-calib3d            multi-view geometry and camera calibration
├── opencv-photo              inpainting, seamless cloning, denoising, tone
├── opencv-ml                 SVM, k-NN, Bayes, trees, logistic regression
├── opencv-flann              nearest-neighbour indexes
├── opencv-stitching          panorama pipeline
└── opencv-dnn                JSON-described neural-network runtime
```

Dependencies are strictly top-down:

- every module crate depends on `opencv-core`;
- `opencv-imgcodecs` and `opencv-videoio` additionally depend on the `image`
  crate for codec support;
- `opencv-objdetect` and `opencv-dnn` additionally depend on `opencv-imgproc`;
- `opencv-stitching` composes `opencv-features2d` and `opencv-calib3d`.

Nothing else depends on third-party crates.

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

## API fidelity conventions

- **Exact discriminants** — every enum carries `#[repr(i32)]` with the literal
  OpenCV value and exposes `as_i32()`; many also provide `From<i32>` /
  `TryFrom<i32>`. Where OpenCV reuses one integer for two names (e.g.
  `COLOR_RGB2BGR == COLOR_BGR2RGB`), the duplicate is exposed as an associated
  constant so every OpenCV name remains callable.
- **Channel order** is BGR for color images, matching OpenCV.
- **Border handling** uses `BorderType` with the same semantics as
  `cv::BorderTypes`; `BorderType::map` resolves out-of-bounds coordinates.
- **Return types** — functions that can reject invalid input return
  `CvResult<T>`; pure data transforms that cannot fail return `Mat<T>` directly.
- **Errors** use `CvError` / `ErrorCode`, modeled after `cv::Error::Code`.
- **Testing** — every public function has `#[cfg(test)]` unit tests in its own
  module file. The umbrella crate has additional integration examples.
- **Clippy** — the workspace is warning-clean. Three lints are allowed by
  explicit policy in the root manifest (see `[workspace.lints.clippy]`):
  `needless_range_loop` (C++-style index loops are the clearest reading of
  matrix/accumulator code), `too_many_arguments` and `type_complexity`
  (functions mirror OpenCV signatures verbatim).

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
| Optical flow | Pyramidal Lucas–Kanade, Farneback polynomial flow                        |
| SVM         | Platt-style SMO, one-vs-rest multi-class, linear and RBF kernels           |
| Stitching   | ORB + BF-Hamming matching, RANSAC homography, multi-band blending          |

## Adding a new module

1. Add a new workspace member under `crates/` and register it in the root
   manifest (`members` and `[workspace.dependencies]`).
2. Depend on `opencv-core` (and other module crates only when composing them).
3. Implement with English doc comments on every public item and unit tests.
4. Re-export the module's API from `crates/opencv-rust/src/lib.rs`.
5. Update `docs/API.md`, `docs/ARCHITECTURE.md` and `README.md`.
