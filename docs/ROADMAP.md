# Roadmap

## Implemented (v0.1)

- `opencv-core`: `Mat<T>` and the full `Scalar` type set, value types, all
  fundamental arithmetic/logical/statistical/geometric-layout operations.
- `opencv-imgproc`: color conversion, linear/non-linear filtering, Canny,
  pyramids, geometric transforms, morphology, thresholding, histograms,
  contours, moments, template matching, distance transform, flood fill and the
  Hough family.
- `opencv-imgcodecs`: PNG / JPEG / BMP / GIF / TIFF / WebP read and write.
- `opencv-features2d`: single-scale ORB (FAST-9 + Harris + rotated BRIEF) and
  brute-force ratio-test matching.
- `opencv-calib3d`: homography, fundamental matrix, triangulation, camera
  undistortion, essential-matrix decomposition.
- `opencv-photo`: brightness/contrast, gamma, gray-world white balance,
  denoising and inpainting.

## Planned

### Near term

- Multi-scale ORB (pyramid + `scale_factor` / `n_levels`).
- `match_template` GPU-friendly separable optimization for large images.
- `bilateral_filter` and `median_blur` fast approximations.
- `calibrate_camera` / `solve_pnp` (Zhang's method and a DLT+optimization PnP).
- `warp_polar`, `remap`, `integral2`.
- `stereo` rectification and disparity.

### Medium term

- `opencv-video` — optical flow (Lucas–Kanade, Horn–Schunck), background
  subtraction, object tracking.
- `opencv-objdetect` — Haar/LBP cascade loading and evaluation, HOG + SVM.
- `opencv-dnn` — ONNX model loading and a small inference runtime.

### Long term

- `opencv-highgui` — windowing via a cross-platform backend, optional feature.
- SIMD-accelerated kernels behind a nightly/`std::simd` feature flag.
- `opencv-stitching` and panorama pipeline.

Contributions are welcome in any of these areas — see
[CONTRIBUTING.md](../CONTRIBUTING.md).
