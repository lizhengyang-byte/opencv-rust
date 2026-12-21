# Roadmap

## Implemented

- `opencv-core`: `Mat<T>` and the full `Scalar` type set, value types,
  `TermCriteria`, `RotatedRect`, exact enum/flag discriminants, arithmetic,
  logical, statistical and geometric-layout operations.
- `opencv-imgproc`: color conversion, linear/non-linear filtering, Canny,
  pyramids, geometric transforms (including `remap`), drawing primitives,
  morphology, thresholding, histograms, contours, moments, template matching,
  distance transform, flood fill and the Hough family.
- `opencv-imgcodecs`: PNG / JPEG / BMP / GIF / TIFF / WebP read and write.
- `opencv-videoio`: image-sequence and MJPEG-AVI capture and writing.
- `opencv-highgui`: headless window / trackbar registry.
- `opencv-video`: pyramidal Lucas–Kanade, Farneback dense flow, MOG2/KNN
  background subtraction, mean-shift/CamShift, `KalmanFilter`.
- `opencv-objdetect`: HOG descriptor, JSON cascade classifier, Haar feature
  family, `QRCodeDetector` (Version-1 byte mode).
- `opencv-features2d`: single-scale ORB, `BFMatcher`, `DMatch`, drawing helpers.
- `opencv-calib3d`: homography, fundamental/essential matrix, `rodrigues`,
  `project_points`, `solve_pnp` (Iterative/EPnP-style), `recover_pose`,
  `stereo_rectify`, triangulation, undistortion.
- `opencv-photo`: inpainting, seamless cloning, NL-Means denoising, tone
  adjustment.
- `opencv-ml`: SVM, k-NN, normal Bayes, decision trees / random forest,
  logistic regression, k-means.
- `opencv-flann`: linear / KD-tree / k-means nearest-neighbour indexes.
- `opencv-stitching`: `Stitcher`, plane/cylindrical/spherical warpers, gain
  compensation and multi-band blending.
- `opencv-dnn`: JSON-described layer runtime (conv, pooling, FC, softmax,
  batch-norm, ReLU, flatten).

## Planned

### Near term

- Multi-scale ORB (pyramid + `scale_factor` / `n_levels`).
- `calibrate_camera` (Zhang's method).
- EPnP exact solver and five-point essential matrix.
- OpenCV XML cascade (`<opencv_storage>`) parsing in `objdetect`.
- ONNX model import for `dnn`.

### Medium term

- A real cross-platform windowing backend behind `highgui` (optional feature).
- A live-camera backend for `videoio` behind FFmpeg/GStreamer (optional).
- SIFT/SURF in `features2d`.
- Bundle adjustment and multi-camera pose graph in `stitching`.

### Long term

- SIMD-accelerated kernels behind a `std::simd` feature flag.
- GPU-accelerated kernels.

Contributions are welcome in any of these areas — see
[CONTRIBUTING.md](../CONTRIBUTING.md).
