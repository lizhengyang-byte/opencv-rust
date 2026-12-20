# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-20

### Added

- `opencv-core`: `Mat<T>`, `Scalar` trait (`u8/u16/i16/i32/f32/f64`), `Point`,
  `Size`, `Rect`, `ScalarVal`, `BorderType`, `Interpolation`, arithmetic and
  bitwise operations, `sum`, `mean`, `mean_std_dev`, `min_max_loc`,
  `normalize`, `reduce`, `transpose`, `flip`, `rotate`, `repeat`.
- `opencv-imgproc`: color conversion (BGR/GRAY/RGB/HSV/YCrCb), box/Gaussian/
  median filtering, Sobel/Scharr/Laplacian, Canny, pyramids, `filter_2d`,
  resize, affine/perspective warps and transforms, morphology, thresholding,
  histogram equalization, contours, moments, template matching, integral
  image, distance transform, flood fill, Hough lines/circles.
- `opencv-imgcodecs`: `imread`, `imwrite`, `imencode`, `imdecode` for PNG,
  JPEG, BMP, GIF, TIFF and WebP.
- `opencv-features2d`: ORB keypoint detection, rotated BRIEF descriptors and
  brute-force ratio-test matching.
- `opencv-calib3d`: homography (DLT + RANSAC), fundamental matrix (8-point +
  RANSAC), triangulation, camera undistortion, essential matrix decomposition.
- `opencv-photo`: brightness/contrast, gamma correction, gray-world white
  balance, box/Gaussian/median denoising, inpainting.
- Umbrella `opencv-rust` crate with a `prelude`, CI workflow, examples and
  documentation.
