# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Eight new module crates: `opencv-videoio`, `opencv-highgui`, `opencv-video`,
  `opencv-objdetect`, `opencv-ml`, `opencv-flann`, `opencv-stitching` and
  `opencv-dnn`, all re-exported from the umbrella crate.
- `opencv-core`: exact `#[repr(i32)]` discriminants and `as_i32()` /
  `From<i32>` / `TryFrom<i32>` for `CmpOp`, `NormType`, `ReduceOp`,
  `BorderType`, `Interpolation`, `RotateCode`; `TermCriteria`
  (`COUNT`/`EPS`); `RotatedRect` (`points`, `bounding_rect`); a `constants`
  module with the CV_8U/CV_64F/CV_8UC1/CV_32FC1 family and
  `cv_make_type` / `cv_mat_depth` / `cv_mat_channels`.
- `opencv-imgproc`: exact `ColorConversion` codes (including aliases as
  associated constants), exact contour/morphology/threshold/adaptive/template
  discriminants, and drawing primitives (`line`, `circle`, `rectangle`,
  `ellipse`, `polylines`, `fill_poly`, `LineType`).
- `opencv-imgcodecs`: exact `ImreadModes` codes (`IMREAD_ANYDEPTH`,
  `IMREAD_ANYCOLOR`, `IMREAD_LOAD_GDAL`, `IMREAD_REDUCED_*`,
  `IMREAD_IGNORE_ORIENTATION`, `IMREAD_COLOR_RGB`).
- `opencv-features2d`: `DescriptorMatcher` + `BFMatcher`, `DMatch` with
  `img_idx`, `draw_matches` and `draw_keypoints`.
- `opencv-calib3d`: `rodrigues`, `project_points`, `solve_pnp`
  (`SolvePnpMethod`), `find_essential_mat`, `recover_pose`, `stereo_rectify`;
  exact `HomographyMethod` / `FundamentalMethod` codes.
- `opencv-photo`: `InpaintMethod`, `SeamlessCloneMethod`, `inpaint`,
  `seamless_clone` and `fast_nl_means_denoising`.
- Workspace-wide Clippy policy and an exact-constant reference table
  (`docs/OPENCV_CONSTANTS.md`).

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
