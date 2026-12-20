# API overview

This document lists the public symbols of each crate. The umbrella crate
`opencv-rust` re-exports all of them under one namespace.

## opencv-core

### Core types

| Type | Description |
|------|-------------|
| `Mat<T>` | Dense, row-major, channel-interleaved matrix. `T: Scalar`. |
| `Scalar` | Sealed trait implemented by `u8`, `u16`, `i16`, `i32`, `f32`, `f64`. |
| `ScalarVal` | Four-component `f64` scalar (`cv::Scalar` equivalent). |
| `Point<T>` / `Point2i` / `Point2f` / `Point2d` | 2D point. |
| `Size<T>` / `Size2i` / `Size2f` | Width and height. |
| `Rect<T>` / `Rect2i` / `Rect2f` | Axis-aligned rectangle. |
| `CvError` / `CvResult<T>` / `ErrorCode` | Error type, result alias, error codes. |

### Enums

`BorderType` (`Constant`, `Replicate`, `Reflect`, `Reflect101`, `Wrap`,
`Transparent`), `Interpolation` (`Nearest`, `Linear`, `Cubic`, `Area`,
`Lanczos4`), `CmpOp`, `NormType`, `ReduceOp`, `RotateCode`.

### `Mat<T>` methods (selection)

```rust
Mat::zeros(rows, cols, channels)
Mat::from_value(rows, cols, channels, value)
Mat::from_slice(rows, cols, channels, data) -> CvResult<Mat<T>>
Mat::from_fn(rows, cols, channels, |row, col, ch| -> T)
Mat::eye(n)
m.rows() / m.cols() / m.channels() / m.total()
m.at(row, col, ch) -> T
m.at_mut(row, col, ch) -> &mut T
m.try_get(..) / m.try_set(..)
m.as_slice() / m.as_slice_mut() / m.iter() / m.iter_mut()
m.clone() / m.copy_to()
m.convert_to::<U>(alpha, beta) -> Mat<U>
m.split() -> Vec<Mat<T>>          // Mat::merge(&[Mat<T>]) -> CvResult<Mat<T>>
m.row(r) / m.col(c) / m.roi(Rect<i32>)
m.reshape(channels, rows)
```

### Free functions

```rust
// element-wise
add, subtract, multiply, divide, absdiff, min, max
add_scalar, subtract_scalar, multiply_scalar
add_weighted(a, alpha, b, beta, gamma)
compare(a, b, CmpOp) -> Mat<u8>
in_range(a, lower, upper) -> Mat<u8>
bitwise_and, bitwise_or, bitwise_xor, bitwise_not

// statistics
sum, mean, mean_std_dev, min_max_loc, count_non_zero
normalize(m, NormType, alpha, beta) -> Mat<f64>
reduce(m, dim, ReduceOp) -> CvResult<Mat<f64>>

// layout
transpose, flip, rotate, repeat
saturate_cast::<T>(f64) -> T
```

## opencv-imgproc

### Color conversion

```rust
enum ColorConversion { BGR2GRAY, GRAY2BGR, BGR2RGB, RGB2BGR, RGB2GRAY, GRAY2RGB, BGR2HSV, HSV2BGR, BGR2YCrCb, YCrCb2BGR }
cvt_color(src: &Mat<u8>, code: ColorConversion) -> CvResult<Mat<u8>>
```

### Filtering

```rust
get_gaussian_kernel(ksize, sigma) -> CvResult<Mat<f64>>
blur(src, ksize, border) -> CvResult<Mat<u8>>
box_filter(src, ksize, normalize, border) -> CvResult<Mat<u8>>
gaussian_blur(src, ksize, sigma_x, sigma_y, border) -> CvResult<Mat<u8>>
median_blur(src, ksize) -> CvResult<Mat<u8>>
sobel(src, dx, dy, ksize, scale, delta, border) -> CvResult<Mat<i16>>
scharr(src, dx, dy, scale, delta, border) -> CvResult<Mat<i16>>
laplacian(src, ksize, scale, delta, border) -> CvResult<Mat<i16>>
canny(src, threshold1, threshold2, aperture_size, l2_gradient) -> CvResult<Mat<u8>>
pyr_down(src, border) -> CvResult<Mat<u8>>
pyr_up(src, border) -> CvResult<Mat<u8>>
filter_2d(src: &Mat<f64>, kernel: &Mat<f64>, border) -> CvResult<Mat<f64>>
```

### Geometric transforms

```rust
resize(src, dsize, fx, fy, Interpolation) -> CvResult<Mat<u8>>
get_rotation_matrix_2d(center: Point2f, angle_deg, scale) -> Mat<f64>
get_affine_transform(&[Point2f; 3], &[Point2f; 3]) -> CvResult<Mat<f64>>
get_perspective_transform(&[Point2f; 4], &[Point2f; 4]) -> CvResult<Mat<f64>>
invert_affine_transform(&Mat<f64>) -> CvResult<Mat<f64>>
warp_affine(src, m, dsize, interp, border, border_value) -> CvResult<Mat<u8>>
warp_perspective(src, m, dsize, interp, border, border_value) -> CvResult<Mat<u8>>
```

### Morphology

```rust
enum MorphShape { Rect, Cross, Ellipse }
enum MorphOp { Erode, Dilate, Open, Close, Gradient, Tophat, Blackhat }
get_structuring_element(MorphShape, ksize) -> CvResult<Mat<u8>>
erode(src, kernel, anchor, iterations, border) -> CvResult<Mat<u8>>
dilate(src, kernel, anchor, iterations, border) -> CvResult<Mat<u8>>
morphology_ex(src, MorphOp, kernel, anchor, iterations, border) -> CvResult<Mat<u8>>
```

### Thresholding and histograms

```rust
enum ThresholdType { Binary, BinaryInv, Trunc, ToZero, ToZeroInv, Otsu, Triangle }
enum AdaptiveMethod { MeanC, GaussianC }
enum AdaptiveThresholdType { Binary, BinaryInv }
threshold(src, thresh, maxval, ThresholdType) -> CvResult<Mat<u8>>
adaptive_threshold(src, max_value, AdaptiveMethod, AdaptiveThresholdType, block_size, c) -> CvResult<Mat<u8>>
equalize_hist(src) -> Mat<u8>
calc_hist(src, bins, range: (f32, f32)) -> CvResult<Mat<f32>>
```

### Contours

```rust
type Contour = Vec<Point<i32>>
enum RetrievalMode { External, List, CComp, Tree }
enum ContourApproximation { ChainApproxNone, ChainApproxSimple }
find_contours(binary, RetrievalMode, ContourApproximation) -> CvResult<Vec<Contour>>
draw_contours(&mut Mat<u8>, &[Contour], contour_idx: i32, color: ScalarVal, thickness: i32)
contour_area(&Contour, oriented: bool) -> f64
arc_length(&Contour, closed: bool) -> f64
bounding_rect(&Contour) -> Rect<i32>
approx_poly_dp(&Contour, epsilon, closed) -> Contour
convex_hull(&Contour) -> Contour
connected_components(binary) -> CvResult<(i32, Mat<i32>)>
```

### Hough transforms

```rust
hough_lines(binary, rho, theta, threshold) -> CvResult<Vec<(f64, f64)>>
hough_lines_p(binary, rho, theta, threshold, min_line_length, max_line_gap) -> CvResult<Vec<(Point<i32>, Point<i32>)>>
hough_circles(src, dp, min_dist, param1, param2, min_radius, max_radius) -> CvResult<Vec<(f64, f64, f64)>>
```

### Moments

```rust
struct Moments { m00..m03, mu20..mu03, nu20..nu03: f64 }
moments(&Contour) -> Moments
contour_centroid(&Contour) -> Point2f
hu_moments(&Moments) -> [f64; 7]
```

### Miscellaneous

```rust
enum TemplateMatchMethod { SqDiff, SqDiffNormed, Ccorr, CcorrNormed, Ccoeff, CcoeffNormed }
match_template(image, templ, TemplateMatchMethod) -> CvResult<Mat<f32>>
integral(src) -> Mat<i32>
flood_fill(&mut Mat<u8>, seed, new_value) -> Rect<i32>
distance_transform(src) -> Mat<f32>
```

## opencv-imgcodecs

```rust
enum ImreadModes { Unchanged, Grayscale, Color }
imread(path, ImreadModes) -> CvResult<Mat<u8>>
imwrite(path, &Mat<u8>) -> CvResult<()>
imencode(ext, &Mat<u8>) -> CvResult<Vec<u8>>
imdecode(&[u8], ImreadModes) -> CvResult<Mat<u8>>
```

## opencv-features2d

```rust
struct KeyPoint { pt: Point2f, size: f32, angle: f32, response: f32, octave: i32, class_id: i32 }
struct OrbParams { n_features, scale_factor, n_levels, edge_threshold, fast_threshold, patch_size }
struct DMatch { query_idx, train_idx, distance: f32 }

detect(&Mat<u8>, &OrbParams) -> Vec<KeyPoint>
compute(&Mat<u8>, &[KeyPoint], &OrbParams) -> CvResult<Vec<Vec<u8>>>
detect_and_compute(&Mat<u8>, &OrbParams) -> CvResult<(Vec<KeyPoint>, Vec<Vec<u8>>)>
match_features(&[Vec<u8>], &[Vec<u8>], max_ratio: f32) -> Vec<DMatch>
hamming(&[u8], &[u8]) -> u32
```

## opencv-calib3d

```rust
enum HomographyMethod { AllPoints, Ransac }
enum FundamentalMethod { AllPoints, Ransac }
find_homography(&[Point2d], &[Point2d], HomographyMethod, ransac_reproj_threshold, max_iters) -> CvResult<Mat<f64>>
find_fundamental_mat(&[Point2d], &[Point2d], FundamentalMethod, threshold, max_iters) -> CvResult<Mat<f64>>
get_perspective_transform_4(&[Point2d; 4], &[Point2d; 4]) -> CvResult<Mat<f64>>
triangulate_points(p1, p2, proj1, proj2) -> CvResult<Mat<f64>>
undistort_points(&[Point2d], camera, dist) -> CvResult<Vec<Point2d>>
undistort_image(&Mat<u8>, camera, dist) -> CvResult<Mat<u8>>
decompose_essential_mat(&Mat<f64>) -> CvResult<(Mat<f64>, Mat<f64>)>
```

## opencv-photo

```rust
brightness_contrast(&Mat<u8>, alpha, beta) -> Mat<u8>
gamma_correction(&Mat<u8>, gamma) -> Mat<u8>
white_balance_gray_world(&Mat<u8>) -> Mat<u8>
denoise_box(&Mat<u8>, ksize) -> Mat<u8>
denoise_gaussian(&Mat<u8>, ksize, sigma) -> Mat<u8>
denoise_median(&Mat<u8>, ksize) -> Mat<u8>
inpaint(&Mat<u8>, mask, radius) -> CvResult<Mat<u8>>
```
