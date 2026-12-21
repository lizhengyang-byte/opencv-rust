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
| `RotatedRect` | Center, size and angle; `points()` / `bounding_rect()`. |
| `TermCriteria` | `COUNT` / `EPS` stop conditions; `count()` / `eps()`. |
| `CvError` / `CvResult<T>` / `ErrorCode` | Error type, result alias, error codes. |

### Enums (exact `#[repr(i32)]` discriminants)

`BorderType`, `Interpolation`, `CmpOp`, `NormType`, `ReduceOp`, `RotateCode`.

### Constants

`CV_8U`..`CV_64F`, `CV_16F`, `CV_8UC1`..`CV_8UC4`, `CV_32FC1`..`CV_64FC4`,
plus `cv_make_type` / `cv_mat_depth` / `cv_mat_channels`. See
[`OPENCV_CONSTANTS.md`](OPENCV_CONSTANTS.md).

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
m.as_slice() / m.as_slice_mut() / m.iter() / m.iter_mut()
m.convert_to::<U>(alpha, beta) -> Mat<U>
m.split() -> Vec<Mat<T>>          // Mat::merge(&[Mat<T>]) -> CvResult<Mat<T>>
m.row(r) / m.col(c) / m.roi(Rect<i32>) / m.reshape(channels, rows)
```

### Free functions

```rust
add, subtract, multiply, divide, absdiff, min, max
add_scalar, subtract_scalar, multiply_scalar
add_weighted(a, alpha, b, beta, gamma)
compare(a, b, CmpOp) -> Mat<u8>
in_range(a, lower, upper) -> Mat<u8>
bitwise_and, bitwise_or, bitwise_xor, bitwise_not
sum, mean, mean_std_dev, min_max_loc, count_non_zero
normalize(m, NormType, alpha, beta) -> Mat<f64>
reduce(m, dim, ReduceOp) -> CvResult<Mat<f64>>
transpose, flip, rotate, repeat
saturate_cast::<T>(f64) -> T
```

## opencv-imgproc

### Color conversion

```rust
enum ColorConversion { BGR2GRAY, GRAY2BGR, BGR2RGB, BGR2HSV, HSV2BGR, BGR2YCrCb, BGR2Lab, BGR2Luv, BGR2HLS, ... }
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
filter_2d(src, kernel, border) -> CvResult<Mat<f64>>
```

### Geometric transforms

```rust
resize(src, dsize, fx, fy, Interpolation) -> CvResult<Mat<u8>>
get_rotation_matrix_2d(center: Point2f, angle, scale) -> Mat<f64>
get_affine_transform(&[Point2f; 3], &[Point2f; 3]) -> Mat<f64>
get_perspective_transform(&[Point2f; 4], &[Point2f; 4]) -> Mat<f64>
invert_affine_transform(&Mat<f64>) -> CvResult<Mat<f64>>
warp_affine(src, m, dsize, interp, border, border_value) -> CvResult<Mat<u8>>
warp_perspective(src, m, dsize, interp, border, border_value) -> CvResult<Mat<u8>>
remap(src, map_x, map_y, interp, border, border_value) -> CvResult<Mat<u8>>
```

### Drawing

```rust
enum LineType { Filled, Line4, Line8, LineAa }
line(&mut Mat<u8>, Point2i, Point2i, ScalarVal, thickness, LineType)
circle(&mut Mat<u8>, Point2i, radius, ScalarVal, thickness, LineType)
rectangle(&mut Mat<u8>, Point2i, Point2i, ScalarVal, thickness, LineType)
ellipse(&mut Mat<u8>, center, axes, angle, start, end, ScalarVal, thickness, LineType)
polylines(&mut Mat<u8>, &[Point2i], is_closed, ScalarVal, thickness, LineType)
fill_poly(&mut Mat<u8>, &[Point2i], ScalarVal, LineType)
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
calc_hist(src, bins, range) -> CvResult<Mat<f32>>
```

### Contours and shapes

```rust
type Contour = Vec<Point<i32>>
enum RetrievalMode { External, List, CComp, Tree }
enum ContourApproximation { ChainApproxNone, ChainApproxSimple }
find_contours(binary, RetrievalMode, ContourApproximation) -> CvResult<Vec<Contour>>
draw_contours(&mut Mat<u8>, &[Contour], contour_idx, color, thickness)
contour_area(&[Point2i], oriented) -> f64
arc_length(&[Point2i], closed) -> f64
bounding_rect(&[Point2i]) -> Rect<i32>
min_area_rect(&[Point2i]) -> RotatedRect
convex_hull(&[Point2i], clockwise) -> Vec<Point2i>
approx_poly_dp(&[Point2i], epsilon, closed) -> Vec<Point2i>
fit_ellipse(&[Point2i]) -> CvResult<RotatedRect>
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

## opencv-videoio

```rust
fourcc(c1, c2, c3, c4) -> i32
enum VideoCaptureProperties { PosMsec, PosFrames, FrameWidth, FrameHeight, Fps, Fourcc, FrameCount, ... }
enum VideoCaptureAPIs { Any, Gstreamer, Ffmpeg, Images, OpencvMjpeg, Dshow }
enum VideoWriterProperties { Quality, FrameBytes, Nstripes, IsColor }
struct VideoCapture { new, open_file, open_index, is_opened, read, read_frame, get, set, release }
struct VideoWriter { new, open, is_opened, write, release, get, set }
```

## opencv-highgui

```rust
enum WindowFlags { ... }
enum WindowPropertyFlags { ... }
enum MouseEventTypes { ... }
enum MouseEventFlags { ... }
named_window(name, flags) -> CvResult<()>
imshow(name, &Mat<u8>)
wait_key(delay) -> i32
poll_key() -> i32
destroy_window(name) -> CvResult<()>
destroy_all_windows()
create_trackbar(name, window, value, count, callback) -> CvResult<()>
```

## opencv-video

```rust
calc_optical_flow_pyr_lk(prev, next, prev_pts, next_pts, status, err, ...) -> CvResult<()>
calc_optical_flow_farneback(prev, next, flow, ...) -> CvResult<()>
struct BackgroundSubtractorMOG2 { new, apply, get_background_image }
struct BackgroundSubtractorKNN { new, apply, get_background_image }
mean_shift(prob_image, window, criteria) -> CvResult<i32>
cam_shift(prob_image, window, criteria) -> CvResult<RotatedRect>
struct KalmanFilter { new, predict, correct }
```

## opencv-objdetect

```rust
struct HOGDescriptor { new, compute, detect, detect_multi_scale, set_svm_detector }
struct CascadeClassifier { new, load, empty, detect_multi_scale }
struct CascadeModel { is_empty, to_json, from_json, load, save }
struct QRCodeDetector { new, detect, decode, detect_and_decode }
group_rectangles(&mut Vec<Rect<i32>>, group_threshold, eps)
```

## opencv-features2d

```rust
struct KeyPoint { pt, size, angle, response, octave, class_id }
struct OrbParams { n_features, scale_factor, n_levels, edge_threshold, fast_threshold, patch_size }
struct DMatch { query_idx: i32, train_idx: i32, img_idx: i32, distance: f32 }
trait DescriptorMatcher { knn_match, match_ }
struct BFMatcher { new(norm, cross_check) }
detect(&Mat<u8>, &OrbParams) -> Vec<KeyPoint>
compute(&Mat<u8>, &[KeyPoint], &OrbParams) -> CvResult<Vec<Vec<u8>>>
detect_and_compute(&Mat<u8>, &OrbParams) -> CvResult<(Vec<KeyPoint>, Vec<Vec<u8>>)>
match_features(&[Vec<u8>], &[Vec<u8>], max_ratio) -> Vec<DMatch>
hamming(&[u8], &[u8]) -> u32
draw_matches(img1, kp1, img2, kp2, matches, out) -> CvResult<()>
draw_keypoints(img, kp, out, color) -> CvResult<()>
```

## opencv-calib3d

```rust
enum HomographyMethod { AllPoints, Ransac }
enum FundamentalMethod { AllPoints, Ransac }
enum SolvePnpMethod { Iterative, Epnp, P3p, Dls, Upnp, Ap3p, Ippe, IppeSquare, SqPnp }
find_homography(&[Point2d], &[Point2d], HomographyMethod, threshold, max_iters) -> CvResult<Mat<f64>>
find_fundamental_mat(&[Point2d], &[Point2d], FundamentalMethod, threshold, max_iters) -> CvResult<Mat<f64>>
rodrigues(&Mat<f64>, jacobian) -> CvResult<Mat<f64>>
project_points(object_points, rvec, tvec, camera_matrix, dist_coeffs) -> CvResult<Mat<f64>>
solve_pnp(object_points, image_points, camera_matrix, dist_coeffs, use_extrinsic_guess, flags) -> CvResult<(Mat<f64>, Mat<f64>)>
find_essential_mat(points1, points2, camera_matrix, method, prob, threshold) -> CvResult<(Mat<f64>, Mat<u8>)>
recover_pose(e, points1, points2, camera_matrix) -> CvResult<(Mat<f64>, Mat<f64>, i32)>
stereo_rectify(camera1, dist1, camera2, dist2, image_size, r, t) -> CvResult<(Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>)>
triangulate_points(p1, p2, proj1, proj2) -> CvResult<Mat<f64>>
undistort_points(&[Point2d], camera, dist) -> CvResult<Vec<Point2d>>
undistort_image(&Mat<u8>, camera, dist) -> CvResult<Mat<u8>>
decompose_essential_mat(&Mat<f64>) -> CvResult<(Mat<f64>, Mat<f64>)>
```

## opencv-photo

```rust
enum InpaintMethod { Telea, NavierStokes }
enum SeamlessCloneMethod { NormalClone, MixedClone, MonochromeTransfer }
brightness_contrast(&Mat<u8>, alpha, beta) -> Mat<u8>
gamma_correction(&Mat<u8>, gamma) -> Mat<u8>
white_balance_gray_world(&Mat<u8>) -> Mat<u8>
denoise_box(&Mat<u8>, ksize) -> Mat<u8>
denoise_gaussian(&Mat<u8>, ksize, sigma) -> Mat<u8>
denoise_median(&Mat<u8>, ksize) -> Mat<u8>
inpaint(&Mat<u8>, mask, radius, InpaintMethod) -> CvResult<Mat<u8>>
seamless_clone(src, dst, mask, center, SeamlessCloneMethod) -> CvResult<Mat<u8>>
fast_nl_means_denoising(src, h, template_window_size, search_window_size) -> CvResult<Mat<u8>>
```

## opencv-ml

```rust
struct TrainData { new, from_slices, get_samples, get_responses }
trait StatModel { train, predict, save, load, is_trained, is_classifier }
kmeans(data, k, best_labels, criteria, attempts, flags, centers) -> CvResult<f64>
struct KNearest { create, train, find_nearest }
struct NormalBayesClassifier { create, train, predict }
enum SvmTypes { CSvc, NuSvc, OneClass, EpsSvr, NuSvr }
enum SvmKernelTypes { Linear, Poly, Rbf, Sigmoid, Chi2, Inter }
struct SVM { create, set_type, set_kernel, set_c, set_gamma, train, predict }
enum LogisticRegressionMethods { Batch, MiniBatch }
enum LogisticRegressionRegKinds { RegDisable, RegL1, RegL2 }
struct LogisticRegression { create, set_learning_rate, train, predict }
struct DTrees { create, set_max_depth, train, predict }
struct RTrees { create, set_n_estimators, train, predict }
```

## opencv-flann

```rust
enum FlannIndexType { Linear, KDTree, KMeans }
enum FlannDistance { Euclidean, L2, Manhattan }
struct IndexParams { algorithm }
struct SearchParams { checks, eps }
struct Index { new, knn_search, radius_search, size, veclen }
trait IndexAlgorithm { knn_search, radius_search }
```

## opencv-stitching

```rust
enum Status { Ok, ErrNeedMoreImgs, ErrHomographyEstFail, ErrCameraParamsAdjustFail }
enum Mode { Panorama, Scans }
struct Stitcher { default, new, mode, set_warper, estimate_transform, compose_panorama, stitch }
trait Warper { warp_roi, warp }
struct PlaneWarper / CylindricalWarper / SphericalWarper { new, Default }
detail::GainCompensator { new, feed, apply, gains }
detail::MultiBandBlender { new, prepare, feed, blend, roi }
```

## opencv-dnn

```rust
enum Backend { Default, Halide, InferenceEngine, OpenCV }
enum Target { Cpu, OpenCL, OpenCLFP16, Myriad, Vulkan, Fpga, Cuda, CudaFP16, Hddl }
blob_from_image(image, scalefactor, size, mean, swap_rb, crop) -> CvResult<Mat<f32>>
trait Layer { forward, kind, blobs, params }
struct Net { new, with_input_name, add_layer, set_input, forward, forward_layers, read_from_disk, write_to_disk }
struct TensorShape { n, c, h, w }
```
