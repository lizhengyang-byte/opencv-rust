//! Linear and non-linear image filters for 8-bit images.
//!
//! All filters preserve the source channel count and process every channel
//! independently. Out-of-bounds pixels are sampled according to the supplied
//! [`BorderType`]; [`BorderType::Constant`] samples zero.

use opencv_core::{BorderType, CvError, CvResult, ErrorCode, Mat, Scalar, Size};

/// Sample an `u8` pixel at `(r, c)` with the given border policy.
///
/// The `Constant` sentinel `(-1, -1)` and the `Transparent` case both yield
/// zero.
fn border_sample(src: &Mat<u8>, r: i32, c: i32, ch: usize, border: BorderType) -> u8 {
    let rows = src.rows() as i32;
    let cols = src.cols() as i32;
    match border.map(c, r, cols, rows) {
        Some((-1, -1)) => 0,
        Some((cc, rr)) => src.at(rr as usize, cc as usize, ch),
        None => 0,
    }
}

/// Sample an `f64` pixel at `(r, c)` with the given border policy.
fn border_sample_f64(src: &Mat<f64>, r: i32, c: i32, ch: usize, border: BorderType) -> f64 {
    let rows = src.rows() as i32;
    let cols = src.cols() as i32;
    match border.map(c, r, cols, rows) {
        Some((-1, -1)) => 0.0,
        Some((cc, rr)) => src.at(rr as usize, cc as usize, ch),
        None => 0.0,
    }
}

/// Validate a rectangular box-filter size: positive and odd in both axes.
fn validate_box_size(ksize: Size<i32>) -> CvResult<()> {
    if ksize.width <= 0 || ksize.height <= 0 || ksize.width % 2 == 0 || ksize.height % 2 == 0 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "kernel size must be positive and odd in both dimensions",
        ));
    }
    Ok(())
}

/// Build a normalized 1-D Gaussian kernel.
///
/// When `sigma <= 0`, OpenCV's default formula is used:
/// `sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8`. The kernel is normalized so
/// that its values sum to `1.0`.
///
/// # Errors
///
/// Returns [`ErrorCode::OutOfRange`] when `ksize` is zero or even.
pub fn get_gaussian_kernel(ksize: usize, sigma: f64) -> CvResult<Mat<f64>> {
    if ksize == 0 || ksize % 2 == 0 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "kernel size must be a positive odd number",
        ));
    }
    let sigma = if sigma <= 0.0 {
        0.3 * ((ksize - 1) as f64 * 0.5 - 1.0) + 0.8
    } else {
        sigma
    };

    let half = (ksize - 1) / 2;
    let two_sigma2 = 2.0 * sigma * sigma;
    let mut kernel: Vec<f64> = (0..ksize)
        .map(|i| {
            let x = (i as i32 - half as i32) as f64;
            (-x * x / two_sigma2).exp()
        })
        .collect();

    let sum: f64 = kernel.iter().sum();
    for v in kernel.iter_mut() {
        *v /= sum;
    }
    Mat::from_slice(1, ksize, 1, kernel)
}

/// Normalized box blur (every output pixel is the mean of its local window).
///
/// # Errors
///
/// Returns [`ErrorCode::OutOfRange`] when `ksize` is not positive and odd.
pub fn blur(src: &Mat<u8>, ksize: Size<i32>, border: BorderType) -> CvResult<Mat<u8>> {
    validate_box_size(ksize)?;
    box_filter_impl(src, ksize, true, border)
}

/// Box filter, optionally normalized.
///
/// When `normalize` is `true` the output is the window mean; otherwise the
/// window sum is kept and saturated to `u8`, matching OpenCV's unnormalized
/// `boxFilter`.
///
/// # Errors
///
/// Returns [`ErrorCode::OutOfRange`] when `ksize` is not positive and odd.
pub fn box_filter(
    src: &Mat<u8>,
    ksize: Size<i32>,
    normalize: bool,
    border: BorderType,
) -> CvResult<Mat<u8>> {
    validate_box_size(ksize)?;
    box_filter_impl(src, ksize, normalize, border)
}

/// Shared implementation for [`blur`] and [`box_filter`].
fn box_filter_impl(
    src: &Mat<u8>,
    ksize: Size<i32>,
    normalize: bool,
    border: BorderType,
) -> CvResult<Mat<u8>> {
    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();
    let half_w = (ksize.width / 2) as i32;
    let half_h = (ksize.height / 2) as i32;
    let area = (ksize.width * ksize.height) as f64;

    let mut out = Mat::zeros(rows, cols, chans);
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut sum = 0.0;
                for kr in -half_h..=half_h {
                    for kc in -half_w..=half_w {
                        sum += border_sample(src, r as i32 + kr, c as i32 + kc, ch, border) as f64;
                    }
                }
                let value = if normalize { sum / area } else { sum };
                *out.at_mut(r, c, ch) = u8::from_f64(value);
            }
        }
    }
    Ok(out)
}

/// Separable Gaussian blur.
///
/// If either sigma is `<= 0`, it is derived from the corresponding kernel size
/// with OpenCV's default formula.
///
/// # Errors
///
/// Returns [`ErrorCode::OutOfRange`] when either kernel dimension is not
/// positive and odd.
pub fn gaussian_blur(
    src: &Mat<u8>,
    ksize: Size<i32>,
    sigma_x: f64,
    sigma_y: f64,
    border: BorderType,
) -> CvResult<Mat<u8>> {
    if ksize.width <= 0 || ksize.height <= 0 || ksize.width % 2 == 0 || ksize.height % 2 == 0 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "kernel size must be positive and odd in both dimensions",
        ));
    }

    let kx = get_gaussian_kernel(ksize.width as usize, sigma_x)?;
    let ky = get_gaussian_kernel(ksize.height as usize, sigma_y)?;
    let kxv: Vec<f64> = kx.as_slice().to_vec();
    let kyv: Vec<f64> = ky.as_slice().to_vec();

    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();
    let half_w = ksize.width as usize / 2;
    let half_h = ksize.height as usize / 2;

    // Horizontal pass: temporary floating-point buffer.
    let mut temp = vec![0.0; rows * cols * chans];
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut acc = 0.0;
                for j in 0..ksize.width as usize {
                    let cc = c as i32 + j as i32 - half_w as i32;
                    acc += kxv[j] * border_sample(src, r as i32, cc, ch, border) as f64;
                }
                temp[(r * cols + c) * chans + ch] = acc;
            }
        }
    }

    // Vertical pass, clamping the temporary buffer like a replicated border.
    let mut out = Mat::zeros(rows, cols, chans);
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut acc = 0.0;
                for i in 0..ksize.height as usize {
                    let rr = r as i32 + i as i32 - half_h as i32;
                    let rr_c = rr.clamp(0, rows as i32 - 1) as usize;
                    acc += kyv[i] * temp[(rr_c * cols + c) * chans + ch];
                }
                *out.at_mut(r, c, ch) = u8::from_f64(acc);
            }
        }
    }
    Ok(out)
}

/// Per-channel median blur with a square window of side `ksize`.
///
/// The border is replicated (edge pixels are clamped).
///
/// # Errors
///
/// Returns [`ErrorCode::OutOfRange`] when `ksize` is zero or even.
pub fn median_blur(src: &Mat<u8>, ksize: usize) -> CvResult<Mat<u8>> {
    if ksize == 0 || ksize % 2 == 0 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "median kernel size must be a positive odd number",
        ));
    }
    let half = ksize / 2;
    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();

    let mut out = Mat::zeros(rows, cols, chans);
    let mut window: Vec<u8> = Vec::with_capacity(ksize * ksize);

    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                window.clear();
                for kr in 0..ksize {
                    for kc in 0..ksize {
                        let rr = (r as i32 + kr as i32 - half as i32).clamp(0, rows as i32 - 1);
                        let cc = (c as i32 + kc as i32 - half as i32).clamp(0, cols as i32 - 1);
                        window.push(src.at(rr as usize, cc as usize, ch));
                    }
                }
                window.sort();
                *out.at_mut(r, c, ch) = window[half];
            }
        }
    }
    Ok(out)
}

/// Standard Sobel derivative kernels.
///
/// Returns the `x`-derivative kernel, the `y`-derivative kernel, and the kernel
/// side length. `ksize = 1` uses the basic 3x3 Sobel pair.
fn sobel_kernels(ksize: i32) -> CvResult<(Vec<i32>, Vec<i32>, usize)> {
    match ksize {
        1 | 3 => Ok((
            vec![-1, 0, 1, -2, 0, 2, -1, 0, 1],
            vec![-1, -2, -1, 0, 0, 0, 1, 2, 1],
            3,
        )),
        5 => Ok((
            vec![
                -1, -2, 0, 2, 1, -4, -8, 0, 8, 4, -6, -12, 0, 12, 6, -4, -8, 0, 8, 4, -1, -2, 0, 2,
                1,
            ],
            vec![
                -1, -4, -6, -4, -1, -2, -8, -12, -8, -2, 0, 0, 0, 0, 0, 2, 8, 12, 8, 2, 1, 4, 6, 4,
                1,
            ],
            5,
        )),
        7 => Ok((
            vec![
                -1, -4, -5, 0, 5, 4, 1, -6, -24, -30, 0, 30, 24, 6, -15, -60, -75, 0, 75, 60, 15,
                -20, -80, -100, 0, 100, 80, 20, -15, -60, -75, 0, 75, 60, 15, -6, -24, -30, 0, 30,
                24, 6, -1, -4, -5, 0, 5, 4, 1,
            ],
            vec![
                -1, -6, -15, -20, -15, -6, -1, -4, -24, -60, -80, -60, -24, -4, -5, -30, -75, -100,
                -75, -30, -5, 0, 0, 0, 0, 0, 0, 0, 5, 30, 75, 100, 75, 30, 5, 4, 24, 60, 80, 60,
                24, 4, 1, 6, 15, 20, 15, 6, 1,
            ],
            7,
        )),
        _ => Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "sobel ksize must be 1, 3, 5 or 7",
        )),
    }
}

/// Sobel operator, producing a signed 16-bit result.
///
/// `dx` and `dy` are the derivative orders; exactly one must be non-zero. The
/// filtered value is `result * scale + delta`, saturated to `i16`.
///
/// # Errors
///
/// Returns [`ErrorCode::OutOfRange`] for an invalid derivative order or kernel
/// size.
pub fn sobel(
    src: &Mat<u8>,
    dx: i32,
    dy: i32,
    ksize: i32,
    scale: f64,
    delta: f64,
    border: BorderType,
) -> CvResult<Mat<i16>> {
    if dx < 0 || dy < 0 || dx > 1 || dy > 1 || (dx + dy) == 0 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "dx and dy must each be 0 or 1, with at least one non-zero",
        ));
    }
    let (kx, ky, k) = sobel_kernels(ksize)?;
    let kernel = if dx > 0 { &kx } else { &ky };
    let half = k / 2;

    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();
    let mut out = Mat::zeros(rows, cols, chans);

    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut acc = 0.0;
                for i in 0..k {
                    for j in 0..k {
                        let rr = r as i32 + i as i32 - half as i32;
                        let cc = c as i32 + j as i32 - half as i32;
                        acc += kernel[i * k + j] as f64
                            * border_sample(src, rr, cc, ch, border) as f64;
                    }
                }
                *out.at_mut(r, c, ch) = i16::from_f64(acc * scale + delta);
            }
        }
    }
    Ok(out)
}

/// Scharr operator (3x3), producing a signed 16-bit result.
///
/// `dx` and `dy` are the derivative orders; exactly one must be non-zero. The
/// filtered value is `result * scale + delta`, saturated to `i16`.
///
/// # Errors
///
/// Returns [`ErrorCode::OutOfRange`] for an invalid derivative order.
pub fn scharr(
    src: &Mat<u8>,
    dx: i32,
    dy: i32,
    scale: f64,
    delta: f64,
    border: BorderType,
) -> CvResult<Mat<i16>> {
    if dx < 0 || dy < 0 || dx > 1 || dy > 1 || (dx + dy) == 0 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "dx and dy must each be 0 or 1, with at least one non-zero",
        ));
    }
    let kx = vec![-3, 0, 3, -10, 0, 10, -3, 0, 3];
    let ky = vec![-3, -10, -3, 0, 0, 0, 3, 10, 3];
    let kernel = if dx > 0 { &kx } else { &ky };
    let k = 3;
    let half = 1;

    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();
    let mut out = Mat::zeros(rows, cols, chans);

    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut acc = 0.0;
                for i in 0..k {
                    for j in 0..k {
                        let rr = r as i32 + i as i32 - half as i32;
                        let cc = c as i32 + j as i32 - half as i32;
                        acc += kernel[i * k + j] as f64
                            * border_sample(src, rr, cc, ch, border) as f64;
                    }
                }
                *out.at_mut(r, c, ch) = i16::from_f64(acc * scale + delta);
            }
        }
    }
    Ok(out)
}

/// Laplacian operator, producing a signed 16-bit result.
///
/// `ksize = 1` uses the 4-neighbour kernel `[[0,1,0],[1,-4,1],[0,1,0]]`;
/// `ksize = 3` uses the 8-neighbour kernel `[[1,1,1],[1,-8,1],[1,1,1]]`. The
/// filtered value is `result * scale + delta`, saturated to `i16`.
///
/// # Errors
///
/// Returns [`ErrorCode::OutOfRange`] for an unsupported kernel size.
pub fn laplacian(
    src: &Mat<u8>,
    ksize: i32,
    scale: f64,
    delta: f64,
    border: BorderType,
) -> CvResult<Mat<i16>> {
    let kernel: Vec<i32> = match ksize {
        1 => vec![0, 1, 0, 1, -4, 1, 0, 1, 0],
        3 => vec![1, 1, 1, 1, -8, 1, 1, 1, 1],
        _ => {
            return Err(CvError::with_code(
                ErrorCode::OutOfRange,
                "laplacian ksize must be 1 or 3",
            ))
        }
    };
    let k = 3;
    let half = 1;

    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();
    let mut out = Mat::zeros(rows, cols, chans);

    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut acc = 0.0;
                for i in 0..k {
                    for j in 0..k {
                        let rr = r as i32 + i as i32 - half as i32;
                        let cc = c as i32 + j as i32 - half as i32;
                        acc += kernel[i * k + j] as f64
                            * border_sample(src, rr, cc, ch, border) as f64;
                    }
                }
                *out.at_mut(r, c, ch) = i16::from_f64(acc * scale + delta);
            }
        }
    }
    Ok(out)
}

/// Quantize the gradient direction `(gx, gy)` to one of four sectors.
///
/// Returns `0` for horizontal, `1` for 45 degrees, `2` for vertical and
/// `3` for 135 degrees.
fn quantize_direction(gx: f64, gy: f64) -> u8 {
    let theta = gy.atan2(gx).to_degrees();
    let t = (theta + 180.0) % 180.0;
    if t < 22.5 || t >= 157.5 {
        0
    } else if t < 67.5 {
        1
    } else if t < 112.5 {
        2
    } else {
        3
    }
}

/// Canny edge detector.
///
/// Pipeline: 5x5 Gaussian blur, Sobel gradients, magnitude and orientation
/// quantization, non-maximum suppression, and double-threshold hysteresis
/// performed with an explicit stack (no recursion). The output is a
/// single-channel `u8` map where `255` marks an edge.
///
/// # Errors
///
/// Returns [`ErrorCode::BadSize`] for an empty source and
/// [`ErrorCode::BadNumChannels`] when the source is not single-channel.
pub fn canny(
    src: &Mat<u8>,
    threshold1: f64,
    threshold2: f64,
    aperture_size: i32,
    l2_gradient: bool,
) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source image is empty",
        ));
    }
    if src.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "Canny expects a single-channel source",
        ));
    }
    if !matches!(aperture_size, 3 | 5 | 7) {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "Canny aperture size must be 3, 5 or 7",
        ));
    }

    let rows = src.rows();
    let cols = src.cols();

    // 1. 5x5 Gaussian blur.
    let blurred = gaussian_blur(src, Size::new(5, 5), 0.0, 0.0, BorderType::Reflect101)?;

    // 2. Sobel gradients.
    let gx = sobel(
        &blurred,
        1,
        0,
        aperture_size,
        1.0,
        0.0,
        BorderType::Reflect101,
    )?;
    let gy = sobel(
        &blurred,
        0,
        1,
        aperture_size,
        1.0,
        0.0,
        BorderType::Reflect101,
    )?;

    // 3. Magnitude and orientation.
    let mut mag = vec![0.0; rows * cols];
    let mut angle = vec![0u8; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let x = gx.at(r, c, 0) as f64;
            let y = gy.at(r, c, 0) as f64;
            mag[idx] = if l2_gradient {
                (x * x + y * y).sqrt()
            } else {
                x.abs() + y.abs()
            };
            angle[idx] = quantize_direction(x, y);
        }
    }

    // 4. Non-maximum suppression.
    let mut nms = vec![0.0; rows * cols];
    for r in 1..rows - 1 {
        for c in 1..cols - 1 {
            let idx = r * cols + c;
            let ((r1, c1), (r2, c2)) = match angle[idx] {
                0 => ((r, c - 1), (r, c + 1)),
                1 => ((r - 1, c + 1), (r + 1, c - 1)),
                2 => ((r - 1, c), (r + 1, c)),
                _ => ((r - 1, c - 1), (r + 1, c + 1)),
            };
            let m1 = mag[r1 * cols + c1];
            let m2 = mag[r2 * cols + c2];
            if mag[idx] >= m1 && mag[idx] >= m2 {
                nms[idx] = mag[idx];
            }
        }
    }

    // 5. Double threshold and hysteresis via an explicit stack.
    let low = threshold1.min(threshold2);
    let high = threshold1.max(threshold2);
    let mut edge = vec![0u8; rows * cols];
    let mut stack: Vec<(usize, usize)> = Vec::new();

    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            if nms[idx] >= high {
                edge[idx] = 255;
                stack.push((r, c));
            } else if nms[idx] >= low {
                edge[idx] = 128; // weak candidate
            }
        }
    }

    while let Some((r, c)) = stack.pop() {
        for dr in -1..=1 {
            for dc in -1..=1 {
                let rr = r as i32 + dr;
                let cc = c as i32 + dc;
                if rr < 0 || rr >= rows as i32 || cc < 0 || cc >= cols as i32 {
                    continue;
                }
                let idx = rr as usize * cols + cc as usize;
                if edge[idx] == 128 {
                    edge[idx] = 255;
                    stack.push((rr as usize, cc as usize));
                }
            }
        }
    }

    for v in edge.iter_mut() {
        if *v == 128 {
            *v = 0;
        }
    }

    Mat::from_slice(rows, cols, 1, edge)
}

/// Apply a separable 1-D Gaussian `[1, 4, 6, 4, 1]` kernel twice (rows then
/// columns). The kernel weights are supplied already normalized; the caller
/// decides whether the second pass keeps the OpenCV upscaling factor.
fn separable_gaussian(src: &Mat<u8>, kernel: &[f64; 5], border: BorderType) -> CvResult<Mat<u8>> {
    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();
    let half = 2;

    let mut temp = vec![0.0; rows * cols * chans];
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut acc = 0.0;
                for j in 0..5 {
                    let cc = c as i32 + j as i32 - half as i32;
                    acc += kernel[j] * border_sample(src, r as i32, cc, ch, border) as f64;
                }
                temp[(r * cols + c) * chans + ch] = acc;
            }
        }
    }

    let mut out = Mat::zeros(rows, cols, chans);
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut acc = 0.0;
                for i in 0..5 {
                    let rr = r as i32 + i as i32 - half as i32;
                    let rr_c = rr.clamp(0, rows as i32 - 1) as usize;
                    acc += kernel[i] * temp[(rr_c * cols + c) * chans + ch];
                }
                *out.at_mut(r, c, ch) = u8::from_f64(acc);
            }
        }
    }
    Ok(out)
}

/// Downsample by one octave (OpenCV `pyrDown`).
///
/// Applies the separable Gaussian `[1, 4, 6, 4, 1] / 16` kernel, then keeps
/// the even rows and columns. Output size is `floor((size + 1) / 2)` per axis.
pub fn pyr_down(src: &Mat<u8>, border: BorderType) -> CvResult<Mat<u8>> {
    let kernel: [f64; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let blurred = separable_gaussian(src, &kernel, border)?;

    let out_rows = (blurred.rows() + 1) / 2;
    let out_cols = (blurred.cols() + 1) / 2;
    let chans = blurred.channels();
    let mut out = Mat::zeros(out_rows, out_cols, chans);

    for r in 0..out_rows {
        for c in 0..out_cols {
            for ch in 0..chans {
                *out.at_mut(r, c, ch) = blurred.at(r * 2, c * 2, ch);
            }
        }
    }
    Ok(out)
}

/// Upsample by one octave (OpenCV `pyrUp`).
///
/// Inserts zero rows and columns, then applies the separable Gaussian
/// `[1, 4, 6, 4, 1]` kernel scaled by `4` (`/4`). Output size is twice the
/// input size per axis.
pub fn pyr_up(src: &Mat<u8>, border: BorderType) -> CvResult<Mat<u8>> {
    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();
    let out_rows = rows * 2;
    let out_cols = cols * 2;

    let mut up = Mat::zeros(out_rows, out_cols, chans);
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                *up.at_mut(r * 2, c * 2, ch) = src.at(r, c, ch);
            }
        }
    }

    // After zero insertion the Gaussian kernel is multiplied by 4 to preserve
    // brightness: [1, 4, 6, 4, 1] / 16 * 4 == [1, 4, 6, 4, 1] / 4.
    let kernel: [f64; 5] = [0.25, 1.0, 1.5, 1.0, 0.25];
    separable_gaussian(&up, &kernel, border)
}

/// General 2-D correlation filter, matching OpenCV `filter2D`.
///
/// The kernel is correlated (not convolved), so it is used as-is over the
/// local window. The kernel must be single-channel and odd-sized in both
/// dimensions. The channel count of the source is preserved.
///
/// # Errors
///
/// Returns [`ErrorCode::OutOfRange`] for an empty or even-sized kernel, and
/// [`ErrorCode::BadNumChannels`] for a multi-channel kernel.
pub fn filter_2d(src: &Mat<f64>, kernel: &Mat<f64>, border: BorderType) -> CvResult<Mat<f64>> {
    let kr = kernel.rows();
    let kc = kernel.cols();
    if kr == 0 || kc == 0 || kr % 2 == 0 || kc % 2 == 0 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "kernel must be non-empty and odd-sized in both dimensions",
        ));
    }
    if kernel.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "kernel must be single-channel",
        ));
    }

    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();
    let half_r = kr / 2;
    let half_c = kc / 2;
    let mut out = Mat::zeros(rows, cols, chans);

    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut acc = 0.0;
                for i in 0..kr {
                    for j in 0..kc {
                        let rr = r as i32 + i as i32 - half_r as i32;
                        let cc = c as i32 + j as i32 - half_c as i32;
                        acc += kernel.at(i, j, 0) * border_sample_f64(src, rr, cc, ch, border);
                    }
                }
                *out.at_mut(r, c, ch) = acc;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_kernel_sums_to_one() {
        for ksize in [1usize, 3, 5, 7] {
            let kernel = get_gaussian_kernel(ksize, 0.0).unwrap();
            let sum: f64 = kernel.iter().map(|v| *v).sum();
            assert!((sum - 1.0).abs() < 1e-9, "kernel sum = {sum}");
            assert_eq!(kernel.cols(), ksize);
        }
    }

    #[test]
    fn blur_constant_image_unchanged() {
        let src = Mat::<u8>::from_value(6, 6, 1, 100);
        let blurred = blur(&src, Size::new(3, 3), BorderType::Reflect101).unwrap();
        for r in 0..6 {
            for c in 0..6 {
                assert_eq!(blurred.at(r, c, 0), 100);
            }
        }
    }

    #[test]
    fn median_blur_removes_salt_and_pepper() {
        let mut data = vec![128u8; 7 * 7];
        // Inject salt and pepper at interior positions.
        data[1 * 7 + 1] = 255;
        data[1 * 7 + 3] = 0;
        data[3 * 7 + 2] = 255;
        data[5 * 7 + 4] = 0;
        let src = Mat::from_slice(7, 7, 1, data).unwrap();
        let denoised = median_blur(&src, 3).unwrap();
        for r in 0..7 {
            for c in 0..7 {
                assert_eq!(denoised.at(r, c, 0), 128);
            }
        }
    }

    #[test]
    fn sobel_detects_vertical_edge_with_correct_sign() {
        // 5 rows x 9 columns: left half dark, right half bright.
        let mut src = Mat::<u8>::zeros(5, 9, 1);
        for r in 0..5 {
            for c in 0..9 {
                *src.at_mut(r, c, 0) = if c < 4 { 0 } else { 255 };
            }
        }
        let gx = sobel(&src, 1, 0, 3, 1.0, 0.0, BorderType::Reflect101).unwrap();
        // Edge between column 3 (dark) and column 4 (bright): x-derivative positive.
        assert!(gx.at(2, 4, 0) > 0);
        // Dark interior: derivative near zero.
        assert_eq!(gx.at(2, 1, 0), 0);
        // Bright interior: derivative near zero.
        assert_eq!(gx.at(2, 7, 0), 0);
    }

    #[test]
    fn canny_synthetic_rectangle_produces_outline() {
        let n = 16;
        let mut src = Mat::<u8>::zeros(n, n, 1);
        // White rectangle inside a black background.
        for r in 3..=12 {
            for c in 3..=12 {
                *src.at_mut(r, c, 0) = 255;
            }
        }
        let edges = canny(&src, 50.0, 150.0, 3, false).unwrap();
        assert_eq!(edges.rows(), n);
        assert_eq!(edges.cols(), n);

        let edge_count: usize = edges.iter().filter(|&&v| v == 255).count();
        assert!(edge_count > 0, "expected some edge pixels");

        // Outline is symmetric: top and bottom halves, left and right halves.
        let top: Vec<(usize, usize)> = (0..n / 2)
            .flat_map(|r| (0..n).map(move |c| (r, c)))
            .collect();
        let bottom: Vec<(usize, usize)> = (n / 2..n)
            .flat_map(|r| (0..n).map(move |c| (r, c)))
            .collect();
        let left: Vec<(usize, usize)> = (0..n)
            .flat_map(|r| (0..n / 2).map(move |c| (r, c)))
            .collect();
        let right: Vec<(usize, usize)> = (0..n)
            .flat_map(|r| (n / 2..n).map(move |c| (r, c)))
            .collect();
        let count = |pts: &[(usize, usize)]| {
            pts.iter()
                .filter(|&&(r, c)| edges.at(r, c, 0) == 255)
                .count()
        };
        let top_n = count(&top);
        let bottom_n = count(&bottom);
        let left_n = count(&left);
        let right_n = count(&right);
        assert!(top_n > 0 && bottom_n > 0, "top and bottom edges present");
        assert!(left_n > 0 && right_n > 0, "left and right edges present");
        assert!(top_n.abs_diff(bottom_n) <= 2);
        assert!(left_n.abs_diff(right_n) <= 2);
    }

    #[test]
    fn pyr_down_halves_size() {
        let src = Mat::<u8>::from_value(10, 8, 1, 200);
        let down = pyr_down(&src, BorderType::Reflect101).unwrap();
        assert_eq!(down.rows(), 5);
        assert_eq!(down.cols(), 4);
    }

    #[test]
    fn pyr_up_doubles_size() {
        let src = Mat::<u8>::from_value(5, 4, 1, 120);
        let up = pyr_up(&src, BorderType::Reflect101).unwrap();
        assert_eq!(up.rows(), 10);
        assert_eq!(up.cols(), 8);
    }

    #[test]
    fn filter_2d_hand_computed_case() {
        // All-ones 3x3 source, all-ones 3x3 kernel: center correlation = 9.
        let src = Mat::<f64>::from_value(3, 3, 1, 1.0);
        let kernel = Mat::<f64>::from_value(3, 3, 1, 1.0);
        let out = filter_2d(&src, &kernel, BorderType::Constant).unwrap();
        assert_eq!(out.at(1, 1, 0), 9.0);

        // A horizontal edge detector should vanish on a constant image (interior).
        let edge_kernel = Mat::from_slice(
            3,
            3,
            1,
            vec![-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
        )
        .unwrap();
        let out2 = filter_2d(&src, &edge_kernel, BorderType::Constant).unwrap();
        assert_eq!(out2.at(1, 1, 0), 0.0);
    }

    #[test]
    fn box_filter_unnormalized_sums_window() {
        let src = Mat::<u8>::from_value(3, 3, 1, 10);
        let out = box_filter(&src, Size::new(3, 3), false, BorderType::Constant).unwrap();
        // 9 pixels of 10 -> 90, saturated to u8.
        assert_eq!(out.at(1, 1, 0), 90);
    }
}
