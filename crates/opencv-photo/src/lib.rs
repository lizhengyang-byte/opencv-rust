//! # opencv-photo
//!
//! Computational photography: brightness/contrast adjustment, gamma correction,
//! gray-world white balance, spatial denoising (box, Gaussian, median,
//! non-local means), Telea / Navier-Stokes inpainting and Poisson seamless
//! cloning.
//!
//! All entry points operate on [`Mat<u8>`] matrices. Point-wise and filtering
//! operations accept 1, 3 and 4 channel images; white balance expects a
//! three-channel BGR image; inpainting and seamless cloning accept single- or
//! three-channel images.

#![warn(missing_docs)]

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Point2i, Scalar};

/// Clamp a signed pixel coordinate into the `[0, max_len)` range, replicating
/// the border pixel outside the image.
#[inline]
fn clamp_coord(v: isize, max_len: usize) -> usize {
    v.max(0).min(max_len as isize - 1) as usize
}

/// Return the four valid 4-neighbors of a pixel `(r, c)`.
fn four_neighbors(r: usize, c: usize, rows: usize, cols: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(4);
    if r > 0 {
        out.push((r - 1, c));
    }
    if r + 1 < rows {
        out.push((r + 1, c));
    }
    if c > 0 {
        out.push((r, c - 1));
    }
    if c + 1 < cols {
        out.push((r, c + 1));
    }
    out
}

/// Normalize a filter window size: non-positive falls back to `default`, even
/// sizes are shrunk to the nearest odd value, and the result is at least one.
fn odd_window(size: i32, default: usize) -> usize {
    let s = if size <= 0 { default } else { size as usize };
    let s = if s % 2 == 0 { s - 1 } else { s };
    s.max(1)
}

/// Adjust brightness and contrast of an image.
///
/// Applies `dst = saturate(alpha * src + beta)` per channel, matching
/// `cv::Mat::convertTo`. `alpha` controls contrast, `beta` controls brightness.
/// Supports 1, 3 and 4 channel images.
///
/// # Arguments
/// * `src` — source 8-bit image.
/// * `alpha` — contrast gain applied to every pixel.
/// * `beta` — brightness offset added to every pixel.
///
/// # Returns
/// A new 8-bit image with the transformed pixel values, saturated to `[0, 255]`.
pub fn brightness_contrast(src: &Mat<u8>, alpha: f64, beta: f64) -> Mat<u8> {
    src.convert_to::<u8>(alpha, beta)
}

/// Apply gamma correction to an 8-bit image.
///
/// Computes `dst = 255 * (src / 255)^(1 / gamma)` per channel. A `gamma` of
/// one leaves the image unchanged; values above one brighten shadows, values
/// below one darken them. Non-positive or non-finite `gamma` is treated as
/// identity and the source image is returned unchanged.
///
/// # Arguments
/// * `src` — source 8-bit image.
/// * `gamma` — gamma exponent, must be strictly greater than zero.
///
/// # Returns
/// A gamma-corrected 8-bit image.
pub fn gamma_correction(src: &Mat<u8>, gamma: f64) -> Mat<u8> {
    if gamma <= 0.0 || !gamma.is_finite() {
        return src.clone();
    }
    let inv_gamma = 1.0 / gamma;
    Mat::from_fn(src.rows(), src.cols(), src.channels(), |r, c, ch| {
        let normalized = src.at(r, c, ch) as f64 / 255.0;
        u8::from_f64(255.0 * normalized.powf(inv_gamma))
    })
}

/// Gray-world white balance for a three-channel BGR image.
///
/// Computes the per-channel mean, the global mean of those channel means, and
/// rescales each channel by `global / channel_mean`. The per-channel scale is
/// capped to avoid amplifying near-black channels, and results are saturated to
/// `[0, 255]`.
///
/// # Arguments
/// * `src` — source 8-bit three-channel image.
///
/// # Returns
/// A white-balanced 8-bit image. If the source does not have three channels, a
/// clone of the source is returned unchanged.
pub fn white_balance_gray_world(src: &Mat<u8>) -> Mat<u8> {
    if src.channels() != 3 {
        return src.clone();
    }

    let planes = src.split();
    let means: Vec<f64> = planes
        .iter()
        .map(|plane| opencv_core::mean(plane).v[0])
        .collect();
    let global_mean = means.iter().sum::<f64>() / means.len() as f64;

    const MAX_SCALE: f64 = 4.0;
    let scales: Vec<f64> = means
        .iter()
        .map(|&channel_mean| {
            if channel_mean < 1e-6 {
                1.0
            } else {
                (global_mean / channel_mean).min(MAX_SCALE)
            }
        })
        .collect();

    Mat::from_fn(src.rows(), src.cols(), src.channels(), |r, c, ch| {
        u8::from_f64(src.at(r, c, ch) as f64 * scales[ch])
    })
}

/// Per-channel box (mean) blur with replicated borders.
///
/// Every output pixel is the arithmetic mean of its `ksize x ksize` window.
/// Coordinates outside the image are clamped to the border pixel (replicate
/// border).
///
/// # Arguments
/// * `src` — source 8-bit image.
/// * `ksize` — side length of the square averaging window.
///
/// # Returns
/// The blurred 8-bit image.
pub fn denoise_box(src: &Mat<u8>, ksize: usize) -> Mat<u8> {
    let half = ksize / 2;
    let rows = src.rows();
    let cols = src.cols();
    let channels = src.channels();
    let mut out = Mat::zeros(rows, cols, channels);

    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..channels {
                let mut sum = 0.0f64;
                let mut count = 0.0f64;
                for dr in 0..ksize {
                    let rr = clamp_coord(r as isize - half as isize + dr as isize, rows);
                    for dc in 0..ksize {
                        let cc = clamp_coord(c as isize - half as isize + dc as isize, cols);
                        sum += src.at(rr, cc, ch) as f64;
                        count += 1.0;
                    }
                }
                *out.at_mut(r, c, ch) = u8::from_f64(sum / count);
            }
        }
    }
    out
}

/// Build a normalized 1D zero-mean Gaussian kernel of length `ksize`.
///
/// When `sigma <= 0.0`, the standard deviation is derived from the kernel size
/// as in OpenCV: `sigma = 0.3 * ((ksize - 1) / 2) + 0.08`.
fn gaussian_kernel(ksize: usize, sigma: f64) -> Vec<f64> {
    let half = (ksize - 1) as f64 / 2.0;
    let s = if sigma > 0.0 { sigma } else { 0.3 * half + 0.08 };
    let two_sigma_sq = 2.0 * s * s;

    let mut kernel: Vec<f64> = (0..ksize)
        .map(|i| {
            let x = i as f64 - half;
            (-x * x / two_sigma_sq).exp()
        })
        .collect();
    let sum: f64 = kernel.iter().sum();
    for weight in kernel.iter_mut() {
        *weight /= sum;
    }
    kernel
}

/// Per-channel separable Gaussian blur with replicated borders.
///
/// The 2D Gaussian is applied as two 1D passes: first horizontally, then
/// vertically. Coordinates outside the image are clamped to the border pixel.
///
/// # Arguments
/// * `src` — source 8-bit image.
/// * `ksize` — side length of the square Gaussian window.
/// * `sigma` — standard deviation of the Gaussian; non-positive values fall
///   back to a size-derived default.
///
/// # Returns
/// The Gaussian-blurred 8-bit image.
pub fn denoise_gaussian(src: &Mat<u8>, ksize: usize, sigma: f64) -> Mat<u8> {
    let kernel = gaussian_kernel(ksize, sigma);
    let half = ksize / 2;
    let rows = src.rows();
    let cols = src.cols();
    let channels = src.channels();

    // Horizontal pass, kept in a floating-point working buffer.
    let mut horizontal = vec![0.0f64; rows * cols * channels];
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..channels {
                let mut acc = 0.0f64;
                for (i, &weight) in kernel.iter().enumerate() {
                    let cc = clamp_coord(c as isize - half as isize + i as isize, cols);
                    acc += src.at(r, cc, ch) as f64 * weight;
                }
                horizontal[(r * cols + c) * channels + ch] = acc;
            }
        }
    }

    // Vertical pass over the horizontal result.
    let mut out = Mat::zeros(rows, cols, channels);
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..channels {
                let mut acc = 0.0f64;
                for (i, &weight) in kernel.iter().enumerate() {
                    let rr = clamp_coord(r as isize - half as isize + i as isize, rows);
                    acc += horizontal[(rr * cols + c) * channels + ch] * weight;
                }
                *out.at_mut(r, c, ch) = u8::from_f64(acc);
            }
        }
    }
    out
}

/// Per-channel median filter with replicated borders.
///
/// Every output pixel is the median of its `ksize x ksize` window, which
/// suppresses isolated salt-and-pepper outliers while preserving edges.
/// Coordinates outside the image are clamped to the border pixel.
///
/// # Arguments
/// * `src` — source 8-bit image.
/// * `ksize` — side length of the square median window.
///
/// # Returns
/// The median-filtered 8-bit image.
pub fn denoise_median(src: &Mat<u8>, ksize: usize) -> Mat<u8> {
    let half = ksize / 2;
    let rows = src.rows();
    let cols = src.cols();
    let channels = src.channels();
    let mut out = Mat::zeros(rows, cols, channels);
    let mut window: Vec<u8> = Vec::with_capacity(ksize * ksize);

    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..channels {
                window.clear();
                for dr in 0..ksize {
                    let rr = clamp_coord(r as isize - half as isize + dr as isize, rows);
                    for dc in 0..ksize {
                        let cc = clamp_coord(c as isize - half as isize + dc as isize, cols);
                        window.push(src.at(rr, cc, ch));
                    }
                }
                window.sort_unstable();
                *out.at_mut(r, c, ch) = window[window.len() / 2];
            }
        }
    }
    out
}

/// Inpainting methods, matching the OpenCV `INPAINT_TELEA` and `INPAINT_NS`
/// constants.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InpaintMethod {
    /// Telea's fast marching method (`INPAINT_TELEA = 0`).
    Telea = 0,
    /// Navier-Stokes based fluid-dynamics inpainting (`INPAINT_NS = 1`).
    NavierStokes = 1,
}

impl InpaintMethod {
    /// The integer discriminant, bit-for-bit identical to the OpenCV constant.
    pub fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Seamless cloning methods, matching the OpenCV `NORMAL_CLONE`,
/// `MIXED_CLONE` and `MONOCHROME_TRANSFER` constants.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeamlessCloneMethod {
    /// Preserve the source gradients while blending into the destination
    /// (`NORMAL_CLONE = 1`).
    NormalClone = 1,
    /// Mix source and destination gradients, keeping the stronger one per
    /// direction (`MIXED_CLONE = 2`).
    MixedClone = 2,
    /// Transfer only the source luminance onto the destination region
    /// (`MONOCHROME_TRANSFER = 3`).
    MonochromeTransfer = 3,
}

impl SeamlessCloneMethod {
    /// The integer discriminant, bit-for-bit identical to the OpenCV constant.
    pub fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Validate inpaint layout and build the per-pixel unknown flag.
fn check_inpaint_layout(
    src: &Mat<u8>,
    mask: &Mat<u8>,
) -> CvResult<(usize, usize, usize, Vec<bool>)> {
    if src.rows() != mask.rows() || src.cols() != mask.cols() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "src and mask must have equal rows and columns",
        ));
    }
    if src.channels() != 1 && src.channels() != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "src must be single-channel or three-channel",
        ));
    }
    let plane = src.rows() * src.cols();
    let unknown: Vec<bool> = (0..plane)
        .map(|p| {
            let r = p / src.cols();
            let c = p % src.cols();
            (0..mask.channels()).any(|ch| mask.at(r, c, ch) != 0)
        })
        .collect();
    Ok((src.rows(), src.cols(), src.channels(), unknown))
}

/// Telea fast-marching fill: boundary unknown pixels are propagated inward
/// layer by layer, each filled with the inverse-distance weighted average of
/// already resolved neighbors within `radius`.
fn inpaint_telea(
    value: &mut [f64],
    unknown: &[bool],
    rows: usize,
    cols: usize,
    channels: usize,
    radius: usize,
) {
    let plane = rows * cols;
    let mut resolved: Vec<bool> = unknown.iter().map(|flag| !flag).collect();

    loop {
        let mut pending: Vec<(usize, Vec<f64>)> = Vec::new();
        for p in 0..plane {
            if unknown[p] && !resolved[p] {
                let pr = p / cols;
                let pc = p % cols;
                let mut acc = vec![0.0f64; channels];
                let mut weight_sum = 0.0f64;

                for dr in -(radius as isize)..=radius as isize {
                    for dc in -(radius as isize)..=radius as isize {
                        let nr = pr as isize + dr;
                        let nc = pc as isize + dc;
                        if nr < 0 || nr >= rows as isize || nc < 0 || nc >= cols as isize {
                            continue;
                        }
                        let np = (nr as usize) * cols + nc as usize;
                        if resolved[np] {
                            let distance = ((dr * dr + dc * dc) as f64).sqrt();
                            let weight = 1.0 / (distance + 1e-6);
                            for ch in 0..channels {
                                acc[ch] += value[np * channels + ch] * weight;
                            }
                            weight_sum += weight;
                        }
                    }
                }

                if weight_sum > 0.0 {
                    for ch in 0..channels {
                        acc[ch] /= weight_sum;
                    }
                    pending.push((p, acc));
                }
            }
        }

        if pending.is_empty() {
            break;
        }
        for (p, acc) in pending {
            for ch in 0..channels {
                value[p * channels + ch] = acc[ch];
            }
            resolved[p] = true;
        }
    }
}

/// Navier-Stokes fill: unknown pixels relax toward the average of their
/// neighbors through Laplace diffusion (Gauss-Seidel iterations), keeping the
/// known boundary pixels fixed.
fn inpaint_ns(
    value: &mut [f64],
    unknown: &[bool],
    rows: usize,
    cols: usize,
    channels: usize,
) {
    let plane = rows * cols;
    let passes = (4 * rows.max(cols)).clamp(64, 4096);

    for _ in 0..passes {
        let mut changed = false;
        for p in 0..plane {
            if !unknown[p] {
                continue;
            }
            let pr = p / cols;
            let pc = p % cols;
            let mut acc = [0.0f64; 3];
            let mut count = 0.0f64;
            for (nr, nc) in four_neighbors(pr, pc, rows, cols) {
                let np = nr * cols + nc;
                for ch in 0..channels {
                    acc[ch] += value[np * channels + ch];
                }
                count += 1.0;
            }
            if count > 0.0 {
                for ch in 0..channels {
                    let next = acc[ch] / count;
                    if (next - value[p * channels + ch]).abs() > 1e-6 {
                        changed = true;
                    }
                    value[p * channels + ch] = next;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Inpaint the region marked by `mask` using the selected method.
///
/// Pixels where `mask` is non-zero are treated as unknown and reconstructed
/// from the surrounding image; zero mask pixels are kept unchanged. `Telea`
/// propagates a distance-weighted average from the boundary inward;
/// `NavierStokes` solves a Laplace diffusion over the unknown region with the
/// known boundary fixed.
///
/// # Arguments
/// * `src` — source 8-bit image, single channel or three channels.
/// * `mask` — non-zero entries mark pixels to be filled; must match `src` in
///   rows and columns.
/// * `radius` — neighborhood radius used by the Telea method; non-positive
///   values fall back to a one-pixel radius.
/// * `method` — [`InpaintMethod::Telea`] or [`InpaintMethod::NavierStokes`].
///
/// # Returns
/// The inpainted 8-bit image.
///
/// # Errors
/// * [`ErrorCode::BadSize`] if `src` and `mask` have different dimensions.
/// * [`ErrorCode::BadNumChannels`] if `src` has neither one nor three channels.
pub fn inpaint(
    src: &Mat<u8>,
    mask: &Mat<u8>,
    radius: f64,
    method: InpaintMethod,
) -> CvResult<Mat<u8>> {
    let (rows, cols, channels, unknown) = check_inpaint_layout(src, mask)?;
    let radius_usize = if radius <= 0.0 || !radius.is_finite() {
        1
    } else {
        radius.ceil() as usize
    };

    let mut value: Vec<f64> = src.as_slice().iter().map(|v| v.to_f64()).collect();
    match method {
        InpaintMethod::Telea => {
            inpaint_telea(&mut value, &unknown, rows, cols, channels, radius_usize)
        }
        InpaintMethod::NavierStokes => {
            inpaint_ns(&mut value, &unknown, rows, cols, channels)
        }
    }

    // Fallback: any unresolved pixel takes the per-channel mean of known pixels.
    let mut known_sum = vec![0.0f64; channels];
    let mut known_count = 0.0f64;
    for p in 0..rows * cols {
        if !unknown[p] {
            for ch in 0..channels {
                known_sum[ch] += value[p * channels + ch];
            }
            known_count += 1.0;
        }
    }
    let fallback: Vec<f64> = if known_count > 0.0 {
        known_sum.iter().map(|s| s / known_count).collect()
    } else {
        vec![0.0f64; channels]
    };
    for p in 0..rows * cols {
        if unknown[p] {
            for ch in 0..channels {
                value[p * channels + ch] = fallback[ch];
            }
        }
    }

    let out = Mat::from_fn(rows, cols, channels, |r, c, ch| {
        u8::from_f64(value[(r * cols + c) * channels + ch])
    });
    Ok(out)
}

/// Poisson seamless cloning: blend the masked source patch into the
/// destination at `center` by solving the Poisson equation over the target
/// region with Gauss-Seidel iterations.
///
/// The source mask bounding box is centered on `center` in the destination
/// image. Pixels outside the target region keep their destination values.
///
/// # Arguments
/// * `src` — foreground 8-bit image (single or three channels).
/// * `dst` — background 8-bit image; the output has its size and layout.
/// * `mask` — non-zero entries select source pixels to clone; same size as
///   `src`.
/// * `center` — destination point where the source mask center is placed.
/// * `flags` — [`SeamlessCloneMethod`] selecting the gradient blending rule.
///
/// # Returns
/// The cloned 8-bit image, sized like `dst`.
///
/// # Errors
/// * [`ErrorCode::BadSize`] if `src` and `mask` differ in size, or `dst` is
///   empty.
/// * [`ErrorCode::BadNumChannels`] if `src` and `dst` channel counts differ,
///   or either has neither one nor three channels.
pub fn seamless_clone(
    src: &Mat<u8>,
    dst: &Mat<u8>,
    mask: &Mat<u8>,
    center: Point2i,
    flags: SeamlessCloneMethod,
) -> CvResult<Mat<u8>> {
    if src.rows() != mask.rows() || src.cols() != mask.cols() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "src and mask must have equal rows and columns",
        ));
    }
    if dst.is_empty() {
        return Err(CvError::with_code(ErrorCode::BadSize, "destination image is empty"));
    }
    if src.channels() != dst.channels() || (src.channels() != 1 && src.channels() != 3) {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "src and dst must share one or three channels",
        ));
    }

    let rows = dst.rows();
    let cols = dst.cols();
    let channels = dst.channels();
    let plane = rows * cols;

    // Source mask bounding box, used to center the patch on `center`.
    let mut min_r = src.rows();
    let mut min_c = src.cols();
    let mut max_r = 0usize;
    let mut max_c = 0usize;
    let mut has_mask = false;
    for r in 0..src.rows() {
        for c in 0..src.cols() {
            if mask.at(r, c, 0) != 0 {
                has_mask = true;
                min_r = min_r.min(r);
                min_c = min_c.min(c);
                max_r = max_r.max(r);
                max_c = max_c.max(c);
            }
        }
    }
    if !has_mask {
        return Ok(dst.clone());
    }

    let bbox_cr = (min_r + max_r) as i32 / 2;
    let bbox_cc = (min_c + max_c) as i32 / 2;
    let tx = center.x - bbox_cc;
    let ty = center.y - bbox_cr;

    // Region mask in destination coordinates, plus mapped source values `g`.
    let mut region = vec![false; plane];
    let mut g = vec![0.0f64; plane * channels];
    for r in 0..src.rows() {
        for c in 0..src.cols() {
            if mask.at(r, c, 0) == 0 {
                continue;
            }
            let dx = c as i32 + tx;
            let dy = r as i32 + ty;
            if dx < 0 || dx >= cols as i32 || dy < 0 || dy >= rows as i32 {
                continue;
            }
            let dx = dx as usize;
            let dy = dy as usize;
            region[dy * cols + dx] = true;
            for ch in 0..channels {
                g[(dy * cols + dx) * channels + ch] = src.at(r, c, ch) as f64;
            }
        }
    }

    // Fill `g` for every destination pixel from the translated source; pixels
    // outside the source patch fall back to the destination value.
    let mut f: Vec<f64> = dst.as_slice().iter().map(|v| v.to_f64()).collect();
    for dy in 0..rows {
        for dx in 0..cols {
            let sx = dx as i32 - tx;
            let sy = dy as i32 - ty;
            let mapped: Vec<f64> = if sx >= 0 && sx < src.cols() as i32 && sy >= 0 && sy < src.rows() as i32 {
                let sy = sy as usize;
                let sx = sx as usize;
                (0..channels).map(|ch| src.at(sy, sx, ch) as f64).collect()
            } else {
                (0..channels).map(|ch| f[(dy * cols + dx) * channels + ch]).collect()
            };
            for ch in 0..channels {
                g[(dy * cols + dx) * channels + ch] = mapped[ch];
            }
        }
    }

    // Monochrome transfer reduces the source to a luminance image.
    if flags == SeamlessCloneMethod::MonochromeTransfer && channels == 3 {
        for p in 0..plane {
            let lum = 0.299 * g[p * channels]
                + 0.587 * g[p * channels + 1]
                + 0.114 * g[p * channels + 2];
            g[p * channels] = lum;
            g[p * channels + 1] = lum;
            g[p * channels + 2] = lum;
        }
    }

    // Per-channel Poisson solve with Gauss-Seidel relaxation.
    const POISSON_PASSES: usize = 100;
    for ch in 0..channels {
        let mut rhs = vec![0.0f64; plane];
        for p in 0..plane {
            if !region[p] {
                continue;
            }
            let pr = p / cols;
            let pc = p % cols;
            let g_p = g[p * channels + ch];
            let mut lap = 0.0f64;
            for (nr, nc) in four_neighbors(pr, pc, rows, cols) {
                let np = nr * cols + nc;
                let g_q = g[np * channels + ch];
                match flags {
                    SeamlessCloneMethod::MixedClone => {
                        let src_grad = g_p - g_q;
                        let dst_grad = f[p * channels + ch] - f[np * channels + ch];
                        // Keep the stronger gradient in this direction.
                        lap += if src_grad.abs() >= dst_grad.abs() { src_grad } else { dst_grad };
                    }
                    _ => {
                        lap += g_p - g_q;
                    }
                }
            }
            rhs[p] = lap;
        }

        for _ in 0..POISSON_PASSES {
            for p in 0..plane {
                if !region[p] {
                    continue;
                }
                let pr = p / cols;
                let pc = p % cols;
                let mut neighbor_sum = 0.0f64;
                for (nr, nc) in four_neighbors(pr, pc, rows, cols) {
                    let np = nr * cols + nc;
                    neighbor_sum += f[np * channels + ch];
                }
                f[p * channels + ch] = (neighbor_sum + rhs[p]) / 4.0;
            }
        }
    }

    let out = Mat::from_fn(rows, cols, channels, |r, c, ch| {
        u8::from_f64(f[(r * cols + c) * channels + ch])
    });
    Ok(out)
}

/// Fast non-local means denoising for a grayscale image.
///
/// For every pixel, candidate pixels inside the search window are compared by
/// the mean squared difference of their template patches; candidates are
/// combined with a Gaussian weight `exp(-dist² / h²)`, and the output is the
/// weighted average of the candidate intensities. Border pixels use replicated
/// border values.
///
/// # Arguments
/// * `src` — source single-channel 8-bit image.
/// * `h` — filtering strength; larger values smooth more aggressively.
/// * `template_window_size` — odd side length of the patch used for comparison;
///   non-positive values use the default `7`.
/// * `search_window_size` — odd side length of the neighborhood searched for
///   similar patches; non-positive values use the default `21`.
///
/// # Returns
/// The denoised 8-bit single-channel image.
///
/// # Errors
/// * [`ErrorCode::BadNumChannels`] if `src` is not single-channel.
pub fn fast_nl_means_denoising(
    src: &Mat<u8>,
    h: f32,
    template_window_size: i32,
    search_window_size: i32,
) -> CvResult<Mat<u8>> {
    if src.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "fast_nl_means_denoising requires a single-channel image",
        ));
    }

    let template = odd_window(template_window_size, 7);
    let search = odd_window(search_window_size, 21);
    let rows = src.rows();
    let cols = src.cols();
    let th = (template / 2) as isize;
    let sh = (search / 2) as isize;
    let h2 = (h as f64).powi(2);

    let sample = |r: isize, c: isize| -> f64 {
        let rr = clamp_coord(r, rows);
        let cc = clamp_coord(c, cols);
        src.at(rr, cc, 0) as f64
    };

    let mut out = Mat::zeros(rows, cols, 1);
    for r in 0..rows {
        for c in 0..cols {
            let mut weight_sum = 0.0f64;
            let mut intensity_sum = 0.0f64;

            for sr in (r as isize - sh)..=(r as isize + sh) {
                for sc in (c as isize - sh)..=(c as isize + sh) {
                    let mut dist2 = 0.0f64;
                    let mut patch_pixels = 0.0f64;
                    for tr in -th..=th {
                        for tc in -th..=th {
                            let a = sample(r as isize + tr, c as isize + tc);
                            let b = sample(sr + tr, sc + tc);
                            dist2 += (a - b) * (a - b);
                            patch_pixels += 1.0;
                        }
                    }
                    dist2 /= patch_pixels;
                    let weight = if h2 > 0.0 { (-dist2 / h2).exp() } else { 1.0 };
                    weight_sum += weight;
                    intensity_sum += weight * sample(sr, sc);
                }
            }

            *out.at_mut(r, c, 0) = u8::from_f64(intensity_sum / weight_sum);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brightness/contrast with identity gain leaves the image unchanged.
    #[test]
    fn brightness_contrast_identity() {
        let src = Mat::<u8>::from_fn(4, 5, 3, |r, c, ch| ((r * 5 + c) * 3 + ch) as u8);
        let dst = brightness_contrast(&src, 1.0, 0.0);
        assert_eq!(dst, src);
    }

    /// Gamma correction with gamma equal to one is identity within rounding.
    #[test]
    fn gamma_correction_identity() {
        let src = Mat::<u8>::from_fn(4, 4, 3, |r, c, ch| ((r * 4 + c) * 3 + ch) as u8);
        let dst = gamma_correction(&src, 1.0);
        for i in 0..src.total() {
            let diff = (dst.as_slice()[i] as i16 - src.as_slice()[i] as i16).abs();
            assert!(diff <= 1, "channel {i} differs by {diff}");
        }
    }

    /// A box filter on a constant image must leave it unchanged.
    #[test]
    fn denoise_box_constant_image_unchanged() {
        let src = Mat::<u8>::from_value(7, 7, 1, 130);
        let dst = denoise_box(&src, 3);
        assert_eq!(dst, src);
    }

    /// A median filter removes a single salt-and-pepper outlier pixel.
    #[test]
    fn denoise_median_removes_outlier() {
        let mut src = Mat::<u8>::from_value(5, 5, 1, 100);
        *src.at_mut(2, 2, 0) = 0;
        let dst = denoise_median(&src, 3);
        assert_eq!(dst.at(2, 2, 0), 100);
    }

    /// Gray-world white balance on an equal-channel gray image is unchanged.
    #[test]
    fn white_balance_gray_image_unchanged() {
        let src = Mat::<u8>::from_value(4, 4, 3, 60);
        let dst = white_balance_gray_world(&src);
        assert_eq!(dst, src);
    }

    /// Inpaint method discriminants match the OpenCV constants.
    #[test]
    fn inpaint_method_discriminants() {
        assert_eq!(InpaintMethod::Telea.as_i32(), 0);
        assert_eq!(InpaintMethod::NavierStokes.as_i32(), 1);
    }

    /// Seamless clone method discriminants match the OpenCV constants.
    #[test]
    fn seamless_method_discriminants() {
        assert_eq!(SeamlessCloneMethod::NormalClone.as_i32(), 1);
        assert_eq!(SeamlessCloneMethod::MixedClone.as_i32(), 2);
        assert_eq!(SeamlessCloneMethod::MonochromeTransfer.as_i32(), 3);
    }

    /// Telea inpainting fills a one-pixel hole close to its neighbors.
    #[test]
    fn inpaint_telea_fills_small_hole() {
        let src = Mat::<u8>::from_value(5, 5, 1, 120);
        let mut mask = Mat::<u8>::zeros(5, 5, 1);
        *mask.at_mut(2, 2, 0) = 255;
        let dst = inpaint(&src, &mask, 3.0, InpaintMethod::Telea).unwrap();
        let diff = (dst.at(2, 2, 0) as i16 - 120).abs();
        assert!(diff <= 2, "hole value differs by {diff}");
    }

    /// Navier-Stokes inpainting fills a one-pixel hole close to its neighbors.
    #[test]
    fn inpaint_ns_fills_small_hole() {
        let src = Mat::<u8>::from_value(5, 5, 1, 120);
        let mut mask = Mat::<u8>::zeros(5, 5, 1);
        *mask.at_mut(2, 2, 0) = 255;
        let dst = inpaint(&src, &mask, 3.0, InpaintMethod::NavierStokes).unwrap();
        let diff = (dst.at(2, 2, 0) as i16 - 120).abs();
        assert!(diff <= 5, "hole value differs by {diff}");
    }

    /// Inpaint rejects mismatched source and mask dimensions.
    #[test]
    fn inpaint_dimension_mismatch_errors() {
        let src = Mat::<u8>::from_value(4, 4, 1, 100);
        let mask = Mat::<u8>::zeros(5, 3, 1);
        assert!(inpaint(&src, &mask, 1.0, InpaintMethod::Telea).is_err());
    }

    /// Seamless clone keeps the destination size and leaves outside-region
    /// pixels untouched.
    #[test]
    fn seamless_clone_keeps_dst_size_and_border() {
        let src = Mat::<u8>::from_value(5, 5, 3, 200);
        let mask = Mat::<u8>::from_value(5, 5, 1, 255);
        let dst = Mat::<u8>::from_value(9, 9, 3, 50);
        let out = seamless_clone(
            &src,
            &dst,
            &mask,
            Point2i::new(4, 4),
            SeamlessCloneMethod::NormalClone,
        )
        .unwrap();
        assert_eq!(out.rows(), dst.rows());
        assert_eq!(out.cols(), dst.cols());
        // Corner lies outside the centered patch and must stay at 50.
        assert_eq!(out.at(0, 0, 0), 50);
    }

    /// Mixed clone runs without error on a three-channel image.
    #[test]
    fn seamless_clone_mixed_runs() {
        let src = Mat::<u8>::from_value(5, 5, 3, 180);
        let mask = Mat::<u8>::from_value(5, 5, 1, 255);
        let dst = Mat::<u8>::from_value(9, 9, 3, 60);
        let out = seamless_clone(
            &src,
            &dst,
            &mask,
            Point2i::new(4, 4),
            SeamlessCloneMethod::MixedClone,
        )
        .unwrap();
        assert_eq!(out.rows(), dst.rows());
    }

    /// NL-means on a constant image leaves it unchanged.
    #[test]
    fn nl_means_constant_image_unchanged() {
        let src = Mat::<u8>::from_value(6, 6, 1, 120);
        let out = fast_nl_means_denoising(&src, 10.0, 7, 21).unwrap();
        assert_eq!(out, src);
    }

    /// NL-means pulls an isolated outlier toward the surrounding intensity.
    #[test]
    fn nl_means_reduces_outlier() {
        let mut src = Mat::<u8>::from_value(7, 7, 1, 100);
        *src.at_mut(3, 3, 0) = 0;
        let out = fast_nl_means_denoising(&src, 20.0, 3, 5).unwrap();
        let center = out.at(3, 3, 0) as i16;
        assert!(center > 0 && center < 100, "center value {center} not smoothed");
    }

    /// NL-means rejects a multi-channel image.
    #[test]
    fn nl_means_rejects_color_image() {
        let src = Mat::<u8>::from_value(4, 4, 3, 100);
        assert!(fast_nl_means_denoising(&src, 10.0, 7, 21).is_err());
    }
}
