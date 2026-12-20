//! # opencv-photo
//!
//! Computational photography: brightness/contrast adjustment, gamma correction,
//! gray-world white balance, spatial denoising (box, Gaussian, median) and
//! image inpainting.
//!
//! All entry points operate on [`Mat<u8>`] matrices. Channel counts of one,
//! three and four are supported by the point-wise and filtering operations;
//! white balance expects a three-channel BGR image and inpainting accepts
//! single- or three-channel images.

#![warn(missing_docs)]

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Scalar};

/// Clamp a signed pixel coordinate into the `[0, max_len)` range, replicating
/// the border pixel outside the image.
#[inline]
fn clamp_coord(v: isize, max_len: usize) -> usize {
    v.max(0).min(max_len as isize - 1) as usize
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
    let s = if sigma > 0.0 {
        sigma
    } else {
        0.3 * half + 0.08
    };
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

/// Inpaint the region marked by `mask` using an iterative boundary-filling
/// scheme in the spirit of Telea's method.
///
/// Pixels where `mask` is non-zero are treated as unknown. In each iteration,
/// boundary unknown pixels are filled with the distance-weighted average of
/// their already-known neighbors within `radius` (Chebyshev distance). Layers
/// propagate inward until no unknown pixels remain. Any pixel that still
/// cannot be resolved falls back to the per-channel mean of the known pixels.
///
/// # Arguments
/// * `src` — source 8-bit image, single channel or three channels.
/// * `mask` — non-zero entries mark pixels to be filled; must match `src` in
///   rows and columns.
/// * `radius` — maximum neighborhood offset used when averaging neighbors.
///
/// # Returns
/// The inpainted 8-bit image.
///
/// # Errors
/// * [`ErrorCode::BadSize`] if `src` and `mask` have different dimensions.
/// * [`ErrorCode::BadNumChannels`] if `src` has neither one nor three channels.
pub fn inpaint(src: &Mat<u8>, mask: &Mat<u8>, radius: usize) -> CvResult<Mat<u8>> {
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

    let rows = src.rows();
    let cols = src.cols();
    let channels = src.channels();
    let plane = rows * cols;

    // Unknown flag per pixel: any non-zero mask channel counts as unknown.
    let unknown: Vec<bool> = (0..plane)
        .map(|p| {
            let r = p / cols;
            let c = p % cols;
            (0..mask.channels()).any(|ch| mask.at(r, c, ch) != 0)
        })
        .collect();

    // Working values in floating point; resolved pixels are known to the fill.
    let mut value: Vec<f64> = src.as_slice().iter().map(|v| v.to_f64()).collect();
    let mut resolved: Vec<bool> = unknown.iter().map(|flag| !flag).collect();

    let search_radius = if radius == 0 { 1 } else { radius };

    loop {
        // Collect boundary pixels to fill this round; they do not influence
        // each other within the same iteration.
        let mut pending: Vec<(usize, Vec<f64>)> = Vec::new();
        for p in 0..plane {
            if unknown[p] && !resolved[p] {
                let pr = p / cols;
                let pc = p % cols;
                let mut acc = vec![0.0f64; channels];
                let mut weight_sum = 0.0f64;

                for dr in -(search_radius as isize)..=search_radius as isize {
                    for dc in -(search_radius as isize)..=search_radius as isize {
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

    // Fallback: unresolved pixels take the per-channel mean of known pixels.
    let mut known_sum = vec![0.0f64; channels];
    let mut known_count = 0.0f64;
    for p in 0..plane {
        if resolved[p] {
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
    for p in 0..plane {
        if !resolved[p] {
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

    /// Inpainting fills a one-pixel hole with a value close to its neighbors.
    #[test]
    fn inpaint_fills_small_hole() {
        let src = Mat::<u8>::from_value(5, 5, 1, 120);
        let mut mask = Mat::<u8>::zeros(5, 5, 1);
        *mask.at_mut(2, 2, 0) = 255;
        let dst = inpaint(&src, &mask, 1).unwrap();
        let diff = (dst.at(2, 2, 0) as i16 - 120).abs();
        assert!(diff <= 2, "hole value differs by {diff}");
    }

    /// Gray-world white balance on an equal-channel gray image is unchanged.
    #[test]
    fn white_balance_gray_image_unchanged() {
        let src = Mat::<u8>::from_value(4, 4, 3, 60);
        let dst = white_balance_gray_world(&src);
        assert_eq!(dst, src);
    }

    /// Inpaint rejects mismatched source and mask dimensions.
    #[test]
    fn inpaint_dimension_mismatch_errors() {
        let src = Mat::<u8>::from_value(4, 4, 1, 100);
        let mask = Mat::<u8>::zeros(5, 3, 1);
        assert!(inpaint(&src, &mask, 1).is_err());
    }
}
