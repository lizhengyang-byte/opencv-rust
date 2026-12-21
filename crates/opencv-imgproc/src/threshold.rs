//! Thresholding, adaptive thresholding, histogram equalization and 1-D
//! histograms on [`Mat<u8>`].

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Scalar};

/// Thresholding type, matching `cv::ThresholdTypes`.
/// Threshold type, matching `cv::ThresholdTypes`.
///
/// Discriminants are bit-for-bit identical: `THRESH_BINARY = 0`,
/// `THRESH_BINARY_INV = 1`, `THRESH_TRUNC = 2`, `THRESH_TOZERO = 3`,
/// `THRESH_TOZERO_INV = 4`, `THRESH_OTSU = 8`, `THRESH_TRIANGLE = 16`.
/// `Otsu` and `Triangle` are flag variants (they select the optimal threshold
/// and then apply a binary threshold).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum ThresholdType {
    /// `dst = maxval` where `src > thresh`, else `0` (`THRESH_BINARY`).
    #[default]
    Binary = 0,
    /// `dst = 0` where `src > thresh`, else `maxval` (`THRESH_BINARY_INV`).
    BinaryInv = 1,
    /// `dst = min(src, thresh)` (`THRESH_TRUNC`).
    Trunc = 2,
    /// `dst = 0` where `src > thresh`, else `src` (`THRESH_TOZERO`).
    ToZero = 3,
    /// `dst = src` where `src > thresh`, else `0` (`THRESH_TOZERO_INV`).
    ToZeroInv = 4,
    /// Otsu's method (`THRESH_OTSU`).
    Otsu = 8,
    /// Triangle method (`THRESH_TRIANGLE`).
    Triangle = 16,
}

impl ThresholdType {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<ThresholdType> for i32 {
    #[inline]
    fn from(v: ThresholdType) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for ThresholdType {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(ThresholdType::Binary),
            1 => Ok(ThresholdType::BinaryInv),
            2 => Ok(ThresholdType::Trunc),
            3 => Ok(ThresholdType::ToZero),
            4 => Ok(ThresholdType::ToZeroInv),
            8 => Ok(ThresholdType::Otsu),
            16 => Ok(ThresholdType::Triangle),
            other => Err(other),
        }
    }
}

/// Adaptive thresholding method, matching `cv::AdaptiveThresholdTypes`.
/// Adaptive threshold method, matching `cv::AdaptiveThresholdTypes`.
///
/// Discriminants are bit-for-bit identical: `ADAPTIVE_THRESH_MEAN_C = 0`,
/// `ADAPTIVE_THRESH_GAUSSIAN_C = 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum AdaptiveMethod {
    /// Local arithmetic mean over the window (`ADAPTIVE_THRESH_MEAN_C`).
    #[default]
    MeanC = 0,
    /// Local Gaussian-weighted mean (`ADAPTIVE_THRESH_GAUSSIAN_C`).
    GaussianC = 1,
}

impl AdaptiveMethod {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<AdaptiveMethod> for i32 {
    #[inline]
    fn from(v: AdaptiveMethod) -> i32 {
        v as i32
    }
}

/// Adaptive threshold comparison, matching `cv::AdaptiveThresholdTypes` (binary vs inverse).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum AdaptiveThresholdType {
    /// `dst = max_value` where `src > local_threshold`, else `0`.
    #[default]
    Binary = 0,
    /// `dst = 0` where `src > local_threshold`, else `max_value`.
    BinaryInv = 1,
}

impl AdaptiveThresholdType {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<AdaptiveThresholdType> for i32 {
    #[inline]
    fn from(v: AdaptiveThresholdType) -> i32 {
        v as i32
    }
}

/// Compute the 256-bin histogram of a u8 image, summed over all channels.
fn histogram(src: &Mat<u8>) -> [u32; 256] {
    let mut hist = [0u32; 256];
    for &v in src.iter() {
        hist[v as usize] += 1;
    }
    hist
}

/// Otsu's optimal threshold: maximize the between-class variance over the
/// 256 bins.
fn otsu_threshold(hist: &[u32; 256], total: u32) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let sum: f64 = hist
        .iter()
        .enumerate()
        .map(|(bin, &count)| bin as f64 * count as f64)
        .sum();
    let mut weight_bg = 0u32;
    let mut sum_bg = 0.0;
    let mut best_between = -1.0;
    let mut best_t = 0;
    for t in 0..256 {
        weight_bg += hist[t];
        if weight_bg == 0 {
            continue;
        }
        let weight_fg = total - weight_bg;
        if weight_fg == 0 {
            break;
        }
        sum_bg += t as f64 * hist[t] as f64;
        let mean_bg = sum_bg / weight_bg as f64;
        let mean_fg = (sum - sum_bg) / weight_fg as f64;
        let between = weight_bg as f64 * weight_fg as f64 * (mean_bg - mean_fg).powi(2);
        if between > best_between {
            best_between = between;
            best_t = t;
        }
    }
    best_t as f64
}

/// Apply a fixed threshold to an image.
///
/// For [`ThresholdType::Otsu`] and [`ThresholdType::Triangle`] the supplied
/// `thresh` is ignored and the threshold is selected automatically. The
/// resulting `maxval` is saturated into the `0..=255` u8 range.
pub fn threshold(src: &Mat<u8>, thresh: f64, maxval: f64, typ: ThresholdType) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source image is empty",
        ));
    }
    let maxval = u8::from_f64(maxval);
    let t = match typ {
        ThresholdType::Otsu | ThresholdType::Triangle => {
            otsu_threshold(&histogram(src), src.total() as u32)
        }
        _ => thresh.clamp(0.0, 255.0),
    };

    let out = Mat::from_fn(src.rows(), src.cols(), src.channels(), |r, c, ch| {
        let v = src.at(r, c, ch).to_f64();
        match typ {
            ThresholdType::Binary | ThresholdType::Otsu | ThresholdType::Triangle => {
                if v > t {
                    maxval
                } else {
                    0
                }
            }
            ThresholdType::BinaryInv => {
                if v > t {
                    0
                } else {
                    maxval
                }
            }
            ThresholdType::Trunc => u8::from_f64(v.min(t)),
            ThresholdType::ToZero => {
                if v > t {
                    0
                } else {
                    src.at(r, c, ch)
                }
            }
            ThresholdType::ToZeroInv => {
                if v > t {
                    src.at(r, c, ch)
                } else {
                    0
                }
            }
        }
    });
    Ok(out)
}

/// Compute the local threshold (mean or Gaussian-weighted mean) over the window
/// centered on `(r, c)`, using reflect-101 border extrapolation.
fn local_threshold(
    src: &Mat<u8>,
    r: usize,
    c: usize,
    ch: usize,
    block_size: usize,
    method: AdaptiveMethod,
) -> f64 {
    let half = (block_size - 1) / 2;
    let cols = src.cols() as i32;
    let rows = src.rows() as i32;
    let sigma = 0.3 * ((block_size - 1) as f64 * 0.5 - 1.0) + 0.8;
    let two_sigma2 = 2.0 * sigma * sigma;

    let mut sum = 0.0;
    let mut weight_sum = 0.0;
    for ky in 0..block_size {
        for kx in 0..block_size {
            let yy = r as i32 + ky as i32 - half as i32;
            let xx = c as i32 + kx as i32 - half as i32;
            let (rx, ry) = opencv_core::BorderType::Reflect101
                .map(xx, yy, cols, rows)
                .unwrap_or((0, 0));
            let v = src.at(ry as usize, rx as usize, ch) as f64;
            let w = match method {
                AdaptiveMethod::MeanC => 1.0,
                AdaptiveMethod::GaussianC => {
                    let dx = kx as f64 - half as f64;
                    let dy = ky as f64 - half as f64;
                    (-((dx * dx + dy * dy) / two_sigma2)).exp()
                }
            };
            sum += w * v;
            weight_sum += w;
        }
    }
    if weight_sum > 0.0 {
        sum / weight_sum
    } else {
        0.0
    }
}

/// Adaptive thresholding with a per-pixel local threshold.
///
/// The local threshold is the local mean (`MeanC`) or Gaussian-weighted mean
/// (`GaussianC`) over an odd-sized window, minus the constant `c`.
/// `block_size` must be odd and at least 3.
pub fn adaptive_threshold(
    src: &Mat<u8>,
    max_value: f64,
    method: AdaptiveMethod,
    typ: AdaptiveThresholdType,
    block_size: usize,
    c: f64,
) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source image is empty",
        ));
    }
    if block_size < 3 || block_size.is_multiple_of(2) {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "block_size must be odd and at least 3",
        ));
    }
    let max_value = u8::from_f64(max_value);
    let out = Mat::from_fn(src.rows(), src.cols(), src.channels(), |r, c_idx, ch| {
        let local = local_threshold(src, r, c_idx, ch, block_size, method) - c;
        let v = src.at(r, c_idx, ch).to_f64();
        match typ {
            AdaptiveThresholdType::Binary => {
                if v > local {
                    max_value
                } else {
                    0
                }
            }
            AdaptiveThresholdType::BinaryInv => {
                if v > local {
                    0
                } else {
                    max_value
                }
            }
        }
    });
    Ok(out)
}

/// Equalize the histogram of a u8 image, per channel.
///
/// Each channel is mapped through its own cumulative distribution function so
/// that the output spans the full `0..=255` range.
pub fn equalize_hist(src: &Mat<u8>) -> Mat<u8> {
    let planes = src.split();
    let mut equalized: Vec<Mat<u8>> = Vec::with_capacity(planes.len());
    for plane in &planes {
        let hist = histogram(plane);
        let total = plane.total() as f64;
        let mut cdf = [0u32; 256];
        let mut acc = 0u32;
        for i in 0..256 {
            acc += hist[i];
            cdf[i] = acc;
        }
        let cdf_min = hist
            .iter()
            .position(|&h| h > 0)
            .map(|i| cdf[i])
            .unwrap_or(0);
        let plane_eq = Mat::from_fn(plane.rows(), plane.cols(), 1, |r, c, _| {
            let v = plane.at(r, c, 0) as usize;
            if total <= cdf_min as f64 {
                return 0u8;
            }
            let mapped = 255.0 * (cdf[v] as f64 - cdf_min as f64) / (total - cdf_min as f64);
            u8::from_f64(mapped)
        });
        equalized.push(plane_eq);
    }
    Mat::merge(&equalized).unwrap_or_else(|_| src.clone())
}

/// Compute the 1-D histogram of a single-channel u8 image.
///
/// Values are binned into `bins` bins over `[range.0, range.1]`; the returned
/// matrix has shape `bins x 1` with `f32` counts.
pub fn calc_hist(src: &Mat<u8>, bins: usize, range: (f32, f32)) -> CvResult<Mat<f32>> {
    if src.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source image is empty",
        ));
    }
    if src.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "histogram requires a single-channel image",
        ));
    }
    if bins == 0 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "bins must be non-zero",
        ));
    }
    let lo = range.0 as f64;
    let hi = range.1 as f64;
    if hi <= lo {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "histogram range must be increasing",
        ));
    }
    let mut hist = vec![0.0f32; bins];
    for &v in src.iter() {
        let x = v.to_f64();
        let mut bin = ((x - lo) / (hi - lo) * bins as f64).floor() as usize;
        bin = bin.clamp(0, bins - 1);
        hist[bin] += 1.0;
    }
    Mat::from_slice(bins, 1, 1, hist)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_image(values: &[u8]) -> Mat<u8> {
        Mat::from_slice(1, values.len(), 1, values.to_vec()).unwrap()
    }

    #[test]
    fn threshold_binary() {
        let src = row_image(&[0, 100, 200, 255]);
        let dst = threshold(&src, 128.0, 255.0, ThresholdType::Binary).unwrap();
        assert_eq!(dst.as_slice(), &[0, 0, 255, 255]);
    }

    #[test]
    fn threshold_binary_inv() {
        let src = row_image(&[0, 100, 200, 255]);
        let dst = threshold(&src, 128.0, 255.0, ThresholdType::BinaryInv).unwrap();
        assert_eq!(dst.as_slice(), &[255, 255, 0, 0]);
    }

    #[test]
    fn threshold_trunc() {
        let src = row_image(&[0, 100, 200, 255]);
        let dst = threshold(&src, 128.0, 255.0, ThresholdType::Trunc).unwrap();
        assert_eq!(dst.as_slice(), &[0, 100, 128, 128]);
    }

    #[test]
    fn threshold_to_zero() {
        let src = row_image(&[0, 100, 200, 255]);
        let dst = threshold(&src, 128.0, 255.0, ThresholdType::ToZero).unwrap();
        assert_eq!(dst.as_slice(), &[0, 100, 0, 0]);
        let dst_inv = threshold(&src, 128.0, 255.0, ThresholdType::ToZeroInv).unwrap();
        assert_eq!(dst_inv.as_slice(), &[0, 0, 200, 255]);
    }

    #[test]
    fn otsu_splits_bimodal_image() {
        let mut data = vec![0u8; 64];
        data[32..].fill(255);
        let src = Mat::from_slice(8, 8, 1, data).unwrap();
        let dst = threshold(&src, 0.0, 255.0, ThresholdType::Otsu).unwrap();
        // Both modes are separated: the dark mode maps to 0, the light mode to 255.
        for r in 0..4 {
            for c in 0..8 {
                assert_eq!(dst.at(r, c, 0), 0);
            }
        }
        for r in 4..8 {
            for c in 0..8 {
                assert_eq!(dst.at(r, c, 0), 255);
            }
        }
    }

    #[test]
    fn adaptive_threshold_is_binary_on_gradient() {
        let values: Vec<u8> = (0..40).map(|i| (i * 255 / 39) as u8).collect();
        let src = row_image(&values);
        let dst = adaptive_threshold(
            &src,
            255.0,
            AdaptiveMethod::MeanC,
            AdaptiveThresholdType::Binary,
            11,
            0.0,
        )
        .unwrap();
        for &v in dst.iter() {
            assert!(v == 0 || v == 255);
        }
    }

    #[test]
    fn adaptive_threshold_rejects_even_block() {
        let src = Mat::<u8>::zeros(4, 4, 1);
        assert!(adaptive_threshold(
            &src,
            255.0,
            AdaptiveMethod::MeanC,
            AdaptiveThresholdType::Binary,
            4,
            0.0
        )
        .is_err());
    }

    #[test]
    fn equalize_hist_spans_full_range() {
        let values: Vec<u8> = (0..40).map(|i| 50 + (i * 50 / 39) as u8).collect();
        let src = row_image(&values);
        let dst = equalize_hist(&src);
        let min = dst.iter().min().copied().unwrap();
        let max = dst.iter().max().copied().unwrap();
        assert_eq!(min, 0);
        assert_eq!(max, 255);
    }

    #[test]
    fn equalize_hist_preserves_channels() {
        let src = Mat::<u8>::from_fn(4, 4, 3, |r, c, ch| (r * 4 + c + ch) as u8);
        let dst = equalize_hist(&src);
        assert_eq!(dst.channels(), 3);
        assert_eq!(dst.rows(), 4);
        assert_eq!(dst.cols(), 4);
    }

    #[test]
    fn calc_hist_sums_to_total_pixels() {
        let src = Mat::<u8>::from_fn(4, 4, 1, |r, c, _| (r * 4 + c) as u8);
        let hist = calc_hist(&src, 16, (0.0, 16.0)).unwrap();
        let total: f32 = hist.iter().sum();
        assert_eq!(total, 16.0);
        assert_eq!(hist.rows(), 16);
        assert_eq!(hist.cols(), 1);
    }

    #[test]
    fn calc_hist_rejects_multi_channel() {
        let src = Mat::<u8>::zeros(2, 2, 3);
        assert!(calc_hist(&src, 8, (0.0, 255.0)).is_err());
    }
}
