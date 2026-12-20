//! Statistical reductions on `Mat`, corresponding to OpenCV `core` (`stat.cpp`,
//! `sum.dispatch.cpp`, `mean.dispatch.cpp`, `minmax.cpp`, `norm.cpp`,
//! `count_non_zero.dispatch.cpp`).
//!
//! All reductions return `f64`/`Scalar` results (OpenCV also accumulates in `double`), so
//! integer sums are exact and floating-point sums match within the P1 tolerance.

use crate::cv_assert;
use crate::error::{CvError, CvResult};
use crate::mat::{Depth, Mat};
use crate::types::{Point, Scalar};

/// Norm type, corresponding to OpenCV `NormTypes`. `NormMinMax` is the range-normalization
/// flag used by [`normalize`] rather than a vector norm (see `NORM_MINMAX = 32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum NormType {
    NormInf = 1,
    NormL1 = 2,
    NormL2 = 4,
    NormL2Sqr = 5,
    NormMinMax = 32,
}

/// Result of `min_max_loc` on a single-channel matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinMaxLoc {
    pub min_val: f64,
    pub max_val: f64,
    /// `(x, y)` = `(col, row)` of the first occurrence of the minimum.
    pub min_loc: Point<i32>,
    /// `(x, y)` = `(col, row)` of the first occurrence of the maximum.
    pub max_loc: Point<i32>,
}

/// Sum of every element, per channel, corresponding to `cv::sum`. Requires `cn <= 4`.
pub fn sum(src: &Mat) -> CvResult<Scalar> {
    cv_assert!(src.channels() <= 4);
    let cn = src.channels();
    let mut acc = [0.0f64; 4];
    for r in 0..src.rows() {
        for c in 0..src.cols() {
            for ch in 0..cn {
                acc[ch as usize] += src.read_f64(r, c, ch);
            }
        }
    }
    Ok(Scalar::new(acc[0], acc[1], acc[2], acc[3]))
}

/// Mean value per channel, corresponding to `cv::mean` (no mask). Divides by the pixel
/// count (`rows * cols`), not the channel count.
pub fn mean(src: &Mat) -> CvResult<Scalar> {
    let n = (src.rows() * src.cols()) as f64;
    if n == 0.0 {
        return Ok(Scalar::default());
    }
    let s = sum(src)?;
    Ok(Scalar::new(s[0] / n, s[1] / n, s[2] / n, s[3] / n))
}

/// Number of non-zero elements, corresponding to `cv::countNonZero` (single channel only).
pub fn count_non_zero(src: &Mat) -> CvResult<i32> {
    cv_assert!(src.channels() == 1);
    let mut n = 0i32;
    for r in 0..src.rows() {
        for c in 0..src.cols() {
            if src.read_f64(r, c, 0) != 0.0 {
                n += 1;
            }
        }
    }
    Ok(n)
}

/// Minimum and maximum values with their locations, corresponding to `cv::minMaxLoc` on a
/// single-channel matrix. Locations are the first occurrence in row-major order.
pub fn min_max_loc(src: &Mat) -> CvResult<MinMaxLoc> {
    cv_assert!(src.channels() == 1);
    if src.empty() {
        return Ok(MinMaxLoc {
            min_val: 0.0,
            max_val: 0.0,
            min_loc: Point::new(-1, -1),
            max_loc: Point::new(-1, -1),
        });
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let (mut min_r, mut min_c) = (0, 0);
    let (mut max_r, mut max_c) = (0, 0);
    for r in 0..src.rows() {
        for c in 0..src.cols() {
            let v = src.read_f64(r, c, 0);
            if v < min_v {
                min_v = v;
                min_r = r;
                min_c = c;
            }
            if v > max_v {
                max_v = v;
                max_r = r;
                max_c = c;
            }
        }
    }
    Ok(MinMaxLoc {
        min_val: min_v,
        max_val: max_v,
        min_loc: Point::new(min_c, min_r),
        max_loc: Point::new(max_c, max_r),
    })
}

/// Global minimum and maximum values, corresponding to `cv::minMaxIdx` (no locations).
///
/// Multi-channel arrays are flattened (all scalar elements participate in a single global
/// minimum/maximum), matching `minMaxIdx`'s `NAryMatIterator` plane iteration. Returns
/// `(min, max)`; an empty array yields `(0.0, 0.0)` exactly like the C++ side.
pub fn min_max_idx(src: &Mat) -> CvResult<(f64, f64)> {
    if src.empty() {
        return Ok((0.0, 0.0));
    }
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    for r in 0..src.rows() {
        for c in 0..src.cols() {
            for ch in 0..src.channels() {
                let v = src.read_f64(r, c, ch);
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
        }
    }
    Ok((mn, mx))
}

/// Vector norm over all scalar elements, corresponding to `cv::norm`. For multi-channel
/// arrays the norm is computed over the flattened `rows * cols * channels` values.
pub fn norm(src: &Mat, norm_type: NormType) -> CvResult<f64> {
    cv_assert!(norm_type != NormType::NormMinMax);
    let mut acc = 0.0f64;
    let mut max_abs = 0.0f64;
    for r in 0..src.rows() {
        for c in 0..src.cols() {
            for ch in 0..src.channels() {
                let v = src.read_f64(r, c, ch);
                match norm_type {
                    NormType::NormInf => max_abs = max_abs.max(v.abs()),
                    NormType::NormL1 => acc += v.abs(),
                    NormType::NormL2 | NormType::NormL2Sqr => acc += v * v,
                    NormType::NormMinMax => unreachable!("guarded above"),
                }
            }
        }
    }
    Ok(match norm_type {
        NormType::NormInf => max_abs,
        NormType::NormL1 => acc,
        NormType::NormL2 => acc.sqrt(),
        NormType::NormL2Sqr => acc,
        NormType::NormMinMax => unreachable!("guarded above"),
    })
}

/// Normalize the value range or norm of an array, corresponding to `cv::normalize`.
///
/// * [`NormType::NormMinMax`]: maps the global `[min, max]` range to `[alpha, beta]` —
///   `dst = saturate(scale * src + shift)` with `scale = (b - a)/(max - min)`,
///   `shift = a - min * scale` (`a`/`b` are `min(alpha, beta)` / `max(alpha, beta)`).
/// * [`NormType::NormL1`] / [`NormType::NormL2`] / [`NormType::NormInf`]: scales so the norm
///   equals `alpha` — `dst = saturate((alpha / norm) * src)` (`beta` is ignored).
///
/// `rtype < 0` keeps the source depth; otherwise `rtype & 7` selects the destination depth.
/// The MINMAX branch reproduces OpenCV's `float` pre-rounding of `scale`/`shift` when the
/// destination is `CV_32F`.
pub fn normalize(
    src: &Mat,
    alpha: f64,
    beta: f64,
    norm_type: NormType,
    rtype: i32,
) -> CvResult<Mat> {
    cv_assert!(src.depth() != Depth::CV_16F);
    let sdepth = src.depth();
    let ddepth = if rtype < 0 {
        sdepth
    } else {
        Depth::from_i32(rtype & 7)
            .ok_or_else(|| CvError::bad_arg(format!("invalid dtype {rtype}")))?
    };

    let (scale, shift) = match norm_type {
        NormType::NormMinMax => {
            let (smin, smax) = min_max_idx(src)?;
            let dmin = alpha.min(beta);
            let dmax = alpha.max(beta);
            let scale = (dmax - dmin)
                * if smax - smin > f64::EPSILON {
                    1.0 / (smax - smin)
                } else {
                    0.0
                };
            if ddepth == Depth::CV_32F {
                // OpenCV: `scale = (float)scale; shift = (float)dmin - (float)(smin*scale)`.
                let s = scale as f32;
                let t = dmin as f32 - (smin * s as f64) as f32;
                (s as f64, t as f64)
            } else {
                (scale, dmin - smin * scale)
            }
        }
        NormType::NormInf | NormType::NormL1 | NormType::NormL2 => {
            let n = norm(src, norm_type)?;
            let scale = if n > f64::EPSILON { alpha / n } else { 0.0 };
            (scale, 0.0)
        }
        NormType::NormL2Sqr => {
            return Err(CvError::bad_arg("Unknown/unsupported norm type"));
        }
    };

    src.convert_to(ddepth, scale, shift)
}

/// Mean and population standard deviation per channel, corresponding to `cv::meanStdDev`
/// (no mask). The standard deviation divides by `n` (not `n - 1`).
pub fn mean_std_dev(src: &Mat) -> CvResult<(Scalar, Scalar)> {
    cv_assert!(src.channels() <= 4);
    let n = (src.rows() * src.cols()) as f64;
    let cn = src.channels();
    if n == 0.0 {
        return Ok((Scalar::default(), Scalar::default()));
    }
    let mut sums = [0.0f64; 4];
    let mut sumsq = [0.0f64; 4];
    for r in 0..src.rows() {
        for c in 0..src.cols() {
            for ch in 0..cn {
                let v = src.read_f64(r, c, ch);
                sums[ch as usize] += v;
                sumsq[ch as usize] += v * v;
            }
        }
    }
    let mut mean = [0.0f64; 4];
    let mut stddev = [0.0f64; 4];
    for ch in 0..cn {
        let m = sums[ch as usize] / n;
        mean[ch as usize] = m;
        stddev[ch as usize] = (sumsq[ch as usize] / n - m * m).max(0.0).sqrt();
    }
    Ok((
        Scalar::new(mean[0], mean[1], mean[2], mean[3]),
        Scalar::new(stddev[0], stddev[1], stddev[2], stddev[3]),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mat::{Depth, MatType};

    fn mat1x4<T: Copy + 'static>(vals: [T; 4]) -> Mat {
        let (depth, cn) = match std::mem::size_of::<T>() {
            1 => (Depth::CV_8U, 1),
            2 => (Depth::CV_16U, 1),
            4 => (Depth::CV_32S, 1),
            _ => panic!("unsupported test type"),
        };
        let mut m = Mat::zeros(1, 4, MatType::new(depth, cn));
        for (i, v) in vals.iter().enumerate() {
            *m.at_mut::<T>(0, i as i32) = *v;
        }
        m
    }

    fn mat2x2_u8() -> Mat {
        let mut m = Mat::zeros(2, 2, MatType::CV_8UC1);
        for (i, v) in [1u8, 2, 3, 4].iter().enumerate() {
            *m.at_mut::<u8>((i / 2) as i32, (i % 2) as i32) = *v;
        }
        m
    }

    #[test]
    fn sum_basic() {
        let m = mat2x2_u8();
        let s = sum(&m).unwrap();
        assert_eq!(s[0], 10.0); // 1+2+3+4
    }

    #[test]
    fn mean_basic() {
        let m = mat2x2_u8();
        let s = mean(&m).unwrap();
        assert_eq!(s[0], 2.5);
    }

    #[test]
    fn sum_multi_channel() {
        let mut m = Mat::zeros(1, 2, MatType::CV_8UC3);
        *m.at2_mut::<u8>(0, 0, 0) = 1;
        *m.at2_mut::<u8>(0, 0, 1) = 2;
        *m.at2_mut::<u8>(0, 0, 2) = 3;
        *m.at2_mut::<u8>(0, 1, 0) = 4;
        *m.at2_mut::<u8>(0, 1, 1) = 5;
        *m.at2_mut::<u8>(0, 1, 2) = 6;
        let s = sum(&m).unwrap();
        assert_eq!((s[0], s[1], s[2]), (5.0, 7.0, 9.0));
    }

    #[test]
    fn count_non_zero_basic() {
        let m = mat1x4([0u8, 1, 0, 5]);
        assert_eq!(count_non_zero(&m).unwrap(), 2);
    }

    #[test]
    fn min_max_loc_basic() {
        let m = mat2x2_u8(); // [[1,2],[3,4]]
        let r = min_max_loc(&m).unwrap();
        assert_eq!(r.min_val, 1.0);
        assert_eq!(r.max_val, 4.0);
        assert_eq!(r.min_loc, Point::new(0, 0));
        assert_eq!(r.max_loc, Point::new(1, 1));
    }

    #[test]
    fn min_max_loc_first_occurrence() {
        let m = mat1x4([5u8, 1, 1, 9]);
        let r = min_max_loc(&m).unwrap();
        assert_eq!(r.min_val, 1.0);
        assert_eq!(r.min_loc, Point::new(1, 0)); // first "1" is at col 1
        assert_eq!(r.max_val, 9.0);
        assert_eq!(r.max_loc, Point::new(3, 0));
    }

    #[test]
    fn min_max_idx_global_across_channels() {
        let mut m = Mat::zeros(1, 2, MatType::CV_8UC3);
        *m.at2_mut::<u8>(0, 0, 0) = 10;
        *m.at2_mut::<u8>(0, 0, 1) = 200;
        *m.at2_mut::<u8>(0, 0, 2) = 3;
        *m.at2_mut::<u8>(0, 1, 0) = 5;
        *m.at2_mut::<u8>(0, 1, 1) = 1;
        *m.at2_mut::<u8>(0, 1, 2) = 250;
        // Global min/max over all 6 scalar elements, matching `cv::minMaxIdx`.
        assert_eq!(min_max_idx(&m).unwrap(), (1.0, 250.0));
    }

    #[test]
    fn min_max_idx_empty_is_zero() {
        let m = Mat::zeros(0, 0, MatType::CV_8UC1);
        assert_eq!(min_max_idx(&m).unwrap(), (0.0, 0.0));
    }

    #[test]
    fn normalize_minmax_u8() {
        // 1x4 CV_8U [0, 32, 64, 128] -> map [0,128] to [0,255]: scale = 255/128, shift = 0.
        let mut m = Mat::zeros(1, 4, MatType::CV_8UC1);
        for (i, v) in [0u8, 32, 64, 128].iter().enumerate() {
            *m.at_mut::<u8>(0, i as i32) = *v;
        }
        let out = normalize(&m, 255.0, 0.0, NormType::NormMinMax, -1).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 0); // 0 * 255/128
        assert_eq!(out.at::<u8>(0, 1), 64); // 32 * 255/128 = 63.75 -> 64
        assert_eq!(out.at::<u8>(0, 2), 128); // 64 * 255/128 = 127.5 -> 128
        assert_eq!(out.at::<u8>(0, 3), 255); // 128 * 255/128 = 255
    }

    #[test]
    fn normalize_minmax_f32_shift() {
        // 1x2 CV_32F [1, 3] -> map [1,3] to [0,1]: scale = 0.5, shift = -0.5.
        let mut m = Mat::zeros(1, 2, MatType::CV_32FC1);
        *m.at_mut::<f32>(0, 0) = 1.0;
        *m.at_mut::<f32>(0, 1) = 3.0;
        let out = normalize(&m, 0.0, 1.0, NormType::NormMinMax, -1).unwrap();
        assert_eq!(out.at::<f32>(0, 0), 0.0);
        assert_eq!(out.at::<f32>(0, 1), 1.0);
    }

    #[test]
    fn normalize_l2_f32() {
        // 1x2 CV_32F [3, 4] -> L2 = 5 -> dst = src * (1/5).
        let mut m = Mat::zeros(1, 2, MatType::CV_32FC1);
        *m.at_mut::<f32>(0, 0) = 3.0;
        *m.at_mut::<f32>(0, 1) = 4.0;
        let out = normalize(&m, 1.0, 0.0, NormType::NormL2, -1).unwrap();
        assert!((out.at::<f32>(0, 0) - 0.6).abs() < 1e-6);
        assert!((out.at::<f32>(0, 1) - 0.8).abs() < 1e-6);
    }

    #[test]
    fn norm_l1_l2_inf() {
        let m = mat1x4([3u8, 4, 0, 0]); // |3|+|4| = 7, L2 = 5, inf = 4
        assert_eq!(norm(&m, NormType::NormL1).unwrap(), 7.0);
        assert_eq!(norm(&m, NormType::NormL2).unwrap(), 5.0);
        assert_eq!(norm(&m, NormType::NormL2Sqr).unwrap(), 25.0);
        assert_eq!(norm(&m, NormType::NormInf).unwrap(), 4.0);
    }

    #[test]
    fn mean_std_dev_basic() {
        let m = mat1x4([1u8, 2, 3, 4]);
        let (mean, stddev) = mean_std_dev(&m).unwrap();
        assert_eq!(mean[0], 2.5);
        // population variance = (1.5^2 + 0.5^2 + 0.5^2 + 1.5^2)/4 = (2.25+0.25+0.25+2.25)/4 = 1.25
        assert!((stddev[0] - 1.25f64.sqrt()).abs() < 1e-12);
    }
}
