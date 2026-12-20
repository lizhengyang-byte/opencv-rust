//! Statistical reductions on `Mat`, corresponding to OpenCV `core` (`stat.cpp`,
//! `sum.dispatch.cpp`, `mean.dispatch.cpp`, `minmax.cpp`, `norm.cpp`,
//! `count_non_zero.dispatch.cpp`).
//!
//! All reductions return `f64`/`Scalar` results (OpenCV also accumulates in `double`), so
//! integer sums are exact and floating-point sums match within the P1 tolerance.

use crate::cv_assert;
use crate::error::CvResult;
use crate::mat::Mat;
use crate::types::{Point, Scalar};

/// Norm type, corresponding to OpenCV `NormTypes` (the four vector norms implemented here).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum NormType {
    NormInf = 1,
    NormL1 = 2,
    NormL2 = 4,
    NormL2Sqr = 5,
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

/// Per-channel minimum and maximum values, corresponding to `cv::minMaxIdx` on a
/// multi-channel array (no locations). Requires `cn <= 4`.
pub fn min_max(src: &Mat) -> CvResult<(Scalar, Scalar)> {
    cv_assert!(src.channels() <= 4);
    let cn = src.channels();
    if src.empty() {
        return Ok((Scalar::default(), Scalar::default()));
    }
    let mut mins = [f64::INFINITY; 4];
    let mut maxs = [f64::NEG_INFINITY; 4];
    for r in 0..src.rows() {
        for c in 0..src.cols() {
            for ch in 0..cn {
                let v = src.read_f64(r, c, ch);
                mins[ch as usize] = mins[ch as usize].min(v);
                maxs[ch as usize] = maxs[ch as usize].max(v);
            }
        }
    }
    Ok((
        Scalar::new(mins[0], mins[1], mins[2], mins[3]),
        Scalar::new(maxs[0], maxs[1], maxs[2], maxs[3]),
    ))
}

/// Vector norm over all scalar elements, corresponding to `cv::norm`. For multi-channel
/// arrays the norm is computed over the flattened `rows * cols * channels` values.
pub fn norm(src: &Mat, norm_type: NormType) -> CvResult<f64> {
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
                }
            }
        }
    }
    Ok(match norm_type {
        NormType::NormInf => max_abs,
        NormType::NormL1 => acc,
        NormType::NormL2 => acc.sqrt(),
        NormType::NormL2Sqr => acc,
    })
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
    fn min_max_per_channel() {
        let mut m = Mat::zeros(1, 2, MatType::CV_8UC3);
        *m.at2_mut::<u8>(0, 0, 0) = 10;
        *m.at2_mut::<u8>(0, 0, 1) = 200;
        *m.at2_mut::<u8>(0, 0, 2) = 3;
        *m.at2_mut::<u8>(0, 1, 0) = 5;
        *m.at2_mut::<u8>(0, 1, 1) = 1;
        *m.at2_mut::<u8>(0, 1, 2) = 250;
        let (mn, mx) = min_max(&m).unwrap();
        assert_eq!((mn[0], mn[1], mn[2]), (5.0, 1.0, 3.0));
        assert_eq!((mx[0], mx[1], mx[2]), (10.0, 200.0, 250.0));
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
