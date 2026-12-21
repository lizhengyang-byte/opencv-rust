//! Statistical reductions: sum, mean, min/max, normalization, and reduce.

use crate::mat::Mat;
use crate::scalar::Scalar;
use crate::types::{Point, ScalarVal};
use crate::{CvError, CvResult, ErrorCode};

/// Per-channel sum of all elements.
pub fn sum<T: Scalar>(m: &Mat<T>) -> ScalarVal {
    let mut acc = [0.0f64; 4];
    for (i, v) in m.iter().enumerate() {
        let ch = i % m.channels();
        if ch < 4 {
            acc[ch] += v.to_f64();
        }
    }
    ScalarVal { v: acc }
}

/// Per-channel mean of all elements.
pub fn mean<T: Scalar>(m: &Mat<T>) -> ScalarVal {
    let n = m.total_plane();
    let s = sum(m);
    if n == 0 {
        return ScalarVal::default();
    }
    ScalarVal::new(
        s.v[0] / n as f64,
        s.v[1] / n as f64,
        s.v[2] / n as f64,
        s.v[3] / n as f64,
    )
}

/// Per-channel mean and population standard deviation.
pub fn mean_std_dev<T: Scalar>(m: &Mat<T>) -> (ScalarVal, ScalarVal) {
    let n = m.total_plane();
    if n == 0 {
        return (ScalarVal::default(), ScalarVal::default());
    }
    let mut sum_x = [0.0f64; 4];
    let mut sum_x2 = [0.0f64; 4];
    for (i, v) in m.iter().enumerate() {
        let ch = i % m.channels();
        if ch < 4 {
            let x = v.to_f64();
            sum_x[ch] += x;
            sum_x2[ch] += x * x;
        }
    }
    let nf = n as f64;
    let mut mean = [0.0f64; 4];
    let mut std = [0.0f64; 4];
    for ch in 0..4 {
        mean[ch] = sum_x[ch] / nf;
        let var = (sum_x2[ch] / nf - mean[ch] * mean[ch]).max(0.0);
        std[ch] = var.sqrt();
    }
    (ScalarVal { v: mean }, ScalarVal { v: std })
}

/// Find the minimum and maximum values and their `(row, col)` locations.
///
/// For multi-channel matrices the location is reported in the interleaved
/// element space (channel information is folded into the column index).
pub fn min_max_loc<T: Scalar>(m: &Mat<T>) -> Option<(T, T, Point<i32>, Point<i32>)> {
    if m.is_empty() {
        return None;
    }
    let mut min = m.as_slice()[0];
    let mut max = m.as_slice()[0];
    let (mut min_i, mut max_i) = (0usize, 0usize);
    for (i, v) in m.iter().enumerate() {
        if *v < min {
            min = *v;
            min_i = i;
        }
        if *v > max {
            max = *v;
            max_i = i;
        }
    }
    let loc = |i: usize| {
        let pixel = i / m.channels();
        Point::new((pixel % m.cols()) as i32, (pixel / m.cols()) as i32)
    };
    Some((min, max, loc(min_i), loc(max_i)))
}

/// Count elements that differ from the zero value.
pub fn count_non_zero<T: Scalar>(m: &Mat<T>) -> usize {
    m.iter().filter(|v| **v != T::ZERO).count()
}

/// Norm types supported by [`normalize`].
///
/// The discriminants are bit-for-bit identical to OpenCV's `cv::NormTypes`:
/// `NORM_INF = 1`, `NORM_L1 = 2`, `NORM_L2 = 4`, `NORM_L2SQR = 5`, `NORM_MINMAX = 32`.
/// The relative-scale flag `NORM_RELATIVE = 8` is not a base norm type and is
/// exposed separately as [`NORM_RELATIVE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum NormType {
    /// `||x||_inf = max |x|` (`NORM_INF`).
    Inf = 1,
    /// `||x||_1 = sum |x|` (`NORM_L1`).
    L1 = 2,
    /// `||x||_2 = sqrt(sum x^2)` (`NORM_L2`).
    L2 = 4,
    /// `||x||_2^2 = sum x^2` (`NORM_L2SQR`).
    L2Sqr = 5,
    /// Linearly map `[min, max]` to `[alpha, beta]` (`NORM_MINMAX`).
    MinMax = 32,
}

/// `NORM_RELATIVE` flag: normalize with respect to the norm of the input.
pub const NORM_RELATIVE: i32 = 8;
/// `NORM_HAMMING`: Hamming distance over 8-bit rows.
pub const NORM_HAMMING: i32 = 6;
/// `NORM_HAMMING2`: Hamming distance computed over 2 bits at a time.
pub const NORM_HAMMING2: i32 = 7;
/// `NORM_TYPE_MASK`: mask isolating the base norm type.
pub const NORM_TYPE_MASK: i32 = 7;

impl NormType {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<NormType> for i32 {
    #[inline]
    fn from(v: NormType) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for NormType {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            1 => Ok(NormType::Inf),
            2 => Ok(NormType::L1),
            4 => Ok(NormType::L2),
            5 => Ok(NormType::L2Sqr),
            32 => Ok(NormType::MinMax),
            other => Err(other),
        }
    }
}

/// Normalize a matrix to a given norm or range, returning an `f64` matrix.
///
/// * For `MinMax`, the elements are mapped linearly from `[min, max]` to
///   `[alpha, beta]`.
/// * Otherwise, the whole matrix is divided by the requested norm and then
///   multiplied by `alpha` (matching `cv::normalize`).
pub fn normalize<T: Scalar>(m: &Mat<T>, norm_type: NormType, alpha: f64, beta: f64) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(m.rows(), m.cols(), m.channels());
    if m.is_empty() {
        return out;
    }
    let dst = out.as_slice_mut();
    match norm_type {
        NormType::MinMax => {
            let (mn, mx, _, _) = min_max_loc(m).expect("non-empty");
            let lo = mn.to_f64();
            let hi = mx.to_f64();
            let scale = if hi > lo {
                (beta - alpha) / (hi - lo)
            } else {
                0.0
            };
            for (i, v) in m.iter().enumerate() {
                dst[i] = alpha + (v.to_f64() - lo) * scale;
            }
        }
        _ => {
            let norm = match norm_type {
                NormType::Inf => m.iter().map(|v| v.to_f64().abs()).fold(0.0, f64::max),
                NormType::L1 => m.iter().map(|v| v.to_f64().abs()).sum(),
                NormType::L2 => m
                    .iter()
                    .map(|v| v.to_f64() * v.to_f64())
                    .sum::<f64>()
                    .sqrt(),
                NormType::L2Sqr => m.iter().map(|v| v.to_f64() * v.to_f64()).sum(),
                NormType::MinMax => unreachable!(),
            };
            let factor = if norm > 0.0 { alpha / norm } else { 0.0 };
            for (i, v) in m.iter().enumerate() {
                dst[i] = v.to_f64() * factor;
            }
        }
    }
    out
}

/// Reduction operators for [`reduce`].
///
/// The discriminants are bit-for-bit identical to OpenCV's `cv::ReduceTypes`:
/// `REDUCE_SUM = 0`, `REDUCE_AVG = 1`, `REDUCE_MAX = 2`, `REDUCE_MIN = 3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ReduceOp {
    /// Sum (`REDUCE_SUM`).
    Sum = 0,
    /// Average (`REDUCE_AVG`).
    Avg = 1,
    /// Maximum (`REDUCE_MAX`).
    Max = 2,
    /// Minimum (`REDUCE_MIN`).
    Min = 3,
}

impl ReduceOp {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<ReduceOp> for i32 {
    #[inline]
    fn from(v: ReduceOp) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for ReduceOp {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(ReduceOp::Sum),
            1 => Ok(ReduceOp::Avg),
            2 => Ok(ReduceOp::Max),
            3 => Ok(ReduceOp::Min),
            other => Err(other),
        }
    }
}

/// Reduce a matrix along one dimension.
///
/// * `dim = 0` reduces columns into a single `1 x cols` row.
/// * `dim = 1` reduces rows into a single `rows x 1` column.
///
/// The result is an `f64` matrix (the channel count is preserved).
pub fn reduce<T: Scalar>(m: &Mat<T>, dim: i32, op: ReduceOp) -> CvResult<Mat<f64>> {
    if dim != 0 && dim != 1 {
        return Err(CvError::with_code(ErrorCode::BadSize, "dim must be 0 or 1"));
    }
    let (rows, cols) = if dim == 0 {
        (1usize, m.cols())
    } else {
        (m.rows(), 1usize)
    };
    let mut out = Mat::<f64>::zeros(rows, cols, m.channels());
    for r in 0..m.rows() {
        for c in 0..m.cols() {
            for ch in 0..m.channels() {
                let v = m.at(r, c, ch).to_f64();
                let dst = if dim == 0 {
                    out.at_mut(0, c, ch)
                } else {
                    out.at_mut(r, 0, ch)
                };
                match op {
                    ReduceOp::Sum | ReduceOp::Avg => *dst += v,
                    ReduceOp::Max => {
                        if r == 0 && c == 0 || *dst < v {
                            *dst = v;
                        }
                    }
                    ReduceOp::Min => {
                        if r == 0 && c == 0 || *dst > v {
                            *dst = v;
                        }
                    }
                }
            }
        }
    }
    if matches!(op, ReduceOp::Avg) {
        let n = if dim == 0 { m.rows() } else { m.cols() };
        let n = (n as f64).max(1.0);
        for v in out.as_slice_mut() {
            *v /= n;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_and_mean() {
        let m = Mat::<f64>::from_slice(2, 2, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(sum(&m).v[0], 10.0);
        assert_eq!(mean(&m).v[0], 2.5);
    }

    #[test]
    fn per_channel_mean() {
        let m = Mat::<f64>::from_slice(1, 2, 2, vec![1.0, 10.0, 3.0, 30.0]).unwrap();
        let mu = mean(&m);
        assert_eq!(mu.v[0], 2.0);
        assert_eq!(mu.v[1], 20.0);
    }

    #[test]
    fn min_max_loc_finds_positions() {
        let m = Mat::<u8>::from_slice(2, 2, 1, vec![5, 9, 1, 3]).unwrap();
        let (mn, mx, min_loc, max_loc) = min_max_loc(&m).unwrap();
        assert_eq!((mn, mx), (1, 9));
        assert_eq!(min_loc, Point::new(0, 1));
        assert_eq!(max_loc, Point::new(1, 0));
    }

    #[test]
    fn normalize_minmax_maps_range() {
        let m = Mat::<f64>::from_slice(1, 3, 1, vec![0.0, 5.0, 10.0]).unwrap();
        let n = normalize(&m, NormType::MinMax, 0.0, 1.0);
        assert!((n.at(0, 0, 0) - 0.0).abs() < 1e-9);
        assert!((n.at(0, 1, 0) - 0.5).abs() < 1e-9);
        assert!((n.at(0, 2, 0) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn reduce_sum_dim0() {
        let m = Mat::<f64>::from_slice(2, 3, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let r = reduce(&m, 0, ReduceOp::Sum).unwrap();
        assert_eq!(r.rows(), 1);
        assert_eq!(r.as_slice(), &[5.0, 7.0, 9.0]);
    }

    #[test]
    fn count_non_zero_works() {
        let m = Mat::<u8>::from_slice(1, 4, 1, vec![0, 1, 0, 2]).unwrap();
        assert_eq!(count_non_zero(&m), 2);
    }
}
