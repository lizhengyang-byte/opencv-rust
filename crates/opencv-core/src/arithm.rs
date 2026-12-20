//! Element-wise arithmetic, comparison, and bitwise operations on `Mat`, corresponding to
//! OpenCV `core/arithm.hpp`.
//!
//! Semantics follow OpenCV: integer results saturate at the type bounds (via
//! `saturate_cast`) instead of wrapping; floating-point results are computed in floating
//! point. `CV_16F` (half precision) is not implemented yet.

use crate::cv_assert;
use crate::error::{CvError, CvResult};
use crate::mat::{Depth, Mat, MatType};
use crate::saturate::SaturateCast;
use crate::types::Scalar;

// ================= saturating element trait =================

/// Scalar element types supported by the saturating arithmetic kernels.
trait ArithElem: Copy + 'static {
    fn sat_add(self, o: Self) -> Self;
    fn sat_sub(self, o: Self) -> Self;
    fn abs_diff(self, o: Self) -> Self;
    fn sat_mul(self, o: Self, scale: f64) -> Self;
    fn sat_div(self, o: Self, scale: f64) -> Self;
    fn weighted(self, o: Self, alpha: f64, beta: f64, gamma: f64) -> Self;
}

macro_rules! impl_int_arith {
    ($t:ty) => {
        impl ArithElem for $t {
            #[inline]
            fn sat_add(self, o: Self) -> Self {
                (self as i64 + o as i64).saturate_cast::<Self>()
            }
            #[inline]
            fn sat_sub(self, o: Self) -> Self {
                (self as i64 - o as i64).saturate_cast::<Self>()
            }
            #[inline]
            fn abs_diff(self, o: Self) -> Self {
                (self as i64 - o as i64).abs().saturate_cast::<Self>()
            }
            #[inline]
            fn sat_mul(self, o: Self, scale: f64) -> Self {
                (self as f64 * o as f64 * scale).saturate_cast::<Self>()
            }
            #[inline]
            fn sat_div(self, o: Self, scale: f64) -> Self {
                (self as f64 / o as f64 * scale).saturate_cast::<Self>()
            }
            #[inline]
            fn weighted(self, o: Self, alpha: f64, beta: f64, gamma: f64) -> Self {
                (alpha * self as f64 + beta * o as f64 + gamma).saturate_cast::<Self>()
            }
        }
    };
}
impl_int_arith!(u8);
impl_int_arith!(i8);
impl_int_arith!(u16);
impl_int_arith!(i16);
impl_int_arith!(i32);

macro_rules! impl_float_arith {
    ($t:ty) => {
        impl ArithElem for $t {
            #[inline]
            fn sat_add(self, o: Self) -> Self {
                self + o
            }
            #[inline]
            fn sat_sub(self, o: Self) -> Self {
                self - o
            }
            #[inline]
            fn abs_diff(self, o: Self) -> Self {
                (self - o).abs()
            }
            #[inline]
            fn sat_mul(self, o: Self, scale: f64) -> Self {
                (self as f64 * o as f64 * scale).saturate_cast::<Self>()
            }
            #[inline]
            fn sat_div(self, o: Self, scale: f64) -> Self {
                (self as f64 / o as f64 * scale).saturate_cast::<Self>()
            }
            #[inline]
            fn weighted(self, o: Self, alpha: f64, beta: f64, gamma: f64) -> Self {
                (alpha * self as f64 + beta * o as f64 + gamma).saturate_cast::<Self>()
            }
        }
    };
}
impl_float_arith!(f32);
impl_float_arith!(f64);

// ================= helpers =================

fn check_binary_args(a: &Mat, b: &Mat) -> CvResult<()> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(CvError::unmatched_sizes(format!(
            "src1 is {}x{} but src2 is {}x{}",
            a.rows(),
            a.cols(),
            b.rows(),
            b.cols()
        )));
    }
    if a.mat_type() != b.mat_type() {
        return Err(CvError::unmatched_formats(
            "src1 and src2 must have the same type",
        ));
    }
    Ok(())
}

fn reject_16f(a: &Mat) -> CvResult<()> {
    if a.depth() == Depth::CV_16F {
        return Err(CvError::not_implemented(
            "CV_16F arithmetic is not implemented yet",
        ));
    }
    Ok(())
}

/// Element-wise binary kernel over two same-type/size mats, applying `op` to every scalar
/// (single-channel) element.
fn map2<T, F>(a: &Mat, b: &Mat, out: &mut Mat, rows: i32, cols: i32, cn: i32, op: F)
where
    T: Copy + 'static,
    F: Fn(T, T) -> T,
{
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..cn {
                let x = a.at2::<T>(r, c, ch);
                let y = b.at2::<T>(r, c, ch);
                *out.at2_mut::<T>(r, c, ch) = op(x, y);
            }
        }
    }
}

/// Unary kernel, applying `op` to every scalar element.
fn map1<T, F>(a: &Mat, out: &mut Mat, rows: i32, cols: i32, cn: i32, op: F)
where
    T: Copy + 'static,
    F: Fn(T) -> T,
{
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..cn {
                let x = a.at2::<T>(r, c, ch);
                *out.at2_mut::<T>(r, c, ch) = op(x);
            }
        }
    }
}

// Simple same-type binary ops shared by `add` / `subtract` / `absdiff`.
fn sat_add_op<T: ArithElem>(x: T, y: T) -> T {
    x.sat_add(y)
}
fn sat_sub_op<T: ArithElem>(x: T, y: T) -> T {
    x.sat_sub(y)
}
fn abs_diff_op<T: ArithElem>(x: T, y: T) -> T {
    x.abs_diff(y)
}

// ================= public API =================

/// Saturating element-wise addition, corresponding to `cv::add` (same-type overload).
pub fn add(a: &Mat, b: &Mat) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    reject_16f(a)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(a, b, &mut out, rows, cols, cn, sat_add_op::<u8>),
        Depth::CV_8S => map2(a, b, &mut out, rows, cols, cn, sat_add_op::<i8>),
        Depth::CV_16U => map2(a, b, &mut out, rows, cols, cn, sat_add_op::<u16>),
        Depth::CV_16S => map2(a, b, &mut out, rows, cols, cn, sat_add_op::<i16>),
        Depth::CV_32S => map2(a, b, &mut out, rows, cols, cn, sat_add_op::<i32>),
        Depth::CV_32F => map2(a, b, &mut out, rows, cols, cn, sat_add_op::<f32>),
        Depth::CV_64F => map2(a, b, &mut out, rows, cols, cn, sat_add_op::<f64>),
        Depth::CV_16F => unreachable!(),
    }
    Ok(out)
}

/// Saturating element-wise subtraction, corresponding to `cv::subtract` (same-type overload).
pub fn subtract(a: &Mat, b: &Mat) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    reject_16f(a)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(a, b, &mut out, rows, cols, cn, sat_sub_op::<u8>),
        Depth::CV_8S => map2(a, b, &mut out, rows, cols, cn, sat_sub_op::<i8>),
        Depth::CV_16U => map2(a, b, &mut out, rows, cols, cn, sat_sub_op::<u16>),
        Depth::CV_16S => map2(a, b, &mut out, rows, cols, cn, sat_sub_op::<i16>),
        Depth::CV_32S => map2(a, b, &mut out, rows, cols, cn, sat_sub_op::<i32>),
        Depth::CV_32F => map2(a, b, &mut out, rows, cols, cn, sat_sub_op::<f32>),
        Depth::CV_64F => map2(a, b, &mut out, rows, cols, cn, sat_sub_op::<f64>),
        Depth::CV_16F => unreachable!(),
    }
    Ok(out)
}

/// Absolute difference, corresponding to `cv::absdiff`.
pub fn absdiff(a: &Mat, b: &Mat) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    reject_16f(a)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(a, b, &mut out, rows, cols, cn, abs_diff_op::<u8>),
        Depth::CV_8S => map2(a, b, &mut out, rows, cols, cn, abs_diff_op::<i8>),
        Depth::CV_16U => map2(a, b, &mut out, rows, cols, cn, abs_diff_op::<u16>),
        Depth::CV_16S => map2(a, b, &mut out, rows, cols, cn, abs_diff_op::<i16>),
        Depth::CV_32S => map2(a, b, &mut out, rows, cols, cn, abs_diff_op::<i32>),
        Depth::CV_32F => map2(a, b, &mut out, rows, cols, cn, abs_diff_op::<f32>),
        Depth::CV_64F => map2(a, b, &mut out, rows, cols, cn, abs_diff_op::<f64>),
        Depth::CV_16F => unreachable!(),
    }
    Ok(out)
}

/// Absolute value of each element, corresponding to `cv::abs`.
///
/// Matches OpenCV's `absdiff(src, 0)`: `CV_8U` / `CV_16U` are unchanged; signed integer
/// types saturate (`abs(-128) == 127` for `CV_8S`, `abs(-32768) == 32767` for `CV_16S`);
/// `CV_32S` negates in two's complement (`abs(INT_MIN) == INT_MIN`); floats use `fabs`.
pub fn abs(src: &Mat) -> CvResult<Mat> {
    reject_16f(src)?;
    let (rows, cols, cn) = (src.rows(), src.cols(), src.channels());
    match src.depth() {
        // Unsigned sources are already non-negative.
        Depth::CV_8U | Depth::CV_16U => Ok(src.clone()),
        _ => {
            let mut out = Mat::zeros(rows, cols, src.mat_type());
            match src.depth() {
                Depth::CV_8S => map1(src, &mut out, rows, cols, cn, |x: i8| {
                    (x as i32).abs().saturate_cast::<i8>()
                }),
                Depth::CV_16S => map1(src, &mut out, rows, cols, cn, |x: i16| {
                    (x as i32).abs().saturate_cast::<i16>()
                }),
                Depth::CV_32S => map1(src, &mut out, rows, cols, cn, |x: i32| {
                    if x > 0 {
                        x
                    } else {
                        x.wrapping_neg()
                    }
                }),
                Depth::CV_32F => map1(src, &mut out, rows, cols, cn, |x: f32| x.abs()),
                Depth::CV_64F => map1(src, &mut out, rows, cols, cn, |x: f64| x.abs()),
                Depth::CV_16F => unreachable!(),
                _ => unreachable!(),
            }
            Ok(out)
        }
    }
}

/// `saturate(scale * a * b)`, corresponding to `cv::multiply`.
pub fn multiply(a: &Mat, b: &Mat, scale: f64) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    reject_16f(a)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(a, b, &mut out, rows, cols, cn, |x: u8, y: u8| {
            x.sat_mul(y, scale)
        }),
        Depth::CV_8S => map2(a, b, &mut out, rows, cols, cn, |x: i8, y: i8| {
            x.sat_mul(y, scale)
        }),
        Depth::CV_16U => map2(a, b, &mut out, rows, cols, cn, |x: u16, y: u16| {
            x.sat_mul(y, scale)
        }),
        Depth::CV_16S => map2(a, b, &mut out, rows, cols, cn, |x: i16, y: i16| {
            x.sat_mul(y, scale)
        }),
        Depth::CV_32S => map2(a, b, &mut out, rows, cols, cn, |x: i32, y: i32| {
            x.sat_mul(y, scale)
        }),
        Depth::CV_32F => map2(a, b, &mut out, rows, cols, cn, |x: f32, y: f32| {
            x.sat_mul(y, scale)
        }),
        Depth::CV_64F => map2(a, b, &mut out, rows, cols, cn, |x: f64, y: f64| {
            x.sat_mul(y, scale)
        }),
        Depth::CV_16F => unreachable!(),
    }
    Ok(out)
}

/// `saturate(scale * a / b)`, corresponding to `cv::divide`.
pub fn divide(a: &Mat, b: &Mat, scale: f64) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    reject_16f(a)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(a, b, &mut out, rows, cols, cn, |x: u8, y: u8| {
            x.sat_div(y, scale)
        }),
        Depth::CV_8S => map2(a, b, &mut out, rows, cols, cn, |x: i8, y: i8| {
            x.sat_div(y, scale)
        }),
        Depth::CV_16U => map2(a, b, &mut out, rows, cols, cn, |x: u16, y: u16| {
            x.sat_div(y, scale)
        }),
        Depth::CV_16S => map2(a, b, &mut out, rows, cols, cn, |x: i16, y: i16| {
            x.sat_div(y, scale)
        }),
        Depth::CV_32S => map2(a, b, &mut out, rows, cols, cn, |x: i32, y: i32| {
            x.sat_div(y, scale)
        }),
        Depth::CV_32F => map2(a, b, &mut out, rows, cols, cn, |x: f32, y: f32| {
            x.sat_div(y, scale)
        }),
        Depth::CV_64F => map2(a, b, &mut out, rows, cols, cn, |x: f64, y: f64| {
            x.sat_div(y, scale)
        }),
        Depth::CV_16F => unreachable!(),
    }
    Ok(out)
}

/// `saturate(alpha * a + beta * b + gamma)`, corresponding to `cv::addWeighted`.
pub fn add_weighted(a: &Mat, alpha: f64, b: &Mat, beta: f64, gamma: f64) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    reject_16f(a)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(a, b, &mut out, rows, cols, cn, |x: u8, y: u8| {
            x.weighted(y, alpha, beta, gamma)
        }),
        Depth::CV_8S => map2(a, b, &mut out, rows, cols, cn, |x: i8, y: i8| {
            x.weighted(y, alpha, beta, gamma)
        }),
        Depth::CV_16U => map2(a, b, &mut out, rows, cols, cn, |x: u16, y: u16| {
            x.weighted(y, alpha, beta, gamma)
        }),
        Depth::CV_16S => map2(a, b, &mut out, rows, cols, cn, |x: i16, y: i16| {
            x.weighted(y, alpha, beta, gamma)
        }),
        Depth::CV_32S => map2(a, b, &mut out, rows, cols, cn, |x: i32, y: i32| {
            x.weighted(y, alpha, beta, gamma)
        }),
        Depth::CV_32F => map2(a, b, &mut out, rows, cols, cn, |x: f32, y: f32| {
            x.weighted(y, alpha, beta, gamma)
        }),
        Depth::CV_64F => map2(a, b, &mut out, rows, cols, cn, |x: f64, y: f64| {
            x.weighted(y, alpha, beta, gamma)
        }),
        Depth::CV_16F => unreachable!(),
    }
    Ok(out)
}

/// Comparison operator, corresponding to `cv::CmpTypes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum CmpOp {
    CmpEQ = 0,
    CmpGT = 1,
    CmpGE = 2,
    CmpLT = 3,
    CmpLE = 4,
    CmpNE = 5,
}

/// Element-wise comparison producing a `CV_8U` mask (255 where true, 0 otherwise),
/// corresponding to `cv::compare`.
pub fn compare(a: &Mat, b: &Mat, op: CmpOp) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    reject_16f(a)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, MatType::new(Depth::CV_8U, cn));
    match a.depth() {
        Depth::CV_8U => map2_cmp::<u8>(a, b, &mut out, rows, cols, cn, op),
        Depth::CV_8S => map2_cmp::<i8>(a, b, &mut out, rows, cols, cn, op),
        Depth::CV_16U => map2_cmp::<u16>(a, b, &mut out, rows, cols, cn, op),
        Depth::CV_16S => map2_cmp::<i16>(a, b, &mut out, rows, cols, cn, op),
        Depth::CV_32S => map2_cmp::<i32>(a, b, &mut out, rows, cols, cn, op),
        Depth::CV_32F => map2_cmp::<f32>(a, b, &mut out, rows, cols, cn, op),
        Depth::CV_64F => map2_cmp::<f64>(a, b, &mut out, rows, cols, cn, op),
        Depth::CV_16F => unreachable!(),
    }
    Ok(out)
}

fn map2_cmp<T>(a: &Mat, b: &Mat, out: &mut Mat, rows: i32, cols: i32, cn: i32, op: CmpOp)
where
    T: Copy + 'static + PartialOrd,
{
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..cn {
                let x = a.at2::<T>(r, c, ch);
                let y = b.at2::<T>(r, c, ch);
                let hit = match op {
                    CmpOp::CmpEQ => x == y,
                    CmpOp::CmpGT => x > y,
                    CmpOp::CmpGE => x >= y,
                    CmpOp::CmpLT => x < y,
                    CmpOp::CmpLE => x <= y,
                    CmpOp::CmpNE => x != y,
                };
                *out.at2_mut::<u8>(r, c, ch) = if hit { 255 } else { 0 };
            }
        }
    }
}

/// Bitwise AND (integer types only), corresponding to `cv::bitwise_and`.
pub fn bitwise_and(a: &Mat, b: &Mat) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(a, b, &mut out, rows, cols, cn, |x: u8, y: u8| x & y),
        Depth::CV_8S => map2(a, b, &mut out, rows, cols, cn, |x: i8, y: i8| x & y),
        Depth::CV_16U => map2(a, b, &mut out, rows, cols, cn, |x: u16, y: u16| x & y),
        Depth::CV_16S => map2(a, b, &mut out, rows, cols, cn, |x: i16, y: i16| x & y),
        Depth::CV_32S => map2(a, b, &mut out, rows, cols, cn, |x: i32, y: i32| x & y),
        d => return Err(bitwise_bad_depth(d)),
    }
    Ok(out)
}

/// Bitwise OR (integer types only), corresponding to `cv::bitwise_or`.
pub fn bitwise_or(a: &Mat, b: &Mat) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(a, b, &mut out, rows, cols, cn, |x: u8, y: u8| x | y),
        Depth::CV_8S => map2(a, b, &mut out, rows, cols, cn, |x: i8, y: i8| x | y),
        Depth::CV_16U => map2(a, b, &mut out, rows, cols, cn, |x: u16, y: u16| x | y),
        Depth::CV_16S => map2(a, b, &mut out, rows, cols, cn, |x: i16, y: i16| x | y),
        Depth::CV_32S => map2(a, b, &mut out, rows, cols, cn, |x: i32, y: i32| x | y),
        d => return Err(bitwise_bad_depth(d)),
    }
    Ok(out)
}

/// Bitwise XOR (integer types only), corresponding to `cv::bitwise_xor`.
pub fn bitwise_xor(a: &Mat, b: &Mat) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(a, b, &mut out, rows, cols, cn, |x: u8, y: u8| x ^ y),
        Depth::CV_8S => map2(a, b, &mut out, rows, cols, cn, |x: i8, y: i8| x ^ y),
        Depth::CV_16U => map2(a, b, &mut out, rows, cols, cn, |x: u16, y: u16| x ^ y),
        Depth::CV_16S => map2(a, b, &mut out, rows, cols, cn, |x: i16, y: i16| x ^ y),
        Depth::CV_32S => map2(a, b, &mut out, rows, cols, cn, |x: i32, y: i32| x ^ y),
        d => return Err(bitwise_bad_depth(d)),
    }
    Ok(out)
}

/// Bitwise NOT (integer types only), corresponding to `cv::bitwise_not`.
pub fn bitwise_not(a: &Mat) -> CvResult<Mat> {
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map1(a, &mut out, rows, cols, cn, |x: u8| !x),
        Depth::CV_8S => map1(a, &mut out, rows, cols, cn, |x: i8| !x),
        Depth::CV_16U => map1(a, &mut out, rows, cols, cn, |x: u16| !x),
        Depth::CV_16S => map1(a, &mut out, rows, cols, cn, |x: i16| !x),
        Depth::CV_32S => map1(a, &mut out, rows, cols, cn, |x: i32| !x),
        d => return Err(bitwise_bad_depth(d)),
    }
    Ok(out)
}

fn bitwise_bad_depth(d: Depth) -> CvError {
    CvError::bad_depth(format!(
        "bitwise operations require an integer type, got {:?}",
        d
    ))
}

/// Element-wise minimum, corresponding to `cv::min` (same-type overload).
///
/// Ties resolve to the first argument, matching C++ `std::min` (`(b < a) ? b : a`).
pub fn min(a: &Mat, b: &Mat) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    reject_16f(a)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: u8, y: u8| if y < x { y } else { x },
        ),
        Depth::CV_8S => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: i8, y: i8| if y < x { y } else { x },
        ),
        Depth::CV_16U => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: u16, y: u16| if y < x { y } else { x },
        ),
        Depth::CV_16S => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: i16, y: i16| if y < x { y } else { x },
        ),
        Depth::CV_32S => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: i32, y: i32| if y < x { y } else { x },
        ),
        Depth::CV_32F => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: f32, y: f32| if y < x { y } else { x },
        ),
        Depth::CV_64F => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: f64, y: f64| if y < x { y } else { x },
        ),
        Depth::CV_16F => unreachable!(),
    }
    Ok(out)
}

/// Element-wise maximum, corresponding to `cv::max` (same-type overload).
///
/// Ties resolve to the first argument, matching C++ `std::max` (`(a < b) ? b : a`).
pub fn max(a: &Mat, b: &Mat) -> CvResult<Mat> {
    check_binary_args(a, b)?;
    reject_16f(a)?;
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let mut out = Mat::zeros(rows, cols, a.mat_type());
    match a.depth() {
        Depth::CV_8U => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: u8, y: u8| if x < y { y } else { x },
        ),
        Depth::CV_8S => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: i8, y: i8| if x < y { y } else { x },
        ),
        Depth::CV_16U => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: u16, y: u16| if x < y { y } else { x },
        ),
        Depth::CV_16S => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: i16, y: i16| if x < y { y } else { x },
        ),
        Depth::CV_32S => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: i32, y: i32| if x < y { y } else { x },
        ),
        Depth::CV_32F => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: f32, y: f32| if x < y { y } else { x },
        ),
        Depth::CV_64F => map2(
            a,
            b,
            &mut out,
            rows,
            cols,
            cn,
            |x: f64, y: f64| if x < y { y } else { x },
        ),
        Depth::CV_16F => unreachable!(),
    }
    Ok(out)
}

// ================= inRange =================

/// A bound for [`in_range`], corresponding to the `InputArray` bounds of `cv::inRange`: either
/// a broadcast [`Scalar`] or an array of the same size and type as the source.
#[derive(Debug, Clone)]
pub enum RangeBound<'a> {
    /// A scalar bound broadcast to every element (one component per channel).
    Scalar(Scalar),
    /// An array bound, compared element-wise (same size and type as the source).
    Array(&'a Mat),
}

/// Checks whether each element lies between two bounds, corresponding to `cv::inRange`:
/// `dst[i] = lowerb[i] <= src[i] <= upperb[i]` (both comparisons inclusive).
///
/// The output is a single-channel `CV_8U` mask (`255` where in range, `0` otherwise); for a
/// multi-channel source every channel must satisfy the bound (the per-channel results are
/// AND-ed). Both bounds must be scalars or both arrays, matching OpenCV's
/// `CV_Assert(lbScalar == ubScalar)`.
///
/// Scalar bounds are converted to the source depth exactly like OpenCV: for integer depths
/// below `CV_32S` both bounds are first rounded to `i32` (`saturate_cast<i32>`) and a channel
/// whose range is empty (`lowerb > upperb`, or a bound outside the source's representable
/// range) yields no in-range pixels; otherwise the rounded values are used. Float bounds are
/// compared in the source's precision.
pub fn in_range(src: &Mat, lowerb: &RangeBound<'_>, upperb: &RangeBound<'_>) -> CvResult<Mat> {
    cv_assert!(!src.empty());
    cv_assert!(src.depth() != Depth::CV_16F);
    let (rows, cols, cn) = (src.rows(), src.cols(), src.channels());
    let depth = src.depth();

    // Scalar mode pre-converts the bounds once; array mode reads them lazily per element.
    let scalar_bounds: Option<([f64; 4], [f64; 4])> = match (lowerb, upperb) {
        (RangeBound::Scalar(l), RangeBound::Scalar(u)) => Some(convert_scalar_pair(*l, *u, depth)),
        (RangeBound::Array(l), RangeBound::Array(u)) => {
            cv_assert!(l.rows() == rows && l.cols() == cols && l.mat_type() == src.mat_type());
            cv_assert!(u.rows() == rows && u.cols() == cols && u.mat_type() == src.mat_type());
            None
        }
        _ => {
            return Err(CvError::unmatched_sizes(
                "lower and upper bounds must both be scalars or both be arrays",
            ))
        }
    };

    let mut dst = Mat::zeros(rows, cols, MatType::CV_8UC1);
    for r in 0..rows {
        for c in 0..cols {
            let mut inr = true;
            for ch in 0..cn {
                let v = src.read_f64(r, c, ch);
                let (lo, hi) = match &scalar_bounds {
                    Some((lo, hi)) => (lo[ch as usize], hi[ch as usize]),
                    None => {
                        let l = match lowerb {
                            RangeBound::Array(m) => m.read_f64(r, c, ch),
                            _ => unreachable!("array mode"),
                        };
                        let u = match upperb {
                            RangeBound::Array(m) => m.read_f64(r, c, ch),
                            _ => unreachable!("array mode"),
                        };
                        (l, u)
                    }
                };
                if !(lo <= v && v <= hi) {
                    inr = false;
                }
            }
            if inr {
                *dst.at_mut::<u8>(r, c) = 255;
            }
        }
    }
    Ok(dst)
}

/// Convert a scalar `(lowerb, upperb)` pair to the source depth's comparison precision (see
/// [`in_range`]). Sub-`CV_32S` integer depths clamp an empty or out-of-range channel to the
/// empty sentinel `(minval + 1, minval)`, mirroring OpenCV's `minval+1, minval` empty range.
fn convert_scalar_pair(lb: Scalar, ub: Scalar, depth: Depth) -> ([f64; 4], [f64; 4]) {
    let mut lo = [0.0f64; 4];
    let mut hi = [0.0f64; 4];
    for (k, &l) in lb.0.iter().enumerate() {
        let u = ub.0[k];
        let (l, u) = match depth {
            Depth::CV_8U | Depth::CV_8S | Depth::CV_16U | Depth::CV_16S => {
                let il = l.saturate_cast::<i32>();
                let iu = u.saturate_cast::<i32>();
                let (minval, maxval) = depth_range(depth);
                if il > iu || il > maxval || iu < minval {
                    ((minval + 1) as f64, minval as f64)
                } else {
                    (il as f64, iu as f64)
                }
            }
            Depth::CV_32S => (
                l.saturate_cast::<i32>() as f64,
                u.saturate_cast::<i32>() as f64,
            ),
            Depth::CV_32F => ((l as f32) as f64, (u as f32) as f64),
            Depth::CV_64F => (l, u),
            Depth::CV_16F => unreachable!("CV_16F is not supported"),
        };
        lo[k] = l;
        hi[k] = u;
    }
    (lo, hi)
}

/// The inclusive representable range `[min, max]` of an integer depth.
fn depth_range(depth: Depth) -> (i32, i32) {
    match depth {
        Depth::CV_8U => (0, 255),
        Depth::CV_8S => (-128, 127),
        Depth::CV_16U => (0, 65535),
        Depth::CV_16S => (-32768, 32767),
        _ => unreachable!("depth_range is only called for sub-CV_32S depths"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat1x3<T: Copy + 'static>(vals: [T; 3]) -> Mat {
        let (depth, cn) = match std::mem::size_of::<T>() {
            1 => (Depth::CV_8U, 1),
            2 => (Depth::CV_16U, 1),
            4 => (Depth::CV_32S, 1),
            _ => panic!("unsupported test type"),
        };
        let mut m = Mat::zeros(1, 3, MatType::new(depth, cn));
        for (i, v) in vals.iter().enumerate() {
            *m.at_mut::<T>(0, i as i32) = *v;
        }
        m
    }

    fn mat_f32(vals: [f32; 3]) -> Mat {
        let mut m = Mat::zeros(1, 3, MatType::CV_32FC1);
        for (i, v) in vals.iter().enumerate() {
            *m.at_mut::<f32>(0, i as i32) = *v;
        }
        m
    }

    #[test]
    fn add_saturates() {
        let a = mat1x3([200u8, 255, 10]);
        let b = mat1x3([100u8, 1, 20]);
        let out = add(&a, &b).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 255); // 200 + 100 saturates
        assert_eq!(out.at::<u8>(0, 1), 255); // 255 + 1 saturates
        assert_eq!(out.at::<u8>(0, 2), 30);
    }

    #[test]
    fn subtract_saturates_at_zero() {
        let a = mat1x3([5u8, 0, 100]);
        let b = mat1x3([10u8, 1, 1]);
        let out = subtract(&a, &b).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 0); // 5 - 10 saturates at 0
        assert_eq!(out.at::<u8>(0, 1), 0); // 0 - 1 saturates at 0
        assert_eq!(out.at::<u8>(0, 2), 99);
    }

    #[test]
    fn absdiff_unsigned() {
        let a = mat1x3([3u8, 10, 0]);
        let b = mat1x3([10u8, 3, 0]);
        let out = absdiff(&a, &b).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 7);
        assert_eq!(out.at::<u8>(0, 1), 7);
        assert_eq!(out.at::<u8>(0, 2), 0);
    }

    #[test]
    fn multiply_with_scale() {
        let a = mat1x3([10u8, 20, 3]);
        let b = mat1x3([10u8, 10, 10]);
        let out = multiply(&a, &b, 1.0).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 100);
        assert_eq!(out.at::<u8>(0, 1), 200);
        assert_eq!(out.at::<u8>(0, 2), 30);

        // scale = 0.5 -> 10 * 10 * 0.5 = 50
        let half = multiply(&a, &b, 0.5).unwrap();
        assert_eq!(half.at::<u8>(0, 0), 50);
    }

    #[test]
    fn add_weighted_blend() {
        let a = mat1x3([100u8, 100, 100]);
        let b = mat1x3([0u8, 0, 0]);
        // 0.5*100 + 0.5*0 + 0 = 50
        let out = add_weighted(&a, 0.5, &b, 0.5, 0.0).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 50);
        assert_eq!(out.at::<u8>(0, 2), 50);
    }

    #[test]
    fn divide_rounds() {
        let a = mat1x3([10u8, 100, 5]);
        let b = mat1x3([3u8, 3, 2]);
        let out = divide(&a, &b, 1.0).unwrap();
        // 10/3 -> 3.33 -> 3; 100/3 -> 33.33 -> 33; 5/2 -> 2.5 -> 3 (round half away)
        assert_eq!(out.at::<u8>(0, 0), 3);
        assert_eq!(out.at::<u8>(0, 1), 33);
        assert_eq!(out.at::<u8>(0, 2), 3);
    }

    #[test]
    fn compare_masks() {
        let a = mat1x3([1u8, 5, 5]);
        let b = mat1x3([2u8, 5, 0]);
        let eq = compare(&a, &b, CmpOp::CmpEQ).unwrap();
        assert_eq!(eq.at::<u8>(0, 0), 0);
        assert_eq!(eq.at::<u8>(0, 1), 255);
        assert_eq!(eq.at::<u8>(0, 2), 0);

        let gt = compare(&a, &b, CmpOp::CmpGT).unwrap();
        assert_eq!(gt.at::<u8>(0, 2), 255);
    }

    #[test]
    fn bitwise_ops() {
        let a = mat1x3([0b1100u8, 0b1010, 0b1111]);
        let b = mat1x3([0b1010u8, 0b1100, 0b0000]);
        let and = bitwise_and(&a, &b).unwrap();
        assert_eq!(and.at::<u8>(0, 0), 0b1000);
        let or = bitwise_or(&a, &b).unwrap();
        assert_eq!(or.at::<u8>(0, 0), 0b1110);
        let xor = bitwise_xor(&a, &b).unwrap();
        assert_eq!(xor.at::<u8>(0, 0), 0b0110);
        let not = bitwise_not(&a).unwrap();
        assert_eq!(not.at::<u8>(0, 0), 0b1111_0011);
    }

    #[test]
    fn float_add_no_saturation() {
        let a = mat_f32([1.5, -2.0, 100.0]);
        let b = mat_f32([2.5, 3.0, 50.0]);
        let out = add(&a, &b).unwrap();
        assert_eq!(out.at::<f32>(0, 0), 4.0);
        assert_eq!(out.at::<f32>(0, 1), 1.0);
        assert_eq!(out.at::<f32>(0, 2), 150.0);
    }

    #[test]
    fn multi_channel_add() {
        let mut a = Mat::zeros(1, 2, MatType::CV_8UC3);
        *a.at2_mut::<u8>(0, 0, 0) = 10;
        *a.at2_mut::<u8>(0, 0, 1) = 20;
        *a.at2_mut::<u8>(0, 0, 2) = 30;
        let mut b = Mat::zeros(1, 2, MatType::CV_8UC3);
        *b.at2_mut::<u8>(0, 0, 0) = 5;
        *b.at2_mut::<u8>(0, 0, 1) = 6;
        *b.at2_mut::<u8>(0, 0, 2) = 7;
        let out = add(&a, &b).unwrap();
        assert_eq!(out.at2::<u8>(0, 0, 0), 15);
        assert_eq!(out.at2::<u8>(0, 0, 1), 26);
        assert_eq!(out.at2::<u8>(0, 0, 2), 37);
    }

    #[test]
    fn min_max_elementwise() {
        let a = mat1x3([10u8, 5, 100]);
        let b = mat1x3([5u8, 10, 200]);
        let mn = min(&a, &b).unwrap();
        assert_eq!(mn.at::<u8>(0, 0), 5);
        assert_eq!(mn.at::<u8>(0, 1), 5);
        assert_eq!(mn.at::<u8>(0, 2), 100);
        let mx = max(&a, &b).unwrap();
        assert_eq!(mx.at::<u8>(0, 0), 10);
        assert_eq!(mx.at::<u8>(0, 1), 10);
        assert_eq!(mx.at::<u8>(0, 2), 200);
    }

    #[test]
    fn mismatched_size_is_error() {
        let a = Mat::zeros(2, 2, MatType::CV_8UC1);
        let b = Mat::zeros(3, 3, MatType::CV_8UC1);
        assert!(add(&a, &b).is_err());
    }

    #[test]
    fn in_range_scalar_u8() {
        let mut m = Mat::zeros(1, 4, MatType::CV_8UC1);
        for (i, v) in [10u8, 50, 100, 200].iter().enumerate() {
            *m.at_mut::<u8>(0, i as i32) = *v;
        }
        let out = in_range(
            &m,
            &RangeBound::Scalar(Scalar::all(50.0)),
            &RangeBound::Scalar(Scalar::all(150.0)),
        )
        .unwrap();
        assert_eq!(out.mat_type(), MatType::CV_8UC1);
        assert_eq!(out.at::<u8>(0, 0), 0);
        assert_eq!(out.at::<u8>(0, 1), 255);
        assert_eq!(out.at::<u8>(0, 2), 255);
        assert_eq!(out.at::<u8>(0, 3), 0);
    }

    #[test]
    fn in_range_inclusive_bounds() {
        let mut m = Mat::zeros(1, 3, MatType::CV_8UC1);
        for (i, v) in [0u8, 128, 255].iter().enumerate() {
            *m.at_mut::<u8>(0, i as i32) = *v;
        }
        let out = in_range(
            &m,
            &RangeBound::Scalar(Scalar::all(0.0)),
            &RangeBound::Scalar(Scalar::all(255.0)),
        )
        .unwrap();
        assert_eq!(out.at::<u8>(0, 0), 255);
        assert_eq!(out.at::<u8>(0, 1), 255);
        assert_eq!(out.at::<u8>(0, 2), 255);
    }

    #[test]
    fn in_range_scalar_out_of_range_is_empty() {
        // lowerb 300 saturates to i32 300 > 255 → empty range.
        let mut m = Mat::zeros(1, 3, MatType::CV_8UC1);
        for (i, v) in [0u8, 128, 255].iter().enumerate() {
            *m.at_mut::<u8>(0, i as i32) = *v;
        }
        let out = in_range(
            &m,
            &RangeBound::Scalar(Scalar::all(300.0)),
            &RangeBound::Scalar(Scalar::all(400.0)),
        )
        .unwrap();
        for i in 0..3 {
            assert_eq!(out.at::<u8>(0, i), 0);
        }
    }

    #[test]
    fn in_range_array_bounds() {
        let mut m = Mat::zeros(1, 3, MatType::CV_8UC1);
        let mut lo = Mat::zeros(1, 3, MatType::CV_8UC1);
        let mut hi = Mat::zeros(1, 3, MatType::CV_8UC1);
        for (i, v) in [5u8, 10, 35].iter().enumerate() {
            *m.at_mut::<u8>(0, i as i32) = *v;
        }
        for (i, v) in [0u8, 10, 10].iter().enumerate() {
            *lo.at_mut::<u8>(0, i as i32) = *v;
        }
        for (i, v) in [10u8, 10, 15].iter().enumerate() {
            *hi.at_mut::<u8>(0, i as i32) = *v;
        }
        let out = in_range(&m, &RangeBound::Array(&lo), &RangeBound::Array(&hi)).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 255); // 0 <= 5 <= 10
        assert_eq!(out.at::<u8>(0, 1), 255); // 10 <= 10 <= 10
        assert_eq!(out.at::<u8>(0, 2), 0); // 10 <= 35 <= 15 false
    }

    #[test]
    fn in_range_multi_channel_requires_all() {
        let mut m = Mat::zeros(1, 2, MatType::CV_8UC3);
        // pixel 0: (10, 20, 30) all in [0, 100]; pixel 1: (10, 200, 30) channel 1 out.
        for (i, v) in [10u8, 20, 30, 10, 200, 30].iter().enumerate() {
            *m.at2_mut::<u8>(0, (i / 3) as i32, (i % 3) as i32) = *v;
        }
        let out = in_range(
            &m,
            &RangeBound::Scalar(Scalar::all(0.0)),
            &RangeBound::Scalar(Scalar::all(100.0)),
        )
        .unwrap();
        assert_eq!(out.mat_type(), MatType::CV_8UC1);
        assert_eq!(out.at::<u8>(0, 0), 255);
        assert_eq!(out.at::<u8>(0, 1), 0);
    }
}
