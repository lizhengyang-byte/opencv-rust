//! Element-wise arithmetic, logical and comparison operations.

use crate::mat::Mat;
use crate::scalar::Scalar;
use crate::{CvError, CvResult, ErrorCode};

fn assert_same_size<T: Scalar, U: Scalar>(a: &Mat<T>, b: &Mat<U>) -> CvResult<()> {
    if a.rows() != b.rows() || a.cols() != b.cols() || a.channels() != b.channels() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            format!(
                "matrix sizes differ: {}x{}x{} vs {}x{}x{}",
                a.rows(),
                a.cols(),
                a.channels(),
                b.rows(),
                b.cols(),
                b.channels()
            ),
        ));
    }
    Ok(())
}

macro_rules! binary_op {
    ($name:ident, $doc:literal, $body:expr) => {
        #[doc = $doc]
        pub fn $name<T: Scalar>(a: &Mat<T>, b: &Mat<T>) -> CvResult<Mat<T>> {
            assert_same_size(a, b)?;
            let mut out = Mat::zeros(a.rows(), a.cols(), a.channels());
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                out.as_slice_mut()[i] = ($body)(*x, *y);
            }
            Ok(out)
        }
    };
}

binary_op!(
    add,
    "Element-wise saturating addition (`dst = a + b`).",
    |x: T, y: T| x.saturating_add(y)
);
binary_op!(
    subtract,
    "Element-wise saturating subtraction (`dst = a - b`).",
    |x: T, y: T| x.saturating_sub(y)
);
binary_op!(
    multiply,
    "Element-wise saturating multiplication (`dst = a * b`).",
    |x: T, y: T| x.saturating_mul(y)
);
binary_op!(
    divide,
    "Element-wise division returning zero when the divisor is zero.",
    |x: T, y: T| x.div_safe(y)
);
binary_op!(
    absdiff,
    "Element-wise absolute difference (`dst = |a - b|`).",
    |x: T, y: T| x.abs_diff(y)
);
binary_op!(max, "Element-wise maximum.", |x: T, y: T| x.max(y));
binary_op!(min, "Element-wise minimum.", |x: T, y: T| x.min(y));

/// Add a scalar to every element with saturation.
pub fn add_scalar<T: Scalar>(a: &Mat<T>, s: T) -> Mat<T> {
    let mut out = a.clone();
    for v in out.as_slice_mut() {
        *v = v.saturating_add(s);
    }
    out
}

/// Subtract a scalar from every element with saturation.
pub fn subtract_scalar<T: Scalar>(a: &Mat<T>, s: T) -> Mat<T> {
    let mut out = a.clone();
    for v in out.as_slice_mut() {
        *v = v.saturating_sub(s);
    }
    out
}

/// Multiply every element by a scalar with saturation.
pub fn multiply_scalar<T: Scalar>(a: &Mat<T>, s: T) -> Mat<T> {
    let mut out = a.clone();
    for v in out.as_slice_mut() {
        *v = v.saturating_mul(s);
    }
    out
}

/// Weighted sum of two matrices: `dst = saturate(alpha * a + beta * b + gamma)`.
pub fn add_weighted<T: Scalar>(
    a: &Mat<T>,
    alpha: f64,
    b: &Mat<T>,
    beta: f64,
    gamma: f64,
) -> CvResult<Mat<T>> {
    assert_same_size(a, b)?;
    let mut out = Mat::zeros(a.rows(), a.cols(), a.channels());
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        out.as_slice_mut()[i] = T::from_f64(alpha * x.to_f64() + beta * y.to_f64() + gamma);
    }
    Ok(out)
}

/// Comparison operators used by [`compare`].
///
/// The discriminants are bit-for-bit identical to OpenCV's `cv::CmpTypes`:
/// `CMP_EQ = 0`, `CMP_GT = 1`, `CMP_GE = 2`, `CMP_LT = 3`, `CMP_LE = 4`, `CMP_NE = 5`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum CmpOp {
    /// `a == b` (`CMP_EQ`).
    Eq = 0,
    /// `a > b` (`CMP_GT`).
    Gt = 1,
    /// `a >= b` (`CMP_GE`).
    Ge = 2,
    /// `a < b` (`CMP_LT`).
    Lt = 3,
    /// `a <= b` (`CMP_LE`).
    Le = 4,
    /// `a != b` (`CMP_NE`).
    Ne = 5,
}

impl CmpOp {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<CmpOp> for i32 {
    #[inline]
    fn from(v: CmpOp) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for CmpOp {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(CmpOp::Eq),
            1 => Ok(CmpOp::Gt),
            2 => Ok(CmpOp::Ge),
            3 => Ok(CmpOp::Lt),
            4 => Ok(CmpOp::Le),
            5 => Ok(CmpOp::Ne),
            other => Err(other),
        }
    }
}

/// Compare two matrices element-wise, producing a `u8` mask with `255` where
/// the condition holds and `0` elsewhere (matching `cv::compare`).
pub fn compare<T: Scalar>(a: &Mat<T>, b: &Mat<T>, op: CmpOp) -> CvResult<Mat<u8>> {
    assert_same_size(a, b)?;
    let mut out = Mat::<u8>::zeros(a.rows(), a.cols(), a.channels());
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let hit = match op {
            CmpOp::Eq => x == y,
            CmpOp::Gt => x > y,
            CmpOp::Ge => x >= y,
            CmpOp::Lt => x < y,
            CmpOp::Le => x <= y,
            CmpOp::Ne => x != y,
        };
        out.as_slice_mut()[i] = if hit { 255 } else { 0 };
    }
    Ok(out)
}

/// `in_range`: produce a mask where `lower <= element <= upper`.
pub fn in_range<T: Scalar>(a: &Mat<T>, lower: T, upper: T) -> Mat<u8> {
    let mut out = Mat::<u8>::zeros(a.rows(), a.cols(), a.channels());
    for (i, x) in a.iter().enumerate() {
        out.as_slice_mut()[i] = if *x >= lower && *x <= upper { 255 } else { 0 };
    }
    out
}

/// Trait bound helper for integer bitwise operations (floats are excluded at
/// compile time because they do not implement the bitwise operators).
fn bitwise_ok<T>() {}

macro_rules! bitwise_op {
    ($name:ident, $doc:literal, $body:expr) => {
        #[doc = $doc]
        pub fn $name<T>(a: &Mat<T>, b: &Mat<T>) -> CvResult<Mat<T>>
        where
            T: Scalar
                + std::ops::BitAnd<Output = T>
                + std::ops::BitOr<Output = T>
                + std::ops::BitXor<Output = T>,
        {
            bitwise_ok::<T>();
            assert_same_size(a, b)?;
            let mut out = Mat::zeros(a.rows(), a.cols(), a.channels());
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                out.as_slice_mut()[i] = ($body)(*x, *y);
            }
            Ok(out)
        }
    };
}

bitwise_op!(bitwise_and, "Element-wise bitwise AND.", |x: T, y: T| x & y);
bitwise_op!(bitwise_or, "Element-wise bitwise OR.", |x: T, y: T| x | y);
bitwise_op!(bitwise_xor, "Element-wise bitwise XOR.", |x: T, y: T| x ^ y);

/// Element-wise bitwise NOT.
pub fn bitwise_not<T>(a: &Mat<T>) -> Mat<T>
where
    T: Scalar + std::ops::Not<Output = T>,
{
    let mut out = a.clone();
    for v in out.as_slice_mut() {
        *v = !*v;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m1() -> Mat<u8> {
        Mat::from_slice(1, 2, 1, vec![10, 200]).unwrap()
    }
    fn m2() -> Mat<u8> {
        Mat::from_slice(1, 2, 1, vec![20, 100]).unwrap()
    }

    #[test]
    fn add_saturates() {
        let r = add(&m1(), &m2()).unwrap();
        assert_eq!(r.as_slice(), &[30, 255]);
    }

    #[test]
    fn subtract_saturates_at_zero() {
        let r = subtract(&m1(), &m2()).unwrap();
        assert_eq!(r.as_slice(), &[0, 100]);
    }

    #[test]
    fn absdiff_is_commutative() {
        let a = absdiff(&m1(), &m2()).unwrap();
        let b = absdiff(&m2(), &m1()).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.as_slice(), &[10, 100]);
    }

    #[test]
    fn add_weighted_scales() {
        let r = add_weighted(&m1(), 0.5, &m2(), 0.5, 0.0).unwrap();
        assert_eq!(r.as_slice(), &[15, 150]);
    }

    #[test]
    fn compare_produces_mask() {
        let r = compare(&m1(), &m2(), CmpOp::Gt).unwrap();
        assert_eq!(r.as_slice(), &[0, 255]);
    }

    #[test]
    fn bitwise_ops() {
        let a = Mat::<u8>::from_slice(1, 2, 1, vec![0b1100, 0b1111]).unwrap();
        let b = Mat::<u8>::from_slice(1, 2, 1, vec![0b1010, 0b0000]).unwrap();
        assert_eq!(bitwise_and(&a, &b).unwrap().as_slice(), &[0b1000, 0]);
        assert_eq!(bitwise_or(&a, &b).unwrap().as_slice(), &[0b1110, 0b1111]);
        assert_eq!(bitwise_not(&a).as_slice(), &[0b11110011, 0b11110000]);
    }
}
