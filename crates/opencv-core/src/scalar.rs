//! The [`Scalar`] sealed trait and its implementations for supported pixel types.

use std::fmt::Debug;

/// Sealed marker preventing downstream crates from implementing `Scalar` for
/// unsupported types.
mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for i16 {}
    impl Sealed for i32 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// A numeric type that can be stored as a matrix element.
///
/// Implemented for `u8`, `u16`, `i16`, `i32`, `f32` and `f64`. Integer
/// conversions saturate exactly like OpenCV's `saturate_cast`.
pub trait Scalar:
    sealed::Sealed + Copy + Clone + PartialOrd + PartialEq + Default + Send + Sync + Debug + 'static
{
    /// The additive identity (`0`).
    const ZERO: Self;
    /// The multiplicative identity (`1`).
    const ONE: Self;
    /// The smallest representable value.
    const MIN: Self;
    /// The largest representable value.
    const MAX: Self;

    /// Saturating conversion from `f64` (rounds to nearest, then clamps).
    fn from_f64(v: f64) -> Self;
    /// Lossless-ish widening conversion to `f64`.
    fn to_f64(self) -> f64;
    /// Whether this is an integer type.
    fn is_integer() -> bool;

    /// Saturating addition.
    fn saturating_add(self, rhs: Self) -> Self;
    /// Saturating subtraction.
    fn saturating_sub(self, rhs: Self) -> Self;
    /// Saturating multiplication.
    fn saturating_mul(self, rhs: Self) -> Self;
    /// Division returning zero when the divisor is zero (never panics).
    fn div_safe(self, rhs: Self) -> Self;
    /// Absolute value.
    fn abs(self) -> Self;
    /// Saturating absolute difference (`|self - rhs|`).
    fn abs_diff(self, rhs: Self) -> Self;
    /// Round to the nearest `i32`.
    fn round_i32(self) -> i32;
    /// The maximum of `self` and `rhs`.
    fn max(self, rhs: Self) -> Self;
    /// The minimum of `self` and `rhs`.
    fn min(self, rhs: Self) -> Self;
}

macro_rules! impl_scalar_signed_int {
    ($t:ty) => {
        impl Scalar for $t {
            const ZERO: Self = 0;
            const ONE: Self = 1;
            const MIN: Self = <$t>::MIN;
            const MAX: Self = <$t>::MAX;

            #[inline]
            fn from_f64(v: f64) -> Self {
                let r = v.round();
                let lo = <$t>::MIN as f64;
                let hi = <$t>::MAX as f64;
                if r <= lo {
                    <$t>::MIN
                } else if r >= hi {
                    <$t>::MAX
                } else {
                    r as $t
                }
            }

            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }

            #[inline]
            fn is_integer() -> bool {
                true
            }

            #[inline]
            fn saturating_add(self, rhs: Self) -> Self {
                <$t>::saturating_add(self, rhs)
            }
            #[inline]
            fn saturating_sub(self, rhs: Self) -> Self {
                <$t>::saturating_sub(self, rhs)
            }
            #[inline]
            fn saturating_mul(self, rhs: Self) -> Self {
                <$t>::saturating_mul(self, rhs)
            }
            #[inline]
            fn div_safe(self, rhs: Self) -> Self {
                if rhs == 0 {
                    0
                } else {
                    self / rhs
                }
            }
            #[inline]
            fn abs(self) -> Self {
                <$t>::saturating_abs(self)
            }
            #[inline]
            fn abs_diff(self, rhs: Self) -> Self {
                if self >= rhs {
                    self.saturating_sub(rhs)
                } else {
                    rhs.saturating_sub(self)
                }
            }
            #[inline]
            fn round_i32(self) -> i32 {
                self as i32
            }
            #[inline]
            fn max(self, rhs: Self) -> Self {
                core::cmp::Ord::max(self, rhs)
            }
            #[inline]
            fn min(self, rhs: Self) -> Self {
                core::cmp::Ord::min(self, rhs)
            }
        }
    };
}

macro_rules! impl_scalar_unsigned_int {
    ($t:ty) => {
        impl Scalar for $t {
            const ZERO: Self = 0;
            const ONE: Self = 1;
            const MIN: Self = <$t>::MIN;
            const MAX: Self = <$t>::MAX;

            #[inline]
            fn from_f64(v: f64) -> Self {
                let r = v.round();
                let lo = <$t>::MIN as f64;
                let hi = <$t>::MAX as f64;
                if r <= lo {
                    <$t>::MIN
                } else if r >= hi {
                    <$t>::MAX
                } else {
                    r as $t
                }
            }

            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }

            #[inline]
            fn is_integer() -> bool {
                true
            }

            #[inline]
            fn saturating_add(self, rhs: Self) -> Self {
                <$t>::saturating_add(self, rhs)
            }
            #[inline]
            fn saturating_sub(self, rhs: Self) -> Self {
                <$t>::saturating_sub(self, rhs)
            }
            #[inline]
            fn saturating_mul(self, rhs: Self) -> Self {
                <$t>::saturating_mul(self, rhs)
            }
            #[inline]
            fn div_safe(self, rhs: Self) -> Self {
                if rhs == 0 {
                    0
                } else {
                    self / rhs
                }
            }
            #[inline]
            fn abs(self) -> Self {
                self
            }
            #[inline]
            fn abs_diff(self, rhs: Self) -> Self {
                if self >= rhs {
                    self - rhs
                } else {
                    rhs - self
                }
            }
            #[inline]
            fn round_i32(self) -> i32 {
                self as i32
            }
            #[inline]
            fn max(self, rhs: Self) -> Self {
                core::cmp::Ord::max(self, rhs)
            }
            #[inline]
            fn min(self, rhs: Self) -> Self {
                core::cmp::Ord::min(self, rhs)
            }
        }
    };
}

macro_rules! impl_scalar_float {
    ($t:ty) => {
        impl Scalar for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const MIN: Self = <$t>::NEG_INFINITY;
            const MAX: Self = <$t>::INFINITY;

            #[inline]
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline]
            fn is_integer() -> bool {
                false
            }
            #[inline]
            fn saturating_add(self, rhs: Self) -> Self {
                self + rhs
            }
            #[inline]
            fn saturating_sub(self, rhs: Self) -> Self {
                self - rhs
            }
            #[inline]
            fn saturating_mul(self, rhs: Self) -> Self {
                self * rhs
            }
            #[inline]
            fn div_safe(self, rhs: Self) -> Self {
                if rhs == 0.0 {
                    0.0
                } else {
                    self / rhs
                }
            }
            #[inline]
            fn abs(self) -> Self {
                <$t>::abs(self)
            }
            #[inline]
            fn abs_diff(self, rhs: Self) -> Self {
                (self - rhs).abs()
            }
            #[inline]
            fn round_i32(self) -> i32 {
                self.round() as i32
            }
            #[inline]
            fn max(self, rhs: Self) -> Self {
                if self > rhs {
                    self
                } else {
                    rhs
                }
            }
            #[inline]
            fn min(self, rhs: Self) -> Self {
                if self < rhs {
                    self
                } else {
                    rhs
                }
            }
        }
    };
}

impl_scalar_unsigned_int!(u8);
impl_scalar_unsigned_int!(u16);
impl_scalar_signed_int!(i16);
impl_scalar_signed_int!(i32);
impl_scalar_float!(f32);
impl_scalar_float!(f64);

/// Alias kept for familiarity with OpenCV's `DataType` naming convention.
pub use self::Scalar as ScalarTrait;

/// Saturating cast helper: `saturate_cast::<T>(v)` behaves like OpenCV's
/// `cv::saturate_cast<T>`.
#[inline]
pub fn saturate_cast<T: Scalar>(v: f64) -> T {
    T::from_f64(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturate_cast_u8() {
        assert_eq!(saturate_cast::<u8>(-1.0), 0);
        assert_eq!(saturate_cast::<u8>(300.0), 255);
        assert_eq!(saturate_cast::<u8>(127.4), 127);
        assert_eq!(saturate_cast::<u8>(127.6), 128);
    }

    #[test]
    fn saturate_cast_i16() {
        assert_eq!(saturate_cast::<i16>(-40000.0), i16::MIN);
        assert_eq!(saturate_cast::<i16>(40000.0), i16::MAX);
    }

    #[test]
    fn div_safe_never_panics() {
        assert_eq!(10u8.div_safe(0), 0);
        assert_eq!(1.0f32.div_safe(0.0), 0.0);
        assert_eq!(10i32.div_safe(2), 5);
    }
}
