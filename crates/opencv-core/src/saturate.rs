//! `saturate_cast`, corresponding to OpenCV `cv::saturate_cast<T>`.
//!
//! Mirrors `core/include/opencv2/core/saturate.hpp`.

/// Round-half-away-from-zero in `f64` precision, corresponding to OpenCV `cvRound(double)`.
///
/// OpenCV scalar path: `(int)(value + (value >= 0 ? 0.5 : -0.5))`, with the addition done
/// in `double`.
#[inline]
pub fn cv_round(value: f64) -> i32 {
    (value + if value >= 0.0 { 0.5 } else { -0.5 }) as i32
}

/// Round-half-away-from-zero in `f32` precision, corresponding to OpenCV `cvRound(float)`.
///
/// OpenCV has two overloads: `cvRound(float)` adds `0.5f` in single precision, while
/// `cvRound(double)` adds `0.5` in double precision. `saturate_cast<integer>(float)` uses the
/// single-precision path, so a `float` source must round in `f32` to be bit-exact (a `f32`
/// value promoted to `f64` then rounded in `f64` can differ by one ulp at the half boundary).
#[inline]
pub fn cv_round_f32(value: f32) -> i32 {
    (value + if value >= 0.0 { 0.5 } else { -0.5 }) as i32
}

/// Generic saturated-cast entry point: `src.saturate_cast::<Dst>()` saturating-casts `src`
/// to `Dst`.
///
/// A blanket impl gives every type this method; the actual logic is implemented per
/// (source, target) pair by [`CastInto`]. Unsupported (source, target) pairs fail at
/// compile time.
pub trait SaturateCast {
    fn saturate_cast<Dst>(self) -> Dst
    where
        Self: Sized + CastInto<Dst>,
    {
        self.cast_into()
    }
}

impl<T> SaturateCast for T {}

/// Concrete conversion logic, implemented per (source, target) type pair.
///
/// - Integer targets: floating sources round first (away from zero) then clamp to
///   `[Dst::MIN, Dst::MAX]`; integer sources clamp directly;
/// - Floating targets: plain `as` conversion.
pub trait CastInto<Dst> {
    fn cast_into(self) -> Dst;
}

// Float source → integer target: round (in the source's own precision, matching OpenCV's
// `cvRound(float)` / `cvRound(double)` overloads) then clamp, mirroring
// `saturate_cast<dst>(float) == saturate_cast<dst>(cvRound(v))`.
macro_rules! impl_f32_to_int {
    ($dst:ty) => {
        impl CastInto<$dst> for f32 {
            #[inline]
            fn cast_into(self) -> $dst {
                let iv = cv_round_f32(self);
                (iv as i128).clamp(<$dst>::MIN as i128, <$dst>::MAX as i128) as $dst
            }
        }
    };
}

macro_rules! impl_f64_to_int {
    ($dst:ty) => {
        impl CastInto<$dst> for f64 {
            #[inline]
            fn cast_into(self) -> $dst {
                let iv = cv_round(self);
                (iv as i128).clamp(<$dst>::MIN as i128, <$dst>::MAX as i128) as $dst
            }
        }
    };
}

// Integer source → integer target: clamp (via i128 to avoid unsigned→signed wrap-around)
macro_rules! impl_int_to_int {
    ($src:ty, $dst:ty) => {
        impl CastInto<$dst> for $src {
            #[inline]
            fn cast_into(self) -> $dst {
                (self as i128).clamp(<$dst>::MIN as i128, <$dst>::MAX as i128) as $dst
            }
        }
    };
}

// Any source → floating target: plain conversion
macro_rules! impl_to_float {
    ($src:ty, $dst:ty) => {
        impl CastInto<$dst> for $src {
            #[inline]
            fn cast_into(self) -> $dst {
                self as $dst
            }
        }
    };
}

// Expand over each integer target
macro_rules! apply_int_targets {
    ($macro:ident, $src:ty) => {
        $macro!($src, u8);
        $macro!($src, i8);
        $macro!($src, u16);
        $macro!($src, i16);
        $macro!($src, i32);
        $macro!($src, u32);
    };
}

// Same targets, for single-argument impl macros (the source type is fixed).
macro_rules! apply_int_targets1 {
    ($macro:ident) => {
        $macro!(u8);
        $macro!(i8);
        $macro!(u16);
        $macro!(i16);
        $macro!(i32);
        $macro!(u32);
    };
}

// Expand over each floating target
macro_rules! apply_float_targets {
    ($macro:ident, $src:ty) => {
        $macro!($src, f32);
        $macro!($src, f64);
    };
}

// —— Float sources ——
apply_int_targets1!(impl_f32_to_int);
apply_int_targets1!(impl_f64_to_int);
apply_float_targets!(impl_to_float, f32);
apply_float_targets!(impl_to_float, f64);

// —— Integer sources ——
apply_int_targets!(impl_int_to_int, u8);
apply_int_targets!(impl_int_to_int, i8);
apply_int_targets!(impl_int_to_int, u16);
apply_int_targets!(impl_int_to_int, i16);
apply_int_targets!(impl_int_to_int, i32);
apply_int_targets!(impl_int_to_int, u32);
apply_int_targets!(impl_int_to_int, i64);
apply_int_targets!(impl_int_to_int, u64);
apply_float_targets!(impl_to_float, u8);
apply_float_targets!(impl_to_float, i8);
apply_float_targets!(impl_to_float, u16);
apply_float_targets!(impl_to_float, i16);
apply_float_targets!(impl_to_float, i32);
apply_float_targets!(impl_to_float, u32);
apply_float_targets!(impl_to_float, i64);
apply_float_targets!(impl_to_float, u64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u8_clamp_from_float() {
        assert_eq!(300.0f64.saturate_cast::<u8>(), 255);
        assert_eq!((-5.0f64).saturate_cast::<u8>(), 0);
        assert_eq!(254.6f64.saturate_cast::<u8>(), 255);
        assert_eq!(254.4f64.saturate_cast::<u8>(), 254);
        assert_eq!(255.5f32.saturate_cast::<u8>(), 255);
    }

    #[test]
    fn rounding_half_away_from_zero() {
        assert_eq!(2.5f64.saturate_cast::<i32>(), 3);
        assert_eq!((-2.5f64).saturate_cast::<i32>(), -3);
        assert_eq!(2.4f64.saturate_cast::<i32>(), 2);
        assert_eq!((-2.4f64).saturate_cast::<i32>(), -2);
        assert_eq!(0.5f64.saturate_cast::<i32>(), 1);
    }

    #[test]
    fn int_to_int_clamp() {
        assert_eq!(300i32.saturate_cast::<u8>(), 255);
        assert_eq!((-1i32).saturate_cast::<u8>(), 0);
        assert_eq!(300i32.saturate_cast::<i8>(), 127);
        assert_eq!(100000i64.saturate_cast::<i16>(), 32767);
        assert_eq!(u64::MAX.saturate_cast::<i32>(), i32::MAX);
        assert_eq!((-5i64).saturate_cast::<u16>(), 0);
    }

    #[test]
    fn to_float_plain_cast() {
        assert_eq!(5i32.saturate_cast::<f32>(), 5.0f32);
        assert_eq!(2.5f32.saturate_cast::<f64>(), 2.5f64);
        assert_eq!(255u8.saturate_cast::<f32>(), 255.0f32);
    }

    #[test]
    fn cv_round_basic() {
        assert_eq!(cv_round(2.5), 3);
        assert_eq!(cv_round(-2.5), -3);
        assert_eq!(cv_round(2.4), 2);
        assert_eq!(cv_round(-2.4), -2);
    }
}
