//! SIMD abstraction layer, corresponding to OpenCV `universal intrinsics`
//! (`core/hal/intrin.hpp`).
//!
//! Constraint (see P3 §7): the algorithm layer may only use this module's vector types and
//! operations and must not write `#[cfg(target_feature)]` inline code; the low-level backend
//! is `portable_simd` (`std::simd`), portable across platforms.

use std::simd::*;

// —— 128-bit vector types (aligned to the SSE / NEON 128-bit registers, OpenCV `v_*` naming) ——

/// 16×u8 vector, corresponding to OpenCV `v_uint8x16`.
pub type VU8x16 = Simd<u8, 16>;
/// 16×i8 vector, corresponding to OpenCV `v_int8x16`.
pub type VI8x16 = Simd<i8, 16>;
/// 8×u16 vector, corresponding to OpenCV `v_uint16x8`.
pub type VU16x8 = Simd<u16, 8>;
/// 8×i16 vector, corresponding to OpenCV `v_int16x8`.
pub type VI16x8 = Simd<i16, 8>;
/// 4×u32 vector, corresponding to OpenCV `v_uint32x4`.
pub type VU32x4 = Simd<u32, 4>;
/// 4×i32 vector, corresponding to OpenCV `v_int32x4`.
pub type VI32x4 = Simd<i32, 4>;
/// 2×u64 vector, corresponding to OpenCV `v_uint64x2`.
pub type VU64x2 = Simd<u64, 2>;
/// 2×i64 vector, corresponding to OpenCV `v_int64x2`.
pub type VI64x2 = Simd<i64, 2>;
/// 4×f32 vector, corresponding to OpenCV `v_float32x4`.
pub type VF32x4 = Simd<f32, 4>;
/// 2×f64 vector, corresponding to OpenCV `v_float64x2`.
pub type VF64x2 = Simd<f64, 2>;

// —— Broadcast (splat), corresponding to OpenCV `v_setall_*` ——

/// Broadcast u8, corresponding to OpenCV `v_setall_u8`.
#[inline]
pub fn v_setall_u8(v: u8) -> VU8x16 {
    VU8x16::splat(v)
}

/// Broadcast i32, corresponding to OpenCV `v_setall_s32`.
#[inline]
pub fn v_setall_i32(v: i32) -> VI32x4 {
    VI32x4::splat(v)
}

/// Broadcast f32, corresponding to OpenCV `v_setall_f32`.
#[inline]
pub fn v_setall_f32(v: f32) -> VF32x4 {
    VF32x4::splat(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_add_u8() {
        let a = v_setall_u8(1);
        let b = v_setall_u8(2);
        let c = a + b;
        assert_eq!(c.to_array(), [3u8; 16]);
    }

    #[test]
    fn simd_mul_i32() {
        let a = VI32x4::from_array([1, 2, 3, 4]);
        let b = VI32x4::splat(10);
        let c = a * b;
        assert_eq!(c.to_array(), [10, 20, 30, 40]);
    }

    #[test]
    fn simd_float_add() {
        let a = VF32x4::from_array([1.0, 2.0, 3.0, 4.0]);
        let b = VF32x4::splat(0.5);
        let c = a + b;
        assert_eq!(c.to_array(), [1.5, 2.5, 3.5, 4.5]);
    }
}
