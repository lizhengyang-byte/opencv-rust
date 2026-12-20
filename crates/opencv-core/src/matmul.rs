//! Matrix multiplication, corresponding to OpenCV `core/matmul.dispatch.cpp`
//! (`cv::gemm`, `cv::mulTransposed`).
//!
//! Only the real (`CV_32FC1` / `CV_64FC1`) paths are implemented; the complex
//! `CV_32FC2` / `CV_64FC2` variants return `StsNotImplemented`. The arithmetic reproduces
//! OpenCV's baseline kernels bit-for-bit for the non-blocked sizes used by the golden tests:
//! `gemm` follows `gemmImpl`'s small-matrix closed forms and `GEMMSingleMul` (work type
//! `float` for 32F, `double` for 64F), and `mulTransposed` follows `MulTransposedR` /
//! `MulTransposedL`, which accumulate in `double` and fill only the upper triangle before
//! `completeSymm`.

use crate::cv_assert;
use crate::error::{CvError, CvResult};
use crate::mat::{Depth, Mat, MatType};

/// Transpose `src1` (A) in `gemm`, corresponding to OpenCV `GEMM_1_T`.
pub const GEMM_1_T: i32 = 1;
/// Transpose `src2` (B) in `gemm`, corresponding to OpenCV `GEMM_2_T`.
pub const GEMM_2_T: i32 = 2;
/// Transpose `src3` (C) in `gemm`, corresponding to OpenCV `GEMM_3_T`.
pub const GEMM_3_T: i32 = 4;

/// Real work type for the GEMM kernels (`float` for 32F, `double` for 64F).
trait GemmType: Copy {
    fn zero() -> Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn mul(self, o: Self) -> Self;
    fn add(self, o: Self) -> Self;
}

impl GemmType for f32 {
    fn zero() -> Self {
        0.0
    }
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn mul(self, o: Self) -> Self {
        self * o
    }
    fn add(self, o: Self) -> Self {
        self + o
    }
}

impl GemmType for f64 {
    fn zero() -> Self {
        0.0
    }
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn mul(self, o: Self) -> Self {
        self * o
    }
    fn add(self, o: Self) -> Self {
        self + o
    }
}

/// Generalized matrix multiplication, corresponding to `cv::gemm`:
/// `dst = alpha * op(A) * op(B) + beta * op(C)`.
///
/// `src3` (`C`) is ignored when `beta == 0.0` (mirroring OpenCV, which treats `C` as empty in
/// that case). Only `CV_32FC1` and `CV_64FC1` are supported.
pub fn gemm(
    a: &Mat,
    b: &Mat,
    alpha: f64,
    src3: Option<&Mat>,
    beta: f64,
    flags: i32,
) -> CvResult<Mat> {
    let ty = a.mat_type();
    cv_assert!(ty == b.mat_type());
    cv_assert!(ty == MatType::CV_32FC1 || ty == MatType::CV_64FC1);

    // Output geometry and inner dimension `len` (the contraction length).
    let (d_w, d_h, len) = match flags & (GEMM_1_T | GEMM_2_T) {
        0 => {
            cv_assert!(a.cols() == b.rows());
            (b.cols(), a.rows(), b.rows())
        }
        GEMM_1_T => {
            cv_assert!(a.rows() == b.rows());
            (b.cols(), a.cols(), b.rows())
        }
        GEMM_2_T => {
            cv_assert!(a.cols() == b.cols());
            (b.rows(), a.rows(), b.cols())
        }
        _ => {
            cv_assert!(a.rows() == b.cols());
            (b.rows(), a.cols(), b.cols())
        }
    };

    let c = if beta != 0.0 { src3 } else { None };
    if let Some(c) = c {
        cv_assert!(c.mat_type() == ty);
        if flags & GEMM_3_T == 0 {
            cv_assert!(c.rows() == d_h && c.cols() == d_w);
        } else {
            cv_assert!(c.rows() == d_w && c.cols() == d_h);
        }
    }

    let mut dst = Mat::zeros(d_h, d_w, ty);
    if ty == MatType::CV_32FC1 {
        gemm_impl::<f32>(a, b, c, alpha, beta, flags, len, d_w, d_h, &mut dst);
    } else {
        gemm_impl::<f64>(a, b, c, alpha, beta, flags, len, d_w, d_h, &mut dst);
    }
    Ok(dst)
}

// Mirrors the C++ `gemmImpl` signature; the many scalar parameters are kept flat to stay
// close to the reference implementation.
#[allow(clippy::too_many_arguments)]
fn gemm_impl<T: GemmType>(
    a: &Mat,
    b: &Mat,
    c: Option<&Mat>,
    alpha: f64,
    beta: f64,
    flags: i32,
    len: i32,
    d_w: i32,
    d_h: i32,
    dst: &mut Mat,
) {
    // Fast closed forms: flags == 0 with a small square-ish contraction dimension.
    // `t = sum_k A[i][k]*B[k][j]` in the work type, then a single `(double)` scale+shift.
    let fast = flags == 0 && (2..=4).contains(&len) && (len == d_w || len == d_h);

    for i in 0..d_h {
        for j in 0..d_w {
            let av = |k: i32| {
                let v = if flags & GEMM_1_T != 0 {
                    a.read_f64(k, i, 0)
                } else {
                    a.read_f64(i, k, 0)
                };
                T::from_f64(v)
            };
            let bv = |k: i32| {
                let v = if flags & GEMM_2_T != 0 {
                    b.read_f64(j, k, 0)
                } else {
                    b.read_f64(k, j, 0)
                };
                T::from_f64(v)
            };
            let cv = || match c {
                Some(c) => {
                    let v = if flags & GEMM_3_T != 0 {
                        c.read_f64(j, i, 0)
                    } else {
                        c.read_f64(i, j, 0)
                    };
                    T::from_f64(v)
                }
                None => T::zero(),
            };

            if fast {
                let mut t = T::zero();
                for k in 0..len {
                    t = T::add(t, T::mul(av(k), bv(k)));
                }
                let out = T::from_f64(T::to_f64(t) * alpha + T::to_f64(cv()) * beta);
                dst.write_from_f64(i, j, 0, T::to_f64(out));
            } else if len == 1 {
                // External product: `al = (T)(A*alpha)`, then `al * B`.
                let al = T::from_f64(T::to_f64(av(0)) * alpha);
                let out = if c.is_some() {
                    T::from_f64(T::to_f64(T::mul(al, bv(0))) + T::to_f64(cv()) * beta)
                } else {
                    T::mul(al, bv(0))
                };
                dst.write_from_f64(i, j, 0, T::to_f64(out));
            } else if flags & GEMM_2_T != 0 {
                // `A * B^T`: four interleaved partial sums (`CV_ENABLE_UNROLLED`), summed as
                // `((s0+s1)+s2)+s3`, then scaled in `double`.
                let (mut s0, mut s1, mut s2, mut s3) = (T::zero(), T::zero(), T::zero(), T::zero());
                let mut k = 0;
                while k <= len - 4 {
                    s0 = T::add(s0, T::mul(av(k), bv(k)));
                    s1 = T::add(s1, T::mul(av(k + 1), bv(k + 1)));
                    s2 = T::add(s2, T::mul(av(k + 2), bv(k + 2)));
                    s3 = T::add(s3, T::mul(av(k + 3), bv(k + 3)));
                    k += 4;
                }
                for kk in k..len {
                    s0 = T::add(s0, T::mul(av(kk), bv(kk)));
                }
                let sum = T::add(T::add(T::add(s0, s1), s2), s3);
                let scaled = T::from_f64(T::to_f64(sum) * alpha);
                let out = if c.is_some() {
                    T::from_f64(T::to_f64(scaled) + T::to_f64(cv()) * beta)
                } else {
                    scaled
                };
                dst.write_from_f64(i, j, 0, T::to_f64(out));
            } else {
                // Plain `A * B`: sequential contraction in the work type, then scale in
                // `double`, then add `C*beta` in `double`.
                let mut s = T::zero();
                for k in 0..len {
                    s = T::add(s, T::mul(av(k), bv(k)));
                }
                let s = T::from_f64(T::to_f64(s) * alpha);
                let out = if c.is_some() {
                    T::from_f64(T::to_f64(s) + T::to_f64(cv()) * beta)
                } else {
                    s
                };
                dst.write_from_f64(i, j, 0, T::to_f64(out));
            }
        }
    }
}

/// `dst = scale * src^T * src` (`ata`) or `dst = scale * src * src^T` (`!ata`), corresponding
/// to `cv::mulTransposed`. An optional `delta` is subtracted from `src` first.
///
/// `dtype < 0` keeps the source depth; the effective output depth is clamped to at least
/// `CV_32F` and at least `delta`'s depth (mirroring OpenCV). Accumulation follows the
/// `MulTransposedR` / `MulTransposedL` scalar kernels: in `double`, over the upper triangle,
/// then `completeSymm`.
pub fn mul_transposed(
    src: &Mat,
    ata: bool,
    delta: Option<&Mat>,
    scale: f64,
    dtype: i32,
) -> CvResult<Mat> {
    cv_assert!(src.channels() == 1);
    cv_assert!(src.depth() != Depth::CV_16F);
    let sdepth = src.depth();

    let mut ddepth = if dtype < 0 {
        sdepth
    } else {
        Depth::from_i32(dtype & 7)
            .ok_or_else(|| CvError::bad_arg(format!("invalid dtype {dtype}")))?
    };
    if let Some(d) = delta {
        cv_assert!(d.channels() == 1);
        cv_assert!(d.rows() == src.rows() || d.rows() == 1);
        cv_assert!(d.cols() == src.cols() || d.cols() == 1);
        if (d.depth() as i32) > (ddepth as i32) {
            ddepth = d.depth();
        }
    }
    if (ddepth as i32) < (Depth::CV_32F as i32) {
        ddepth = Depth::CV_32F;
    }

    let dsize = if ata { src.cols() } else { src.rows() };
    let mut dst = Mat::zeros(dsize, dsize, MatType::new(ddepth, 1));

    // `delta` value at (r, c): a scalar delta is broadcast; an exact-size delta is converted
    // to the destination depth (mirrors `delta.convertTo(delta, dtype)`).
    let delta_at = |r: i32, c: i32| -> f64 {
        match delta {
            None => 0.0,
            Some(d) => {
                let (dr, dc) = (
                    if d.rows() == 1 { 0 } else { r },
                    if d.cols() == 1 { 0 } else { c },
                );
                d.read_f64(dr, dc, 0)
            }
        }
    };

    if ata {
        // `dst = src^T * src` (MulTransposedR): contract over rows.
        let height = src.rows();
        for i in 0..dsize {
            for j in i..dsize {
                let mut s = 0.0f64;
                for k in 0..height {
                    let a = src.read_f64(k, i, 0) - delta_at(k, i);
                    let b = src.read_f64(k, j, 0) - delta_at(k, j);
                    s += a * b;
                }
                dst.write_from_f64(i, j, 0, s * scale);
            }
        }
    } else {
        // `dst = src * src^T` (MulTransposedL): contract over cols, 4-way unrolled.
        let width = src.cols();
        for i in 0..dsize {
            for j in i..dsize {
                let mut s = 0.0f64;
                let mut k = 0;
                while k <= width - 4 {
                    let a0 = src.read_f64(i, k, 0) - delta_at(i, k);
                    let b0 = src.read_f64(j, k, 0) - delta_at(j, k);
                    let a1 = src.read_f64(i, k + 1, 0) - delta_at(i, k + 1);
                    let b1 = src.read_f64(j, k + 1, 0) - delta_at(j, k + 1);
                    let a2 = src.read_f64(i, k + 2, 0) - delta_at(i, k + 2);
                    let b2 = src.read_f64(j, k + 2, 0) - delta_at(j, k + 2);
                    let a3 = src.read_f64(i, k + 3, 0) - delta_at(i, k + 3);
                    let b3 = src.read_f64(j, k + 3, 0) - delta_at(j, k + 3);
                    s += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
                    k += 4;
                }
                for kk in k..width {
                    let a = src.read_f64(i, kk, 0) - delta_at(i, kk);
                    let b = src.read_f64(j, kk, 0) - delta_at(j, kk);
                    s += a * b;
                }
                dst.write_from_f64(i, j, 0, s * scale);
            }
        }
    }

    // Fill the lower triangle from the upper one (OpenCV's `completeSymm(dst, false)`).
    crate::matrixops::complete_symm(&mut dst, false)?;
    Ok(dst)
}

/// Dot product of two equally-sized arrays of the same type, corresponding to `cv::Mat::dot`.
///
/// The arrays are flattened into `rows * cols * channels` scalar elements in memory order
/// (matching `Mat::dot`'s `NAryMatIterator` plane iteration). Integer depths accumulate in
/// `i64` (exact, mirroring OpenCV's SIMD widening dot kernels); floating-point depths
/// accumulate in `f64` following the scalar `dotProd_` kernel (4-way unrolled groups summed
/// left-to-right, then the tail).
pub fn dot(a: &Mat, b: &Mat) -> CvResult<f64> {
    cv_assert!(a.mat_type() == b.mat_type());
    cv_assert!(a.rows() == b.rows() && a.cols() == b.cols());
    let (rows, cols, cn) = (a.rows(), a.cols(), a.channels());
    let depth = a.depth();
    let total = rows as usize * cols as usize * cn as usize;

    // Map a flat scalar index (memory order) back to `(row, col, channel)`.
    let read = |idx: usize| -> (f64, f64) {
        let p = idx / cn as usize;
        let ch = (idx % cn as usize) as i32;
        let r = (p / cols as usize) as i32;
        let c = (p % cols as usize) as i32;
        (a.read_f64(r, c, ch), b.read_f64(r, c, ch))
    };

    match depth {
        Depth::CV_32F | Depth::CV_64F => {
            let mut result = 0.0f64;
            let mut i = 0;
            while i + 4 <= total {
                let (a0, b0) = read(i);
                let (a1, b1) = read(i + 1);
                let (a2, b2) = read(i + 2);
                let (a3, b3) = read(i + 3);
                result += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
                i += 4;
            }
            while i < total {
                let (a0, b0) = read(i);
                result += a0 * b0;
                i += 1;
            }
            Ok(result)
        }
        _ => {
            let mut acc: i64 = 0;
            for i in 0..total {
                let (a0, b0) = read(i);
                acc += a0 as i64 * b0 as i64;
            }
            Ok(acc as f64)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat32f(rows: i32, cols: i32, vals: &[f32]) -> Mat {
        let mut m = Mat::zeros(rows, cols, MatType::CV_32FC1);
        for (i, &v) in vals.iter().enumerate() {
            *m.at_mut::<f32>((i as i32) / cols, (i as i32) % cols) = v;
        }
        m
    }

    fn mat64f(rows: i32, cols: i32, vals: &[f64]) -> Mat {
        let mut m = Mat::zeros(rows, cols, MatType::CV_64FC1);
        for (i, &v) in vals.iter().enumerate() {
            *m.at_mut::<f64>((i as i32) / cols, (i as i32) % cols) = v;
        }
        m
    }

    #[test]
    fn gemm_2x2_f32_square() {
        let a = mat32f(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let b = mat32f(2, 2, &[5.0, 6.0, 7.0, 8.0]);
        let d = gemm(&a, &b, 1.0, None, 0.0, 0).unwrap();
        assert_eq!(d.at::<f32>(0, 0), 19.0);
        assert_eq!(d.at::<f32>(0, 1), 22.0);
        assert_eq!(d.at::<f32>(1, 0), 43.0);
        assert_eq!(d.at::<f32>(1, 1), 50.0);
    }

    #[test]
    fn gemm_2x3_times_3x2_f32() {
        let a = mat32f(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = mat32f(3, 2, &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let d = gemm(&a, &b, 1.0, None, 0.0, 0).unwrap();
        assert_eq!((d.rows(), d.cols()), (2, 2));
        assert_eq!(d.at::<f32>(0, 0), 58.0);
        assert_eq!(d.at::<f32>(0, 1), 64.0);
        assert_eq!(d.at::<f32>(1, 0), 139.0);
        assert_eq!(d.at::<f32>(1, 1), 154.0);
    }

    #[test]
    fn gemm_with_c_f32() {
        let a = mat32f(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let b = mat32f(2, 2, &[5.0, 6.0, 7.0, 8.0]);
        let c = mat32f(2, 2, &[1.0, 1.0, 1.0, 1.0]);
        let d = gemm(&a, &b, 1.0, Some(&c), 1.0, 0).unwrap();
        assert_eq!(d.at::<f32>(0, 0), 20.0);
        assert_eq!(d.at::<f32>(1, 1), 51.0);
    }

    #[test]
    fn gemm_64f_square() {
        let a = mat64f(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let b = mat64f(2, 2, &[5.0, 6.0, 7.0, 8.0]);
        let d = gemm(&a, &b, 1.0, None, 0.0, 0).unwrap();
        assert_eq!(d.depth(), Depth::CV_64F);
        assert_eq!(d.at::<f64>(0, 0), 19.0);
        assert_eq!(d.at::<f64>(1, 1), 50.0);
    }

    #[test]
    fn gemm_1_t_f32() {
        // A (3x2) transposed -> A^T (2x3), times B (3x2) -> 2x2.
        let a = mat32f(3, 2, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        let b = mat32f(3, 2, &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let d = gemm(&a, &b, 1.0, None, 0.0, GEMM_1_T).unwrap();
        assert_eq!((d.rows(), d.cols()), (2, 2));
        assert_eq!(d.at::<f32>(0, 0), 58.0);
        assert_eq!(d.at::<f32>(0, 1), 64.0);
        assert_eq!(d.at::<f32>(1, 0), 139.0);
        assert_eq!(d.at::<f32>(1, 1), 154.0);
    }

    #[test]
    fn gemm_2_t_f32() {
        // A (2x3) times B^T where B (2x3) -> B^T (3x2) -> 2x2.
        let a = mat32f(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = mat32f(2, 3, &[7.0, 9.0, 11.0, 8.0, 10.0, 12.0]);
        // B^T = [[7,8],[9,10],[11,12]]
        let d = gemm(&a, &b, 1.0, None, 0.0, GEMM_2_T).unwrap();
        assert_eq!((d.rows(), d.cols()), (2, 2));
        assert_eq!(d.at::<f32>(0, 0), 58.0);
        assert_eq!(d.at::<f32>(0, 1), 64.0);
        assert_eq!(d.at::<f32>(1, 0), 139.0);
        assert_eq!(d.at::<f32>(1, 1), 154.0);
    }

    #[test]
    fn gemm_outer_product_len_1() {
        // A (2x1) * B (1x3) -> 2x3 outer product.
        let a = mat32f(2, 1, &[2.0, 3.0]);
        let b = mat32f(1, 3, &[4.0, 5.0, 6.0]);
        let d = gemm(&a, &b, 1.0, None, 0.0, 0).unwrap();
        assert_eq!((d.rows(), d.cols()), (2, 3));
        assert_eq!(d.at::<f32>(0, 0), 8.0);
        assert_eq!(d.at::<f32>(0, 2), 12.0);
        assert_eq!(d.at::<f32>(1, 0), 12.0);
        assert_eq!(d.at::<f32>(1, 2), 18.0);
    }

    #[test]
    fn mul_transposed_ata_f32() {
        // src 3x2 -> src^T * src (2x2).
        let s = mat32f(3, 2, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        let d = mul_transposed(&s, true, None, 1.0, -1).unwrap();
        assert_eq!((d.rows(), d.cols()), (2, 2));
        assert_eq!(d.at::<f32>(0, 0), 14.0);
        assert_eq!(d.at::<f32>(0, 1), 32.0);
        assert_eq!(d.at::<f32>(1, 0), 32.0);
        assert_eq!(d.at::<f32>(1, 1), 77.0);
    }

    #[test]
    fn mul_transposed_aat_f32() {
        // src 2x3 -> src * src^T (2x2).
        let s = mat32f(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let d = mul_transposed(&s, false, None, 1.0, -1).unwrap();
        assert_eq!((d.rows(), d.cols()), (2, 2));
        assert_eq!(d.at::<f32>(0, 0), 14.0);
        assert_eq!(d.at::<f32>(0, 1), 32.0);
        assert_eq!(d.at::<f32>(1, 0), 32.0);
        assert_eq!(d.at::<f32>(1, 1), 77.0);
    }

    #[test]
    fn mul_transposed_8u_to_32f() {
        // src 2x2 CV_8U [[1,2],[3,4]] -> src^T*src = [[10,14],[14,20]] in CV_32F.
        let mut s = Mat::zeros(2, 2, MatType::CV_8UC1);
        for (i, v) in [1u8, 2, 3, 4].iter().enumerate() {
            *s.at_mut::<u8>((i / 2) as i32, (i % 2) as i32) = *v;
        }
        let d = mul_transposed(&s, true, None, 1.0, -1).unwrap();
        assert_eq!(d.depth(), Depth::CV_32F);
        assert_eq!(d.at::<f32>(0, 0), 10.0); // 1*1 + 3*3
        assert_eq!(d.at::<f32>(0, 1), 14.0); // 1*2 + 3*4
        assert_eq!(d.at::<f32>(1, 1), 20.0); // 2*2 + 4*4
    }

    #[test]
    fn dot_u8_exact() {
        let mut a = Mat::zeros(2, 2, MatType::CV_8UC1);
        let mut b = Mat::zeros(2, 2, MatType::CV_8UC1);
        for (i, v) in [1u8, 2, 3, 4].iter().enumerate() {
            *a.at_mut::<u8>((i / 2) as i32, (i % 2) as i32) = *v;
        }
        for (i, v) in [5u8, 6, 7, 8].iter().enumerate() {
            *b.at_mut::<u8>((i / 2) as i32, (i % 2) as i32) = *v;
        }
        // 1*5 + 2*6 + 3*7 + 4*8 = 70
        assert_eq!(dot(&a, &b).unwrap(), 70.0);
    }

    #[test]
    fn dot_f32_exact() {
        let a = mat32f(1, 3, &[1.5, 2.5, 3.5]);
        let b = mat32f(1, 3, &[2.0, 4.0, 6.0]);
        // 1.5*2 + 2.5*4 + 3.5*6 = 3 + 10 + 21 = 34
        assert_eq!(dot(&a, &b).unwrap(), 34.0);
    }

    #[test]
    fn dot_signed_8s() {
        let mut a = Mat::zeros(1, 4, MatType::CV_8SC1);
        let mut b = Mat::zeros(1, 4, MatType::CV_8SC1);
        for (i, v) in [-2i8, -1, 0, 3].iter().enumerate() {
            *a.at_mut::<i8>(0, i as i32) = *v;
        }
        for (i, v) in [4i8, 5, -6, 1].iter().enumerate() {
            *b.at_mut::<i8>(0, i as i32) = *v;
        }
        // (-2*4) + (-1*5) + (0*-6) + (3*1) = -8 - 5 + 0 + 3 = -10
        assert_eq!(dot(&a, &b).unwrap(), -10.0);
    }

    #[test]
    fn dot_multi_channel() {
        let mut a = Mat::zeros(1, 2, MatType::CV_8UC3);
        let mut b = Mat::zeros(1, 2, MatType::CV_8UC3);
        for (i, v) in [1u8, 2, 3, 4, 5, 6].iter().enumerate() {
            *a.at2_mut::<u8>(0, (i / 3) as i32, (i % 3) as i32) = *v;
        }
        for (i, v) in [7u8, 8, 9, 10, 11, 12].iter().enumerate() {
            *b.at2_mut::<u8>(0, (i / 3) as i32, (i % 3) as i32) = *v;
        }
        // Flattened: 1*7+2*8+3*9+4*10+5*11+6*12 = 7+16+27+40+55+72 = 217
        assert_eq!(dot(&a, &b).unwrap(), 217.0);
    }
}
