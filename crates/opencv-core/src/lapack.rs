//! Linear algebra on `Mat`, corresponding to OpenCV `core/lapack.cpp` +
//! `core/matrix_decomp.cpp` (`cv::determinant`, `cv::invert`, `cv::solve`).
//!
//! Only the `DECOMP_LU` and `DECOMP_CHOLESKY` paths are implemented (the SVD/EIG/QR paths and
//! `DECOMP_NORMAL` need `gemm`/`SVD`/eigen, which are deferred). The LU factorization
//! (`LUImpl`) and Cholesky factorization (`CholImpl`) are replicated exactly, including the
//! `f64` work accumulator Cholesky uses even for `CV_32F` input, so float results match
//! OpenCV bit-for-bit.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use crate::cv_assert;
use crate::error::{CvError, CvResult};
use crate::mat::{Depth, Mat};
use crate::matrixops::set_identity;
use crate::types::Scalar;

/// Decomposition method flags, matching OpenCV `DecompTypes` (bit values).
pub const DECOMP_LU: i32 = 0;
pub const DECOMP_SVD: i32 = 1;
pub const DECOMP_EIG: i32 = 2;
pub const DECOMP_CHOLESKY: i32 = 3;
pub const DECOMP_QR: i32 = 4;
/// Modifier flag for `solve`: solve the normal equations instead of the square system.
pub const DECOMP_NORMAL: i32 = 16;

/// The float scalar types the factorization kernels run on (`f32` / `f64`).
trait LapFloat: Copy + PartialOrd + 'static {
    fn abs(self) -> Self;
    fn one() -> Self;
    fn epsilon() -> Self;
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
}

impl LapFloat for f32 {
    fn abs(self) -> Self {
        self.abs()
    }
    fn one() -> Self {
        1.0
    }
    fn epsilon() -> Self {
        f32::EPSILON
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl LapFloat for f64 {
    fn abs(self) -> Self {
        self.abs()
    }
    fn one() -> Self {
        1.0
    }
    fn epsilon() -> Self {
        f64::EPSILON
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(v: f64) -> Self {
        v
    }
}

/// LU decomposition with partial pivoting (`LUImpl` in `matrix_decomp.cpp`), in place on `a`
/// (an `n × n` row-major matrix). When `b` (`n × nb`) is `Some`, also solves `a · x = b`,
/// leaving `x` in `b`. Returns the pivot parity (±1), or 0 if the matrix is singular.
fn lu_impl<T>(a: &mut [T], n: usize, mut b: Option<&mut [T]>, nb: usize, eps: T) -> i32
where
    T: LapFloat
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Neg<Output = T>
        + AddAssign<T>
        + SubAssign<T>,
{
    let mut p = 1i32;
    for i in 0..n {
        let mut k = i;
        for j in (i + 1)..n {
            if a[j * n + i].abs() > a[k * n + i].abs() {
                k = j;
            }
        }
        if a[k * n + i].abs() < eps {
            return 0;
        }
        if k != i {
            for j in i..n {
                a.swap(i * n + j, k * n + j);
            }
            if let Some(bm) = b.as_mut() {
                for j in 0..nb {
                    bm.swap(i * nb + j, k * nb + j);
                }
            }
            p = -p;
        }
        let d = -T::one() / a[i * n + i];
        for j in (i + 1)..n {
            let alpha = a[j * n + i] * d;
            for kk in (i + 1)..n {
                a[j * n + kk] += alpha * a[i * n + kk];
            }
            if let Some(bm) = b.as_mut() {
                for kk in 0..nb {
                    bm[j * nb + kk] += alpha * bm[i * nb + kk];
                }
            }
        }
    }
    if let Some(bm) = b.as_mut() {
        for i in (0..n).rev() {
            for j in 0..nb {
                let mut s = bm[i * nb + j];
                for k in (i + 1)..n {
                    s -= a[i * n + k] * bm[k * nb + j];
                }
                bm[i * nb + j] = s / a[i * n + i];
            }
        }
    }
    p
}

/// Cholesky factorization (`CholImpl` in `matrix_decomp.cpp`), in place on `a` (an `n × n`
/// symmetric positive-definite matrix, lower triangle). When `b` (`n × nb`) is `Some`, also
/// solves `a · x = b`. The `s` accumulator is always `f64` (matching OpenCV's mixed
/// precision) even when `T` is `f32`. Returns `false` if the matrix is not positive-definite.
fn chol_impl<T>(a: &mut [T], n: usize, mut b: Option<&mut [T]>, nb: usize) -> bool
where
    T: LapFloat + Mul<Output = T> + Div<Output = T>,
{
    for i in 0..n {
        let mut j = 0usize;
        while j < i {
            let mut s = a[i * n + j].to_f64();
            for k in 0..j {
                s -= (a[i * n + k] * a[j * n + k]).to_f64();
            }
            a[i * n + j] = T::from_f64(s * a[j * n + j].to_f64());
            j += 1;
        }
        // `j == i` here: the diagonal.
        let mut s = a[i * n + i].to_f64();
        for k in 0..j {
            let t = a[i * n + k].to_f64();
            s -= t * t;
        }
        if s < T::epsilon().to_f64() {
            return false;
        }
        a[i * n + i] = T::from_f64(1.0 / s.sqrt());
    }
    let Some(bm) = b.as_mut() else {
        for i in 0..n {
            a[i * n + i] = T::one() / a[i * n + i];
        }
        return true;
    };
    // Forward substitution: L y = b.
    for i in 0..n {
        for j in 0..nb {
            let mut s = bm[i * nb + j].to_f64();
            for k in 0..i {
                s -= (a[i * n + k] * bm[k * nb + j]).to_f64();
            }
            bm[i * nb + j] = T::from_f64(s * a[i * n + i].to_f64());
        }
    }
    // Back substitution: L^T x = y.
    for i in (0..n).rev() {
        for j in 0..nb {
            let mut s = bm[i * nb + j].to_f64();
            for k in ((i + 1)..n).rev() {
                s -= (a[k * n + i] * bm[k * nb + j]).to_f64();
            }
            bm[i * nb + j] = T::from_f64(s * a[i * n + i].to_f64());
        }
    }
    for i in 0..n {
        a[i * n + i] = T::one() / a[i * n + i];
    }
    true
}

// ---------------------------------------------------------------------------
// closed forms for n <= 3 (computed in f64, exactly like OpenCV)
// ---------------------------------------------------------------------------

/// `det2` on a row-major 2×2 stored as `[a00, a01, a10, a11]`.
fn det2(m: &[f64]) -> f64 {
    m[0] * m[3] - m[1] * m[2]
}

/// `det3` on a row-major 3×3 stored as 9 values.
fn det3(m: &[f64]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// Read an `n × n` (or `n × 1` RHS) single-channel float matrix into a flat row-major `f64`.
fn read_square(src: &Mat, n: usize) -> Vec<f64> {
    let mut v = Vec::with_capacity(n * n);
    for r in 0..n {
        for c in 0..n {
            v.push(src.read_f64(r as i32, c as i32, 0));
        }
    }
    v
}

/// Copy a `rows × cols` single-channel float matrix into a flat `Vec<T>`.
fn mat_to_vec<T: Copy + 'static>(m: &Mat) -> Vec<T> {
    let mut v = Vec::with_capacity(m.total());
    for r in 0..m.rows() {
        for c in 0..m.cols() {
            v.push(m.at::<T>(r, c));
        }
    }
    v
}

fn require_float_square(src: &Mat) -> CvResult<()> {
    cv_assert!(!src.empty());
    cv_assert!(src.channels() == 1);
    cv_assert!(src.rows() == src.cols());
    cv_assert!(src.depth() == Depth::CV_32F || src.depth() == Depth::CV_64F);
    Ok(())
}

/// Determinant of a square `CV_32F`/`CV_64F` matrix, corresponding to `cv::determinant`.
pub fn determinant(src: &Mat) -> CvResult<f64> {
    require_float_square(src)?;
    let n = src.rows() as usize;
    if n == 1 {
        return Ok(src.read_f64(0, 0, 0));
    }
    if n == 2 || n == 3 {
        let m = read_square(src, n);
        return Ok(if n == 2 { det2(&m) } else { det3(&m) });
    }
    match src.depth() {
        Depth::CV_32F => {
            let mut a = mat_to_vec::<f32>(src);
            let p = lu_impl(&mut a, n, None, 0, f32::EPSILON * 10.0);
            let mut result = p as f64;
            if p != 0 {
                for i in 0..n {
                    result *= a[i * n + i] as f64;
                }
            }
            Ok(result)
        }
        Depth::CV_64F => {
            let mut a = mat_to_vec::<f64>(src);
            let p = lu_impl(&mut a, n, None, 0, f64::EPSILON * 100.0);
            let mut result = p as f64;
            if p != 0 {
                for i in 0..n {
                    result *= a[i * n + i];
                }
            }
            Ok(result)
        }
        _ => unreachable!(),
    }
}

/// Inverse of a square `CV_32F`/`CV_64F` matrix, corresponding to `cv::invert` (LU/Cholesky).
///
/// Returns `(retval, dst)`: `retval` is `1.0` on success and `0.0` on singularity (OpenCV
/// returns this as a `double`); `dst` is the inverse, zeroed when singular.
pub fn invert(src: &Mat, method: i32) -> CvResult<(f64, Mat)> {
    cv_assert!(src.channels() == 1);
    cv_assert!(src.depth() == Depth::CV_32F || src.depth() == Depth::CV_64F);
    match method {
        DECOMP_SVD | DECOMP_EIG => {
            return Err(CvError::not_implemented(
                "invert: DECOMP_SVD/DECOMP_EIG are not implemented yet",
            ))
        }
        DECOMP_LU | DECOMP_CHOLESKY => {}
        other => {
            return Err(CvError::bad_arg(format!(
                "invert: unsupported method {other}"
            )))
        }
    }
    cv_assert!(src.rows() == src.cols());
    let n = src.rows() as usize;
    let mut dst = Mat::zeros(src.rows(), src.cols(), src.mat_type());
    let mut result = false;

    if n <= 3 {
        // Closed forms (f64 arithmetic, rounded back to the element type on store).
        match n {
            1 => {
                let d = src.read_f64(0, 0, 0);
                if d != 0.0 {
                    result = true;
                    dst.write_from_f64(0, 0, 0, 1.0 / d);
                }
            }
            2 => {
                let a00 = src.read_f64(0, 0, 0);
                let a01 = src.read_f64(0, 1, 0);
                let a10 = src.read_f64(1, 0, 0);
                let a11 = src.read_f64(1, 1, 0);
                let d = det2(&[a00, a01, a10, a11]);
                if d != 0.0 {
                    result = true;
                    let d = 1.0 / d;
                    let t0 = a00 * d;
                    let t1 = a11 * d;
                    dst.write_from_f64(1, 1, 0, t0);
                    dst.write_from_f64(0, 0, 0, t1);
                    dst.write_from_f64(0, 1, 0, -a01 * d);
                    dst.write_from_f64(1, 0, 0, -a10 * d);
                }
            }
            3 => {
                let m = read_square(src, 3);
                let d = det3(&m);
                if d != 0.0 {
                    result = true;
                    let d = 1.0 / d;
                    let t = [
                        (m[4] * m[8] - m[5] * m[7]) * d,
                        (m[2] * m[7] - m[1] * m[8]) * d,
                        (m[1] * m[5] - m[2] * m[4]) * d,
                        (m[5] * m[6] - m[3] * m[8]) * d,
                        (m[0] * m[8] - m[2] * m[6]) * d,
                        (m[2] * m[3] - m[0] * m[5]) * d,
                        (m[3] * m[7] - m[4] * m[6]) * d,
                        (m[1] * m[6] - m[0] * m[7]) * d,
                        (m[0] * m[4] - m[1] * m[3]) * d,
                    ];
                    for (i, &v) in t.iter().enumerate() {
                        dst.write_from_f64((i / 3) as i32, (i % 3) as i32, 0, v);
                    }
                }
            }
            _ => unreachable!(),
        }
    } else {
        set_identity(&mut dst, Scalar::all(1.0))?;
        match (method, src.depth()) {
            (DECOMP_LU, Depth::CV_32F) => {
                let mut a = mat_to_vec::<f32>(src);
                let mut b = mat_to_vec::<f32>(&dst);
                result = lu_impl(&mut a, n, Some(&mut b), n, f32::EPSILON * 10.0) != 0;
                write_vec_to_mat(&mut dst, &b);
            }
            (DECOMP_CHOLESKY, Depth::CV_32F) => {
                let mut a = mat_to_vec::<f32>(src);
                let mut b = mat_to_vec::<f32>(&dst);
                result = chol_impl(&mut a, n, Some(&mut b), n);
                write_vec_to_mat(&mut dst, &b);
            }
            (DECOMP_LU, Depth::CV_64F) => {
                let mut a = mat_to_vec::<f64>(src);
                let mut b = mat_to_vec::<f64>(&dst);
                result = lu_impl(&mut a, n, Some(&mut b), n, f64::EPSILON * 100.0) != 0;
                write_vec_to_mat(&mut dst, &b);
            }
            (DECOMP_CHOLESKY, Depth::CV_64F) => {
                let mut a = mat_to_vec::<f64>(src);
                let mut b = mat_to_vec::<f64>(&dst);
                result = chol_impl(&mut a, n, Some(&mut b), n);
                write_vec_to_mat(&mut dst, &b);
            }
            _ => unreachable!(),
        }
    }

    if !result {
        dst.set_to(Scalar::all(0.0))?;
    }
    Ok((if result { 1.0 } else { 0.0 }, dst))
}

/// Write a flat row-major `Vec<T>` back into a single-channel `Mat`.
fn write_vec_to_mat<T: Copy + 'static>(m: &mut Mat, v: &[T]) {
    for r in 0..m.rows() {
        for c in 0..m.cols() {
            *m.at_mut::<T>(r, c) = v[(r * m.cols() + c) as usize];
        }
    }
}

/// Solve a linear system `src · x = src2`, corresponding to `cv::solve` (LU/Cholesky,
/// non-normal only). Returns `(ok, dst)` where `dst` is the `n × nb` solution, zeroed when
/// the system is singular.
pub fn solve(src: &Mat, src2: &Mat, method: i32) -> CvResult<(bool, Mat)> {
    cv_assert!(src.mat_type() == src2.mat_type());
    cv_assert!(src.channels() == 1);
    cv_assert!(src.depth() == Depth::CV_32F || src.depth() == Depth::CV_64F);
    let is_normal = (method & DECOMP_NORMAL) != 0;
    let method = method & !DECOMP_NORMAL;
    if is_normal {
        return Err(CvError::not_implemented(
            "solve: DECOMP_NORMAL is not implemented yet",
        ));
    }
    match method {
        DECOMP_LU | DECOMP_CHOLESKY => {}
        other => {
            return Err(CvError::not_implemented(format!(
                "solve: method {other} is not implemented yet"
            )))
        }
    }
    cv_assert!(src.rows() == src.cols());

    let n = src.rows() as usize;
    let nb = src2.cols() as usize;

    // Closed forms for a small square system with a single right-hand side column.
    if n <= 3 && nb == 1 {
        return solve_small(src, src2);
    }

    let mut dst = src2.clone();
    let result;
    match (method, src.depth()) {
        (DECOMP_LU, Depth::CV_32F) => {
            let mut a = mat_to_vec::<f32>(src);
            let mut b = mat_to_vec::<f32>(&dst);
            result = lu_impl(&mut a, n, Some(&mut b), nb, f32::EPSILON * 10.0) != 0;
            write_vec_to_mat(&mut dst, &b);
        }
        (DECOMP_CHOLESKY, Depth::CV_32F) => {
            let mut a = mat_to_vec::<f32>(src);
            let mut b = mat_to_vec::<f32>(&dst);
            result = chol_impl(&mut a, n, Some(&mut b), nb);
            write_vec_to_mat(&mut dst, &b);
        }
        (DECOMP_LU, Depth::CV_64F) => {
            let mut a = mat_to_vec::<f64>(src);
            let mut b = mat_to_vec::<f64>(&dst);
            result = lu_impl(&mut a, n, Some(&mut b), nb, f64::EPSILON * 100.0) != 0;
            write_vec_to_mat(&mut dst, &b);
        }
        (DECOMP_CHOLESKY, Depth::CV_64F) => {
            let mut a = mat_to_vec::<f64>(src);
            let mut b = mat_to_vec::<f64>(&dst);
            result = chol_impl(&mut a, n, Some(&mut b), nb);
            write_vec_to_mat(&mut dst, &b);
        }
        _ => unreachable!(),
    }
    if !result {
        dst.set_to(Scalar::all(0.0))?;
    }
    Ok((result, dst))
}

/// Closed-form `solve` for `n <= 3`, `nb == 1` (single equation per unknown), LU/Cholesky.
fn solve_small(src: &Mat, src2: &Mat) -> CvResult<(bool, Mat)> {
    let n = src.rows() as usize;
    let mut dst = Mat::zeros(src.rows(), 1, src.mat_type());
    let mut result = false;
    // Right-hand side column (single channel).
    let mut b = vec![0.0f64; n];
    for (r, slot) in b.iter_mut().enumerate() {
        *slot = src2.read_f64(r as i32, 0, 0);
    }

    match n {
        1 => {
            let d = src.read_f64(0, 0, 0);
            if d != 0.0 {
                result = true;
                dst.write_from_f64(0, 0, 0, b[0] / d);
            }
        }
        2 => {
            let a00 = src.read_f64(0, 0, 0);
            let a01 = src.read_f64(0, 1, 0);
            let a10 = src.read_f64(1, 0, 0);
            let a11 = src.read_f64(1, 1, 0);
            let d = det2(&[a00, a01, a10, a11]);
            if d != 0.0 {
                result = true;
                let d = 1.0 / d;
                let x0 = (b[0] * a11 - b[1] * a01) * d;
                let x1 = (b[1] * a00 - b[0] * a10) * d;
                dst.write_from_f64(0, 0, 0, x0);
                dst.write_from_f64(1, 0, 0, x1);
            }
        }
        3 => {
            let m = read_square(src, 3);
            let d = det3(&m);
            if d != 0.0 {
                result = true;
                let d = 1.0 / d;
                let x0 = (b[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (b[1] * m[8] - m[5] * b[2])
                    + m[2] * (b[1] * m[7] - m[4] * b[2]))
                    * d;
                let x1 = (m[0] * (b[1] * m[8] - m[5] * b[2]) - b[0] * (m[3] * m[8] - m[5] * m[6])
                    + m[2] * (m[3] * b[2] - b[1] * m[6]))
                    * d;
                let x2 = (m[0] * (m[4] * b[2] - b[1] * m[7]) - m[1] * (m[3] * b[2] - b[1] * m[6])
                    + b[0] * (m[3] * m[7] - m[4] * m[6]))
                    * d;
                dst.write_from_f64(0, 0, 0, x0);
                dst.write_from_f64(1, 0, 0, x1);
                dst.write_from_f64(2, 0, 0, x2);
            }
        }
        _ => unreachable!(),
    }

    if !result {
        dst.set_to(Scalar::all(0.0))?;
    }
    Ok((result, dst))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mat::MatType;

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

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-5 * expected.abs() + 1e-6,
            "actual {actual} != expected {expected}"
        );
    }

    #[test]
    fn determinant_small() {
        assert_close(determinant(&mat32f(1, 1, &[7.0])).unwrap(), 7.0);
        assert_close(
            determinant(&mat32f(2, 2, &[1.0, 2.0, 3.0, 4.0])).unwrap(),
            -2.0,
        );
        assert_close(
            determinant(&mat32f(
                3,
                3,
                &[2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0],
            ))
            .unwrap(),
            24.0,
        );
    }

    #[test]
    fn determinant_lu_general() {
        // 4x4 upper-triangular with determinant 1*2*3*4 = 24.
        let m = mat32f(
            4,
            4,
            &[
                1.0, 5.0, 6.0, 7.0, 0.0, 2.0, 8.0, 9.0, 0.0, 0.0, 3.0, 10.0, 0.0, 0.0, 0.0, 4.0,
            ],
        );
        assert_close(determinant(&m).unwrap(), 24.0);
    }

    #[test]
    fn invert_2x2() {
        let m = mat32f(2, 2, &[4.0, 7.0, 2.0, 6.0]);
        let (ok, inv) = invert(&m, DECOMP_LU).unwrap();
        assert_eq!(ok, 1.0);
        // det = 10, inverse = [[0.6, -0.7], [-0.2, 0.4]]
        assert_close(inv.at::<f32>(0, 0) as f64, 0.6);
        assert_close(inv.at::<f32>(0, 1) as f64, -0.7);
        assert_close(inv.at::<f32>(1, 0) as f64, -0.2);
        assert_close(inv.at::<f32>(1, 1) as f64, 0.4);
    }

    #[test]
    fn invert_4x4_lu() {
        // Diagonal matrix: inverse is diagonal of reciprocals.
        let m = mat32f(
            4,
            4,
            &[
                2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 16.0,
            ],
        );
        let (ok, inv) = invert(&m, DECOMP_LU).unwrap();
        assert_eq!(ok, 1.0);
        for i in 0..4 {
            for j in 0..4 {
                let want = if i == j {
                    1.0 / [2.0, 4.0, 8.0, 16.0][i]
                } else {
                    0.0
                };
                assert_close(inv.at::<f32>(i as i32, j as i32) as f64, want);
            }
        }
    }

    #[test]
    fn solve_2x2() {
        // [4 7; 2 6] x = [1; 2]  -> x = [-0.8, 0.6]
        let a = mat32f(2, 2, &[4.0, 7.0, 2.0, 6.0]);
        let b = mat32f(2, 1, &[1.0, 2.0]);
        let (ok, x) = solve(&a, &b, DECOMP_LU).unwrap();
        assert!(ok);
        assert_close(x.at::<f32>(0, 0) as f64, -0.8);
        assert_close(x.at::<f32>(1, 0) as f64, 0.6);
    }

    #[test]
    fn solve_4x4_lu() {
        // Diagonal system: [2 4 8 16] x = [2 4 8 16] -> x = [1 1 1 1].
        let a = mat32f(
            4,
            4,
            &[
                2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 16.0,
            ],
        );
        let b = mat32f(4, 1, &[2.0, 4.0, 8.0, 16.0]);
        let (ok, x) = solve(&a, &b, DECOMP_LU).unwrap();
        assert!(ok);
        for i in 0..4 {
            assert_close(x.at::<f32>(i, 0) as f64, 1.0);
        }
    }

    #[test]
    fn solve_64f_matches() {
        let a = mat64f(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let b = mat64f(2, 1, &[5.0, 11.0]);
        let (ok, x) = solve(&a, &b, DECOMP_LU).unwrap();
        assert!(ok);
        assert_close(x.at::<f64>(0, 0), 1.0);
        assert_close(x.at::<f64>(1, 0), 2.0);
    }

    #[test]
    fn singular_invert_and_solve() {
        let a = mat32f(2, 2, &[1.0, 2.0, 2.0, 4.0]);
        let (ok, inv) = invert(&a, DECOMP_LU).unwrap();
        assert_eq!(ok, 0.0);
        assert_eq!(inv.at::<f32>(0, 0), 0.0);

        let b = mat32f(2, 1, &[1.0, 2.0]);
        let (ok, x) = solve(&a, &b, DECOMP_LU).unwrap();
        assert!(!ok);
        assert_eq!(x.at::<f32>(0, 0), 0.0);
    }
}
