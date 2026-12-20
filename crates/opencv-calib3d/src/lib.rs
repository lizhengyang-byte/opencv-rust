//! # opencv-calib3d
//!
//! Camera calibration and 3D geometry matching the OpenCV `calib3d` module:
//! * [`find_homography`] — planar projective transformation from point correspondences
//! * [`find_fundamental_mat`] — fundamental matrix via the 8-point algorithm
//! * [`get_perspective_transform_4`] — homography from four point pairs
//! * [`triangulate_points`] — linear DLT triangulation of matched rays
//! * [`undistort_points`] / [`undistort_image`] — radial/tangential undistortion
//! * [`decompose_essential_mat`] — rotation and translation from an essential matrix
//!
//! All geometry operates on `f64`; points are [`Point2d`]. Linear algebra
//! (Gaussian elimination, normal-equations least squares, a Jacobi symmetric
//! eigensolver, and a 3x3 SVD) is implemented internally without extra
//! dependencies.

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Point2d};

// ---------------------------------------------------------------------------
// Internal linear algebra helpers
// ---------------------------------------------------------------------------

/// Gaussian elimination with partial pivoting: solve `A x = b` for a square
/// `n x n` matrix `A` (row-major, flat slice).
fn solve_lu(a: &[f64], n: usize, b: &[f64]) -> CvResult<Vec<f64>> {
    if n == 0 || a.len() != n * n || b.len() != n {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "invalid square system",
        ));
    }
    let mut m = a.to_vec();
    let mut rhs: Vec<f64> = b.to_vec();

    for k in 0..n {
        // Partial pivoting.
        let mut max = m[k * n + k].abs();
        let mut pk = k;
        for r in (k + 1)..n {
            let v = m[r * n + k].abs();
            if v > max {
                max = v;
                pk = r;
            }
        }
        if max < 1e-12 {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "singular linear system",
            ));
        }
        if pk != k {
            let (lo, hi) = if k < pk { (k, pk) } else { (pk, k) };
            let (left, right) = m.split_at_mut(hi * n);
            left[lo * n..(lo + 1) * n].swap_with_slice(&mut right[0..n]);
            rhs.swap(k, pk);
        }
        for r in (k + 1)..n {
            let f = m[r * n + k] / m[k * n + k];
            for c in k..n {
                m[r * n + c] -= f * m[k * n + c];
            }
            rhs[r] -= f * rhs[k];
        }
    }

    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = rhs[r];
        for c in (r + 1)..n {
            s -= m[r * n + c] * x[c];
        }
        x[r] = s / m[r * n + r];
    }
    Ok(x)
}

/// Least-squares solution of `A x = b` via the normal equations:
/// solve `(A^T A) x = A^T b`. `A` is `m x n`, row-major.
fn normal_solve(a: &[f64], m: usize, n: usize, b: &[f64]) -> CvResult<Vec<f64>> {
    if m == 0 || n == 0 || a.len() != m * n || b.len() != m {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "invalid least-squares system",
        ));
    }
    let mut ata = vec![0.0; n * n];
    let mut atb = vec![0.0; n];
    for i in 0..m {
        for p in 0..n {
            let ai = a[i * n + p];
            atb[p] += ai * b[i];
            for q in 0..n {
                ata[p * n + q] += ai * a[i * n + q];
            }
        }
    }
    solve_lu(&ata, n, &atb)
}

/// Cyclic Jacobi eigendecomposition of a symmetric `n x n` matrix.
/// Returns the eigenvalues and the eigenvectors stored as column vectors
/// (flat row-major: eigenvector `k` lives at `v[k*n .. (k+1)*n]`).
fn jacobi_sym(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _ in 0..300 {
        let mut off = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                off += d[p * n + q] * d[p * n + q];
            }
        }
        if off.sqrt() < 1e-12 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = d[p * n + p];
                let aqq = d[q * n + q];
                let theta = 0.5 * ((aqq - app) / apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (1.0 + theta * theta).sqrt())
                } else {
                    -1.0 / (-theta + (1.0 + theta * theta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for k in 0..n {
                    let akp = d[k * n + p];
                    let akq = d[k * n + q];
                    d[k * n + p] = c * akp - s * akq;
                    d[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = d[p * n + k];
                    let aqk = d[q * n + k];
                    d[p * n + k] = c * apk - s * aqk;
                    d[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    let evals = (0..n).map(|i| d[i * n + i]).collect();
    (evals, v)
}

/// Householder QR null-space vector of a `m x n` matrix with `m >= n`:
/// factor `A = Q R`, then back-substitute the upper triangular `R` for a
/// vector satisfying `R x = 0`. The returned vector is unit length.
fn qr_null_space(a: &[f64], m: usize, n: usize) -> CvResult<Vec<f64>> {
    let mut r = a.to_vec();

    for k in 0..n {
        let mut norm = 0.0;
        for i in k..m {
            norm += r[i * n + k] * r[i * n + k];
        }
        norm = norm.sqrt();
        if norm < 1e-12 {
            continue;
        }
        let sigma = if r[k * n + k] >= 0.0 { -norm } else { norm };
        let mut v = vec![0.0; m];
        v[k] = r[k * n + k] - sigma;
        for i in (k + 1)..m {
            v[i] = r[i * n + k];
        }
        let vnorm = (v.iter().map(|x| x * x).sum::<f64>()).sqrt();
        if vnorm < 1e-12 {
            continue;
        }
        for i in k..m {
            v[i] /= vnorm;
        }
        // Apply H = I - 2 v v^T to the trailing columns of R.
        for j in k..n {
            let dot: f64 = (k..m).map(|i| v[i] * r[i * n + j]).sum();
            for i in k..m {
                r[i * n + j] -= 2.0 * v[i] * dot;
            }
        }
    }

    // Back substitution with x[n-1] = 1: solve R x = 0.
    let mut x = vec![0.0; n];
    x[n - 1] = 1.0;
    for k in (0..n - 1).rev() {
        let mut s = 0.0;
        for j in (k + 1)..n {
            s += r[k * n + j] * x[j];
        }
        let diag = r[k * n + k];
        if diag.abs() < 1e-12 {
            x[k] = 0.0;
        } else {
            x[k] = -s / diag;
        }
    }
    let nrm = (x.iter().map(|v| v * v).sum::<f64>()).sqrt();
    if nrm < 1e-15 {
        return Err(CvError::with_code(ErrorCode::Generic, "empty null space"));
    }
    Ok(x.iter().map(|v| v / nrm).collect())
}

/// Homogeneous null-space vector of `A` (`m x n`).
///
/// A Householder QR factors `A` into an upper-trapezoidal `R`; the null vector
/// is then obtained by back substitution with the trailing free variable set
/// to one. This works for both over- and under-determined systems.
fn null_space(a: &[f64], m: usize, n: usize) -> CvResult<Vec<f64>> {
    if m == 0 || n == 0 || a.len() != m * n {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "invalid null-space system",
        ));
    }
    qr_null_space(a, m, n)
}

/// 3x3 matrix product, row-major `[f64; 9]`.
fn matmul3(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += a[r * 3 + k] * b[k * 3 + c];
            }
            out[r * 3 + c] = s;
        }
    }
    out
}

/// 3x3 matrix transpose, row-major `[f64; 9]`.
fn transpose3(a: &[f64; 9]) -> [f64; 9] {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

/// Determinant of a 3x3 matrix.
fn det3(m: &[f64; 9]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// Small 3x3 SVD: `E = U diag(s) V^T`.
///
/// `V` and the singular values are obtained from the Jacobi eigendecomposition
/// of `E^T E`; `U` is recovered as `E V Σ⁻¹` (the zero singular-value
/// column is completed by a cross product).
fn svd3(e: &[f64; 9]) -> ([f64; 9], [f64; 3], [f64; 9]) {
    let et = transpose3(e);
    let b = matmul3(&et, e);
    let (evals, vcols) = jacobi_sym(&b, 3);

    let mut order: Vec<usize> = (0..3).collect();
    order.sort_by(|&a, &b| evals[b].partial_cmp(&evals[a]).unwrap());

    let mut s = [0.0; 3];
    let mut v = [0.0; 9];
    for k in 0..3 {
        let i = order[k];
        s[k] = evals[i].max(0.0).sqrt();
        for r in 0..3 {
            v[r * 3 + k] = vcols[r * 3 + i];
        }
    }

    let ev = matmul3(e, &v);
    let mut u = [0.0; 9];
    let zero_tol = 1e-7 * s[0];
    for c in 0..3 {
        if s[c] > zero_tol {
            for r in 0..3 {
                u[r * 3 + c] = ev[r * 3 + c] / s[c];
            }
        } else {
            let c1 = (c + 1) % 3;
            let c2 = (c + 2) % 3;
            let a = [ev[c1], ev[3 + c1], ev[6 + c1]];
            let bcol = [ev[c2], ev[3 + c2], ev[6 + c2]];
            let cross = [
                a[1] * bcol[2] - a[2] * bcol[1],
                a[2] * bcol[0] - a[0] * bcol[2],
                a[0] * bcol[1] - a[1] * bcol[0],
            ];
            let nrm = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
            let nrm = if nrm > 1e-12 { nrm } else { 1.0 };
            for r in 0..3 {
                u[r * 3 + c] = cross[r] / nrm;
            }
        }
    }
    (u, s, v)
}

// ---------------------------------------------------------------------------
// Homography
// ---------------------------------------------------------------------------

/// Method used to estimate a homography, matching OpenCV's homography
/// computation methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HomographyMethod {
    /// Least-squares DLT over all correspondences (8 unknowns, `h33 = 1`).
    AllPoints,
    /// RANSAC: sample four correspondences per iteration, score by symmetric
    /// reprojection error, refine on the largest inlier set.
    Ransac,
}

/// Solve the planar homography DLT with `h33 = 1` over the given correspondences.
fn dlt_homography(src: &[Point2d], dst: &[Point2d]) -> CvResult<Mat<f64>> {
    let n = src.len();
    if n < 4 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "at least 4 correspondences required",
        ));
    }
    let mut a = vec![0.0; 2 * n * 8];
    let mut b = vec![0.0; 2 * n];
    for i in 0..n {
        let (x, y) = (src[i].x, src[i].y);
        let (xp, yp) = (dst[i].x, dst[i].y);
        let r0 = 2 * i;
        let r1 = 2 * i + 1;
        a[r0 * 8 + 0] = -x;
        a[r0 * 8 + 1] = -y;
        a[r0 * 8 + 2] = -1.0;
        a[r0 * 8 + 6] = x * xp;
        a[r0 * 8 + 7] = y * xp;
        b[r0] = -xp;

        a[r1 * 8 + 3] = -x;
        a[r1 * 8 + 4] = -y;
        a[r1 * 8 + 5] = -1.0;
        a[r1 * 8 + 6] = x * yp;
        a[r1 * 8 + 7] = y * yp;
        b[r1] = -yp;
    }
    let h = normal_solve(&a, 2 * n, 8, &b)?;
    Mat::from_slice(
        3,
        3,
        1,
        vec![h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0],
    )
}

/// Project a 2D point through a 3x3 homography.
fn homography_map(h: &Mat<f64>, p: Point2d) -> Point2d {
    let w = h.at(2, 0, 0) * p.x + h.at(2, 1, 0) * p.y + h.at(2, 2, 0);
    let w = if w.abs() < 1e-15 {
        f64::copysign(1e-15, w)
    } else {
        w
    };
    let x = (h.at(0, 0, 0) * p.x + h.at(0, 1, 0) * p.y + h.at(0, 2, 0)) / w;
    let y = (h.at(1, 0, 0) * p.x + h.at(1, 1, 0) * p.y + h.at(1, 2, 0)) / w;
    Point2d::new(x, y)
}

/// Invert a 3x3 homography through the adjugate; returns `None` when singular.
fn homography_inverse(h: &Mat<f64>) -> Option<Mat<f64>> {
    let m = [
        h.at(0, 0, 0),
        h.at(0, 1, 0),
        h.at(0, 2, 0),
        h.at(1, 0, 0),
        h.at(1, 1, 0),
        h.at(1, 2, 0),
        h.at(2, 0, 0),
        h.at(2, 1, 0),
        h.at(2, 2, 0),
    ];
    let d = det3(&m);
    if d.abs() < 1e-12 {
        return None;
    }
    let inv = [
        (m[4] * m[8] - m[5] * m[7]) / d,
        (m[2] * m[7] - m[1] * m[8]) / d,
        (m[1] * m[5] - m[2] * m[4]) / d,
        (m[5] * m[6] - m[3] * m[8]) / d,
        (m[0] * m[8] - m[2] * m[6]) / d,
        (m[2] * m[3] - m[0] * m[5]) / d,
        (m[3] * m[7] - m[4] * m[6]) / d,
        (m[1] * m[6] - m[0] * m[7]) / d,
        (m[0] * m[4] - m[1] * m[3]) / d,
    ];
    Mat::from_slice(3, 3, 1, inv.to_vec()).ok()
}

/// RANSAC homography estimation.
fn find_homography_ransac(
    src: &[Point2d],
    dst: &[Point2d],
    threshold: f64,
    max_iters: usize,
) -> CvResult<Mat<f64>> {
    let n = src.len();
    if n < 4 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "at least 4 correspondences required",
        ));
    }
    let mut best: Vec<usize> = Vec::new();

    for iter in 0..max_iters.max(1) {
        // Deterministic pseudo-random selection of four distinct indices.
        let mut seed = (iter as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut idx: Vec<usize> = Vec::with_capacity(4);
        while idx.len() < 4 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (seed % n as u64) as usize;
            if !idx.contains(&j) {
                idx.push(j);
            }
        }
        let s: Vec<Point2d> = idx.iter().map(|&i| src[i]).collect();
        let d: Vec<Point2d> = idx.iter().map(|&i| dst[i]).collect();
        let h = match dlt_homography(&s, &d) {
            Ok(h) => h,
            Err(_) => continue,
        };
        let hinv = homography_inverse(&h);

        let mut inliers: Vec<usize> = Vec::new();
        for i in 0..n {
            let mp = homography_map(&h, src[i]);
            let fwd = (mp.x - dst[i].x).hypot(mp.y - dst[i].y);
            let inv_err = match &hinv {
                Some(hi) => {
                    let mi = homography_map(hi, dst[i]);
                    (mi.x - src[i].x).hypot(mi.y - src[i].y)
                }
                None => 0.0,
            };
            if fwd + inv_err < threshold {
                inliers.push(i);
            }
        }
        if inliers.len() > best.len() {
            best = inliers;
        }
    }

    if best.len() < 4 {
        return Err(CvError::with_code(
            ErrorCode::Generic,
            "RANSAC failed to find a consistent homography",
        ));
    }
    let s: Vec<Point2d> = best.iter().map(|&i| src[i]).collect();
    let d: Vec<Point2d> = best.iter().map(|&i| dst[i]).collect();
    dlt_homography(&s, &d)
}

/// Find the perspective homography relating two sets of planar point
/// correspondences.
///
/// Returns a `3 x 3` `Mat<f64>` with `H[2][2] = 1`. At least four
/// correspondences are required.
///
/// * `src` — source image points
/// * `dst` — destination image points corresponding to `src`
/// * `method` — least-squares DLT over all points, or RANSAC
/// * `ransac_reproj_threshold` — symmetric reprojection error in pixels used
///   to mark a correspondence as an inlier under RANSAC
/// * `max_iters` — maximum RANSAC iterations
pub fn find_homography(
    src: &[Point2d],
    dst: &[Point2d],
    method: HomographyMethod,
    ransac_reproj_threshold: f64,
    max_iters: usize,
) -> CvResult<Mat<f64>> {
    if src.len() != dst.len() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source and destination point counts differ",
        ));
    }
    match method {
        HomographyMethod::AllPoints => dlt_homography(src, dst),
        HomographyMethod::Ransac => {
            find_homography_ransac(src, dst, ransac_reproj_threshold, max_iters)
        }
    }
}

/// Compute a perspective transformation from four source to four destination
/// points.
///
/// The closed-form four-point homography is delegated to the DLT least-squares
/// solver; the result is a `3 x 3` `Mat<f64>` with `H[2][2] = 1`.
pub fn get_perspective_transform_4(src: &[Point2d; 4], dst: &[Point2d; 4]) -> CvResult<Mat<f64>> {
    dlt_homography(src, dst)
}

// ---------------------------------------------------------------------------
// Fundamental matrix
// ---------------------------------------------------------------------------

/// Method used to estimate the fundamental matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FundamentalMethod {
    /// Least-squares 8-point algorithm over all correspondences.
    AllPoints,
    /// RANSAC: sample eight correspondences per iteration, score by epipolar
    /// distance, refine on the largest inlier set.
    Ransac,
}

/// Build the 8-point constraint matrix `A` (`n x 9`) for the given pairs.
fn fundamental_constraints(src: &[Point2d], dst: &[Point2d]) -> Vec<f64> {
    let n = src.len();
    let mut a = vec![0.0; n * 9];
    for i in 0..n {
        let (x, y) = (src[i].x, src[i].y);
        let (xp, yp) = (dst[i].x, dst[i].y);
        a[i * 9 + 0] = x * xp;
        a[i * 9 + 1] = y * xp;
        a[i * 9 + 2] = xp;
        a[i * 9 + 3] = x * yp;
        a[i * 9 + 4] = y * yp;
        a[i * 9 + 5] = yp;
        a[i * 9 + 6] = x;
        a[i * 9 + 7] = y;
        a[i * 9 + 8] = 1.0;
    }
    a
}

/// Enforce rank 2 on a fundamental matrix: zero the smallest singular value
/// via SVD and recompose.
fn rank2_correct(f: &Mat<f64>) -> Mat<f64> {
    let e = [
        f.at(0, 0, 0),
        f.at(0, 1, 0),
        f.at(0, 2, 0),
        f.at(1, 0, 0),
        f.at(1, 1, 0),
        f.at(1, 2, 0),
        f.at(2, 0, 0),
        f.at(2, 1, 0),
        f.at(2, 2, 0),
    ];
    let (u, s, v) = svd3(&e);
    let s2 = [s[0], s[1], 0.0];
    let mut sdiag = [0.0; 9];
    for i in 0..3 {
        sdiag[i * 3 + i] = s2[i];
    }
    let us = matmul3(&u, &sdiag);
    let vt = transpose3(&v);
    let f2 = matmul3(&us, &vt);
    Mat::from_slice(3, 3, 1, f2.to_vec()).expect("rank-2 matrix size invariant")
}

/// 8-point fundamental matrix estimation over all correspondences.
fn fundamental_all(src: &[Point2d], dst: &[Point2d]) -> CvResult<Mat<f64>> {
    if src.len() < 8 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "at least 8 correspondences required",
        ));
    }
    let a = fundamental_constraints(src, dst);
    let f = null_space(&a, src.len(), 9)?;
    let fm = Mat::from_slice(3, 3, 1, f)?;
    Ok(rank2_correct(&fm))
}

/// Symmetric epipolar residual for one correspondence:
/// `|x'^T F x|` averaged over the forward and reverse epipolar distances.
fn epipolar_error(f: &Mat<f64>, src: Point2d, dst: Point2d) -> f64 {
    let fx = [
        f.at(0, 0, 0) * src.x + f.at(0, 1, 0) * src.y + f.at(0, 2, 0),
        f.at(1, 0, 0) * src.x + f.at(1, 1, 0) * src.y + f.at(1, 2, 0),
        f.at(2, 0, 0) * src.x + f.at(2, 1, 0) * src.y + f.at(2, 2, 0),
    ];
    let ft = [
        f.at(0, 0, 0) * dst.x + f.at(1, 0, 0) * dst.y + f.at(2, 0, 0),
        f.at(0, 1, 0) * dst.x + f.at(1, 1, 0) * dst.y + f.at(2, 1, 0),
        f.at(0, 2, 0) * dst.x + f.at(1, 2, 0) * dst.y + f.at(2, 2, 0),
    ];
    let residual = fx[0] * dst.x + fx[1] * dst.y + fx[2];
    let d1 = (fx[0] * fx[0] + fx[1] * fx[1]).sqrt();
    let d2 = (ft[0] * ft[0] + ft[1] * ft[1]).sqrt();
    let e1 = if d1 > 1e-12 { residual.abs() / d1 } else { 0.0 };
    let e2 = if d2 > 1e-12 { residual.abs() / d2 } else { 0.0 };
    e1 + e2
}

/// RANSAC fundamental matrix estimation.
fn fundamental_ransac(
    src: &[Point2d],
    dst: &[Point2d],
    threshold: f64,
    max_iters: usize,
) -> CvResult<Mat<f64>> {
    let n = src.len();
    if n < 8 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "at least 8 correspondences required",
        ));
    }
    let mut best: Vec<usize> = Vec::new();

    for iter in 0..max_iters.max(1) {
        let mut seed = (iter as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut idx: Vec<usize> = Vec::with_capacity(8);
        while idx.len() < 8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = (seed % n as u64) as usize;
            if !idx.contains(&j) {
                idx.push(j);
            }
        }
        let s: Vec<Point2d> = idx.iter().map(|&i| src[i]).collect();
        let d: Vec<Point2d> = idx.iter().map(|&i| dst[i]).collect();
        let f = match fundamental_all(&s, &d) {
            Ok(f) => f,
            Err(_) => continue,
        };

        let mut inliers: Vec<usize> = Vec::new();
        for i in 0..n {
            if epipolar_error(&f, src[i], dst[i]) < threshold {
                inliers.push(i);
            }
        }
        if inliers.len() > best.len() {
            best = inliers;
        }
    }

    if best.len() < 8 {
        return Err(CvError::with_code(
            ErrorCode::Generic,
            "RANSAC failed to find a consistent fundamental matrix",
        ));
    }
    let s: Vec<Point2d> = best.iter().map(|&i| src[i]).collect();
    let d: Vec<Point2d> = best.iter().map(|&i| dst[i]).collect();
    fundamental_all(&s, &d)
}

/// Compute the fundamental matrix relating two views from point
/// correspondences, using the 8-point algorithm.
///
/// Returns a `3 x 3` `Mat<f64>` with enforced rank 2. At least eight
/// correspondences are required.
///
/// * `src` — first-image points
/// * `dst` — second-image points corresponding to `src`
/// * `method` — least-squares over all points, or RANSAC
/// * `threshold` — symmetric epipolar distance in pixels used to mark an
///   inlier under RANSAC
/// * `max_iters` — maximum RANSAC iterations
pub fn find_fundamental_mat(
    src: &[Point2d],
    dst: &[Point2d],
    method: FundamentalMethod,
    threshold: f64,
    max_iters: usize,
) -> CvResult<Mat<f64>> {
    if src.len() != dst.len() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source and destination point counts differ",
        ));
    }
    match method {
        FundamentalMethod::AllPoints => fundamental_all(src, dst),
        FundamentalMethod::Ransac => fundamental_ransac(src, dst, threshold, max_iters),
    }
}

// ---------------------------------------------------------------------------
// Triangulation
// ---------------------------------------------------------------------------

/// Triangulate matched rays from two camera projection matrices.
///
/// `p1` and `p2` are matched point matrices with shape `2 x N` (inhomogeneous
/// coordinates) or `3 x N` (homogeneous coordinates); they must share the same
/// shape. `proj1` and `proj2` are `3 x 4` camera matrices `P = K[R|t]`.
///
/// For each correspondence a `4 x 4` DLT system is built from the two
/// projection equations and solved in its homogeneous null-space.
///
/// * If the inputs are `2 x N` (inhomogeneous), the output is `3 x N`
///   Euclidean 3D points.
/// * If the inputs are `3 x N` (homogeneous), the output is `4 x N`
///   homogeneous 3D points.
pub fn triangulate_points(
    p1: &Mat<f64>,
    p2: &Mat<f64>,
    proj1: &Mat<f64>,
    proj2: &Mat<f64>,
) -> CvResult<Mat<f64>> {
    if p1.rows() != p2.rows() || p1.cols() != p2.cols() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "matched point matrices must share the same shape",
        ));
    }
    if proj1.rows() != 3 || proj1.cols() != 4 || proj2.rows() != 3 || proj2.cols() != 4 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "projection matrices must be 3x4",
        ));
    }
    let rows = p1.rows();
    if rows != 2 && rows != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "point matrices must be 2xN or 3xN",
        ));
    }
    let n = p1.cols();
    let homog = rows == 3;
    let out_rows = if homog { 4 } else { 3 };
    // Row-major planes: all row-0 coordinates, then row-1, and so on.
    let mut planes: Vec<Vec<f64>> = (0..out_rows).map(|_| Vec::with_capacity(n)).collect();

    for i in 0..n {
        let (u1, v1, w1) = if homog {
            (p1.at(0, i, 0), p1.at(1, i, 0), p1.at(2, i, 0))
        } else {
            (p1.at(0, i, 0), p1.at(1, i, 0), 1.0)
        };
        let (u2, v2, w2) = if homog {
            (p2.at(0, i, 0), p2.at(1, i, 0), p2.at(2, i, 0))
        } else {
            (p2.at(0, i, 0), p2.at(1, i, 0), 1.0)
        };

        let mut a = vec![0.0; 16];
        for c in 0..4 {
            a[c] = w1 * proj1.at(0, c, 0) - u1 * proj1.at(2, c, 0);
            a[4 + c] = w1 * proj1.at(1, c, 0) - v1 * proj1.at(2, c, 0);
            a[8 + c] = w2 * proj2.at(0, c, 0) - u2 * proj2.at(2, c, 0);
            a[12 + c] = w2 * proj2.at(1, c, 0) - v2 * proj2.at(2, c, 0);
        }

        let x = null_space(&a, 4, 4)?;
        if homog {
            for r in 0..4 {
                planes[r].push(x[r]);
            }
        } else {
            let w = x[3];
            let w = if w.abs() < 1e-15 {
                f64::copysign(1e-15, w)
            } else {
                w
            };
            planes[0].push(x[0] / w);
            planes[1].push(x[1] / w);
            planes[2].push(x[2] / w);
        }
    }

    let mut out = Vec::with_capacity(out_rows * n);
    for plane in planes {
        out.extend_from_slice(&plane);
    }
    Mat::from_slice(out_rows, n, 1, out)
}

// ---------------------------------------------------------------------------
// Undistortion
// ---------------------------------------------------------------------------

/// Read the distortion vector `[k1, k2, p1, p2, k3]`.
fn read_distortion(dist: &Mat<f64>) -> CvResult<(f64, f64, f64, f64, f64)> {
    if dist.total() < 5 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "distortion vector must contain at least 5 coefficients",
        ));
    }
    Ok((
        dist.at(0, 0, 0),
        dist.at(1, 0, 0),
        dist.at(2, 0, 0),
        dist.at(3, 0, 0),
        dist.at(4, 0, 0),
    ))
}

/// Forward distortion of a normalized ideal point: applies radial and
/// tangential distortion, returning the distorted normalized coordinates.
fn distort_normalized(x: f64, y: f64, k1: f64, k2: f64, p1: f64, p2: f64, k3: f64) -> (f64, f64) {
    let r2 = x * x + y * y;
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
    let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    (xd, yd)
}

/// Undistort a list of 2D image points using the camera intrinsics and the
/// radial/tangential distortion vector `[k1, k2, p1, p2, k3]`.
///
/// The distorted normalized coordinates are `(u - cx) / fx`, `(v - cy) / fy`;
/// the inverse distortion is solved by five fixed-point iterations, after
/// which the corrected normalized coordinates are mapped back to pixels.
pub fn undistort_points(
    src: &[Point2d],
    camera: &Mat<f64>,
    dist: &Mat<f64>,
) -> CvResult<Vec<Point2d>> {
    if camera.rows() != 3 || camera.cols() != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "camera matrix must be 3x3",
        ));
    }
    let (k1, k2, p1, p2, k3) = read_distortion(dist)?;
    let fx = camera.at(0, 0, 0);
    let fy = camera.at(1, 1, 0);
    let cx = camera.at(0, 2, 0);
    let cy = camera.at(1, 2, 0);
    if fx.abs() < 1e-12 || fy.abs() < 1e-12 {
        return Err(CvError::with_code(
            ErrorCode::BadScalar,
            "zero focal length",
        ));
    }

    let mut out = Vec::with_capacity(src.len());
    for &p in src {
        let xd = (p.x - cx) / fx;
        let yd = (p.y - cy) / fy;
        let mut x = xd;
        let mut y = yd;
        for _ in 0..5 {
            let r2 = x * x + y * y;
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
            let x_new = (xd - 2.0 * p1 * x * y - p2 * (r2 + 2.0 * x * x)) / radial;
            let y_new = (yd - p1 * (r2 + 2.0 * y * y) - 2.0 * p2 * x * y) / radial;
            x = x_new;
            y = y_new;
        }
        out.push(Point2d::new(fx * x + cx, fy * y + cy));
    }
    Ok(out)
}

/// Bilinear sample a `u8` image at continuous coordinate `(x, y)`, clamping
/// outside coordinates to the image border.
fn bilinear_u8(src: &Mat<u8>, x: f64, y: f64, ch: usize) -> u8 {
    let w = src.cols();
    let h = src.rows();
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let dx = x - x0 as f64;
    let dy = y - y0 as f64;

    let get = |xx: i32, yy: i32| -> f64 {
        let xx = xx.clamp(0, w as i32 - 1);
        let yy = yy.clamp(0, h as i32 - 1);
        src.at(yy as usize, xx as usize, ch) as f64
    };

    let top = get(x0, y0) * (1.0 - dx) + get(x0 + 1, y0) * dx;
    let bottom = get(x0, y0 + 1) * (1.0 - dx) + get(x0 + 1, y0 + 1) * dx;
    let v = top * (1.0 - dy) + bottom * dy;
    v.round().clamp(0.0, 255.0) as u8
}

/// Undistort an image using inverse mapping.
///
/// For every output pixel the normalized ideal coordinate is forward-distorted
/// by the radial/tangential model, mapped back to distorted pixel coordinates,
/// and bilinearly sampled from `src`. The output has the same size as `src`.
pub fn undistort_image(src: &Mat<u8>, camera: &Mat<f64>, dist: &Mat<f64>) -> CvResult<Mat<u8>> {
    if camera.rows() != 3 || camera.cols() != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "camera matrix must be 3x3",
        ));
    }
    let (k1, k2, p1, p2, k3) = read_distortion(dist)?;
    let fx = camera.at(0, 0, 0);
    let fy = camera.at(1, 1, 0);
    let cx = camera.at(0, 2, 0);
    let cy = camera.at(1, 2, 0);
    if fx.abs() < 1e-12 || fy.abs() < 1e-12 {
        return Err(CvError::with_code(
            ErrorCode::BadScalar,
            "zero focal length",
        ));
    }

    let h = src.rows();
    let w = src.cols();
    let ch = src.channels();
    let mut out = Mat::<u8>::zeros(h, w, ch);

    for r in 0..h {
        for c in 0..w {
            let x = (c as f64 - cx) / fx;
            let y = (r as f64 - cy) / fy;
            let (xd, yd) = distort_normalized(x, y, k1, k2, p1, p2, k3);
            let sx = fx * xd + cx;
            let sy = fy * yd + cy;
            for channel in 0..ch {
                *out.at_mut(r, c, channel) = bilinear_u8(src, sx, sy, channel);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Essential matrix decomposition
// ---------------------------------------------------------------------------

/// Force a 3x3 matrix to have determinant +1 by flipping its third column.
fn fix_rotation_det(m: &mut [f64; 9]) {
    if det3(m) < 0.0 {
        for r in 0..3 {
            m[r * 3 + 2] = -m[r * 3 + 2];
        }
    }
}

/// Decompose an essential matrix into a plausible rotation `R` and translation
/// `t`.
///
/// Approach: compute the 3x3 SVD `E = U diag(σ1, σ2, 0) V^T` with the
/// internal Jacobi eigensolver, then form the candidate rotations
/// `R1 = U W V^T` and `R2 = U W^T V^T` with
/// `W = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]`. The first candidate is returned
/// with its third determinant corrected to `+1`; the translation is the third
/// column of `U`, normalized to unit length.
pub fn decompose_essential_mat(e: &Mat<f64>) -> CvResult<(Mat<f64>, Mat<f64>)> {
    if e.rows() != 3 || e.cols() != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "essential matrix must be 3x3",
        ));
    }
    let e_arr = [
        e.at(0, 0, 0),
        e.at(0, 1, 0),
        e.at(0, 2, 0),
        e.at(1, 0, 0),
        e.at(1, 1, 0),
        e.at(1, 2, 0),
        e.at(2, 0, 0),
        e.at(2, 1, 0),
        e.at(2, 2, 0),
    ];
    let (u, _, v) = svd3(&e_arr);

    let w: [f64; 9] = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let vt = transpose3(&v);

    let uw = matmul3(&u, &w);
    let mut r = matmul3(&uw, &vt);
    fix_rotation_det(&mut r);

    let tx = u[2];
    let ty = u[5];
    let tz = u[8];
    let tnorm = (tx * tx + ty * ty + tz * tz).sqrt();
    let tnorm = if tnorm > 1e-12 { tnorm } else { 1.0 };

    let r_mat = Mat::from_slice(3, 3, 1, r.to_vec())?;
    let t_mat = Mat::from_slice(3, 1, 1, vec![tx / tnorm, ty / tnorm, tz / tnorm])?;
    Ok((r_mat, t_mat))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Project a point through a 3x3 matrix in homogeneous form.
    fn project_h(m: &Mat<f64>, p: Point2d) -> Point2d {
        let w = m.at(2, 0, 0) * p.x + m.at(2, 1, 0) * p.y + m.at(2, 2, 0);
        let x = (m.at(0, 0, 0) * p.x + m.at(0, 1, 0) * p.y + m.at(0, 2, 0)) / w;
        let y = (m.at(1, 0, 0) * p.x + m.at(1, 1, 0) * p.y + m.at(1, 2, 0)) / w;
        Point2d::new(x, y)
    }

    #[test]
    fn homography_maps_exact_correspondences() {
        // Known affine-plus-projective transform:
        // H = [[1.2, -0.3, 5.0], [0.2, 1.1, -3.0], [0.01, -0.02, 1.0]]
        let h_true = Mat::from_slice(
            3,
            3,
            1,
            vec![1.2, -0.3, 5.0, 0.2, 1.1, -3.0, 0.01, -0.02, 1.0],
        )
        .unwrap();
        let src: Vec<Point2d> = vec![
            Point2d::new(10.0, 20.0),
            Point2d::new(80.0, 15.0),
            Point2d::new(45.0, 90.0),
            Point2d::new(120.0, 70.0),
            Point2d::new(60.0, 40.0),
        ];
        let dst: Vec<Point2d> = src.iter().map(|&p| project_h(&h_true, p)).collect();

        for method in [HomographyMethod::AllPoints, HomographyMethod::Ransac] {
            let h = find_homography(&src, &dst, method, 1.0, 200).unwrap();
            for i in 0..src.len() {
                let mapped = project_h(&h, src[i]);
                let err = (mapped.x - dst[i].x).hypot(mapped.y - dst[i].y);
                assert!(err < 1e-6, "method {:?}: err {}", method, err);
            }
        }
    }

    #[test]
    fn perspective_transform_4_maps_exact() {
        let h_true =
            Mat::from_slice(3, 3, 1, vec![1.0, 0.2, 3.0, -0.1, 1.1, 2.0, 0.0, 0.0, 1.0]).unwrap();
        let src = [
            Point2d::new(0.0, 0.0),
            Point2d::new(100.0, 0.0),
            Point2d::new(100.0, 100.0),
            Point2d::new(0.0, 100.0),
        ];
        let dst: Vec<Point2d> = src.iter().map(|&p| project_h(&h_true, p)).collect();
        let dst_arr: [Point2d; 4] = dst.clone().try_into().unwrap();
        let h = get_perspective_transform_4(&src, &dst_arr).unwrap();
        for i in 0..4 {
            let mapped = project_h(&h, src[i]);
            let err = (mapped.x - dst[i].x).hypot(mapped.y - dst[i].y);
            assert!(err < 1e-6, "err {}", err);
        }
    }

    #[test]
    fn fundamental_matrix_satisfies_epipolar_constraint_and_rank2() {
        // Two cameras: P1 = K[I|0], P2 = K[R|t] with a fixed rotation/translation.
        let k = Mat::from_slice(
            3,
            3,
            1,
            vec![800.0, 0.0, 320.0, 0.0, 800.0, 240.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let r = Mat::from_slice(
            3,
            3,
            1,
            vec![0.9848, -0.1736, 0.0, 0.1736, 0.9848, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let t = [0.3, -0.1, 1.5];

        // Build P2 = K [R | t].
        let mut p2 = Mat::<f64>::zeros(3, 4, 1);
        for row in 0..3 {
            for col in 0..3 {
                let mut s = 0.0;
                for kk in 0..3 {
                    s += k.at(row, kk, 0) * r.at(kk, col, 0);
                }
                *p2.at_mut(row, col, 0) = s;
            }
            *p2.at_mut(row, 3, 0) =
                k.at(row, 0, 0) * t[0] + k.at(row, 1, 0) * t[1] + k.at(row, 2, 0) * t[2];
        }
        let p1 = Mat::from_slice(
            3,
            4,
            1,
            vec![
                800.0, 0.0, 320.0, 0.0, 0.0, 800.0, 240.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            ],
        )
        .unwrap();

        let world: Vec<[f64; 3]> = vec![
            [1.0, 2.0, 5.0],
            [-2.0, 1.0, 6.0],
            [3.0, -1.0, 7.0],
            [0.5, 3.0, 5.5],
            [-1.0, -2.0, 8.0],
            [2.5, 1.5, 6.5],
            [-3.0, 0.5, 9.0],
            [1.5, -1.5, 5.2],
        ];
        let project = |p: &Mat<f64>, w: [f64; 3]| -> Point2d {
            let x =
                p.at(0, 0, 0) * w[0] + p.at(0, 1, 0) * w[1] + p.at(0, 2, 0) * w[2] + p.at(0, 3, 0);
            let y =
                p.at(1, 0, 0) * w[0] + p.at(1, 1, 0) * w[1] + p.at(1, 2, 0) * w[2] + p.at(1, 3, 0);
            let z =
                p.at(2, 0, 0) * w[0] + p.at(2, 1, 0) * w[1] + p.at(2, 2, 0) * w[2] + p.at(2, 3, 0);
            Point2d::new(x / z, y / z)
        };
        let src: Vec<Point2d> = world.iter().map(|&w| project(&p1, w)).collect();
        let dst: Vec<Point2d> = world.iter().map(|&w| project(&p2, w)).collect();

        for method in [FundamentalMethod::AllPoints, FundamentalMethod::Ransac] {
            let f = find_fundamental_mat(&src, &dst, method, 1.0, 200).unwrap();
            for i in 0..src.len() {
                let residual = epipolar_error(&f, src[i], dst[i]);
                assert!(
                    residual < 1e-8,
                    "method {:?}: residual {}",
                    method,
                    residual
                );
            }
            // Rank 2: determinant must vanish; the second singular value must be
            // clearly non-zero.
            let arr = [
                f.at(0, 0, 0),
                f.at(0, 1, 0),
                f.at(0, 2, 0),
                f.at(1, 0, 0),
                f.at(1, 1, 0),
                f.at(1, 2, 0),
                f.at(2, 0, 0),
                f.at(2, 1, 0),
                f.at(2, 2, 0),
            ];
            let (_u, s, _v) = svd3(&arr);
            assert!(
                s[2] / s[0] < 1e-6,
                "third singular value too large: {}",
                s[2]
            );
            assert!(s[1] > 1e-6, "second singular value too small: {}", s[1]);
            assert!(det3(&arr).abs() < 1e-6, "determinant {}", det3(&arr));
        }
    }

    #[test]
    fn triangulation_recovers_known_3d_point() {
        let p1 = Mat::from_slice(
            3,
            4,
            1,
            vec![
                1000.0, 0.0, 300.0, 0.0, 0.0, 1000.0, 200.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            ],
        )
        .unwrap();
        // P2 = [I | t] with t = [0.2, 0.0, 0.5].
        let p2 = Mat::from_slice(
            3,
            4,
            1,
            vec![1.0, 0.0, 0.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5],
        )
        .unwrap();

        let world = [[1.0, 2.0, 5.0], [-2.0, 1.0, 6.0], [3.0, -1.0, 7.0]];
        let mut p1_pts = Vec::new();
        let mut p2_pts = Vec::new();
        for w in world {
            let x1 = p1.at(0, 0, 0) * w[0]
                + p1.at(0, 1, 0) * w[1]
                + p1.at(0, 2, 0) * w[2]
                + p1.at(0, 3, 0);
            let y1 = p1.at(1, 0, 0) * w[0]
                + p1.at(1, 1, 0) * w[1]
                + p1.at(1, 2, 0) * w[2]
                + p1.at(1, 3, 0);
            let z1 = p1.at(2, 0, 0) * w[0]
                + p1.at(2, 1, 0) * w[1]
                + p1.at(2, 2, 0) * w[2]
                + p1.at(2, 3, 0);
            p1_pts.push(Point2d::new(x1 / z1, y1 / z1));

            let x2 = p2.at(0, 0, 0) * w[0]
                + p2.at(0, 1, 0) * w[1]
                + p2.at(0, 2, 0) * w[2]
                + p2.at(0, 3, 0);
            let y2 = p2.at(1, 0, 0) * w[0]
                + p2.at(1, 1, 0) * w[1]
                + p2.at(1, 2, 0) * w[2]
                + p2.at(1, 3, 0);
            let z2 = p2.at(2, 0, 0) * w[0]
                + p2.at(2, 1, 0) * w[1]
                + p2.at(2, 2, 0) * w[2]
                + p2.at(2, 3, 0);
            p2_pts.push(Point2d::new(x2 / z2, y2 / z2));
        }

        let n = world.len();
        let p1_mat = Mat::from_slice(2, n, 1, {
            let mut v = Vec::with_capacity(2 * n);
            for p in &p1_pts {
                v.push(p.x);
            }
            for p in &p1_pts {
                v.push(p.y);
            }
            v
        })
        .unwrap();
        let p2_mat = Mat::from_slice(2, n, 1, {
            let mut v = Vec::with_capacity(2 * n);
            for p in &p2_pts {
                v.push(p.x);
            }
            for p in &p2_pts {
                v.push(p.y);
            }
            v
        })
        .unwrap();

        let tri = triangulate_points(&p1_mat, &p2_mat, &p1, &p2).unwrap();
        assert_eq!((tri.rows(), tri.cols()), (3, n));
        for i in 0..n {
            let x = tri.at(0, i, 0);
            let y = tri.at(1, i, 0);
            let z = tri.at(2, i, 0);
            let err = (x - world[i][0]).hypot((y - world[i][1]).hypot(z - world[i][2]));
            assert!(err < 1e-6, "point {} err {}", i, err);
        }
    }

    #[test]
    fn undistort_points_zero_distortion_is_identity() {
        let k = Mat::from_slice(
            3,
            3,
            1,
            vec![800.0, 0.0, 320.0, 0.0, 800.0, 240.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let dist = Mat::from_slice(5, 1, 1, vec![0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let src = vec![
            Point2d::new(10.0, 20.0),
            Point2d::new(320.0, 240.0),
            Point2d::new(630.0, 470.0),
        ];
        let out = undistort_points(&src, &k, &dist).unwrap();
        for i in 0..src.len() {
            let err = (out[i].x - src[i].x).hypot(out[i].y - src[i].y);
            assert!(err < 1e-10, "err {}", err);
        }
    }

    #[test]
    fn undistort_image_zero_distortion_is_identity() {
        let k = Mat::from_slice(
            3,
            3,
            1,
            vec![800.0, 0.0, 320.0, 0.0, 800.0, 240.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let dist = Mat::from_slice(5, 1, 1, vec![0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let src = Mat::<u8>::from_fn(6, 8, 1, |r, c, _| ((r * 8 + c) % 256) as u8);
        let out = undistort_image(&src, &k, &dist).unwrap();
        assert_eq!(out.rows(), src.rows());
        assert_eq!(out.cols(), src.cols());
        assert_eq!(out.as_slice(), src.as_slice());
    }

    #[test]
    fn essential_decomposition_gives_valid_rotation_and_translation() {
        // Build E from a known R, t: E = [t]_x R.
        let r = Mat::from_slice(
            3,
            3,
            1,
            vec![0.9848, -0.1736, 0.0, 0.1736, 0.9848, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let t = [0.3, -0.1, 1.5];
        let tx: [f64; 9] = [0.0, -t[2], t[1], t[2], 0.0, -t[0], -t[1], t[0], 0.0];
        let r_arr = [
            r.at(0, 0, 0),
            r.at(0, 1, 0),
            r.at(0, 2, 0),
            r.at(1, 0, 0),
            r.at(1, 1, 0),
            r.at(1, 2, 0),
            r.at(2, 0, 0),
            r.at(2, 1, 0),
            r.at(2, 2, 0),
        ];
        let e_arr = matmul3(&tx, &r_arr);
        let e = Mat::from_slice(3, 3, 1, e_arr.to_vec()).unwrap();

        let (r_out, t_out) = decompose_essential_mat(&e).unwrap();
        let r_arr_out = [
            r_out.at(0, 0, 0),
            r_out.at(0, 1, 0),
            r_out.at(0, 2, 0),
            r_out.at(1, 0, 0),
            r_out.at(1, 1, 0),
            r_out.at(1, 2, 0),
            r_out.at(2, 0, 0),
            r_out.at(2, 1, 0),
            r_out.at(2, 2, 0),
        ];
        assert!(det3(&r_arr_out) > 0.99, "det(R) = {}", det3(&r_arr_out));
        // R R^T = I.
        let rt = transpose3(&r_arr_out);
        let rr = matmul3(&r_arr_out, &rt);
        for i in 0..3 {
            assert!((rr[i * 3 + i] - 1.0).abs() < 1e-6, "RR^T diagonal");
        }
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    assert!(rr[i * 3 + j].abs() < 1e-6, "RR^T off-diagonal");
                }
            }
        }
        let t_norm =
            (t_out.at(0, 0, 0).powi(2) + t_out.at(1, 0, 0).powi(2) + t_out.at(2, 0, 0).powi(2))
                .sqrt();
        assert!((t_norm - 1.0).abs() < 1e-6, "||t|| = {}", t_norm);
    }
}
