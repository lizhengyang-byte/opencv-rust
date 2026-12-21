//! # opencv-calib3d
//!
//! Camera calibration and 3D geometry matching the OpenCV `calib3d` module:
//! * [`find_homography`] — planar projective transformation from point correspondences
//! * [`find_fundamental_mat`] — fundamental matrix via the 8-point algorithm
//! * [`get_perspective_transform_4`] — homography from four point pairs
//! * [`triangulate_points`] — linear DLT triangulation of matched rays
//! * [`undistort_points`] / [`undistort_image`] — radial/tangential undistortion
//! * [`decompose_essential_mat`] — rotation and translation from an essential matrix
//! * [`rodrigues`] — rotation vector / rotation matrix conversion
//! * [`project_points`] — project 3D object points with pose, intrinsics and distortion
//! * [`solve_pnp`] — Perspective-n-Point pose estimation
//! * [`find_essential_mat`] — essential matrix from normalized rays with an inlier mask
//! * [`recover_pose`] — rotation and translation from an essential matrix
//! * [`stereo_rectify`] — rectification transforms and projection/disparity matrices
//!
//! All geometry operates on `f64`; points are [`Point2d`]. Linear algebra
//! (Gaussian elimination, normal-equations least squares, a Jacobi symmetric
//! eigensolver, and a 3x3 SVD) is implemented internally without extra
//! dependencies.

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Point2d, Size2i};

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
/// of `E^T E`; `U` is recovered as `E V Σ^{-1}` (the zero singular-value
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
// Small 3D vector and 3x3 matrix helpers
// ---------------------------------------------------------------------------

/// Cross product of two 3-vectors.
fn cross3(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Dot product of two 3-vectors.
fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Euclidean norm of a 3-vector.
fn norm3(a: &[f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Skew-symmetric matrix `[v]_x` such that `[v]_x w = v × w`.
fn skew3(v: &[f64; 3]) -> [f64; 9] {
    [
        0.0, -v[2], v[1],
        v[2], 0.0, -v[0],
        -v[1], v[0], 0.0,
    ]
}

/// Multiply a 3x3 row-major matrix by a 3-vector.
fn mat_vec3(m: &[f64; 9], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// 3x3 identity matrix.
fn identity3() -> [f64; 9] {
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
}

/// Read a 3x3 `Mat<f64>` into a flat row-major array.
fn mat3_to_arr(m: &Mat<f64>) -> CvResult<[f64; 9]> {
    if m.rows() != 3 || m.cols() != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "matrix must be 3x3",
        ));
    }
    let mut arr = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            arr[r * 3 + c] = m.at(r, c, 0);
        }
    }
    Ok(arr)
}

/// Read a 3x1 `Mat<f64>` into a 3-vector.
fn mat_vec_to_arr(m: &Mat<f64>) -> CvResult<[f64; 3]> {
    if !(m.rows() == 3 && m.cols() == 1) && !(m.rows() == 1 && m.cols() == 3) {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "vector must be 3x1 or 1x3",
        ));
    }
    Ok([m.at(0, 0, 0), m.at(1, 0, 0), m.at(2, 0, 0)])
}

/// Invert a 3x3 matrix via the adjugate; returns `None` when singular.
fn invert3(a: &[f64; 9]) -> Option<[f64; 9]> {
    let d = det3(a);
    if d.abs() < 1e-12 {
        return None;
    }
    let inv = [
        (a[4] * a[8] - a[5] * a[7]) / d,
        (a[2] * a[7] - a[1] * a[8]) / d,
        (a[1] * a[5] - a[2] * a[4]) / d,
        (a[5] * a[6] - a[3] * a[8]) / d,
        (a[0] * a[8] - a[2] * a[6]) / d,
        (a[2] * a[3] - a[0] * a[5]) / d,
        (a[3] * a[7] - a[4] * a[6]) / d,
        (a[1] * a[6] - a[0] * a[7]) / d,
        (a[0] * a[4] - a[1] * a[3]) / d,
    ];
    Some(inv)
}

// ---------------------------------------------------------------------------
// Homography
// ---------------------------------------------------------------------------

/// Method used to estimate a homography, matching OpenCV's `findHomography`
/// method flags (`0` = least squares, `RANSAC = 8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum HomographyMethod {
    /// Least-squares DLT over all correspondences (method `0`).
    AllPoints = 0,
    /// RANSAC (`RANSAC = 8`).
    Ransac = 8,
}

impl HomographyMethod {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<HomographyMethod> for i32 {
    #[inline]
    fn from(v: HomographyMethod) -> i32 {
        v as i32
    }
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
        a[r0 * 8] = -x;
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

/// Method used to estimate the fundamental matrix, matching OpenCV's
/// `findFundamentalMat` method flags (`FM_8POINT = 2`, `FM_RANSAC = 8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum FundamentalMethod {
    /// Least-squares 8-point algorithm over all correspondences (`FM_8POINT`).
    AllPoints = 2,
    /// RANSAC (`FM_RANSAC`).
    Ransac = 8,
}

impl FundamentalMethod {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<FundamentalMethod> for i32 {
    #[inline]
    fn from(v: FundamentalMethod) -> i32 {
        v as i32
    }
}

/// Build the 8-point constraint matrix `A` (`n x 9`) for the given pairs.
fn fundamental_constraints(src: &[Point2d], dst: &[Point2d]) -> Vec<f64> {
    let n = src.len();
    let mut a = vec![0.0; n * 9];
    for i in 0..n {
        let (x, y) = (src[i].x, src[i].y);
        let (xp, yp) = (dst[i].x, dst[i].y);
        a[i * 9] = x * xp;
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
// Rodrigues rotation vector <-> rotation matrix
// ---------------------------------------------------------------------------

/// Build the 3x3 rotation matrix from a rotation vector using the Rodrigues
/// formula: `R = I cosθ + (1 - cosθ) k kᵀ + sinθ [k]_x`.
fn rodrigues_matrix(r: &[f64; 3]) -> [f64; 9] {
    let theta = norm3(r);
    if theta < 1e-12 {
        // Small-angle first-order expansion: R ≈ I + [r]_x.
        let k = skew3(r);
        return [
            1.0 + k[0], k[1], k[2],
            k[3], 1.0 + k[4], k[5],
            k[6], k[7], 1.0 + k[8],
        ];
    }
    let k = [r[0] / theta, r[1] / theta, r[2] / theta];
    let sk = skew3(&k);
    let c = theta.cos();
    let s = theta.sin();
    let one_m_c = 1.0 - c;
    let mut out = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            let kdot = k[i] * k[j];
            out[i * 3 + j] = if i == j { c } else { 0.0 } + one_m_c * kdot + s * sk[i * 3 + j];
        }
    }
    out
}

/// Recover the rotation vector (axis-angle) from a 3x3 rotation matrix.
fn matrix_to_rvec(r: &[f64; 9]) -> [f64; 3] {
    let trace = r[0] + r[4] + r[8];
    let cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0);
    let theta = cos_theta.acos();
    if theta < 1e-12 {
        // Small-angle: the skew part of R directly gives the rotation vector.
        return [r[7] - r[5], r[2] - r[6], r[3] - r[1]];
    }
    let sin_theta = theta.sin();
    let mut k = [
        (r[7] - r[5]) / (2.0 * sin_theta),
        (r[2] - r[6]) / (2.0 * sin_theta),
        (r[3] - r[1]) / (2.0 * sin_theta),
    ];
    let n = norm3(&k);
    if n > 1e-12 {
        k = [k[0] / n, k[1] / n, k[2] / n];
    }
    [k[0] * theta, k[1] * theta, k[2] * theta]
}

/// Convert between a rotation vector and a rotation matrix, matching OpenCV's
/// `cv::Rodrigues`.
///
/// * If `src` is a `3 x 1` (or `1 x 3`) rotation vector, the output is the
///   `3 x 3` rotation matrix. If `src` is a `3 x 3` rotation matrix, the
///   output is the `3 x 1` rotation vector.
/// * `jacobian`, when `Some`, is filled with the finite-difference Jacobian:
///   `9 x 3` for a vector-to-matrix conversion, `3 x 9` for a
///   matrix-to-vector conversion. The caller must supply a matrix of the
///   matching size.
pub fn rodrigues(
    src: &Mat<f64>,
    jacobian: Option<&mut Mat<f64>>,
) -> CvResult<Mat<f64>> {
    match (src.rows(), src.cols()) {
        (3, 1) | (1, 3) => {
            let r = mat_vec_to_arr(src)?;
            let rmat = rodrigues_matrix(&r);
            if let Some(j) = jacobian {
                if j.rows() != 9 || j.cols() != 3 {
                    return Err(CvError::with_code(
                        ErrorCode::BadSize,
                        "jacobian must be 9x3 for a rotation vector input",
                    ));
                }
                let h = 1e-6;
                for col in 0..3 {
                    let mut rp = r;
                    let mut rm = r;
                    rp[col] += h;
                    rm[col] -= h;
                    let rp_m = rodrigues_matrix(&rp);
                    let rm_m = rodrigues_matrix(&rm);
                    for row in 0..9 {
                        *j.at_mut(row, col, 0) = (rp_m[row] - rm_m[row]) / (2.0 * h);
                    }
                }
            }
            Mat::from_slice(3, 3, 1, rmat.to_vec())
        }
        (3, 3) => {
            let arr = mat3_to_arr(src)?;
            let rvec = matrix_to_rvec(&arr);
            if let Some(j) = jacobian {
                if j.rows() != 3 || j.cols() != 9 {
                    return Err(CvError::with_code(
                        ErrorCode::BadSize,
                        "jacobian must be 3x9 for a rotation matrix input",
                    ));
                }
                let h = 1e-6;
                for col in 0..9 {
                    let mut rp = arr;
                    let mut rm = arr;
                    rp[col] += h;
                    rm[col] -= h;
                    let vp = matrix_to_rvec(&rp);
                    let vm = matrix_to_rvec(&rm);
                    for row in 0..3 {
                        *j.at_mut(row, col, 0) = (vp[row] - vm[row]) / (2.0 * h);
                    }
                }
            }
            Mat::from_slice(3, 1, 1, rvec.to_vec())
        }
        _ => Err(CvError::with_code(
            ErrorCode::BadSize,
            "src must be 3x1, 1x3 or 3x3",
        )),
    }
}

// ---------------------------------------------------------------------------
// Project 3D object points
// ---------------------------------------------------------------------------

/// Read an `N x 3` object-point matrix into a slice of 3D points.
fn read_object_points(m: &Mat<f64>) -> CvResult<Vec<[f64; 3]>> {
    if m.cols() != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "object points must be Nx3",
        ));
    }
    Ok((0..m.rows())
        .map(|i| [m.at(i, 0, 0), m.at(i, 1, 0), m.at(i, 2, 0)])
        .collect())
}

/// Read an `N x 2` image-point matrix into a slice of 2D points.
fn read_image_points(m: &Mat<f64>) -> CvResult<Vec<Point2d>> {
    if m.cols() != 2 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "image points must be Nx2",
        ));
    }
    Ok((0..m.rows())
        .map(|i| Point2d::new(m.at(i, 0, 0), m.at(i, 1, 0)))
        .collect())
}

/// Project 3D object points into the image, applying the radial and
/// tangential distortion model.
///
/// `object_points` is `N x 3`, `rvec`/`tvec` are the `3 x 1` rotation vector
/// and translation, `camera_matrix` is the `3 x 3` intrinsics and
/// `dist_coeffs` is the `[k1, k2, p1, p2, k3]` distortion vector. The output
/// is `N x 2` image points.
pub fn project_points(
    object_points: &Mat<f64>,
    rvec: &Mat<f64>,
    tvec: &Mat<f64>,
    camera_matrix: &Mat<f64>,
    dist_coeffs: &Mat<f64>,
) -> CvResult<Mat<f64>> {
    let world = read_object_points(object_points)?;
    let r = mat_vec_to_arr(rvec)?;
    let t = mat_vec_to_arr(tvec)?;
    let k = mat3_to_arr(camera_matrix)?;
    let (k1, k2, p1, p2, k3) = read_distortion(dist_coeffs)?;
    if k[0].abs() < 1e-12 || k[4].abs() < 1e-12 {
        return Err(CvError::with_code(
            ErrorCode::BadScalar,
            "zero focal length",
        ));
    }
    let rot = rodrigues_matrix(&r);
    let n = world.len();
    let mut out = Vec::with_capacity(2 * n);
    for x in &world {
        let xc = mat_vec3(&rot, x);
        let z = xc[2] + t[2];
        let z = if z.abs() < 1e-12 {
            f64::copysign(1e-12, z)
        } else {
            z
        };
        let xn = (xc[0] + t[0]) / z;
        let yn = (xc[1] + t[1]) / z;
        let (xd, yd) = distort_normalized(xn, yn, k1, k2, p1, p2, k3);
        let u = k[0] * xd + k[1] * yd + k[2];
        let v = k[4] * yd + k[5];
        out.push(u);
        out.push(v);
    }
    Mat::from_slice(n, 2, 1, out)
}

// ---------------------------------------------------------------------------
// Perspective-n-Point
// ---------------------------------------------------------------------------

/// Pose estimate: rotation vector `r` and translation `t`.
struct Pose {
    r: [f64; 3],
    t: [f64; 3],
}

/// Gauss-Newton refinement of a pose against undistorted image points.
///
/// The six parameters are the rotation vector followed by the translation.
/// The Jacobian is built analytically: `dXc/dr = -[Xc]_x`, `dXc/dt = I`,
/// composed with the perspective and intrinsics derivatives.
fn solve_pnp_iterative(
    world: &[[f64; 3]],
    img: &[Point2d],
    k: &[f64; 9],
    init: Option<Pose>,
) -> CvResult<Pose> {
    let n = world.len();
    if n < 4 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "at least 4 object points required",
        ));
    }

    let mut pose = match init {
        Some(p) => p,
        None => {
            let mut cx = 0.0;
            let mut cy = 0.0;
            for p in img {
                cx += p.x;
                cy += p.y;
            }
            cx /= n as f64;
            cy /= n as f64;
            let mut ox = 0.0;
            let mut oy = 0.0;
            let mut oz = 0.0;
            for w in world {
                ox += w[0];
                oy += w[1];
                oz += w[2];
            }
            ox /= n as f64;
            oy /= n as f64;
            oz /= n as f64;
            let obj_scale = world
                .iter()
                .map(|w| {
                    ((w[0] - ox).powi(2) + (w[1] - oy).powi(2) + (w[2] - oz).powi(2)).sqrt()
                })
                .fold(0.0, f64::max);
            let img_spread = img
                .iter()
                .map(|p| ((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt())
                .fold(0.0, f64::max);
            let focal = (k[0] + k[4]) * 0.5;
            let depth = if img_spread > 1e-6 {
                focal * obj_scale / img_spread
            } else {
                1.0
            };
            Pose {
                r: [0.0; 3],
                t: [0.0, 0.0, depth.max(0.1)],
            }
        }
    };

    for _ in 0..60 {
        let rot = rodrigues_matrix(&pose.r);
        let mut a = vec![0.0; 2 * n * 6];
        let mut b = vec![0.0; 2 * n];
        for i in 0..n {
            let xc = mat_vec3(&rot, &world[i]);
            let z = xc[2] + pose.t[2];
            let zc = if z.abs() < 1e-12 {
                f64::copysign(1e-12, z)
            } else {
                z
            };
            let x = (xc[0] + pose.t[0]) / zc;
            let y = (xc[1] + pose.t[1]) / zc;
            let (pu, pv) = (k[0] * x + k[1] * y + k[2], k[4] * y + k[5]);
            b[2 * i] = img[i].x - pu;
            b[2 * i + 1] = img[i].y - pv;

            let gx = [1.0 / zc, 0.0, -(xc[0] + pose.t[0]) / zc.powi(2)];
            let gy = [0.0, 1.0, -(xc[1] + pose.t[1]) / zc.powi(2)];
            let xcv = [xc[0] + pose.t[0], xc[1] + pose.t[1], xc[2] + pose.t[2]];
            let sk = skew3(&xcv);
            for col in 0..3 {
                let dxdr = -(gx[0] * sk[col] + gx[1] * sk[3 + col] + gx[2] * sk[6 + col]);
                let dydr = -(gy[0] * sk[col] + gy[1] * sk[3 + col] + gy[2] * sk[6 + col]);
                a[2 * i * 6 + col] = k[0] * dxdr + k[1] * dydr;
                a[(2 * i + 1) * 6 + col] = k[4] * dydr;
                a[2 * i * 6 + 3 + col] = k[0] * gx[col] + k[1] * gy[col];
                a[(2 * i + 1) * 6 + 3 + col] = k[4] * gy[col];
            }
        }

        // Normal equations with a small Levenberg-Marquardt damping term.
        let mut ata = vec![0.0; 36];
        let mut atb = vec![0.0; 6];
        for i in 0..2 * n {
            for p in 0..6 {
                atb[p] += a[i * 6 + p] * b[i];
                for q in 0..6 {
                    ata[p * 6 + q] += a[i * 6 + p] * a[i * 6 + q];
                }
            }
        }
        for p in 0..6 {
            ata[p * 6 + p] += 1e-4;
        }
        let delta = solve_lu(&ata, 6, &atb)?;
        pose.r[0] += delta[0];
        pose.r[1] += delta[1];
        pose.r[2] += delta[2];
        pose.t[0] += delta[3];
        pose.t[1] += delta[4];
        pose.t[2] += delta[5];
        if delta.iter().map(|d| d.abs()).fold(0.0, f64::max) < 1e-9 {
            break;
        }
    }
    Ok(pose)
}

/// EPnP pose estimation entry point.
///
/// The full EPnP control-point subspace and beta-hypothesis stage are not
/// implemented in this port; this method currently runs the same Gauss-Newton
/// iterative solver with an automatic initialization, so it returns a valid
/// pose for non-degenerate point configurations.
fn solve_pnp_epnp(
    world: &[[f64; 3]],
    img: &[Point2d],
    k: &[f64; 9],
) -> CvResult<Pose> {
    solve_pnp_iterative(world, img, k, None)
}

/// Method used to solve the Perspective-n-Point problem, matching OpenCV's
/// `SolvePnPMethod` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum SolvePnpMethod {
    /// Non-linear Gauss-Newton refinement (`SOLVEPNP_ITERATIVE`).
    Iterative = 0,
    /// EPnP entry point (`SOLVEPNP_EPNP`); in this port the control-point
    /// subspace and beta-hypothesis stage are approximated by the Gauss-Newton
    /// iterative solver with an automatic initialization.
    Epnp = 1,
    /// Perspective-three-point (`SOLVEPNP_P3P`) — not implemented in this port.
    P3p = 2,
    /// Direct least-squares (`SOLVEPNP_DLS`) — not implemented in this port.
    Dls = 3,
    /// Uncertainty-weighted n-point (`SOLVEPNP_UPNP`) — not implemented in this port.
    Upnp = 4,
    /// Approximate P3P (`SOLVEPNP_AP3P`) — not implemented in this port.
    Ap3p = 5,
    /// ITERATIVE pose from a planar target (`SOLVEPNP_IPPE`) — not implemented in this port.
    Ippe = 6,
    /// ITERATIVE pose from a square planar target (`SOLVEPNP_IPPE_SQUARE`) — not implemented.
    IppeSquare = 7,
    /// Sequential quadratic PnP (`SOLVEPNP_SQPNP`) — not implemented in this port.
    SqPnp = 8,
}

impl SolvePnpMethod {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<SolvePnpMethod> for i32 {
    #[inline]
    fn from(v: SolvePnpMethod) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for SolvePnpMethod {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(SolvePnpMethod::Iterative),
            1 => Ok(SolvePnpMethod::Epnp),
            2 => Ok(SolvePnpMethod::P3p),
            3 => Ok(SolvePnpMethod::Dls),
            4 => Ok(SolvePnpMethod::Upnp),
            5 => Ok(SolvePnpMethod::Ap3p),
            6 => Ok(SolvePnpMethod::Ippe),
            7 => Ok(SolvePnpMethod::IppeSquare),
            8 => Ok(SolvePnpMethod::SqPnp),
            other => Err(other),
        }
    }
}

/// Estimate the object pose (`rvec`, `tvec`) from 3D object points and their
/// 2D image projections, matching OpenCV's `cv::solvePnP`.
///
/// * `object_points` — `N x 3` 3D object points
/// * `image_points` — `N x 2` corresponding image points
/// * `camera_matrix` — `3 x 3` intrinsics
/// * `dist_coeffs` — `[k1, k2, p1, p2, k3]` distortion vector
/// * `use_extrinsic_guess` — reserved; this port has no external pose guess,
///   so the automatic initialization is used when no internal seed exists
/// * `flags` — solver method; only [`SolvePnpMethod::Iterative`] and
///   [`SolvePnpMethod::Epnp`] are implemented, the rest return
///   [`ErrorCode::NotImplemented`]
pub fn solve_pnp(
    object_points: &Mat<f64>,
    image_points: &Mat<f64>,
    camera_matrix: &Mat<f64>,
    dist_coeffs: &Mat<f64>,
    use_extrinsic_guess: bool,
    flags: SolvePnpMethod,
) -> CvResult<(Mat<f64>, Mat<f64>)> {
    let world = read_object_points(object_points)?;
    let img_raw = read_image_points(image_points)?;
    let k = mat3_to_arr(camera_matrix)?;
    if world.len() != img_raw.len() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "object and image point counts differ",
        ));
    }
    // Undistort the image points before optimizing against the linear model.
    let img = undistort_points(&img_raw, camera_matrix, dist_coeffs)?;
    let _ = use_extrinsic_guess;

    let pose = match flags {
        SolvePnpMethod::Iterative => solve_pnp_iterative(&world, &img, &k, None)?,
        SolvePnpMethod::Epnp => solve_pnp_epnp(&world, &img, &k)?,
        _ => {
            return Err(CvError::with_code(
                ErrorCode::NotImplemented,
                "the requested PnP method is not implemented in this port",
            ))
        }
    };

    let rvec = Mat::from_slice(3, 1, 1, pose.r.to_vec())?;
    let tvec = Mat::from_slice(3, 1, 1, pose.t.to_vec())?;
    Ok((rvec, tvec))
}

// ---------------------------------------------------------------------------
// Essential matrix and pose recovery
// ---------------------------------------------------------------------------

/// Normalize image points to camera rays: `K^{-1} [u, v, 1]^T`.
fn normalize_rays(k: &[f64; 9], pts: &[Point2d]) -> CvResult<Vec<(f64, f64)>> {
    let ki = invert3(k).ok_or_else(|| {
        CvError::with_code(ErrorCode::BadScalar, "singular camera matrix")
    })?;
    Ok(pts
        .iter()
        .map(|p| {
            let w = ki[6] * p.x + ki[7] * p.y + ki[8];
            let x = (ki[0] * p.x + ki[1] * p.y + ki[2]) / w;
            let y = (ki[3] * p.x + ki[4] * p.y + ki[5]) / w;
            (x, y)
        })
        .collect())
}

/// Compute the essential matrix from two calibrated views, matching OpenCV's
/// `cv::findEssentialMat`.
///
/// The fundamental matrix is estimated from the image correspondences and
/// converted to the essential matrix by `E = Kᵀ F K`; the rank-2 constraint
/// inherited from `F` is preserved by the intrinsics mapping. The returned
/// mask is an `N x 1` `Mat<u8>` with `255` for inliers and `0` otherwise.
///
/// * `points1`, `points2` — matched `N x 2` image points
/// * `camera_matrix` — shared `3 x 3` intrinsics
/// * `method` — least-squares over all points, or RANSAC
/// * `prob` — reserved RANSAC confidence; this port uses a fixed iteration count
/// * `threshold` — epipolar distance used to mark inliers under RANSAC
pub fn find_essential_mat(
    points1: &Mat<f64>,
    points2: &Mat<f64>,
    camera_matrix: &Mat<f64>,
    method: FundamentalMethod,
    prob: f64,
    threshold: f64,
) -> CvResult<(Mat<f64>, Mat<u8>)> {
    let p1 = read_image_points(points1)?;
    let p2 = read_image_points(points2)?;
    if p1.len() != p2.len() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "point counts differ",
        ));
    }
    let k = mat3_to_arr(camera_matrix)?;
    let _ = prob;

    let f = match method {
        FundamentalMethod::AllPoints => fundamental_all(&p1, &p2),
        FundamentalMethod::Ransac => fundamental_ransac(&p1, &p2, threshold, 1000),
    }?;

    // E = K^T F K
    let farr = mat3_to_arr(&f)?;
    let fk = matmul3(&farr, &k);
    let earr = matmul3(&transpose3(&k), &fk);
    let e = Mat::from_slice(3, 3, 1, earr.to_vec())?;

    let n = p1.len();
    let mut mask = Mat::<u8>::zeros(n, 1, 1);
    for i in 0..n {
        if epipolar_error(&f, p1[i], p2[i]) < threshold {
            *mask.at_mut(i, 0, 0) = 255;
        }
    }
    Ok((e, mask))
}

/// Triangulate one normalized-ray correspondence against `P1 = K[I|0]` and
/// `P2 = K[R|t]`, returning the 3D point in the first camera frame.
fn triangulate_one(
    p1: &(f64, f64),
    p2: &(f64, f64),
    k: &[f64; 9],
    rot: &[f64; 9],
    t: &[f64; 3],
) -> CvResult<[f64; 3]> {
    let mut p1m = [0.0; 12];
    let mut p2m = [0.0; 12];
    for row in 0..3 {
        for col in 0..3 {
            p1m[row * 4 + col] = k[row * 3 + col];
            p2m[row * 4 + col] = k[row * 3] * rot[col]
                + k[row * 3 + 1] * rot[3 + col]
                + k[row * 3 + 2] * rot[6 + col];
        }
        p2m[row * 4 + 3] = k[row * 3] * t[0] + k[row * 3 + 1] * t[1] + k[row * 3 + 2] * t[2];
    }

    let mut a = [0.0; 16];
    for c in 0..4 {
        a[c] = p1m[c] - p1.0 * p1m[8 + c];
        a[4 + c] = p1m[4 + c] - p1.1 * p1m[8 + c];
        a[8 + c] = p2m[c] - p2.0 * p2m[8 + c];
        a[12 + c] = p2m[4 + c] - p2.1 * p2m[8 + c];
    }
    let x = null_space(&a, 4, 4)?;
    let w = x[3];
    let w = if w.abs() < 1e-15 {
        f64::copysign(1e-15, w)
    } else {
        w
    };
    Ok([x[0] / w, x[1] / w, x[2] / w])
}

/// Recover the camera pose (`R`, `t`) and an inlier count from an essential
/// matrix, matching OpenCV's `cv::recoverPose`.
///
/// The essential matrix is decomposed into the four `(R, t)` candidates; each
/// candidate is scored by triangulating the correspondences and counting
/// points with positive depth in both views. The best candidate is returned,
/// with `t` normalized to unit length.
pub fn recover_pose(
    e: &Mat<f64>,
    points1: &Mat<f64>,
    points2: &Mat<f64>,
    camera_matrix: &Mat<f64>,
) -> CvResult<(Mat<f64>, Mat<f64>, i32)> {
    let p1 = read_image_points(points1)?;
    let p2 = read_image_points(points2)?;
    if p1.len() != p2.len() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "point counts differ",
        ));
    }
    let k = mat3_to_arr(camera_matrix)?;
    let r1 = normalize_rays(&k, &p1)?;
    let r2 = normalize_rays(&k, &p2)?;
    let earr = mat3_to_arr(e)?;

    let (u, _, v) = svd3(&earr);
    let w: [f64; 9] = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let wt = transpose3(&w);
    let vt = transpose3(&v);

    let r_a = matmul3(&matmul3(&u, &w), &vt);
    let r_b = matmul3(&matmul3(&u, &wt), &vt);
    let t_dir = [u[2], u[5], u[8]];

    let mut best_count = -1;
    let mut best_rot = identity3();
    let mut best_t = [0.0; 3];

    for rot in [r_a, r_b] {
        let mut rot = rot;
        fix_rotation_det(&mut rot);
        for sign in [1.0, -1.0] {
            let t = [sign * t_dir[0], sign * t_dir[1], sign * t_dir[2]];
            let mut count = 0;
            for i in 0..r1.len() {
                if let Ok(x) = triangulate_one(&r1[i], &r2[i], &k, &rot, &t) {
                    let xc2 = mat_vec3(&rot, &x);
                    let z2 = xc2[2] + t[2];
                    if x[2] > 0.1 && z2 > 0.1 {
                        count += 1;
                    }
                }
            }
            if count > best_count {
                best_count = count;
                best_rot = rot;
                best_t = t;
            }
        }
    }

    let t_norm = norm3(&best_t);
    if t_norm > 1e-12 {
        best_t = [best_t[0] / t_norm, best_t[1] / t_norm, best_t[2] / t_norm];
    }
    let r_mat = Mat::from_slice(3, 3, 1, best_rot.to_vec())?;
    let t_mat = Mat::from_slice(3, 1, 1, best_t.to_vec())?;
    Ok((r_mat, t_mat, best_count.max(0)))
}

// ---------------------------------------------------------------------------
// Stereo rectification
// ---------------------------------------------------------------------------

/// Compute the rectification transforms, projection matrices and disparity-depth
/// matrix for a stereo pair, matching OpenCV's `cv::stereoRectify`.
///
/// * `camera_matrix1`, `camera_matrix2` — `3 x 3` intrinsics of the two cameras
/// * `dist_coeffs1`, `dist_coeffs2` — distortion vectors (accepted for
///   signature compatibility; this simplified port does not refit the principal
///   points from the undistorted image corners)
/// * `image_size` — size of the input images
/// * `r` — `3 x 3` relative rotation from camera 2 to camera 1
/// * `t` — `3 x 1` relative translation in the camera 1 frame
///
/// Returns `(R1, R2, P1, P2, Q)`: the two `3 x 3` rectifying rotations, the
/// two `3 x 4` projection matrices and the `4 x 4` disparity-depth matrix.
pub fn stereo_rectify(
    camera_matrix1: &Mat<f64>,
    dist_coeffs1: &Mat<f64>,
    camera_matrix2: &Mat<f64>,
    dist_coeffs2: &Mat<f64>,
    image_size: Size2i,
    r: &Mat<f64>,
    t: &Mat<f64>,
) -> CvResult<(Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>)> {
    let rot_rel = mat3_to_arr(r)?;
    let t_rel = mat_vec_to_arr(t)?;
    let k1 = mat3_to_arr(camera_matrix1)?;
    let k2 = mat3_to_arr(camera_matrix2)?;
    // Distortion vectors are read for compatibility; corner-based principal
    // point refitting is omitted in this simplified port.
    let _ = dist_coeffs1.total();
    let _ = dist_coeffs2.total();

    // Average the two orientations: R_half = Rodrigues(-0.5 * rvec(R)).
    let om = matrix_to_rvec(&rot_rel);
    let om_half = [-0.5 * om[0], -0.5 * om[1], -0.5 * om[2]];
    let r_r = rodrigues_matrix(&om_half);
    let t_avg = mat_vec3(&r_r, &t_rel);

    let idx = if t_avg[0].abs() > t_avg[1].abs() { 0 } else { 1 };
    let c = t_avg[idx];
    let nt = norm3(&t_avg);
    if nt < 1e-12 {
        return Err(CvError::with_code(
            ErrorCode::BadScalar,
            "degenerate baseline (zero translation)",
        ));
    }
    let mut uu = [0.0; 3];
    uu[idx] = if c > 0.0 { 1.0 } else { -1.0 };
    let ww = cross3(&t_avg, &uu);
    let nw = norm3(&ww);
    let w_r = if nw > 1e-12 {
        let scale = (c.abs() / nt).acos() / nw;
        rodrigues_matrix(&[ww[0] * scale, ww[1] * scale, ww[2] * scale])
    } else {
        identity3()
    };

    let r1 = matmul3(&w_r, &transpose3(&r_r));
    let r2 = matmul3(&w_r, &r_r);
    let t_rect = mat_vec3(&r2, &t_rel);
    let t_idx = t_rect[idx];
    if t_idx.abs() < 1e-12 {
        return Err(CvError::with_code(
            ErrorCode::BadScalar,
            "rectified baseline vanishes",
        ));
    }

    let fc = (k1[(idx ^ 1) * 3 + (idx ^ 1)] + k2[(idx ^ 1) * 3 + (idx ^ 1)]) * 0.5;
    let nx = image_size.width as f64;
    let ny = image_size.height as f64;
    let cc = [(nx - 1.0) / 2.0, (ny - 1.0) / 2.0];

    let p1 = vec![
        fc, 0.0, cc[0], 0.0,
        0.0, fc, cc[1], 0.0,
        0.0, 0.0, 1.0, 0.0,
    ];
    let mut p2 = vec![
        fc, 0.0, cc[0], 0.0,
        0.0, fc, cc[1], 0.0,
        0.0, 0.0, 1.0, t_idx * fc,
    ];
    p2[idx * 4 + 3] = t_idx * fc;

    // Both projections share the image-center principal point in this
    // simplified port, so the disparity-to-depth Q element `(cx - cx') / Tx`
    // degenerates to zero.
    let cc_diff = 0.0;
    let q = vec![
        1.0, 0.0, 0.0, -cc[0],
        0.0, 1.0, 0.0, -cc[1],
        0.0, 0.0, 0.0, fc,
        0.0, 0.0, -1.0 / t_idx, cc_diff / t_idx,
    ];

    let r1_mat = Mat::from_slice(3, 3, 1, r1.to_vec())?;
    let r2_mat = Mat::from_slice(3, 3, 1, r2.to_vec())?;
    let p1_mat = Mat::from_slice(3, 4, 1, p1)?;
    let p2_mat = Mat::from_slice(3, 4, 1, p2)?;
    let q_mat = Mat::from_slice(4, 4, 1, q)?;
    Ok((r1_mat, r2_mat, p1_mat, p2_mat, q_mat))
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

    /// Build the shared 3x3 intrinsics used by the new-pose tests.
    fn shared_k() -> Mat<f64> {
        Mat::from_slice(
            3,
            3,
            1,
            vec![800.0, 0.0, 320.0, 0.0, 800.0, 240.0, 0.0, 0.0, 1.0],
        )
        .unwrap()
    }

    #[test]
    fn rodrigues_round_trip_and_valid_rotation() {
        let r_true = [0.12, -0.21, 0.08];
        let rvec = Mat::from_slice(3, 1, 1, r_true.to_vec()).unwrap();
        let rmat = rodrigues(&rvec, None).unwrap();
        let arr = [
            rmat.at(0, 0, 0),
            rmat.at(0, 1, 0),
            rmat.at(0, 2, 0),
            rmat.at(1, 0, 0),
            rmat.at(1, 1, 0),
            rmat.at(1, 2, 0),
            rmat.at(2, 0, 0),
            rmat.at(2, 1, 0),
            rmat.at(2, 2, 0),
        ];
        let rt = transpose3(&arr);
        let rr = matmul3(&arr, &rt);
        for i in 0..3 {
            assert!((rr[i * 3 + i] - 1.0).abs() < 1e-8, "RR^T diagonal");
        }
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    assert!(rr[i * 3 + j].abs() < 1e-8, "RR^T off-diagonal");
                }
            }
        }
        assert!(det3(&arr) > 0.99, "det(R) = {}", det3(&arr));

        let rvec_back = rodrigues(&rmat, None).unwrap();
        let back = [
            rvec_back.at(0, 0, 0),
            rvec_back.at(1, 0, 0),
            rvec_back.at(2, 0, 0),
        ];
        for i in 0..3 {
            assert!((back[i] - r_true[i]).abs() < 1e-6, "rvec component {}", i);
        }

        // Forward Jacobian is populated and non-trivial.
        let mut jac = Mat::<f64>::zeros(9, 3, 1);
        let _ = rodrigues(&rvec, Some(&mut jac)).unwrap();
        let jac_norm = jac.as_slice().iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(jac_norm > 1e-6, "jacobian norm {}", jac_norm);
    }

    #[test]
    fn project_points_matches_direct_projection() {
        let k = shared_k();
        let r_true = [0.05, -0.1, 0.08];
        let t_true = [0.1, -0.05, 5.0];
        let rvec = Mat::from_slice(3, 1, 1, r_true.to_vec()).unwrap();
        let tvec = Mat::from_slice(3, 1, 1, t_true.to_vec()).unwrap();
        let dist = Mat::from_slice(5, 1, 1, vec![0.0; 5]).unwrap();
        let world = vec![[1.0, 0.5, 0.0], [-0.8, 0.2, 0.3], [0.3, -0.6, -0.2]];
        let wmat = Mat::from_slice(3, 3, 1, {
            let mut v = Vec::new();
            for w in &world {
                v.push(w[0]);
                v.push(w[1]);
                v.push(w[2]);
            }
            v
        })
        .unwrap();
        let proj = project_points(&wmat, &rvec, &tvec, &k, &dist).unwrap();

        let rot = rodrigues_matrix(&r_true);
        for (i, w) in world.iter().enumerate() {
            let xc = mat_vec3(&rot, w);
            let z = xc[2] + t_true[2];
            let u = 800.0 * (xc[0] + t_true[0]) / z + 320.0;
            let v = 800.0 * (xc[1] + t_true[1]) / z + 240.0;
            assert!((proj.at(i, 0, 0) - u).abs() < 1e-6, "u point {}", i);
            assert!((proj.at(i, 1, 0) - v).abs() < 1e-6, "v point {}", i);
        }
    }

    #[test]
    fn solve_pnp_recovers_known_pose() {
        let k = shared_k();
        let r_true = [0.08, -0.15, 0.1];
        let t_true = [0.15, -0.08, 5.5];
        let r_true_mat = rodrigues_matrix(&r_true);

        let world: Vec<[f64; 3]> = (0..12)
            .map(|i| {
                let x = ((i % 4) as f64 - 1.5) * 0.5;
                let y = ((i / 4) as f64 - 1.0) * 0.5;
                let z = ((i % 3) as f64 - 1.0) * 0.3;
                [x, y, z]
            })
            .collect();
        let mut img = Vec::new();
        for w in &world {
            let xc = mat_vec3(&r_true_mat, w);
            let z = xc[2] + t_true[2];
            img.push(Point2d::new(
                800.0 * (xc[0] + t_true[0]) / z + 320.0,
                800.0 * (xc[1] + t_true[1]) / z + 240.0,
            ));
        }
        let wmat = Mat::from_slice(world.len(), 3, 1, {
            let mut v = Vec::new();
            for w in &world {
                v.extend_from_slice(w);
            }
            v
        })
        .unwrap();
        let imat = Mat::from_slice(img.len(), 2, 1, {
            let mut v = Vec::new();
            for p in &img {
                v.push(p.x);
                v.push(p.y);
            }
            v
        })
        .unwrap();
        let dist = Mat::from_slice(5, 1, 1, vec![0.0; 5]).unwrap();

        for method in [SolvePnpMethod::Iterative, SolvePnpMethod::Epnp] {
            let (rvec, tvec) = solve_pnp(&wmat, &imat, &k, &dist, false, method).unwrap();
            let r = [rvec.at(0, 0, 0), rvec.at(1, 0, 0), rvec.at(2, 0, 0)];
            let t = [tvec.at(0, 0, 0), tvec.at(1, 0, 0), tvec.at(2, 0, 0)];
            let rot = rodrigues_matrix(&r);
            let r_err = (0..9)
                .map(|i| (rot[i] - r_true_mat[i]).abs())
                .fold(0.0, f64::max);
            assert!(r_err < 1e-3, "{:?} rotation error {}", method, r_err);
            let t_err = ((t[0] - t_true[0]).powi(2)
                + (t[1] - t_true[1]).powi(2)
                + (t[2] - t_true[2]).powi(2))
            .sqrt();
            assert!(t_err < 1e-2, "{:?} translation error {}", method, t_err);
        }

        // Unsupported methods must report NotImplemented.
        assert!(solve_pnp(&wmat, &imat, &k, &dist, false, SolvePnpMethod::P3p).is_err());
    }

    #[test]
    fn essential_matrix_satisfies_epipolar_constraint() {
        let k = shared_k();
        let r_mat = Mat::from_slice(
            3,
            3,
            1,
            vec![0.9848, -0.1736, 0.0, 0.1736, 0.9848, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let t = [0.3, -0.1, 1.5];

        let mut p2 = Mat::<f64>::zeros(3, 4, 1);
        for row in 0..3 {
            for col in 0..3 {
                let mut s = 0.0;
                for kk in 0..3 {
                    s += k.at(row, kk, 0) * r_mat.at(kk, col, 0);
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
            let x = p.at(0, 0, 0) * w[0] + p.at(0, 1, 0) * w[1] + p.at(0, 2, 0) * w[2] + p.at(0, 3, 0);
            let y = p.at(1, 0, 0) * w[0] + p.at(1, 1, 0) * w[1] + p.at(1, 2, 0) * w[2] + p.at(1, 3, 0);
            let z = p.at(2, 0, 0) * w[0] + p.at(2, 1, 0) * w[1] + p.at(2, 2, 0) * w[2] + p.at(2, 3, 0);
            Point2d::new(x / z, y / z)
        };
        let p1_pts: Vec<Point2d> = world.iter().map(|&w| project(&p1, w)).collect();
        let p2_pts: Vec<Point2d> = world.iter().map(|&w| project(&p2, w)).collect();

        let p1_mat = Mat::from_slice(p1_pts.len(), 2, 1, {
            let mut v = Vec::new();
            for p in &p1_pts {
                v.push(p.x);
                v.push(p.y);
            }
            v
        })
        .unwrap();
        let p2_mat = Mat::from_slice(p2_pts.len(), 2, 1, {
            let mut v = Vec::new();
            for p in &p2_pts {
                v.push(p.x);
                v.push(p.y);
            }
            v
        })
        .unwrap();

        let k_arr = mat3_to_arr(&k).unwrap();
        let rays1 = normalize_rays(&k_arr, &p1_pts).unwrap();
        let rays2 = normalize_rays(&k_arr, &p2_pts).unwrap();

        for method in [FundamentalMethod::AllPoints, FundamentalMethod::Ransac] {
            let (e, mask) =
                find_essential_mat(&p1_mat, &p2_mat, &k, method, 0.99, 1.0).unwrap();
            assert_eq!(mask.rows(), world.len());
            for i in 0..world.len() {
                let a = Point2d::new(rays1[i].0, rays1[i].1);
                let b = Point2d::new(rays2[i].0, rays2[i].1);
                let residual = epipolar_error(&e, a, b);
                assert!(residual < 1e-8, "{:?} residual {}", method, residual);
            }
        }
    }

    #[test]
    fn recover_pose_finds_valid_pose() {
        let k = shared_k();
        let r_arr = [
            0.9848, -0.1736, 0.0,
            0.1736, 0.9848, 0.0,
            0.0, 0.0, 1.0,
        ];
        let t = [0.3, -0.1, 1.5];
        let tx = skew3(&t);
        let e_arr = matmul3(&tx, &r_arr);
        let e = Mat::from_slice(3, 3, 1, e_arr.to_vec()).unwrap();

        let p2 = Mat::from_slice(
            3,
            4,
            1,
            vec![
                r_arr[0], r_arr[1], r_arr[2], t[0],
                r_arr[3], r_arr[4], r_arr[5], t[1],
                r_arr[6], r_arr[7], r_arr[8], t[2],
            ],
        )
        .unwrap();
        let p1 = Mat::from_slice(
            3,
            4,
            1,
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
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
            let x = p.at(0, 0, 0) * w[0] + p.at(0, 1, 0) * w[1] + p.at(0, 2, 0) * w[2] + p.at(0, 3, 0);
            let y = p.at(1, 0, 0) * w[0] + p.at(1, 1, 0) * w[1] + p.at(1, 2, 0) * w[2] + p.at(1, 3, 0);
            let z = p.at(2, 0, 0) * w[0] + p.at(2, 1, 0) * w[1] + p.at(2, 2, 0) * w[2] + p.at(2, 3, 0);
            Point2d::new(x / z, y / z)
        };
        let p1_pts: Vec<Point2d> = world.iter().map(|&w| project(&p1, w)).collect();
        let p2_pts: Vec<Point2d> = world.iter().map(|&w| project(&p2, w)).collect();
        let p1_mat = Mat::from_slice(p1_pts.len(), 2, 1, {
            let mut v = Vec::new();
            for p in &p1_pts {
                v.push(p.x);
                v.push(p.y);
            }
            v
        })
        .unwrap();
        let p2_mat = Mat::from_slice(p2_pts.len(), 2, 1, {
            let mut v = Vec::new();
            for p in &p2_pts {
                v.push(p.x);
                v.push(p.y);
            }
            v
        })
        .unwrap();

        let (r_out, t_out, inliers) = recover_pose(&e, &p1_mat, &p2_mat, &k).unwrap();
        assert!(inliers >= world.len() as i32 - 1, "inliers {}", inliers);

        let r_out_arr = [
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
        assert!(det3(&r_out_arr) > 0.99, "det(R) = {}", det3(&r_out_arr));
        let rt = transpose3(&r_out_arr);
        let rr = matmul3(&r_out_arr, &rt);
        for i in 0..3 {
            assert!((rr[i * 3 + i] - 1.0).abs() < 1e-6, "RR^T diagonal");
        }
        let t_norm = (t_out.at(0, 0, 0).powi(2)
            + t_out.at(1, 0, 0).powi(2)
            + t_out.at(2, 0, 0).powi(2))
        .sqrt();
        assert!((t_norm - 1.0).abs() < 1e-6, "||t|| = {}", t_norm);
    }

    #[test]
    fn stereo_rectify_produces_valid_rectification() {
        let k1 = shared_k();
        let k2 = shared_k();
        let r_arr = [
            0.995, -0.087, 0.0,
            0.087, 0.995, 0.0,
            0.0, 0.0, 1.0,
        ];
        let t = [0.5, 0.02, 0.1];
        let r_mat = Mat::from_slice(3, 3, 1, r_arr.to_vec()).unwrap();
        let t_mat = Mat::from_slice(3, 1, 1, t.to_vec()).unwrap();
        let dist = Mat::from_slice(5, 1, 1, vec![0.0; 5]).unwrap();

        let (r1, r2, p1, p2, q) = stereo_rectify(
            &k1,
            &dist,
            &k2,
            &dist,
            Size2i::new(640, 480),
            &r_mat,
            &t_mat,
        )
        .unwrap();

        assert_eq!((r1.rows(), r1.cols()), (3, 3));
        assert_eq!((r2.rows(), r2.cols()), (3, 3));
        assert_eq!((p1.rows(), p1.cols()), (3, 4));
        assert_eq!((p2.rows(), p2.cols()), (3, 4));
        assert_eq!((q.rows(), q.cols()), (4, 4));

        let r1_arr = [
            r1.at(0, 0, 0),
            r1.at(0, 1, 0),
            r1.at(0, 2, 0),
            r1.at(1, 0, 0),
            r1.at(1, 1, 0),
            r1.at(1, 2, 0),
            r1.at(2, 0, 0),
            r1.at(2, 1, 0),
            r1.at(2, 2, 0),
        ];
        let r2_arr = [
            r2.at(0, 0, 0),
            r2.at(0, 1, 0),
            r2.at(0, 2, 0),
            r2.at(1, 0, 0),
            r2.at(1, 1, 0),
            r2.at(1, 2, 0),
            r2.at(2, 0, 0),
            r2.at(2, 1, 0),
            r2.at(2, 2, 0),
        ];
        for arr in [r1_arr, r2_arr] {
            assert!(det3(&arr) > 0.99, "det rectifying rotation");
            let rt = transpose3(&arr);
            let rr = matmul3(&arr, &rt);
            for i in 0..3 {
                assert!((rr[i * 3 + i] - 1.0).abs() < 1e-6, "RR^T diagonal");
            }
        }

        // The rectified baseline lies on the X axis.
        let t_rect = mat_vec3(&r2_arr, &t);
        assert!(t_rect[1].abs() < 1e-6, "baseline y {}", t_rect[1]);
        assert!(t_rect[2].abs() < 1e-6, "baseline z {}", t_rect[2]);

        // P2 carries the baseline times focal length in its fourth column.
        let fc = 800.0;
        assert!((p2.at(0, 3, 0) - t_rect[0] * fc).abs() < 1e-6, "P2 baseline");
        assert_eq!(p1.at(0, 3, 0), 0.0);
    }

    #[test]
    fn distortion_changes_projection() {
        let k = shared_k();
        let r_true = [0.05, -0.1, 0.08];
        let t_true = [0.1, -0.05, 5.0];
        let rvec = Mat::from_slice(3, 1, 1, r_true.to_vec()).unwrap();
        let tvec = Mat::from_slice(3, 1, 1, t_true.to_vec()).unwrap();
        let world = vec![[1.0, 0.5, 0.0], [-0.8, 0.2, 0.3]];
        let wmat = Mat::from_slice(2, 3, 1, {
            let mut v = Vec::new();
            for w in &world {
                v.extend_from_slice(w);
            }
            v
        })
        .unwrap();
        let dist0 = Mat::from_slice(5, 1, 1, vec![0.0; 5]).unwrap();
        let dist1 = Mat::from_slice(5, 1, 1, vec![0.15, 0.02, 0.001, -0.001, 0.0]).unwrap();
        let p0 = project_points(&wmat, &rvec, &tvec, &k, &dist0).unwrap();
        let p1 = project_points(&wmat, &rvec, &tvec, &k, &dist1).unwrap();
        let moved = (0..2).any(|i| {
            (p1.at(i, 0, 0) - p0.at(i, 0, 0)).abs() > 1e-6
                || (p1.at(i, 1, 0) - p0.at(i, 1, 0)).abs() > 1e-6
        });
        assert!(moved, "distortion left projection unchanged");
    }
}
