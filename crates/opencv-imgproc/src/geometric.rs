//! Geometric transforms on [`Mat<u8>`]: resizing, affine/perspective matrix
//! estimation and inverse-warp image resampling.

use opencv_core::{
    BorderType, CvError, CvResult, ErrorCode, Interpolation, Mat, Point2f, Scalar, ScalarVal, Size,
    Size2i,
};

/// Solve a square linear system `A x = b` with partial-pivoting Gaussian elimination.
///
/// Returns `Err(OutOfRange)` when the matrix is singular.
fn solve_system(a: &mut [Vec<f64>], b: &mut [f64]) -> CvResult<Vec<f64>> {
    let n = a.len();
    for col in 0..n {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..n {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                pivot = r;
            }
        }
        if best < 1e-12 {
            return Err(CvError::with_code(
                ErrorCode::OutOfRange,
                "singular linear system",
            ));
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let piv = a[col][col];
        for r in (col + 1)..n {
            let factor = a[r][col] / piv;
            if factor != 0.0 {
                for c in col..n {
                    a[r][c] -= factor * a[col][c];
                }
                b[r] -= factor * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut acc = b[r];
        for c in (r + 1)..n {
            acc -= a[r][c] * x[c];
        }
        x[r] = acc / a[r][r];
    }
    Ok(x)
}

/// Read a source pixel at the nearest integer neighbour under the border policy.
fn sample_nearest(
    src: &Mat<u8>,
    x: f64,
    y: f64,
    border: BorderType,
    border_value: ScalarVal,
) -> Vec<u8> {
    let cols = src.cols() as i32;
    let rows = src.rows() as i32;
    let xi = x.round() as i32;
    let yi = y.round() as i32;
    let resolved = border.map(xi, yi, cols, rows);
    (0..src.channels())
        .map(|ch| match resolved {
            Some((-1, -1)) => u8::from_f64(border_value.v[ch]),
            Some((rx, ry)) => src.at(ry as usize, rx as usize, ch),
            None => 0u8,
        })
        .collect()
}

/// Read a source pixel by bilinear interpolation under the border policy.
fn sample_bilinear(
    src: &Mat<u8>,
    x: f64,
    y: f64,
    border: BorderType,
    border_value: ScalarVal,
) -> Vec<u8> {
    let cols = src.cols() as i32;
    let rows = src.rows() as i32;
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let wx = x - x0 as f64;
    let wy = y - y0 as f64;

    let mut out = Vec::with_capacity(src.channels());
    for ch in 0..src.channels() {
        let mut acc = 0.0;
        for ky in [0i32, 1i32] {
            for kx in [0i32, 1i32] {
                let w =
                    (if kx == 0 { 1.0 - wx } else { wx }) * (if ky == 0 { 1.0 - wy } else { wy });
                let val = match border.map(x0 + kx, y0 + ky, cols, rows) {
                    Some((-1, -1)) => border_value.v[ch],
                    Some((rx, ry)) => src.at(ry as usize, rx as usize, ch) as f64,
                    None => 0.0,
                };
                acc += w * val;
            }
        }
        out.push(u8::from_f64(acc));
    }
    out
}

/// Resize an image to the specified size.
///
/// When `dsize.width` or `dsize.height` is zero, the output size is derived from
/// `fx`/`fy` (`round(src.cols * fx)`, `round(src.rows * fy)`). Only nearest-neighbour
/// and bilinear interpolation are implemented; `Cubic`, `Area` and `Lanczos4`
/// return [`ErrorCode::NotImplemented`]. Channel count is preserved.
pub fn resize(
    src: &Mat<u8>,
    dsize: Size<i32>,
    fx: f64,
    fy: f64,
    interpolation: Interpolation,
) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source image is empty",
        ));
    }
    let dst_cols = if dsize.width > 0 {
        dsize.width as usize
    } else {
        (src.cols() as f64 * fx).round().max(1.0) as usize
    };
    let dst_rows = if dsize.height > 0 {
        dsize.height as usize
    } else {
        (src.rows() as f64 * fy).round().max(1.0) as usize
    };
    if dst_cols == 0 || dst_rows == 0 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "output size must be non-zero",
        ));
    }

    let sx = src.cols() as f64 / dst_cols as f64;
    let sy = src.rows() as f64 / dst_rows as f64;

    let mut out = Mat::<u8>::zeros(dst_rows, dst_cols, src.channels());
    for r in 0..dst_rows {
        for c in 0..dst_cols {
            let x = c as f64 * sx;
            let y = r as f64 * sy;
            let pixel = match interpolation {
                Interpolation::Nearest => {
                    sample_nearest(src, x, y, BorderType::Replicate, ScalarVal::default())
                }
                Interpolation::Linear => {
                    sample_bilinear(src, x, y, BorderType::Replicate, ScalarVal::default())
                }
                Interpolation::Cubic | Interpolation::Area | Interpolation::Lanczos4 => {
                    return Err(CvError::with_code(
                        ErrorCode::NotImplemented,
                        "only Nearest and Linear interpolation are implemented",
                    ));
                }
            };
            for (ch, v) in pixel.into_iter().enumerate() {
                *out.at_mut(r, c, ch) = v;
            }
        }
    }
    Ok(out)
}

/// Build a 2x3 rotation/scale affine matrix around `center`.
///
/// The returned matrix is `[ [alpha, beta, (1-alpha)*cx - beta*cy],
/// [-beta, alpha, beta*cx + (1-alpha)*cy] ]` where
/// `alpha = scale * cos(theta)`, `beta = scale * sin(theta)` and
/// `theta = angle` converted to radians (degrees, OpenCV convention).
pub fn get_rotation_matrix_2d(center: Point2f, angle: f64, scale: f64) -> Mat<f64> {
    let theta = angle.to_radians();
    let alpha = scale * theta.cos();
    let beta = scale * theta.sin();
    let cx = center.x as f64;
    let cy = center.y as f64;
    let tx = (1.0 - alpha) * cx - beta * cy;
    let ty = beta * cx + (1.0 - alpha) * cy;
    Mat::from_fn(2, 3, 1, |r, c, _| match (r, c) {
        (0, 0) => alpha,
        (0, 1) => beta,
        (0, 2) => tx,
        (1, 0) => -beta,
        (1, 1) => alpha,
        (1, 2) => ty,
        _ => 0.0,
    })
}

/// Estimate a 2x3 affine transform from three point correspondences.
///
/// Solves `dst_i = A src_i + t` for the 2x3 matrix (two independent 3x3
/// linear systems, closed-form Gaussian elimination). If the three source
/// points are collinear (system singular), an identity affine matrix is
/// returned as a safe fallback.
pub fn get_affine_transform(src: &[Point2f; 3], dst: &[Point2f; 3]) -> Mat<f64> {
    let mut a_x: Vec<Vec<f64>> = Vec::with_capacity(3);
    let mut a_y: Vec<Vec<f64>> = Vec::with_capacity(3);
    let mut bx = vec![0.0; 3];
    let mut by = vec![0.0; 3];
    for i in 0..3 {
        let (x, y) = (src[i].x as f64, src[i].y as f64);
        a_x.push(vec![x, y, 1.0]);
        a_y.push(vec![x, y, 1.0]);
        bx[i] = dst[i].x as f64;
        by[i] = dst[i].y as f64;
    }
    let Ok(coeff_x) = solve_system(&mut a_x, &mut bx) else {
        return Mat::from_slice(2, 3, 1, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expect("identity affine");
    };
    let Ok(coeff_y) = solve_system(&mut a_y, &mut by) else {
        return Mat::from_slice(2, 3, 1, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expect("identity affine");
    };
    let data = vec![
        coeff_x[0], coeff_x[1], coeff_x[2], coeff_y[0], coeff_y[1], coeff_y[2],
    ];
    Mat::from_slice(2, 3, 1, data).expect("affine matrix size")
}

/// Estimate a 3x3 homography from four point correspondences (DLT).
///
/// Solves the 8 unknowns with `H[2][2] = 1` by Gaussian elimination on the
/// 8x8 linear system. If the system is singular, a 3x3 identity homography
/// is returned as a safe fallback.
pub fn get_perspective_transform(src: &[Point2f; 4], dst: &[Point2f; 4]) -> Mat<f64> {
    let n = 8;
    let mut a = vec![vec![0.0; n]; n];
    let mut b = vec![0.0; n];
    for i in 0..4 {
        let (x, y) = (src[i].x as f64, src[i].y as f64);
        let (xp, yp) = (dst[i].x as f64, dst[i].y as f64);
        // Row for x' = (h11 x + h12 y + h13) / (h31 x + h32 y + 1)
        a[2 * i][0] = x;
        a[2 * i][1] = y;
        a[2 * i][2] = 1.0;
        a[2 * i][6] = -x * xp;
        a[2 * i][7] = -y * xp;
        b[2 * i] = xp;
        // Row for y' = (h21 x + h22 y + h23) / (h31 x + h32 y + 1)
        a[2 * i + 1][3] = x;
        a[2 * i + 1][4] = y;
        a[2 * i + 1][5] = 1.0;
        a[2 * i + 1][6] = -x * yp;
        a[2 * i + 1][7] = -y * yp;
        b[2 * i + 1] = yp;
    }
    let Ok(w) = solve_system(&mut a, &mut b) else {
        return Mat::<f64>::eye(3);
    };
    let data = vec![w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], 1.0];
    Mat::from_slice(3, 3, 1, data).expect("homography matrix size")
}

/// Invert a 2x3 affine transform matrix.
///
/// Inverts the 2x2 linear block and recomputes the translation. Returns
/// [`ErrorCode::BadSize`] when `m` is not 2x3 and [`ErrorCode::OutOfRange`]
/// when the linear block is singular.
pub fn invert_affine_transform(m: &Mat<f64>) -> CvResult<Mat<f64>> {
    if m.rows() != 2 || m.cols() != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "affine matrix must be 2x3",
        ));
    }
    let a = m.at(0, 0, 0);
    let b = m.at(0, 1, 0);
    let c = m.at(0, 2, 0);
    let d = m.at(1, 0, 0);
    let e = m.at(1, 1, 0);
    let f = m.at(1, 2, 0);
    let det = a * e - b * d;
    if det.abs() < 1e-12 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "affine linear block is singular",
        ));
    }
    let inv_det = 1.0 / det;
    let a11 = e * inv_det;
    let a12 = -b * inv_det;
    let a21 = -d * inv_det;
    let a22 = a * inv_det;
    let t1 = -(a11 * c + a12 * f);
    let t2 = -(a21 * c + a22 * f);
    let data = vec![a11, a12, t1, a21, a22, t2];
    Mat::from_slice(2, 3, 1, data)
}

/// Invert a 3x3 matrix using Gaussian elimination against the identity.
fn invert_matrix_3x3(m: &Mat<f64>) -> CvResult<Mat<f64>> {
    if m.rows() != 3 || m.cols() != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "perspective matrix must be 3x3",
        ));
    }
    let mut aug: Vec<Vec<f64>> = (0..3)
        .map(|r| {
            let mut row = vec![0.0; 6];
            for c in 0..3 {
                row[c] = m.at(r, c, 0);
            }
            row[3 + r] = 1.0;
            row
        })
        .collect();
    for col in 0..3 {
        let mut pivot = col;
        let mut best = aug[col][col].abs();
        for r in (col + 1)..3 {
            if aug[r][col].abs() > best {
                best = aug[r][col].abs();
                pivot = r;
            }
        }
        if best < 1e-12 {
            return Err(CvError::with_code(
                ErrorCode::OutOfRange,
                "perspective matrix is singular",
            ));
        }
        if pivot != col {
            aug.swap(col, pivot);
        }
        let piv = aug[col][col];
        for r in 0..3 {
            if r == col {
                continue;
            }
            let factor = aug[r][col] / piv;
            if factor != 0.0 {
                for c in col..6 {
                    aug[r][c] -= factor * aug[col][c];
                }
            }
        }
    }
    let mut data = vec![0.0; 9];
    for r in 0..3 {
        let piv = aug[r][r];
        for c in 0..3 {
            data[r * 3 + c] = aug[r][3 + c] / piv;
        }
    }
    Mat::from_slice(3, 3, 1, data)
}

/// Warp an image with an inverse affine transform.
///
/// For every destination pixel the affine matrix is inverted and the source
/// coordinate is sampled with the chosen interpolation. Out-of-bounds source
/// pixels follow `border`; `BorderType::Constant` fills with `border_value`.
/// `Cubic` and `Lanczos4` interpolation return [`ErrorCode::NotImplemented`].
pub fn warp_affine(
    src: &Mat<u8>,
    m: &Mat<f64>,
    dsize: Size2i,
    interpolation: Interpolation,
    border: BorderType,
    border_value: ScalarVal,
) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source image is empty",
        ));
    }
    let minv = invert_affine_transform(m)?;
    let width = dsize.width as usize;
    let height = dsize.height as usize;
    let mut out = Mat::<u8>::zeros(height, width, src.channels());
    for r in 0..height {
        for c in 0..width {
            let u = c as f64;
            let v = r as f64;
            let x = minv.at(0, 0, 0) * u + minv.at(0, 1, 0) * v + minv.at(0, 2, 0);
            let y = minv.at(1, 0, 0) * u + minv.at(1, 1, 0) * v + minv.at(1, 2, 0);
            let pixel = match interpolation {
                Interpolation::Nearest => sample_nearest(src, x, y, border, border_value),
                Interpolation::Linear => sample_bilinear(src, x, y, border, border_value),
                Interpolation::Cubic | Interpolation::Area | Interpolation::Lanczos4 => {
                    return Err(CvError::with_code(
                        ErrorCode::NotImplemented,
                        "only Nearest and Linear interpolation are implemented",
                    ));
                }
            };
            for (ch, v) in pixel.into_iter().enumerate() {
                *out.at_mut(r, c, ch) = v;
            }
        }
    }
    Ok(out)
}

/// Warp an image with an inverse perspective transform.
///
/// For every destination pixel the 3x3 homography is inverted and the source
/// coordinate is sampled with the chosen interpolation. Out-of-bounds source
/// pixels follow `border`; `BorderType::Constant` fills with `border_value`.
/// `Cubic` and `Lanczos4` interpolation return [`ErrorCode::NotImplemented`].
pub fn warp_perspective(
    src: &Mat<u8>,
    m: &Mat<f64>,
    dsize: Size2i,
    interpolation: Interpolation,
    border: BorderType,
    border_value: ScalarVal,
) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source image is empty",
        ));
    }
    let hinv = invert_matrix_3x3(m)?;
    let width = dsize.width as usize;
    let height = dsize.height as usize;
    let mut out = Mat::<u8>::zeros(height, width, src.channels());
    for r in 0..height {
        for c in 0..width {
            let u = c as f64;
            let v = r as f64;
            let denom = hinv.at(2, 0, 0) * u + hinv.at(2, 1, 0) * v + hinv.at(2, 2, 0);
            if denom.abs() < 1e-12 {
                for ch in 0..src.channels() {
                    *out.at_mut(r, c, ch) = u8::from_f64(border_value.v[ch]);
                }
                continue;
            }
            let x = (hinv.at(0, 0, 0) * u + hinv.at(0, 1, 0) * v + hinv.at(0, 2, 0)) / denom;
            let y = (hinv.at(1, 0, 0) * u + hinv.at(1, 1, 0) * v + hinv.at(1, 2, 0)) / denom;
            let pixel = match interpolation {
                Interpolation::Nearest => sample_nearest(src, x, y, border, border_value),
                Interpolation::Linear => sample_bilinear(src, x, y, border, border_value),
                Interpolation::Cubic | Interpolation::Area | Interpolation::Lanczos4 => {
                    return Err(CvError::with_code(
                        ErrorCode::NotImplemented,
                        "only Nearest and Linear interpolation are implemented",
                    ));
                }
            };
            for (ch, v) in pixel.into_iter().enumerate() {
                *out.at_mut(r, c, ch) = v;
            }
        }
    }
    Ok(out)
}

/// Apply a generic geometric remapping to an image.
///
/// For every destination pixel `(r, c)`, `map_x`/`map_y` give the source
/// coordinate `(x, y)` that samples `src`; the pixel is read with the chosen
/// interpolation. Out-of-bounds source pixels follow `border`, and
/// `BorderType::Constant` fills with `border_value`. The output size equals
/// the size of the maps. `Cubic`, `Area` and `Lanczos4` interpolation return
/// [`ErrorCode::NotImplemented`].
pub fn remap(
    src: &Mat<u8>,
    map_x: &Mat<f32>,
    map_y: &Mat<f32>,
    interpolation: Interpolation,
    border: BorderType,
    border_value: ScalarVal,
) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(ErrorCode::BadSize, "source image is empty"));
    }
    if map_x.is_empty() || map_y.is_empty() {
        return Err(CvError::with_code(ErrorCode::BadSize, "remap maps are empty"));
    }
    if map_x.rows() != map_y.rows()
        || map_x.cols() != map_y.cols()
        || map_x.channels() != 1
        || map_y.channels() != 1
    {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "map_x and map_y must be single-channel and equally sized",
        ));
    }
    let rows = map_x.rows();
    let cols = map_x.cols();
    let mut out = Mat::<u8>::zeros(rows, cols, src.channels());
    for r in 0..rows {
        for c in 0..cols {
            let x = map_x.at(r, c, 0) as f64;
            let y = map_y.at(r, c, 0) as f64;
            let pixel = match interpolation {
                Interpolation::Nearest => sample_nearest(src, x, y, border, border_value),
                Interpolation::Linear => sample_bilinear(src, x, y, border, border_value),
                Interpolation::Cubic | Interpolation::Area | Interpolation::Lanczos4 => {
                    return Err(CvError::with_code(
                        ErrorCode::NotImplemented,
                        "only Nearest and Linear interpolation are implemented",
                    ));
                }
            };
            for (ch, v) in pixel.into_iter().enumerate() {
                *out.at_mut(r, c, ch) = v;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_affine() -> Mat<f64> {
        Mat::from_slice(2, 3, 1, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap()
    }

    #[test]
    fn resize_nearest_keeps_values() {
        let src = Mat::<u8>::from_slice(1, 4, 1, vec![0, 64, 128, 255]).unwrap();
        let dst = resize(&src, Size::new(2, 1), 0.0, 0.0, Interpolation::Nearest).unwrap();
        assert_eq!(dst.cols(), 2);
        assert_eq!(dst.rows(), 1);
        assert_eq!(dst.at(0, 0, 0), 0);
        assert_eq!(dst.at(0, 1, 0), 128);
    }

    #[test]
    fn resize_bilinear_upscale_is_known() {
        let src = Mat::<u8>::from_slice(1, 2, 1, vec![0, 64]).unwrap();
        let dst = resize(&src, Size::new(4, 1), 0.0, 0.0, Interpolation::Linear).unwrap();
        assert_eq!(dst.at(0, 0, 0), 0);
        assert_eq!(dst.at(0, 1, 0), 32);
        assert_eq!(dst.at(0, 2, 0), 64);
        // The right neighbour clamps to the edge under Replicate border.
        assert_eq!(dst.at(0, 3, 0), 64);
    }

    #[test]
    fn resize_rejects_unsupported_interpolation() {
        let src = Mat::<u8>::zeros(2, 2, 1);
        let err = resize(&src, Size::new(2, 2), 1.0, 1.0, Interpolation::Cubic);
        assert!(err.is_err());
        assert_eq!(err.unwrap_err().code(), ErrorCode::NotImplemented);
    }

    #[test]
    fn rotation_matrix_zero_angle_is_scaled_identity() {
        let m = get_rotation_matrix_2d(Point2f::new(10.0, 20.0), 0.0, 2.0);
        assert!((m.at(0, 0, 0) - 2.0).abs() < 1e-10);
        assert!(m.at(0, 1, 0).abs() < 1e-10);
        assert!(m.at(1, 0, 0).abs() < 1e-10);
        assert!((m.at(1, 1, 0) - 2.0).abs() < 1e-10);
        assert!((m.at(0, 2, 0) - (1.0 - 2.0) * 10.0).abs() < 1e-10);
        assert!((m.at(1, 2, 0) - (1.0 - 2.0) * 20.0).abs() < 1e-10);
    }

    #[test]
    fn affine_transform_maps_points_exactly() {
        let src = [
            Point2f::new(0.0, 0.0),
            Point2f::new(1.0, 0.0),
            Point2f::new(0.0, 1.0),
        ];
        let dst = [
            Point2f::new(10.0, 20.0),
            Point2f::new(20.0, 20.0),
            Point2f::new(10.0, 30.0),
        ];
        let m = get_affine_transform(&src, &dst);
        for i in 0..3 {
            let x =
                m.at(0, 0, 0) * src[i].x as f64 + m.at(0, 1, 0) * src[i].y as f64 + m.at(0, 2, 0);
            let y =
                m.at(1, 0, 0) * src[i].x as f64 + m.at(1, 1, 0) * src[i].y as f64 + m.at(1, 2, 0);
            assert!((x - dst[i].x as f64).abs() < 1e-6);
            assert!((y - dst[i].y as f64).abs() < 1e-6);
        }
    }

    #[test]
    fn perspective_transform_maps_corners_exactly() {
        let src = [
            Point2f::new(0.0, 0.0),
            Point2f::new(10.0, 0.0),
            Point2f::new(10.0, 10.0),
            Point2f::new(0.0, 10.0),
        ];
        let dst = [
            Point2f::new(0.0, 0.0),
            Point2f::new(20.0, 0.0),
            Point2f::new(20.0, 20.0),
            Point2f::new(0.0, 20.0),
        ];
        let h = get_perspective_transform(&src, &dst);
        for i in 0..4 {
            let w =
                h.at(2, 0, 0) * src[i].x as f64 + h.at(2, 1, 0) * src[i].y as f64 + h.at(2, 2, 0);
            let x =
                (h.at(0, 0, 0) * src[i].x as f64 + h.at(0, 1, 0) * src[i].y as f64 + h.at(0, 2, 0))
                    / w;
            let y =
                (h.at(1, 0, 0) * src[i].x as f64 + h.at(1, 1, 0) * src[i].y as f64 + h.at(1, 2, 0))
                    / w;
            assert!((x - dst[i].x as f64).abs() < 1e-6);
            assert!((y - dst[i].y as f64).abs() < 1e-6);
        }
    }

    #[test]
    fn invert_affine_recovers_original_matrix() {
        let m = Mat::from_slice(2, 3, 1, vec![2.0, 0.0, 1.0, 0.0, 2.0, 3.0]).unwrap();
        let minv = invert_affine_transform(&m).unwrap();
        assert!((minv.at(0, 0, 0) - 0.5).abs() < 1e-10);
        assert!((minv.at(0, 2, 0) + 0.5).abs() < 1e-10);
        assert!((minv.at(1, 1, 0) - 0.5).abs() < 1e-10);
        assert!((minv.at(1, 2, 0) + 1.5).abs() < 1e-10);
    }

    #[test]
    fn warp_affine_identity_keeps_source() {
        let src = Mat::<u8>::from_fn(5, 5, 1, |r, c, _| (r * 5 + c) as u8);
        let m = identity_affine();
        let dst = warp_affine(
            &src,
            &m,
            Size::new(5, 5),
            Interpolation::Nearest,
            BorderType::Constant,
            ScalarVal::from_f64(0.0),
        )
        .unwrap();
        assert_eq!(dst, src);
    }

    #[test]
    fn warp_affine_roundtrip_with_inverse() {
        let src = Mat::<u8>::from_fn(6, 6, 1, |r, c, _| (r * 6 + c) as u8);
        // Translation by (+1, 0): the inverse translates by (-1, 0).
        let m = Mat::from_slice(2, 3, 1, vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0]).unwrap();
        let minv = invert_affine_transform(&m).unwrap();
        let once = warp_affine(
            &src,
            &m,
            Size::new(6, 6),
            Interpolation::Nearest,
            BorderType::Replicate,
            ScalarVal::default(),
        )
        .unwrap();
        let twice = warp_affine(
            &once,
            &minv,
            Size::new(6, 6),
            Interpolation::Nearest,
            BorderType::Replicate,
            ScalarVal::default(),
        )
        .unwrap();
        for r in 1..5 {
            for c in 1..5 {
                assert_eq!(twice.at(r, c, 0), src.at(r, c, 0));
            }
        }
    }

    #[test]
    fn warp_perspective_identity_keeps_source() {
        let src = Mat::<u8>::from_fn(4, 4, 1, |r, c, _| (r * 4 + c) as u8);
        let h = Mat::<f64>::eye(3);
        let dst = warp_perspective(
            &src,
            &h,
            Size::new(4, 4),
            Interpolation::Nearest,
            BorderType::Constant,
            ScalarVal::from_f64(0.0),
        )
        .unwrap();
        assert_eq!(dst, src);
    }

    #[test]
    fn remap_identity_maps_keep_source() {
        let src = Mat::<u8>::from_fn(5, 5, 1, |r, c, _| (r * 5 + c) as u8);
        let map_x = Mat::<f32>::from_fn(5, 5, 1, |_, c, _| c as f32);
        let map_y = Mat::<f32>::from_fn(5, 5, 1, |r, _, _| r as f32);
        let dst = remap(
            &src,
            &map_x,
            &map_y,
            Interpolation::Nearest,
            BorderType::Constant,
            ScalarVal::from_f64(0.0),
        )
        .unwrap();
        assert_eq!(dst, src);
    }

    #[test]
    fn remap_bilinear_known_value() {
        let src = Mat::<u8>::from_slice(1, 2, 1, vec![0, 64]).unwrap();
        let map_x = Mat::<f32>::from_slice(1, 1, 1, vec![0.5]).unwrap();
        let map_y = Mat::<f32>::from_slice(1, 1, 1, vec![0.0]).unwrap();
        let dst = remap(
            &src,
            &map_x,
            &map_y,
            Interpolation::Linear,
            BorderType::Replicate,
            ScalarVal::default(),
        )
        .unwrap();
        assert_eq!(dst.at(0, 0, 0), 32);
    }

    #[test]
    fn remap_constant_border_fills_out_of_bounds() {
        let src = Mat::<u8>::from_slice(1, 2, 1, vec![0, 64]).unwrap();
        let map_x = Mat::<f32>::from_slice(1, 1, 1, vec![5.0]).unwrap();
        let map_y = Mat::<f32>::from_slice(1, 1, 1, vec![0.0]).unwrap();
        let dst = remap(
            &src,
            &map_x,
            &map_y,
            Interpolation::Nearest,
            BorderType::Constant,
            ScalarVal::from_f64(200.0),
        )
        .unwrap();
        assert_eq!(dst.at(0, 0, 0), 200);
    }

    #[test]
    fn remap_rejects_unsupported_interpolation() {
        let src = Mat::<u8>::zeros(2, 2, 1);
        let map_x = Mat::<f32>::zeros(2, 2, 1);
        let map_y = Mat::<f32>::zeros(2, 2, 1);
        let err = remap(&src, &map_x, &map_y, Interpolation::Cubic, BorderType::Replicate, ScalarVal::default());
        assert!(err.is_err());
        assert_eq!(err.unwrap_err().code(), ErrorCode::NotImplemented);
    }

    #[test]
    fn remap_rejects_mismatched_maps() {
        let src = Mat::<u8>::zeros(2, 2, 1);
        let map_x = Mat::<f32>::zeros(2, 2, 1);
        let map_y = Mat::<f32>::zeros(3, 3, 1);
        assert!(remap(&src, &map_x, &map_y, Interpolation::Nearest, BorderType::Replicate, ScalarVal::default()).is_err());
    }
}
