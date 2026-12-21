//! Rotation and projective warpers, ported from `modules/stitching/src/warpers.cpp`
//! and the private `detail/warpers.hpp` projector definitions.
//!
//! Each warper builds source-to-destination (`mapForward`) and destination-to-
//! source (`mapBackward`) coordinate maps from the camera intrinsics `K` and
//! rotation `R`, then samples the source image with the chosen interpolation
//! and border policy. The plane warper performs a projective planar warp;
//! the cylindrical and spherical warpers first project the camera ray onto a
//! cylinder / sphere of radius `scale`, reproducing the OpenCV focal-length
//! projection.

use opencv_core::{
    BorderType, CvError, CvResult, ErrorCode, Interpolation, Mat, Point, Rect, Size,
};

// ---------------------------------------------------------------------------
// Small 3x3 matrix helpers (row-major, flat `[f64; 9]`)
// ---------------------------------------------------------------------------

fn mat3(m: &Mat<f64>) -> CvResult<[f64; 9]> {
    if m.rows() != 3 || m.cols() != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "expected a 3x3 matrix",
        ));
    }
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = m.at(r, c, 0);
        }
    }
    Ok(out)
}

fn transpose3(a: &[f64; 9]) -> [f64; 9] {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

fn mul3(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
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

fn det3(m: &[f64; 9]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7])
        - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

fn inv3(m: &[f64; 9]) -> CvResult<[f64; 9]> {
    let d = det3(m);
    if d.abs() < 1e-12 {
        return Err(CvError::with_code(ErrorCode::Generic, "singular 3x3 matrix"));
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
    Ok(inv)
}

// ---------------------------------------------------------------------------
// ProjectorBase: cached camera matrices and the plane coordinate maps
// ---------------------------------------------------------------------------

/// Cached decomposition of the camera intrinsics `K`, rotation `R` and scale.
///
/// Mirrors `cv::detail::ProjectorBase` in OpenCV:
/// * `k` — the original `K`;
/// * `rinv` — `R^T`;
/// * `r_kinv` — `R K^{-1}`;
/// * `k_rinv` — `K R^{-1}`.
#[derive(Debug, Clone, Copy)]
struct ProjectorBase {
    k: [f64; 9],
    rinv: [f64; 9],
    r_kinv: [f64; 9],
    k_rinv: [f64; 9],
    scale: f64,
}

impl ProjectorBase {
    fn new(scale: f64) -> Self {
        Self {
            k: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            rinv: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            r_kinv: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            k_rinv: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            scale,
        }
    }

    /// Recompute the cached matrices from `K` and `R` (translation is zero,
    /// matching the two-argument `warpPoint`/`warp` OpenCV overloads).
    fn set_camera_params(&mut self, k_mat: &Mat<f64>, r_mat: &Mat<f64>) -> CvResult<()> {
        let k = mat3(k_mat)?;
        let r = mat3(r_mat)?;
        let k_inv = inv3(&k)?;
        let rinv = transpose3(&r);
        self.k = k;
        self.rinv = rinv;
        self.r_kinv = mul3(&r, &k_inv);
        self.k_rinv = mul3(&k, &rinv);
        Ok(())
    }

    /// Plane forward map: image pixel `(x, y)` -> panorama plane `(u, v)`.
    fn map_forward_plane(&self, x: f64, y: f64) -> (f64, f64) {
        let r = &self.r_kinv;
        let x_ = r[0] * x + r[1] * y + r[2];
        let y_ = r[3] * x + r[4] * y + r[5];
        let z_ = r[6] * x + r[7] * y + r[8];
        let z_ = z_.abs().max(1e-12) * z_.signum();
        let k = &self.k_rinv;
        let u = k[0] * x_ / z_ + k[1] * y_ / z_ + k[2] / z_;
        let v = k[3] * x_ / z_ + k[4] * y_ / z_ + k[5] / z_;
        (u, v)
    }

    /// Plane backward map: panorama plane `(u, v)` -> source pixel `(x, y)`.
    fn map_backward_plane(&self, u: f64, v: f64) -> (f64, f64) {
        let r = &self.rinv;
        let x_ = r[0] * u + r[1] * v + r[2];
        let y_ = r[3] * u + r[4] * v + r[5];
        let z_ = r[6] * u + r[7] * v + r[8];
        let z_ = z_.abs().max(1e-12) * z_.signum();
        let k = &self.k;
        let x = k[0] * x_ / z_ + k[1] * y_ / z_ + k[2] / z_;
        let y = k[3] * x_ / z_ + k[4] * y_ / z_ + k[5] / z_;
        (x, y)
    }
}

// ---------------------------------------------------------------------------
// Warper trait
// ---------------------------------------------------------------------------

/// Common interface implemented by every rotation / projective warper.
pub trait Warper {
    /// Compute the panorama-plane ROI covered by an image of `src_size` under
    /// camera `K`, `R`.
    fn warp_roi(&self, src_size: Size<i32>, k: &Mat<f64>, r: &Mat<f64>) -> CvResult<Rect<i32>>;

    /// Warp `src` into the panorama plane, writing the result into `dst`.
    ///
    /// Returns the top-left corner of the warped ROI in panorama coordinates.
    /// Out-of-bounds source pixels follow `border`; interpolation is
    /// [`Interpolation::Nearest`] or [`Interpolation::Linear`].
    fn warp(
        &self,
        src: &Mat<u8>,
        k: &Mat<f64>,
        r: &Mat<f64>,
        interp: Interpolation,
        border: BorderType,
        dst: &mut Mat<u8>,
    ) -> CvResult<Point<i32>>;
}

/// Bilinear / nearest-neighbour sample of an `u8` image.
fn sample_src(
    src: &Mat<u8>,
    x: f64,
    y: f64,
    ch: usize,
    interp: Interpolation,
    border: BorderType,
) -> u8 {
    let cols = src.cols() as i32;
    let rows = src.rows() as i32;
    match interp {
        Interpolation::Nearest => {
            let xi = x.round() as i32;
            let yi = y.round() as i32;
            match border.map(xi, yi, cols, rows) {
                Some((cx, cy)) => src.at(cy as usize, cx as usize, ch),
                None => 0,
            }
        }
        Interpolation::Linear => {
            let x0 = x.floor() as i32;
            let y0 = y.floor() as i32;
            let dx = (x - x0 as f64).clamp(0.0, 1.0);
            let dy = (y - y0 as f64).clamp(0.0, 1.0);
            let get = |xx: i32, yy: i32| -> f64 {
                match border.map(xx, yy, cols, rows) {
                    Some((cx, cy)) => src.at(cy as usize, cx as usize, ch) as f64,
                    None => 0.0,
                }
            };
            let top = get(x0, y0) * (1.0 - dx) + get(x0 + 1, y0) * dx;
            let bottom = get(x0, y0 + 1) * (1.0 - dx) + get(x0 + 1, y0 + 1) * dx;
            let v = top * (1.0 - dy) + bottom * dy;
            v.round().clamp(0.0, 255.0) as u8
        }
        Interpolation::Cubic | Interpolation::Area | Interpolation::Lanczos4 => 0,
    }
}

/// Forward-map the four source corners and derive the covering ROI.
fn corners_roi<F>(size: Size<i32>, forward: F) -> Rect<i32>
where
    F: Fn(f64, f64) -> (f64, f64),
{
    let w = (size.width - 1) as f64;
    let h = (size.height - 1) as f64;
    let corners = [(0.0, 0.0), (0.0, h), (w, 0.0), (w, h)];
    let mut min_u = f64::INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &(x, y) in &corners {
        let (u, v) = forward(x, y);
        min_u = min_u.min(u);
        min_v = min_v.min(v);
        max_u = max_u.max(u);
        max_v = max_v.max(v);
    }
    let tl_x = min_u.floor() as i32;
    let tl_y = min_v.floor() as i32;
    let br_x = max_u.ceil() as i32;
    let br_y = max_v.ceil() as i32;
    Rect::new(tl_x, tl_y, br_x - tl_x + 1, br_y - tl_y + 1)
}

/// Shared backward-map warp implementation for a concrete projector.
fn warp_with_backward<F>(
    src: &Mat<u8>,
    roi: Rect<i32>,
    backward: F,
    interp: Interpolation,
    border: BorderType,
    dst: &mut Mat<u8>,
) -> CvResult<Point<i32>>
where
    F: Fn(f64, f64) -> (f64, f64),
{
    if matches!(
        interp,
        Interpolation::Cubic | Interpolation::Area | Interpolation::Lanczos4
    ) {
        return Err(CvError::with_code(
            ErrorCode::NotImplemented,
            "only Nearest and Linear interpolation are implemented",
        ));
    }
    let height = roi.height.max(0) as usize;
    let width = roi.width.max(0) as usize;
    let chans = src.channels();
    *dst = Mat::<u8>::zeros(height, width, chans);
    for r in 0..height {
        for c in 0..width {
            let u = (roi.x + c as i32) as f64;
            let v = (roi.y + r as i32) as f64;
            let (x, y) = backward(u, v);
            for ch in 0..chans {
                *dst.at_mut(r, c, ch) = sample_src(src, x, y, ch, interp, border);
            }
        }
    }
    Ok(Point::new(roi.x, roi.y))
}

// ---------------------------------------------------------------------------
// Plane warper
// ---------------------------------------------------------------------------

/// Planar projective warper, mirroring `cv::PlaneWarper`.
#[derive(Debug, Clone, Copy)]
pub struct PlaneWarper {
    base: ProjectorBase,
}

impl PlaneWarper {
    /// Create a plane warper with the given projection scale (`1.0` for the
    /// default OpenCV behavior).
    pub fn new(scale: f64) -> Self {
        Self {
            base: ProjectorBase::new(scale),
        }
    }
}

impl Default for PlaneWarper {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl Warper for PlaneWarper {
    fn warp_roi(&self, src_size: Size<i32>, k: &Mat<f64>, r: &Mat<f64>) -> CvResult<Rect<i32>> {
        let mut base = self.base;
        base.set_camera_params(k, r)?;
        Ok(corners_roi(src_size, |x, y| base.map_forward_plane(x, y)))
    }

    fn warp(
        &self,
        src: &Mat<u8>,
        k: &Mat<f64>,
        r: &Mat<f64>,
        interp: Interpolation,
        border: BorderType,
        dst: &mut Mat<u8>,
    ) -> CvResult<Point<i32>> {
        let mut base = self.base;
        base.set_camera_params(k, r)?;
        let roi = corners_roi(src.size(), |x, y| base.map_forward_plane(x, y));
        warp_with_backward(src, roi, |u, v| base.map_backward_plane(u, v), interp, border, dst)
    }
}

// ---------------------------------------------------------------------------
// Cylindrical warper
// ---------------------------------------------------------------------------

/// Cylindrical projection warper, mirroring `cv::CylindricalWarper`.
///
/// The camera ray is projected onto a cylinder of radius `scale`; the
/// horizontal coordinate uses `atan2(x, z)` and the vertical coordinate the
/// normalized `y / length`.
#[derive(Debug, Clone, Copy)]
pub struct CylindricalWarper {
    base: ProjectorBase,
}

impl CylindricalWarper {
    /// Create a cylindrical warper with the given projection scale.
    pub fn new(scale: f64) -> Self {
        Self {
            base: ProjectorBase::new(scale),
        }
    }
}

impl Default for CylindricalWarper {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl CylindricalWarper {
    fn forward(&self, x: f64, y: f64) -> (f64, f64) {
        let b = &self.base;
        let r = &b.r_kinv;
        let x_ = r[0] * x + r[1] * y + r[2];
        let y_ = r[3] * x + r[4] * y + r[5];
        let z_ = r[6] * x + r[7] * y + r[8];
        let len = (x_ * x_ + z_ * z_).sqrt();
        let u = b.scale * x_.atan2(z_);
        let v = b.scale * y_ / len.max(1e-12);
        (u, v)
    }

    fn backward(&self, u: f64, v: f64) -> (f64, f64) {
        let b = &self.base;
        let x_ = (u / b.scale).sin();
        let y_ = v / b.scale;
        let z_ = (u / b.scale).cos();
        let r = &b.rinv;
        let x__ = r[0] * x_ + r[1] * y_ + r[2] * z_;
        let y__ = r[3] * x_ + r[4] * y_ + r[5] * z_;
        let z__ = r[6] * x_ + r[7] * y_ + r[8] * z_;
        let z__ = z__.abs().max(1e-12) * z__.signum();
        let k = &b.k;
        let x = k[0] * x__ / z__ + k[1] * y__ / z__ + k[2] / z__;
        let y = k[3] * x__ / z__ + k[4] * y__ / z__ + k[5] / z__;
        (x, y)
    }
}

impl Warper for CylindricalWarper {
    fn warp_roi(&self, src_size: Size<i32>, k: &Mat<f64>, r: &Mat<f64>) -> CvResult<Rect<i32>> {
        let mut base = self.base;
        base.set_camera_params(k, r)?;
        let this = CylindricalWarper { base };
        Ok(corners_roi(src_size, |x, y| this.forward(x, y)))
    }

    fn warp(
        &self,
        src: &Mat<u8>,
        k: &Mat<f64>,
        r: &Mat<f64>,
        interp: Interpolation,
        border: BorderType,
        dst: &mut Mat<u8>,
    ) -> CvResult<Point<i32>> {
        let mut base = self.base;
        base.set_camera_params(k, r)?;
        let this = CylindricalWarper { base };
        let roi = corners_roi(src.size(), |x, y| this.forward(x, y));
        warp_with_backward(src, roi, |u, v| this.backward(u, v), interp, border, dst)
    }
}

// ---------------------------------------------------------------------------
// Spherical warper
// ---------------------------------------------------------------------------

/// Spherical projection warper, mirroring `cv::SphericalWarper`.
///
/// The camera ray is normalized and projected onto a unit sphere of radius
/// `scale`; longitude is `atan2(x, z)` and latitude is `asin(y)`.
#[derive(Debug, Clone, Copy)]
pub struct SphericalWarper {
    base: ProjectorBase,
}

impl SphericalWarper {
    /// Create a spherical warper with the given projection scale.
    pub fn new(scale: f64) -> Self {
        Self {
            base: ProjectorBase::new(scale),
        }
    }
}

impl Default for SphericalWarper {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl SphericalWarper {
    fn forward(&self, x: f64, y: f64) -> (f64, f64) {
        let b = &self.base;
        let r = &b.r_kinv;
        let mut x_ = r[0] * x + r[1] * y + r[2];
        let mut y_ = r[3] * x + r[4] * y + r[5];
        let mut z_ = r[6] * x + r[7] * y + r[8];
        let len = (x_ * x_ + y_ * y_ + z_ * z_).sqrt().max(1e-12);
        x_ /= len;
        y_ /= len;
        z_ /= len;
        let u = b.scale * x_.atan2(z_);
        let v = b.scale * y_.asin().clamp(-1.0, 1.0);
        (u, v)
    }

    fn backward(&self, u: f64, v: f64) -> (f64, f64) {
        let b = &self.base;
        let cu = (u / b.scale).cos();
        let su = (u / b.scale).sin();
        let cv_ = (v / b.scale).cos();
        let sv = (v / b.scale).sin();
        let x_ = su * cv_;
        let y_ = sv;
        let z_ = cu * cv_;
        let r = &b.rinv;
        let x__ = r[0] * x_ + r[1] * y_ + r[2] * z_;
        let y__ = r[3] * x_ + r[4] * y_ + r[5] * z_;
        let z__ = r[6] * x_ + r[7] * y_ + r[8] * z_;
        let z__ = z__.abs().max(1e-12) * z__.signum();
        let k = &b.k;
        let x = k[0] * x__ / z__ + k[1] * y__ / z__ + k[2] / z__;
        let y = k[3] * x__ / z__ + k[4] * y__ / z__ + k[5] / z__;
        (x, y)
    }
}

impl Warper for SphericalWarper {
    fn warp_roi(&self, src_size: Size<i32>, k: &Mat<f64>, r: &Mat<f64>) -> CvResult<Rect<i32>> {
        let mut base = self.base;
        base.set_camera_params(k, r)?;
        let this = SphericalWarper { base };
        Ok(corners_roi(src_size, |x, y| this.forward(x, y)))
    }

    fn warp(
        &self,
        src: &Mat<u8>,
        k: &Mat<f64>,
        r: &Mat<f64>,
        interp: Interpolation,
        border: BorderType,
        dst: &mut Mat<u8>,
    ) -> CvResult<Point<i32>> {
        let mut base = self.base;
        base.set_camera_params(k, r)?;
        let this = SphericalWarper { base };
        let roi = corners_roi(src.size(), |x, y| this.forward(x, y));
        warp_with_backward(src, roi, |u, v| this.backward(u, v), interp, border, dst)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_k() -> Mat<f64> {
        Mat::eye(3)
    }

    fn identity_r() -> Mat<f64> {
        Mat::eye(3)
    }

    #[test]
    fn plane_warp_identity_is_identity() {
        let src = Mat::<u8>::from_fn(6, 8, 1, |r, c, _| ((r * 8 + c) % 256) as u8);
        let warper = PlaneWarper::default();
        let mut dst = Mat::<u8>::zeros(0, 0, 1);
        let tl = warper
            .warp(&src, &identity_k(), &identity_r(), Interpolation::Nearest, BorderType::Replicate, &mut dst)
            .unwrap();
        assert_eq!((dst.rows(), dst.cols()), (6, 8));
        assert_eq!(tl, Point::new(0, 0));
        assert_eq!(dst.as_slice(), src.as_slice());
    }

    #[test]
    fn cylindrical_spherical_warp_produces_valid_output() {
        let src = Mat::<u8>::from_fn(10, 12, 3, |r, c, ch| ((r * 12 + c + ch) % 256) as u8);
        for warper in [
            Box::new(CylindricalWarper::default()) as Box<dyn Warper>,
            Box::new(SphericalWarper::default()) as Box<dyn Warper>,
        ] {
            let mut dst = Mat::<u8>::zeros(0, 0, 3);
            let tl = warper
                .warp(&src, &identity_k(), &identity_r(), Interpolation::Linear, BorderType::Reflect101, &mut dst)
                .unwrap();
            assert!(dst.rows() > 0 && dst.cols() > 0);
            let roi = warper.warp_roi(src.size(), &identity_k(), &identity_r()).unwrap();
            assert_eq!(tl, Point::new(roi.x, roi.y));
        }
    }

    #[test]
    fn warper_rejects_non_3x3_camera() {
        let bad = Mat::<f64>::zeros(2, 2, 1);
        let warper = PlaneWarper::default();
        let src = Mat::<u8>::zeros(4, 4, 1);
        let mut dst = Mat::<u8>::zeros(0, 0, 1);
        assert!(warper
            .warp(&src, &bad, &identity_r(), Interpolation::Nearest, BorderType::Constant, &mut dst)
            .is_err());
    }
}
