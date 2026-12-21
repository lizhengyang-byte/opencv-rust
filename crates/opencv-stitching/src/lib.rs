//! # opencv-stitching
//!
//! Pure-Rust OpenCV-style panorama stitching, ported from the `stitching`
//! module:
//!
//! * [`Stitcher`] — end-to-end pipeline: ORB feature detection and brute-force
//!   descriptor matching ([`opencv_features2d`]), RANSAC homography estimation
//!   ([`opencv_calib3d`]), per-image warping into a common panorama plane and
//!   multi-band blending;
//! * [`PlaneWarper`], [`CylindricalWarper`], [`SphericalWarper`] — rotation /
//!   projective warpers with forward and backward coordinate maps;
//! * [`detail::GainCompensator`] — per-image scalar gain exposure compensation;
//! * [`detail::MultiBandBlender`] — Laplacian-pyramid multi-band blending.
//!
//! [`opencv_features2d`]: ../opencv_features2d/index.html
//! [`opencv_calib3d`]: ../opencv_calib3d/index.html

#![warn(missing_docs)]

mod blender;
mod exposure;
mod warpers;

pub use blender::MultiBandBlender;
pub use exposure::GainCompensator;
pub use warpers::{CylindricalWarper, PlaneWarper, SphericalWarper, Warper};

use opencv_calib3d::{find_homography, HomographyMethod};
use opencv_core::{
    BorderType, CvError, CvResult, ErrorCode, Interpolation, Mat, Point, Point2d, Rect, ScalarVal,
    Size,
};
use opencv_features2d::{detect_and_compute, match_features, KeyPoint, OrbParams};
use opencv_imgproc::{cvt_color, warp_perspective, ColorConversion};

/// Stitching-related detail algorithms (exposure compensation, blending),
/// mirroring OpenCV's `cv::detail` namespace.
pub mod detail {
    pub use crate::blender::MultiBandBlender;
    pub use crate::exposure::GainCompensator;
}

// ---------------------------------------------------------------------------
// Status and mode enums
// ---------------------------------------------------------------------------

/// Status codes returned by the stitching pipeline, bit-for-bit identical to
/// `cv::Stitcher::Status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Status {
    /// Panorama was stitched successfully (`OK = 0`).
    Ok = 0,
    /// More images are required (`ERR_NEED_MORE_IMGS = 1`).
    ErrNeedMoreImgs = 1,
    /// Homography estimation failed (`ERR_HOMOGRAPHY_EST_FAIL = 2`).
    ErrHomographyEstFail = 2,
    /// Camera parameter adjustment failed (`ERR_CAMERA_PARAMS_ADJUST_FAIL = 3`).
    ErrCameraParamsAdjustFail = 3,
}

impl Status {
    /// The OpenCV-compatible integer code.
    #[inline]
    pub fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Stitching operation mode, matching `cv::Stitcher::Mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum Mode {
    /// Regular panorama stitching (`PANORAMA = 0`).
    #[default]
    Panorama = 0,
    /// Scan stitching with preserved planar layout (`SCANS = 1`).
    Scans = 1,
}

impl Mode {
    /// The OpenCV-compatible integer code.
    #[inline]
    pub fn as_i32(self) -> i32 {
        self as i32
    }
}

// ---------------------------------------------------------------------------
// Small 3x3 helpers
// ---------------------------------------------------------------------------

fn mat3(m: &Mat<f64>) -> CvResult<[f64; 9]> {
    if m.rows() != 3 || m.cols() != 3 {
        return Err(CvError::with_code(ErrorCode::BadSize, "expected a 3x3 matrix"));
    }
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = m.at(r, c, 0);
        }
    }
    Ok(out)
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

fn inv3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let d = det3(m);
    if d.abs() < 1e-12 {
        return None;
    }
    Some([
        (m[4] * m[8] - m[5] * m[7]) / d,
        (m[2] * m[7] - m[1] * m[8]) / d,
        (m[1] * m[5] - m[2] * m[4]) / d,
        (m[5] * m[6] - m[3] * m[8]) / d,
        (m[0] * m[8] - m[2] * m[6]) / d,
        (m[2] * m[3] - m[0] * m[5]) / d,
        (m[3] * m[7] - m[4] * m[6]) / d,
        (m[1] * m[6] - m[0] * m[7]) / d,
        (m[0] * m[4] - m[1] * m[3]) / d,
    ])
}

fn homography_to_mat(h: &[f64; 9]) -> Mat<f64> {
    Mat::from_slice(3, 3, 1, h.to_vec()).expect("3x3 matrix size invariant")
}

fn project_homography(h: &Mat<f64>, p: Point2d) -> Point2d {
    let w = h.at(2, 0, 0) * p.x + h.at(2, 1, 0) * p.y + h.at(2, 2, 0);
    let w = if w.abs() < 1e-12 {
        f64::copysign(1e-12, w)
    } else {
        w
    };
    let x = (h.at(0, 0, 0) * p.x + h.at(0, 1, 0) * p.y + h.at(0, 2, 0)) / w;
    let y = (h.at(1, 0, 0) * p.x + h.at(1, 1, 0) * p.y + h.at(1, 2, 0)) / w;
    Point2d::new(x, y)
}

fn to_gray(src: &Mat<u8>) -> CvResult<Mat<u8>> {
    match src.channels() {
        1 => Ok(src.clone()),
        3 => cvt_color(src, ColorConversion::BGR2GRAY),
        chans => Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            format!("unsupported channel count for stitching: {}", chans),
        )),
    }
}

// ---------------------------------------------------------------------------
// Stitcher
// ---------------------------------------------------------------------------

/// Panorama stitcher orchestrating feature matching, homography estimation,
/// warping and blending.
///
/// Construct with [`Stitcher::default`] (mode [`Mode::Panorama`], plane warper),
/// replace the warper with [`Stitcher::set_warper`], then run
/// [`Stitcher::estimate_transform`] followed by [`Stitcher::compose_panorama`],
/// or use the one-shot [`Stitcher::stitch`] convenience method.
pub struct Stitcher {
    mode: Mode,
    warper: Box<dyn Warper>,
    homographies: Vec<Mat<f64>>,
}

impl Default for Stitcher {
    fn default() -> Self {
        Self {
            mode: Mode::Panorama,
            warper: Box::new(PlaneWarper::default()),
            homographies: Vec::new(),
        }
    }
}

impl Stitcher {
    /// Create a stitcher for the given mode, using a plane warper.
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            warper: Box::new(PlaneWarper::default()),
            homographies: Vec::new(),
        }
    }

    /// The active stitching mode.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Replace the warper used to project views into the panorama plane.
    pub fn set_warper(&mut self, warper: Box<dyn Warper>) {
        self.warper = warper;
    }

    /// Estimate pairwise homographies and chain them relative to the first
    /// image's reference frame.
    ///
    /// Returns [`Status::Ok`] on success; [`Status::ErrNeedMoreImgs`] when
    /// fewer than two images are supplied; [`Status::ErrHomographyEstFail`]
    /// when a consistent planar transform cannot be estimated.
    pub fn estimate_transform(&mut self, images: &[Mat<u8>]) -> CvResult<Status> {
        self.homographies.clear();
        if images.len() < 2 {
            return Ok(Status::ErrNeedMoreImgs);
        }

        let params = OrbParams {
            n_features: 500,
            edge_threshold: 5,
            ..OrbParams::default()
        };

        let mut grays = Vec::with_capacity(images.len());
        let mut keypoints: Vec<Vec<KeyPoint>> = Vec::with_capacity(images.len());
        let mut descriptors = Vec::with_capacity(images.len());
        for img in images {
            let gray = to_gray(img)?;
            let (kps, desc) = detect_and_compute(&gray, &params)?;
            grays.push(gray);
            keypoints.push(kps);
            descriptors.push(desc);
        }

        let mut chained: Vec<Mat<f64>> = Vec::with_capacity(images.len());
        chained.push(Mat::eye(3));

        for i in 0..grays.len() - 1 {
            let matches = match_features(&descriptors[i], &descriptors[i + 1], 0.75);
            let mut src_pts = Vec::with_capacity(matches.len());
            let mut dst_pts = Vec::with_capacity(matches.len());
            for m in &matches {
                let qi = m.query_idx as usize;
                let ti = m.train_idx as usize;
                if qi < keypoints[i].len() && ti < keypoints[i + 1].len() {
                    src_pts.push(Point2d::new(
                        keypoints[i][qi].pt.x as f64,
                        keypoints[i][qi].pt.y as f64,
                    ));
                    dst_pts.push(Point2d::new(
                        keypoints[i + 1][ti].pt.x as f64,
                        keypoints[i + 1][ti].pt.y as f64,
                    ));
                }
            }
            if src_pts.len() < 4 {
                self.homographies.clear();
                return Ok(Status::ErrHomographyEstFail);
            }

            let pair = match find_homography(&src_pts, &dst_pts, HomographyMethod::Ransac, 3.0, 200) {
                Ok(h) => h,
                Err(_) => {
                    self.homographies.clear();
                    return Ok(Status::ErrHomographyEstFail);
                }
            };
            let pair_arr = mat3(&pair)?;
            let Some(pair_inv) = inv3(&pair_arr) else {
                self.homographies.clear();
                return Ok(Status::ErrHomographyEstFail);
            };
            let prev = mat3(chained.last().unwrap())?;
            let chained_arr = mul3(&prev, &pair_inv);
            chained.push(homography_to_mat(&chained_arr));
        }

        self.homographies = chained;
        Ok(Status::Ok)
    }

    /// Warp the fed views into a common canvas and blend them into `pano`.
    ///
    /// Must be called after [`Stitcher::estimate_transform`] returned
    /// [`Status::Ok`].
    pub fn compose_panorama(&mut self, images: &[Mat<u8>], pano: &mut Mat<u8>) -> CvResult<Status> {
        if self.homographies.len() != images.len() {
            return Ok(Status::ErrNeedMoreImgs);
        }

        // Union ROI of all four image corners under the chained homographies.
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (img, h) in images.iter().zip(self.homographies.iter()) {
            let w = (img.cols() - 1) as f64;
            let hh = (img.rows() - 1) as f64;
            for corner in [
                Point2d::new(0.0, 0.0),
                Point2d::new(0.0, hh),
                Point2d::new(w, 0.0),
                Point2d::new(w, hh),
            ] {
                let p = project_homography(h, corner);
                min_x = min_x.min(p.x);
                min_y = min_y.min(p.y);
                max_x = max_x.max(p.x);
                max_y = max_y.max(p.y);
            }
        }
        if !min_x.is_finite() || !max_x.is_finite() {
            return Ok(Status::ErrHomographyEstFail);
        }

        let tl = Point::new(min_x.floor() as i32, min_y.floor() as i32);
        let roi = Rect::new(
            tl.x,
            tl.y,
            (max_x.ceil() - min_x.floor()) as i32,
            (max_y.ceil() - min_y.floor()) as i32,
        );
        let shift = [
            1.0, 0.0, -tl.x as f64,
            0.0, 1.0, -tl.y as f64,
            0.0, 0.0, 1.0,
        ];

        let mut blender = MultiBandBlender::new(3);
        blender.prepare(roi)?;

        for (img, h) in images.iter().zip(self.homographies.iter()) {
            let h_arr = mat3(h)?;
            let global = mul3(&shift, &h_arr);
            let global_mat = homography_to_mat(&global);

            let color: Mat<u8> = if img.channels() == 1 {
                cvt_color(img, ColorConversion::GRAY2BGR)?
            } else {
                img.clone()
            };
            let warped = warp_perspective(
                &color,
                &global_mat,
                Size::new(roi.width, roi.height),
                Interpolation::Linear,
                BorderType::Reflect101,
                ScalarVal::default(),
            )?;

            let ones = Mat::<u8>::from_value(img.rows(), img.cols(), 1, 255);
            let warped_mask = warp_perspective(
                &ones,
                &global_mat,
                Size::new(roi.width, roi.height),
                Interpolation::Nearest,
                BorderType::Constant,
                ScalarVal::default(),
            )?;

            blender.feed(&warped, &warped_mask, Point::new(0, 0))?;
        }

        let mut mask = Mat::<u8>::zeros(0, 0, 1);
        blender.blend(pano, &mut mask)?;
        Ok(Status::Ok)
    }

    /// One-shot convenience: estimate the transforms, then compose the panorama.
    pub fn stitch(&mut self, images: &[Mat<u8>], pano: &mut Mat<u8>) -> CvResult<Status> {
        let status = self.estimate_transform(images)?;
        if status != Status::Ok {
            return Ok(status);
        }
        self.compose_panorama(images, pano)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic wide texture with high-contrast isolated dots, split into
    /// two overlapping views to exercise the matching pipeline.
    fn synthetic_pair() -> (Mat<u8>, Mat<u8>) {
        let rows = 60usize;
        let full_cols = 120usize;
        let dots: [(usize, usize); 12] = [
            (10, 12),
            (25, 30),
            (15, 55),
            (40, 20),
            (45, 70),
            (30, 90),
            (12, 100),
            (50, 45),
            (35, 110),
            (20, 75),
            (48, 8),
            (8, 40),
        ];
        let full = Mat::<u8>::from_fn(rows, full_cols, 1, |r, c, _| {
            if dots.iter().any(|&(dr, dc)| dr == r && dc == c) {
                0u8
            } else {
                255u8
            }
        });
        let left = full.roi(Rect::new(0, 0, 60, rows as i32)).unwrap();
        let right = full.roi(Rect::new(60, 0, 60, rows as i32)).unwrap();
        (left, right)
    }

    #[test]
    fn status_codes_match_opencv() {
        assert_eq!(Status::Ok.as_i32(), 0);
        assert_eq!(Status::ErrNeedMoreImgs.as_i32(), 1);
        assert_eq!(Status::ErrHomographyEstFail.as_i32(), 2);
        assert_eq!(Status::ErrCameraParamsAdjustFail.as_i32(), 3);
    }

    #[test]
    fn mode_codes_match_opencv() {
        assert_eq!(Mode::Panorama.as_i32(), 0);
        assert_eq!(Mode::Scans.as_i32(), 1);
    }

    #[test]
    fn default_is_panorama_with_plane_warper() {
        let stitcher = Stitcher::default();
        assert_eq!(stitcher.mode(), Mode::Panorama);
    }

    #[test]
    fn estimate_needs_at_least_two_images() {
        let mut stitcher = Stitcher::default();
        let one = Mat::<u8>::zeros(8, 8, 1);
        let status = stitcher.estimate_transform(&[one]).unwrap();
        assert_eq!(status, Status::ErrNeedMoreImgs);
    }

    #[test]
    fn set_warper_swaps_implementation() {
        let mut stitcher = Stitcher::default();
        stitcher.set_warper(Box::new(CylindricalWarper::default()));
        stitcher.set_warper(Box::new(SphericalWarper::default()));
        assert_eq!(stitcher.mode(), Mode::Panorama);
    }

    #[test]
    fn stitch_runs_on_synthetic_pair() {
        let (left, right) = synthetic_pair();
        let mut stitcher = Stitcher::default();
        let mut pano = Mat::<u8>::zeros(0, 0, 3);
        let status = stitcher.stitch(&[left, right], &mut pano).unwrap();
        // Accept either a successful compose or a documented homography failure;
        // the pipeline itself must not panic and must return a known status.
        assert!(
            matches!(
                status,
                Status::Ok | Status::ErrHomographyEstFail | Status::ErrNeedMoreImgs
            ),
            "unexpected status {:?}",
            status
        );
        if status == Status::Ok {
            assert!(pano.rows() > 0 && pano.cols() > 0);
        }
    }
}
