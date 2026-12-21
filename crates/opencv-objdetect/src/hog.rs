//! Histogram-of-Oriented-Gradients (HOG) descriptor and linear-SVM sliding
//! window detector, ported from `modules/objdetect/src/hog.cpp`.
//!
//! The implementation follows Dalal & Triggs' HOG pipeline: gradient
//! computation, per-cell orientation histograms, per-block L2-Hys
//! normalization and concatenation. Spatial bilinear interpolation of votes
//! across cells and the signed-gradient option are kept as parameters; the
//! default configuration matches OpenCV's default people-detector geometry.

use opencv_core::{CvError, CvResult, ErrorCode, Interpolation, Mat, Point, Rect, Size};
use opencv_imgproc::{cvt_color, resize, ColorConversion};

/// HOG descriptor storage order, matching `cv::HOGDescriptor::DescriptorStorageFormat`.
///
/// The discriminants are bit-for-bit identical to OpenCV:
/// `DESCR_FORMAT_COL_BY_COL = 0`, `DESCR_FORMAT_ROW_BY_ROW = 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum DescriptorStorageFormat {
    /// Block descriptors are stored column-by-column (OpenCV default).
    ColByCol = 0,
    /// Block descriptors are stored row-by-row.
    RowByRow = 1,
}

impl DescriptorStorageFormat {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<DescriptorStorageFormat> for i32 {
    #[inline]
    fn from(v: DescriptorStorageFormat) -> i32 {
        v as i32
    }
}

/// One HOG detection hit: the top-left window location and its SVM score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HOGDetection {
    /// Top-left corner of the detected window.
    pub point: Point<i32>,
    /// Linear SVM response (detector dot descriptor minus the bias term).
    pub score: f64,
}

/// Histogram-of-Oriented-Gradients descriptor and object detector.
///
/// # Geometry defaults
///
/// * `win_size = (64, 128)`
/// * `block_size = (16, 16)`
/// * `block_stride = (8, 8)`
/// * `cell_size = (8, 8)`
/// * `nbins = 9`
///
/// # Simplifications versus OpenCV
///
/// * Gradient votes are assigned to their owning cell (nearest-cell); OpenCV
///   additionally applies bilinear spatial interpolation between adjacent
///   cells.
/// * The detector is a plain linear SVM dot product; no SVM overlap threshold
///   or multi-scale grouping is applied inside [`HOGDescriptor::detect`].
/// * Supplied `win_sigma` Gaussian windowing is accepted but not applied.
pub struct HOGDescriptor {
    /// Detection window size.
    pub win_size: Size<i32>,
    /// Block size.
    pub block_size: Size<i32>,
    /// Block stride.
    pub block_stride: Size<i32>,
    /// Cell size.
    pub cell_size: Size<i32>,
    /// Number of orientation bins per cell.
    pub nbins: i32,
    /// Gaussian window sigma; `0.0` selects the OpenCV default
    /// `(block_w + block_h) / 8`. Accepted but not applied in this port.
    pub win_sigma: f64,
    /// L2-Hys clipping threshold.
    pub l2_hys_threshold: f64,
    /// Apply square-root gamma correction before differencing.
    pub gamma_correction: bool,
    /// Use signed gradients (angles over `[0, 2π)`); `false` uses unsigned
    /// gradients over `[0, π)`.
    pub signed_gradient: bool,
    /// Detector descriptor storage format (kept for API compatibility).
    pub descriptor_storage_format: DescriptorStorageFormat,
    svm_detector: Vec<f32>,
    free_coef: f64,
}

impl HOGDescriptor {
    /// OpenCV-compatible constant: column-by-column descriptor order.
    pub const DESCR_FORMAT_COL_BY_COL: DescriptorStorageFormat =
        DescriptorStorageFormat::ColByCol;
    /// OpenCV-compatible constant: row-by-row descriptor order.
    pub const DESCR_FORMAT_ROW_BY_ROW: DescriptorStorageFormat =
        DescriptorStorageFormat::RowByRow;
}

impl Default for HOGDescriptor {
    fn default() -> Self {
        Self {
            win_size: Size::new(64, 128),
            block_size: Size::new(16, 16),
            block_stride: Size::new(8, 8),
            cell_size: Size::new(8, 8),
            nbins: 9,
            win_sigma: 0.0,
            l2_hys_threshold: 0.2,
            gamma_correction: false,
            signed_gradient: false,
            descriptor_storage_format: DescriptorStorageFormat::ColByCol,
            svm_detector: Vec::new(),
            free_coef: 0.0,
        }
    }
}

impl HOGDescriptor {
    /// Construct a HOG descriptor with the OpenCV-compatible geometry.
    ///
    /// Returns [`ErrorCode::BadSize`] when block/cell or window/stride
    /// dimensions are not divisible as required by the HOG layout.
    pub fn new(
        win_size: Size<i32>,
        block_size: Size<i32>,
        block_stride: Size<i32>,
        cell_size: Size<i32>,
        nbins: i32,
    ) -> CvResult<Self> {
        let hog = Self {
            win_size,
            block_size,
            block_stride,
            cell_size,
            nbins,
            ..Self::default()
        };
        hog.validate()?;
        Ok(hog)
    }

    fn validate(&self) -> CvResult<()> {
        if self.nbins <= 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "nbins must be positive"));
        }
        if self.block_size.width % self.cell_size.width != 0
            || self.block_size.height % self.cell_size.height != 0
        {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "block size must be a multiple of cell size",
            ));
        }
        if (self.win_size.width - self.block_size.width) % self.block_stride.width != 0
            || (self.win_size.height - self.block_size.height) % self.block_stride.height != 0
        {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "window/block/stride geometry is not compatible",
            ));
        }
        Ok(())
    }

    /// Number of blocks along the window width.
    pub fn blocks_x(&self) -> i32 {
        (self.win_size.width - self.block_size.width) / self.block_stride.width + 1
    }

    /// Number of blocks along the window height.
    pub fn blocks_y(&self) -> i32 {
        (self.win_size.height - self.block_size.height) / self.block_stride.height + 1
    }

    /// Length of one normalized block histogram.
    pub fn block_histogram_size(&self) -> usize {
        let cb_x = self.block_size.width / self.cell_size.width;
        let cb_y = self.block_size.height / self.cell_size.height;
        (self.nbins * cb_x * cb_y) as usize
    }

    /// Length of the full window descriptor.
    pub fn descriptor_size(&self) -> usize {
        self.block_histogram_size() * self.blocks_x() as usize * self.blocks_y() as usize
    }

    /// Install the linear SVM detector.
    ///
    /// The vector must have length [`descriptor_size`](Self::descriptor_size)
    /// (weights only) or `descriptor_size + 1` (weights followed by the bias
    /// / free coefficient), matching OpenCV's `setSVMDetector`.
    pub fn set_svm_detector(&mut self, detector: &[f32]) -> CvResult<()> {
        let desc = self.descriptor_size();
        if !detector.is_empty() && detector.len() != desc && detector.len() != desc + 1 {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                format!(
                    "SVM detector length {} does not match descriptor size {} (or +1)",
                    detector.len(),
                    desc
                ),
            ));
        }
        self.free_coef = if detector.len() == desc + 1 {
            detector[desc] as f64
        } else {
            0.0
        };
        self.svm_detector = detector.to_vec();
        Ok(())
    }

    /// The installed SVM weights (excluding the bias term).
    pub fn svm_detector(&self) -> &[f32] {
        let n = self.svm_detector.len().min(self.descriptor_size());
        &self.svm_detector[..n]
    }

    /// The SVM bias (`free_coef`).
    pub fn free_coef(&self) -> f64 {
        self.free_coef
    }

    /// Convert an 8-bit image to an owned grayscale `f64` grid.
    fn to_gray(&self, img: &Mat<u8>) -> CvResult<Vec<f64>> {
        let gray: Mat<u8> = match img.channels() {
            1 => img.clone(),
            3 => cvt_color(img, ColorConversion::BGR2GRAY)?,
            ch => {
                return Err(CvError::with_code(
                    ErrorCode::BadNumChannels,
                    format!("HOG expects 1 or 3 channels, got {ch}"),
                ));
            }
        };
        let mut out = Vec::with_capacity(gray.total_plane());
        for v in gray.as_slice() {
            let mut g = *v as f64;
            if self.gamma_correction {
                g = g.sqrt();
            }
            out.push(g);
        }
        Ok(out)
    }

    /// Compute the descriptor for one window already cropped to `win_size`.
    fn compute_window(&self, gray: &[f64]) -> CvResult<Vec<f32>> {
        let win_w = self.win_size.width as usize;
        let win_h = self.win_size.height as usize;
        if gray.len() != win_w * win_h {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "window grid does not match win_size",
            ));
        }

        let cell_w = self.cell_size.width as usize;
        let cell_h = self.cell_size.height as usize;
        let cells_x = win_w / cell_w;
        let cells_y = win_h / cell_h;
        let nbins = self.nbins as usize;

        let mut hist = vec![0.0f64; cells_y * cells_x * nbins];
        let angle_scale = if self.signed_gradient {
            nbins as f64 / (2.0 * std::f64::consts::PI)
        } else {
            nbins as f64 / std::f64::consts::PI
        };
        let two_pi = 2.0 * std::f64::consts::PI;
        let pi = std::f64::consts::PI;

        for y in 0..win_h {
            let yt = y.saturating_sub(1);
            let yb = (y + 1).min(win_h - 1);
            for x in 0..win_w {
                let xl = x.saturating_sub(1);
                let xr = (x + 1).min(win_w - 1);
                let dx = gray[y * win_w + xr] - gray[y * win_w + xl];
                let dy = gray[yb * win_w + x] - gray[yt * win_w + x];
                let mag = (dx * dx + dy * dy).sqrt();
                if mag == 0.0 {
                    continue;
                }
                let mut angle = dy.atan2(dx);
                if self.signed_gradient {
                    angle = angle.rem_euclid(two_pi);
                } else {
                    angle = angle.rem_euclid(pi);
                }
                let f = angle * angle_scale;
                let b0 = f.floor() as usize % nbins;
                let b1 = (b0 + 1) % nbins;
                let frac = f - f.floor();
                let cx = x / cell_w;
                let cy = y / cell_h;
                let base = (cy * cells_x + cx) * nbins;
                hist[base + b0] += mag * (1.0 - frac);
                hist[base + b1] += mag * frac;
            }
        }

        let blocks_x = self.blocks_x() as usize;
        let blocks_y = self.blocks_y() as usize;
        let cb_x = (self.block_size.width / self.cell_size.width) as usize;
        let cb_y = (self.block_size.height / self.cell_size.height) as usize;
        let stride_x = self.block_stride.width as usize;
        let stride_y = self.block_stride.height as usize;

        let mut descriptor = Vec::with_capacity(self.descriptor_size());
        let threshold = self.l2_hys_threshold;

        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let block_x = bx * stride_x;
                let block_y = by * stride_y;
                let mut block_hist = Vec::with_capacity(self.block_histogram_size());
                for cy in 0..cb_y {
                    for cx in 0..cb_x {
                        let cell_x = block_x / cell_w + cx;
                        let cell_y = block_y / cell_h + cy;
                        let base = (cell_y * cells_x + cell_x) * nbins;
                        for b in 0..nbins {
                            block_hist.push(hist[base + b]);
                        }
                    }
                }
                // L2-Hys normalization.
                let norm = block_hist.iter().map(|v| v * v).sum::<f64>().sqrt();
                if norm > 1e-5 {
                    for v in block_hist.iter_mut() {
                        let clipped = v.min(threshold).max(-threshold);
                        *v = clipped / norm;
                    }
                }
                descriptor.extend(block_hist.into_iter().map(|v| v as f32));
            }
        }

        Ok(descriptor)
    }

    /// Compute descriptors for the windows at the given locations.
    ///
    /// Each `location` is the top-left corner of a `win_size` window. A
    /// location whose window does not fit inside the image is skipped. An
    /// empty `locations` slice yields a single descriptor for the window at
    /// `(0, 0)`.
    pub fn compute(&self, img: &Mat<u8>, locations: &[Point<i32>]) -> CvResult<Vec<Vec<f32>>> {
        let gray = self.to_gray(img)?;
        let win_w = self.win_size.width as usize;
        let win_h = self.win_size.height as usize;
        if img.cols() < win_w || img.rows() < win_h {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "image is smaller than the detection window",
            ));
        }

        let locs: Vec<Point<i32>> = if locations.is_empty() {
            vec![Point::new(0, 0)]
        } else {
            locations.to_vec()
        };

        let mut descriptors = Vec::with_capacity(locs.len());
        for loc in locs {
            if loc.x < 0 || loc.y < 0 {
                continue;
            }
            let x0 = loc.x as usize;
            let y0 = loc.y as usize;
            if x0 + win_w > img.cols() || y0 + win_h > img.rows() {
                continue;
            }
            let mut window = Vec::with_capacity(win_w * win_h);
            for y in 0..win_h {
                let row = (y0 + y) * img.cols() + x0;
                window.extend_from_slice(&gray[row..row + win_w]);
            }
            descriptors.push(self.compute_window(&window)?);
        }
        Ok(descriptors)
    }

    /// Single-scale sliding-window detection.
    ///
    /// Scores every `win_size` window on the grid defined by `win_stride` and
    /// returns those whose SVM response is at least `hit_threshold`. The
    /// `padding` argument is accepted for API compatibility; this port scans
    /// only the in-bounds region.
    pub fn detect(
        &self,
        img: &Mat<u8>,
        hit_threshold: f64,
        win_stride: Size<i32>,
        padding: Size<i32>,
    ) -> CvResult<Vec<HOGDetection>> {
        if self.svm_detector.is_empty() {
            return Err(CvError::with_code(
                ErrorCode::NotFound,
                "no SVM detector set: call set_svm_detector first",
            ));
        }
        let win_w = self.win_size.width as usize;
        let win_h = self.win_size.height as usize;
        if img.cols() < win_w || img.rows() < win_h {
            return Ok(Vec::new());
        }
        let gray = self.to_gray(img)?;
        let stride_x = win_stride.width.max(1) as usize;
        let stride_y = win_stride.height.max(1) as usize;
        let _ = padding;

        let mut hits = Vec::new();
        let mut y = 0usize;
        while y + win_h <= img.rows() {
            let mut x = 0usize;
            while x + win_w <= img.cols() {
                let mut window = Vec::with_capacity(win_w * win_h);
                for wy in 0..win_h {
                    let row = (y + wy) * img.cols() + x;
                    window.extend_from_slice(&gray[row..row + win_w]);
                }
                let desc = self.compute_window(&window)?;
                let score = dot(&desc, self.svm_detector()) - self.free_coef;
                if score >= hit_threshold {
                    hits.push(HOGDetection {
                        point: Point::new(x as i32, y as i32),
                        score,
                    });
                }
                x += stride_x;
            }
            y += stride_y;
        }
        Ok(hits)
    }

    /// Multi-scale detection over an image pyramid.
    ///
    /// Windows are evaluated at successive scales starting at `1.0`, shrinking
    /// by `scale_factor` each level until the scaled window no longer fits.
    /// Detections are rescaled back to the original image and merged with
    /// [`crate::group_rectangles`] using `group_threshold` and `eps`.
    pub fn detect_multi_scale(
        &self,
        img: &Mat<u8>,
        hit_threshold: f64,
        win_stride: Size<i32>,
        padding: Size<i32>,
        scale_factor: f64,
        group_threshold: i32,
        eps: f64,
    ) -> CvResult<Vec<Rect<i32>>> {
        if self.svm_detector.is_empty() {
            return Err(CvError::with_code(
                ErrorCode::NotFound,
                "no SVM detector set: call set_svm_detector first",
            ));
        }
        if scale_factor <= 1.0 {
            return Err(CvError::with_code(
                ErrorCode::OutOfRange,
                "scale_factor must be greater than 1.0",
            ));
        }
        let win_w = self.win_size.width as f64;
        let win_h = self.win_size.height as f64;
        let mut rects: Vec<Rect<i32>> = Vec::new();
        let mut scale = 1.0;

        while win_w * scale <= img.cols() as f64 && win_h * scale <= img.rows() as f64 {
            let sw = (img.cols() as f64 / scale).round() as usize;
            let sh = (img.rows() as f64 / scale).round() as usize;
            let scaled = resize(
                img,
                Size::new(sw as i32, sh as i32),
                0.0,
                0.0,
                Interpolation::Linear,
            )?;
            let hits = self.detect(&scaled, hit_threshold, win_stride, padding)?;
            for hit in hits {
                rects.push(Rect::new(
                    (hit.point.x as f64 * scale).round() as i32,
                    (hit.point.y as f64 * scale).round() as i32,
                    (win_w * scale).round() as i32,
                    (win_h * scale).round() as i32,
                ));
            }
            scale *= scale_factor;
        }

        crate::group_rectangles(&mut rects, group_threshold, eps);
        Ok(rects)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut s = 0.0f64;
    for i in 0..n {
        s += a[i] as f64 * b[i] as f64;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_size_matches_opencv_defaults() {
        let hog = HOGDescriptor::default();
        // 9 * 2 * 2 * ((64-16)/8+1) * ((128-16)/8+1) = 3780
        assert_eq!(hog.descriptor_size(), 3780);
        assert_eq!(hog.block_histogram_size(), 36);
    }

    #[test]
    fn rejects_incompatible_geometry() {
        assert!(HOGDescriptor::new(
            Size::new(60, 120),
            Size::new(16, 16),
            Size::new(8, 8),
            Size::new(8, 8),
            9,
        )
        .is_err());
    }

    #[test]
    fn compute_runs_on_flat_image() {
        let hog = HOGDescriptor::default();
        let img = Mat::<u8>::from_value(128, 64, 1, 128);
        let descs = hog.compute(&img, &[]).unwrap();
        assert_eq!(descs.len(), 1);
        assert_eq!(descs[0].len(), 3780);
    }

    #[test]
    fn svm_detector_length_validation() {
        let mut hog = HOGDescriptor::default();
        assert!(hog.set_svm_detector(&vec![0.0f32; 3780]).is_ok());
        assert!(hog.set_svm_detector(&vec![0.0f32; 3781]).is_ok());
        assert!(hog.set_svm_detector(&[0.0f32; 10]).is_err());
    }

    #[test]
    fn detect_requires_detector() {
        let hog = HOGDescriptor::default();
        let img = Mat::<u8>::from_value(128, 64, 1, 128);
        assert!(hog
            .detect(&img, 0.0, Size::new(8, 8), Size::new(0, 0))
            .is_err());
    }
}
