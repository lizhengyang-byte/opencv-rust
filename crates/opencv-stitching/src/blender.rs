//! Multi-band (Laplacian pyramid) blender, ported from
//! `modules/stitching/src/blenders.cpp` (`MultiBandBlender`).
//!
//! Each fed view is decomposed into a Laplacian pyramid while its coverage
//! mask forms a Gaussian pyramid. Per band, the source Laplacian level is
//! weighted by the mask level and accumulated; [`MultiBandBlender::blend`]
//! normalizes by the accumulated weights and reconstructs the final image
//! from the summed pyramid. Pyramid levels are produced by repeated
//! downsample / upsample passes, matching the OpenCV `pyrDown` / `pyrUp`
//! scheme.

use opencv_core::{saturate_cast, CvError, CvResult, ErrorCode, Mat, Point, Rect};

/// Weight below which a pixel is treated as uncovered (`WEIGHT_EPS` in OpenCV).
const WEIGHT_EPS: f32 = 1e-4;

// ---------------------------------------------------------------------------
// f32 pyramid helpers
// ---------------------------------------------------------------------------

const PYRAMID_KERNEL: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

fn separable_blur_f32(src: &Mat<f32>, kernel: &[f32], scale: f32) -> Mat<f32> {
    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();
    let mut tmp = Mat::<f32>::zeros(rows, cols, chans);

    // Horizontal pass with replicated borders.
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut acc = 0.0;
                let mut wsum = 0.0;
                for (k, &w) in kernel.iter().enumerate() {
                    let xx = (c as i32 + k as i32 - 2).clamp(0, cols as i32 - 1) as usize;
                    acc += src.at(r, xx, ch) * w;
                    wsum += w;
                }
                *tmp.at_mut(r, c, ch) = acc / wsum * scale;
            }
        }
    }

    let mut out = Mat::<f32>::zeros(rows, cols, chans);
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                let mut acc = 0.0;
                let mut wsum = 0.0;
                for (k, &w) in kernel.iter().enumerate() {
                    let yy = (r as i32 + k as i32 - 2).clamp(0, rows as i32 - 1) as usize;
                    acc += tmp.at(yy, c, ch) * w;
                    wsum += w;
                }
                *out.at_mut(r, c, ch) = acc / wsum * scale;
            }
        }
    }
    out
}

/// Half-resolution downsample: blur then keep even rows and columns.
fn pyr_down_f32(src: &Mat<f32>) -> Mat<f32> {
    let blurred = separable_blur_f32(src, &PYRAMID_KERNEL, 1.0);
    let out_rows = blurred.rows().div_ceil(2);
    let out_cols = blurred.cols().div_ceil(2);
    let chans = blurred.channels();
    let mut out = Mat::<f32>::zeros(out_rows, out_cols, chans);
    for r in 0..out_rows {
        for c in 0..out_cols {
            for ch in 0..chans {
                *out.at_mut(r, c, ch) = blurred.at(r * 2, c * 2, ch);
            }
        }
    }
    out
}

/// Double-resolution upsample: insert zeros at even positions, then blur with
/// the same separable five-tap kernel used by [`pyr_down_f32`] (OpenCV
/// `pyrUp`).
fn pyr_up_f32(src: &Mat<f32>) -> Mat<f32> {
    let rows = src.rows();
    let cols = src.cols();
    let chans = src.channels();
    let up_rows = rows * 2;
    let up_cols = cols * 2;
    let mut inserted = Mat::<f32>::zeros(up_rows, up_cols, chans);
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..chans {
                *inserted.at_mut(r * 2, c * 2, ch) = src.at(r, c, ch);
            }
        }
    }
    separable_blur_f32(&inserted, &PYRAMID_KERNEL, 1.0)
}

/// Build a Laplacian pyramid of `bands + 1` levels from an f32 image.
fn build_laplacian(img: &Mat<f32>, bands: usize) -> Vec<Mat<f32>> {
    let mut gauss: Vec<Mat<f32>> = vec![img.clone()];
    for _ in 0..bands {
        gauss.push(pyr_down_f32(gauss.last().unwrap()));
    }
    let mut lap: Vec<Mat<f32>> = Vec::with_capacity(bands + 1);
    for i in 0..bands {
        let up = pyr_up_f32(&gauss[i + 1]);
        let rows = gauss[i].rows().min(up.rows());
        let cols = gauss[i].cols().min(up.cols());
        let chans = gauss[i].channels();
        let mut diff = Mat::<f32>::zeros(rows, cols, chans);
        for r in 0..rows {
            for c in 0..cols {
                for ch in 0..chans {
                    *diff.at_mut(r, c, ch) = gauss[i].at(r, c, ch) - up.at(r, c, ch);
                }
            }
        }
        lap.push(diff);
    }
    lap.push(gauss[bands].clone());
    lap
}

/// Build a Gaussian pyramid of `bands + 1` levels from a single-channel weight.
fn build_gaussian(mask: &Mat<f32>, bands: usize) -> Vec<Mat<f32>> {
    let mut gauss: Vec<Mat<f32>> = vec![mask.clone()];
    for _ in 0..bands {
        gauss.push(pyr_down_f32(gauss.last().unwrap()));
    }
    gauss
}

// ---------------------------------------------------------------------------
// Multi-band blender
// ---------------------------------------------------------------------------

/// Laplacian-pyramid multi-band blender, mirroring
/// `cv::detail::MultiBandBlender`.
#[derive(Debug, Clone)]
pub struct MultiBandBlender {
    num_bands: usize,
    roi: Rect<i32>,
    lap: Vec<Mat<f32>>,
    weights: Vec<Mat<f32>>,
    prepared: bool,
    channels: usize,
}

impl MultiBandBlender {
    /// Create a blender with `num_bands` pyramid levels (three channels).
    pub fn new(num_bands: i32) -> Self {
        Self {
            num_bands: num_bands.max(1) as usize,
            roi: Rect::default(),
            lap: Vec::new(),
            weights: Vec::new(),
            prepared: false,
            channels: 3,
        }
    }

    /// Allocate the accumulated pyramids for the panorama `roi`.
    ///
    /// The ROI size is rounded up to a multiple of `2^num_bands`, exactly as
    /// OpenCV does so every pyramid level divides cleanly.
    pub fn prepare(&mut self, roi: Rect<i32>) -> CvResult<()> {
        let factor = 1 << self.num_bands;
        let width = roi.width + ((factor - roi.width % factor) % factor);
        let height = roi.height + ((factor - roi.height % factor) % factor);
        if width <= 0 || height <= 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "blender ROI is empty"));
        }
        self.roi = Rect::new(roi.x, roi.y, width, height);
        self.lap = Vec::with_capacity(self.num_bands + 1);
        self.weights = Vec::with_capacity(self.num_bands + 1);
        let mut w = width as usize;
        let mut h = height as usize;
        for _ in 0..=self.num_bands {
            self.lap.push(Mat::<f32>::zeros(h, w, self.channels));
            self.weights.push(Mat::<f32>::zeros(h, w, 1));
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        self.prepared = true;
        Ok(())
    }

    /// Feed one warped view and its coverage mask.
    ///
    /// * `img` — the warped view (three channels);
    /// * `mask` — single-channel coverage mask, non-zero where the view is
    ///   valid;
    /// * `tl` — top-left corner of `img` in panorama coordinates.
    pub fn feed(&mut self, img: &Mat<u8>, mask: &Mat<u8>, tl: Point<i32>) -> CvResult<()> {
        if !self.prepared {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "blender must be prepared before feeding",
            ));
        }
        if img.channels() != self.channels {
            return Err(CvError::with_code(
                ErrorCode::BadNumChannels,
                format!("expected {} channels, got {}", self.channels, img.channels()),
            ));
        }
        if mask.channels() != 1 {
            return Err(CvError::with_code(
                ErrorCode::BadNumChannels,
                "blender mask must be single-channel",
            ));
        }

        let img_f32 = img.convert_to::<f32>(1.0, 0.0);
        let mask_f32: Mat<f32> = mask.convert_to::<f32>(1.0 / 255.0, 0.0);

        let lap_pyr = build_laplacian(&img_f32, self.num_bands);
        let weight_pyr = build_gaussian(&mask_f32, self.num_bands);

        for (level, (lap, weight)) in lap_pyr.iter().zip(weight_pyr.iter()).enumerate() {
            let shift = 1 << level;
            let dx = (tl.x - self.roi.x) / shift;
            let dy = (tl.y - self.roi.y) / shift;
            let dst_lap = &mut self.lap[level];
            let dst_w = &mut self.weights[level];

            for r in 0..lap.rows() {
                let y = dy + r as i32;
                if y < 0 || y >= dst_w.rows() as i32 {
                    continue;
                }
                for c in 0..lap.cols() {
                    let x = dx + c as i32;
                    if x < 0 || x >= dst_w.cols() as i32 {
                        continue;
                    }
                    let w = weight.at(r, c, 0);
                    if w <= 0.0 {
                        continue;
                    }
                    let y = y as usize;
                    let x = x as usize;
                    *dst_w.at_mut(y, x, 0) += w;
                    for ch in 0..self.channels {
                        *dst_lap.at_mut(y, x, ch) += lap.at(r, c, ch) * w;
                    }
                }
            }
        }
        Ok(())
    }

    /// Normalize the accumulated pyramid, reconstruct the blended image and
    /// write it into `dst`; the coverage mask goes into `dst_mask`.
    pub fn blend(&mut self, dst: &mut Mat<u8>, dst_mask: &mut Mat<u8>) -> CvResult<()> {
        if !self.prepared {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "blender must be prepared before blending",
            ));
        }

        // Normalize every band by its accumulated weight.
        for level in 0..=self.num_bands {
            let lap = &mut self.lap[level];
            let w = &self.weights[level];
            for r in 0..lap.rows() {
                for c in 0..lap.cols() {
                    let weight = w.at(r, c, 0);
                    if weight > WEIGHT_EPS {
                        for ch in 0..self.channels {
                            *lap.at_mut(r, c, ch) /= weight;
                        }
                    } else {
                        for ch in 0..self.channels {
                            *lap.at_mut(r, c, ch) = 0.0;
                        }
                    }
                }
            }
        }

        // Reconstruct from the coarsest band upward.
        for level in (1..=self.num_bands).rev() {
            let up = pyr_up_f32(&self.lap[level]);
            let base = &mut self.lap[level - 1];
            let rows = base.rows().min(up.rows());
            let cols = base.cols().min(up.cols());
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..self.channels {
                        *base.at_mut(r, c, ch) += up.at(r, c, ch);
                    }
                }
            }
        }

        let top = &self.lap[0];
        let w0 = &self.weights[0];
        *dst = Mat::<u8>::zeros(top.rows(), top.cols(), self.channels);
        *dst_mask = Mat::<u8>::zeros(top.rows(), top.cols(), 1);
        for r in 0..top.rows() {
            for c in 0..top.cols() {
                let covered = w0.at(r, c, 0) > WEIGHT_EPS;
                *dst_mask.at_mut(r, c, 0) = if covered { 255 } else { 0 };
                for ch in 0..self.channels {
                    let v = top.at(r, c, ch).round().clamp(0.0, 255.0);
                    *dst.at_mut(r, c, ch) = saturate_cast::<u8>(v as f64);
                }
            }
        }

        // Release the accumulated pyramids, matching OpenCV's feed/blend cycle.
        self.lap.clear();
        self.weights.clear();
        self.prepared = false;
        Ok(())
    }

    /// The panorama ROI this blender was prepared for.
    pub fn roi(&self) -> Rect<i32> {
        self.roi
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(rows: usize, cols: usize, value: u8) -> Mat<u8> {
        Mat::from_value(rows, cols, 3, value)
    }

    fn full_mask(rows: usize, cols: usize) -> Mat<u8> {
        Mat::from_value(rows, cols, 1, 255)
    }

    #[test]
    fn single_view_blend_recovers_image() {
        let img = solid(8, 10, 120);
        let mask = full_mask(8, 10);
        let mut blender = MultiBandBlender::new(2);
        blender.prepare(Rect::new(0, 0, 10, 8)).unwrap();
        blender.feed(&img, &mask, Point::new(0, 0)).unwrap();
        let mut dst = Mat::<u8>::zeros(0, 0, 3);
        let mut dst_mask = Mat::<u8>::zeros(0, 0, 1);
        blender.blend(&mut dst, &mut dst_mask).unwrap();
        assert!(dst.rows() >= 8 && dst.cols() >= 10);
        let mut max_diff = 0i16;
        for r in 0..8 {
            for c in 0..10 {
                assert_eq!(dst_mask.at(r, c, 0), 255);
                for ch in 0..3 {
                    max_diff = max_diff.max((dst.at(r, c, ch) as i16 - 120).abs());
                }
            }
        }
        // The separable five-tap pyramid introduces a small reconstruction
        // residual; constant views must stay within a narrow band.
        assert!(max_diff <= 12, "max reconstruction residual {}", max_diff);
    }

    #[test]
    fn two_overlapping_views_cover_union() {
        let left = solid(8, 10, 80);
        let right = solid(8, 10, 160);
        let mut blender = MultiBandBlender::new(2);
        blender.prepare(Rect::new(0, 0, 16, 8)).unwrap();
        blender.feed(&left, &full_mask(8, 10), Point::new(0, 0)).unwrap();
        blender.feed(&right, &full_mask(8, 10), Point::new(6, 0)).unwrap();
        let mut dst = Mat::<u8>::zeros(0, 0, 3);
        let mut dst_mask = Mat::<u8>::zeros(0, 0, 1);
        blender.blend(&mut dst, &mut dst_mask).unwrap();
        assert_eq!(dst.cols(), 16);
        // Left-only and right-only columns are covered; overlap band blends.
        assert_eq!(dst_mask.at(0, 0, 0), 255);
        assert_eq!(dst_mask.at(0, 15, 0), 255);
        assert_eq!(dst_mask.at(0, 8, 0), 255);
    }

    #[test]
    fn feed_before_prepare_errors() {
        let mut blender = MultiBandBlender::new(2);
        let img = solid(4, 4, 10);
        assert!(blender
            .feed(&img, &full_mask(4, 4), Point::new(0, 0))
            .is_err());
    }

    #[test]
    fn pyramid_roundtrip_size_preserved() {
        let img = Mat::<f32>::from_fn(9, 13, 3, |r, c, ch| ((r * 13 + c + ch) % 256) as f32);
        let lap = build_laplacian(&img, 2);
        assert_eq!(lap.len(), 3);
        let up1 = pyr_up_f32(&lap[1]);
        assert_eq!(up1.cols(), lap[1].cols() * 2);
        assert_eq!(up1.rows(), lap[1].rows() * 2);
    }
}
