//! Gain-based exposure compensation, ported from
//! `modules/stitching/src/exposure_compensate.cpp` (`GainCompensator`).
//!
//! Given overlapping views, the compensator estimates a per-image scalar gain
//! that balances mean intensity across pairwise overlaps. A small regularized
//! linear system (alpha / beta prior, matching OpenCV) is solved once;
//! [`GainCompensator::apply`] multiplies an image by its stored gain.

use opencv_core::{
    saturate_cast, CvError, CvResult, ErrorCode, Mat, Point, Rect, Size,
};

/// Regularization constants from `GainCompensator::singleFeed`.
const ALPHA: f64 = 0.01;
const BETA: f64 = 100.0;

/// Overlap ROI of two rectangles positioned by `c1`/`c2` with sizes `s1`/`s2`.
///
/// Returns `None` when the rectangles do not intersect.
fn overlap_roi(
    c1: Point<i32>,
    s1: Size<i32>,
    c2: Point<i32>,
    s2: Size<i32>,
) -> Option<Rect<i32>> {
    let left = c1.x.max(c2.x);
    let top = c1.y.max(c2.y);
    let right = (c1.x + s1.width).min(c2.x + s2.width);
    let bottom = (c1.y + s1.height).min(c2.y + s2.height);
    if right <= left || bottom <= top {
        None
    } else {
        Some(Rect::new(left, top, right - left, bottom - top))
    }
}

/// Gaussian elimination with partial pivoting: solve `A x = b`.
fn solve_linear(a: &[Vec<f64>], b: &[f64]) -> CvResult<Vec<f64>> {
    let n = a.len();
    if n == 0 || b.len() != n {
        return Err(CvError::with_code(ErrorCode::BadSize, "invalid linear system"));
    }
    let mut m: Vec<Vec<f64>> = a.to_vec();
    let mut rhs = b.to_vec();

    for k in 0..n {
        let mut max = m[k][k].abs();
        let mut pivot = k;
        for r in (k + 1)..n {
            let v = m[r][k].abs();
            if v > max {
                max = v;
                pivot = r;
            }
        }
        if max < 1e-12 {
            return Err(CvError::with_code(ErrorCode::Generic, "singular gain system"));
        }
        if pivot != k {
            m.swap(k, pivot);
            rhs.swap(k, pivot);
        }
        for r in (k + 1)..n {
            let f = m[r][k] / m[k][k];
            for c in k..n {
                m[r][c] -= f * m[k][c];
            }
            rhs[r] -= f * rhs[k];
        }
    }

    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = rhs[r];
        for c in (r + 1)..n {
            s -= m[r][c] * x[c];
        }
        x[r] = s / m[r][r];
    }
    Ok(x)
}

/// Per-image scalar gain exposure compensator, mirroring
/// `cv::detail::GainCompensator`.
#[derive(Debug, Clone, Default)]
pub struct GainCompensator {
    gains: Vec<f64>,
}

impl GainCompensator {
    /// Create an empty compensator (all gains default to `1.0` once images are
    /// fed).
    pub fn new() -> Self {
        Self::default()
    }

    /// Estimate per-image gains from the given images and overlap masks.
    ///
    /// * `corners` — top-left corner of each image in the panorama plane;
    /// * `images` — the input views (1 or 3 channels, 8-bit);
    /// * `masks` — single-channel masks; pixels equal to `255` belong to the
    ///   view and participate in overlap statistics.
    ///
    /// On a singular or degenerate system every gain is left at `1.0`.
    pub fn feed(
        &mut self,
        corners: &[Point<i32>],
        images: &[Mat<u8>],
        masks: &[Mat<u8>],
    ) -> CvResult<()> {
        let n = images.len();
        if n == 0 {
            self.gains = Vec::new();
            return Ok(());
        }
        if corners.len() != n || masks.len() != n {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "corners, images and masks must have equal length",
            ));
        }
        let chans = images[0].channels();
        if chans != 1 && chans != 3 {
            return Err(CvError::with_code(
                ErrorCode::BadNumChannels,
                "gain compensation supports 1 or 3 channels",
            ));
        }
        for img in images {
            if img.channels() != chans {
                return Err(CvError::with_code(
                    ErrorCode::BadNumChannels,
                    "all images must share the same channel count",
                ));
            }
        }

        let mut n_overlap = vec![vec![0usize; n]; n];
        let mut isum = vec![vec![0.0f64; n]; n];
        let mut skip = vec![true; n];

        for i in 0..n {
            for j in i..n {
                let Some(roi) = overlap_roi(
                    corners[i],
                    Size::new(images[i].cols() as i32, images[i].rows() as i32),
                    corners[j],
                    Size::new(images[j].cols() as i32, images[j].rows() as i32),
                ) else {
                    continue;
                };
                let x0 = roi.x - corners[i].x;
                let y0 = roi.y - corners[i].y;
                let x1 = roi.x - corners[j].x;
                let y1 = roi.y - corners[j].y;
                let w = roi.width as usize;
                let h = roi.height as usize;

                let mut intersect_count = 0usize;
                let mut isum1 = 0.0f64;
                let mut isum2 = 0.0f64;

                for yy in 0..h {
                    for xx in 0..w {
                        let inside1 = masks[i].at(y0 as usize + yy, x0 as usize + xx, 0) == 255;
                        let inside2 = masks[j].at(y1 as usize + yy, x1 as usize + xx, 0) == 255;
                        if inside1 && inside2 {
                            intersect_count += 1;
                            if chans == 3 {
                                let p1 = images[i].pixel(y0 as usize + yy, x0 as usize + xx);
                                let p2 = images[j].pixel(y1 as usize + yy, x1 as usize + xx);
                                isum1 += p1.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
                                isum2 += p2.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
                            } else {
                                isum1 += images[i].at(y0 as usize + yy, x0 as usize + xx, 0) as f64;
                                isum2 += images[j].at(y1 as usize + yy, x1 as usize + xx, 0) as f64;
                            }
                        }
                    }
                }

                let n_ij = intersect_count.max(1);
                n_overlap[i][j] = n_ij;
                n_overlap[j][i] = n_ij;
                if intersect_count == 0 {
                    continue;
                }
                if i != j {
                    skip[i] = false;
                    skip[j] = false;
                }
                isum[i][j] = isum1 / n_overlap[i][j] as f64;
                isum[j][i] = isum2 / n_overlap[j][i] as f64;
            }
        }

        let active: Vec<usize> = (0..n).filter(|&i| !skip[i]).collect();
        self.gains = vec![1.0; n];
        if active.is_empty() {
            return Ok(());
        }

        let m = active.len();
        let mut a = vec![vec![0.0f64; m]; m];
        let mut b = vec![0.0f64; m];

        for (ki, &i) in active.iter().enumerate() {
            for (kj, &j) in active.iter().enumerate() {
                let n_ij = n_overlap[i][j] as f64;
                b[ki] += BETA * n_ij;
                a[ki][ki] += BETA * n_ij;
                if j != i {
                    a[ki][ki] += 2.0 * ALPHA * isum[i][j] * isum[i][j] * n_ij;
                    a[ki][kj] -= 2.0 * ALPHA * isum[i][j] * isum[j][i] * n_ij;
                }
            }
        }

        let solved = match solve_linear(&a, &b) {
            Ok(g) => g,
            Err(_) => return Ok(()),
        };
        for (ki, &i) in active.iter().enumerate() {
            self.gains[i] = solved[ki];
        }
        Ok(())
    }

    /// Multiply image `index` in place by its estimated gain, saturating to
    /// `[0, 255]`.
    pub fn apply(&self, index: usize, image: &mut Mat<u8>) -> CvResult<()> {
        if index >= self.gains.len() {
            return Err(CvError::with_code(
                ErrorCode::OutOfRange,
                "gain index out of range",
            ));
        }
        let g = self.gains[index];
        for v in image.iter_mut() {
            *v = saturate_cast::<u8>((*v as f64 * g).round().clamp(0.0, 255.0));
        }
        Ok(())
    }

    /// The estimated per-image gains (defaults to `1.0` before feeding).
    pub fn gains(&self) -> &[f64] {
        &self.gains
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn mask_all(rows: usize, cols: usize) -> Mat<u8> {
        Mat::from_value(rows, cols, 1, 255)
    }

    #[test]
    fn single_image_gain_is_one() {
        let img = Mat::<u8>::from_fn(6, 8, 1, |r, c, _| ((r * 8 + c) % 256) as u8);
        let mut comp = GainCompensator::new();
        comp.feed(&[Point::new(0, 0)], std::slice::from_ref(&img), &[mask_all(6, 8)])
            .unwrap();
        assert_eq!(comp.gains(), &[1.0]);
        let mut out = img.clone();
        comp.apply(0, &mut out).unwrap();
        assert_eq!(out, img);
    }

    #[test]
    fn brighter_view_receives_smaller_gain() {
        // Left view mid-tone; right view twice as bright on the same content.
        let left = Mat::<u8>::from_fn(8, 12, 1, |_r, _c, _| 100u8);
        let right = Mat::<u8>::from_fn(8, 12, 1, |_r, _c, _| 200u8);
        let mut comp = GainCompensator::new();
        comp.feed(
            &[Point::new(0, 0), Point::new(6, 0)],
            &[left, right],
            &[mask_all(8, 12), mask_all(8, 12)],
        )
        .unwrap();
        assert_eq!(comp.gains().len(), 2);
        assert!(comp.gains()[0] > comp.gains()[1]);
    }

    #[test]
    fn apply_saturates_high_gain() {
        let mut comp = GainCompensator::new();
        comp.gains = vec![2.0];
        let mut img = Mat::<u8>::from_value(2, 2, 1, 200);
        comp.apply(0, &mut img).unwrap();
        assert_eq!(img.at(0, 0, 0), 255);
    }

    #[test]
    fn length_mismatch_is_rejected() {
        let img = Mat::<u8>::zeros(4, 4, 1);
        let mut comp = GainCompensator::new();
        assert!(comp
            .feed(&[Point::new(0, 0)], std::slice::from_ref(&img), &[])
            .is_err());
    }
}
