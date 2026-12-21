//! Template matching, integral images, flood fill and distance transform.

use std::cmp::{max, min};

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Point, Rect, Scalar};
use std::collections::VecDeque;

/// Template matching method, matching `cv::TemplateMatchModes`.
/// Template matching method, matching `cv::TemplateMatchModes`.
///
/// Discriminants are bit-for-bit identical: `TM_SQDIFF = 0`, `TM_SQDIFF_NORMED = 1`,
/// `TM_CCORR = 2`, `TM_CCORR_NORMED = 3`, `TM_CCOEFF = 4`, `TM_CCOEFF_NORMED = 5`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum TemplateMatchMethod {
    /// Squared difference (`TM_SQDIFF`). Lower is better.
    #[default]
    SqDiff = 0,
    /// Normalized squared difference (`TM_SQDIFF_NORMED`). Lower is better.
    SqDiffNormed = 1,
    /// Cross-correlation (`TM_CCORR`). Higher is better.
    Ccorr = 2,
    /// Normalized cross-correlation (`TM_CCORR_NORMED`). Higher is better.
    CcorrNormed = 3,
    /// Cross-correlation coefficient (`TM_CCOEFF`). Higher is better.
    Ccoeff = 4,
    /// Normalized cross-correlation coefficient (`TM_CCOEFF_NORMED`). Higher is better.
    CcoeffNormed = 5,
}

impl TemplateMatchMethod {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<TemplateMatchMethod> for i32 {
    #[inline]
    fn from(v: TemplateMatchMethod) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for TemplateMatchMethod {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(TemplateMatchMethod::SqDiff),
            1 => Ok(TemplateMatchMethod::SqDiffNormed),
            2 => Ok(TemplateMatchMethod::Ccorr),
            3 => Ok(TemplateMatchMethod::CcorrNormed),
            4 => Ok(TemplateMatchMethod::Ccoeff),
            5 => Ok(TemplateMatchMethod::CcoeffNormed),
            other => Err(other),
        }
    }
}

/// Match a template over an image using one of the six OpenCV methods.
///
/// Both inputs must be single-channel `u8`. The output size is
/// `(image.rows - templ.rows + 1) x (image.cols - templ.cols + 1)` with `f32`
/// elements. Intermediate sums use `f64` to avoid overflow.
pub fn match_template(
    image: &Mat<u8>,
    templ: &Mat<u8>,
    method: TemplateMatchMethod,
) -> CvResult<Mat<f32>> {
    if image.channels() != 1 || templ.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "match_template requires single-channel images",
        ));
    }
    let ir = image.rows();
    let ic = image.cols();
    let tr = templ.rows();
    let tc = templ.cols();
    if tr == 0 || tc == 0 || tr > ir || tc > ic {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "template does not fit inside the image",
        ));
    }

    let n = (tr * tc) as f64;
    let mut t_sum = 0.0f64;
    let mut t_sum_sq = 0.0f64;
    for v in templ.iter() {
        let f = (*v).to_f64();
        t_sum += f;
        t_sum_sq += f * f;
    }
    let t_mean = t_sum / n;
    let t_var = (t_sum_sq - n * t_mean * t_mean).max(0.0);

    let out_rows = ir - tr + 1;
    let out_cols = ic - tc + 1;
    let mut out = Mat::<f32>::zeros(out_rows, out_cols, 1);

    for r in 0..out_rows {
        for c in 0..out_cols {
            let mut i_sum = 0.0f64;
            let mut i_sum_sq = 0.0f64;
            let mut ti_sum = 0.0f64;
            for dr in 0..tr {
                for dc in 0..tc {
                    let iv = image.at(r + dr, c + dc, 0).to_f64();
                    let tv = templ.at(dr, dc, 0).to_f64();
                    i_sum += iv;
                    i_sum_sq += iv * iv;
                    ti_sum += tv * iv;
                }
            }
            let i_mean = i_sum / n;
            let i_var = (i_sum_sq - n * i_mean * i_mean).max(0.0);

            let value = match method {
                TemplateMatchMethod::SqDiff => t_sum_sq + i_sum_sq - 2.0 * ti_sum,
                TemplateMatchMethod::SqDiffNormed => {
                    let denom = (t_sum_sq * i_sum_sq).sqrt();
                    if denom == 0.0 {
                        0.0
                    } else {
                        (t_sum_sq + i_sum_sq - 2.0 * ti_sum) / denom
                    }
                }
                TemplateMatchMethod::Ccorr => ti_sum,
                TemplateMatchMethod::CcorrNormed => {
                    let denom = (t_sum_sq * i_sum_sq).sqrt();
                    if denom == 0.0 {
                        0.0
                    } else {
                        ti_sum / denom
                    }
                }
                TemplateMatchMethod::Ccoeff => ti_sum - n * t_mean * i_mean,
                TemplateMatchMethod::CcoeffNormed => {
                    let denom = (t_var * i_var).sqrt();
                    if denom == 0.0 {
                        0.0
                    } else {
                        (ti_sum - n * t_mean * i_mean) / denom
                    }
                }
            };
            *out.at_mut(r, c, 0) = value.max(0.0) as f32;
        }
    }
    Ok(out)
}

/// Compute the summed-area table (integral image) of a single-channel image.
///
/// The output has size `(rows + 1) x (cols + 1)`; row 0 and column 0 are
/// zero padding, so that the rectangle sum over `[r0, r1) x [c0, c1)` is
/// `I[r1][c1] - I[r0][c1] - I[r1][c0] + I[r0][c0]`.
pub fn integral(src: &Mat<u8>) -> Mat<i32> {
    let rows = src.rows();
    let cols = src.cols();
    let mut out = Mat::<i32>::zeros(rows + 1, cols + 1, 1);
    for r in 0..rows {
        for c in 0..cols {
            let v = src.at(r, c, 0) as i32;
            let acc = v + out.at(r, c + 1, 0) + out.at(r + 1, c, 0) - out.at(r, c, 0);
            *out.at_mut(r + 1, c + 1, 0) = acc;
        }
    }
    out
}

/// Flood-fill the 4-connected region containing `seed`.
///
/// The region is defined by pixels sharing the seed's original value; all
/// such pixels are replaced with `new_value`. Returns the bounding rectangle
/// of the filled region (an empty rectangle when the seed is out of bounds).
pub fn flood_fill(image: &mut Mat<u8>, seed: Point<i32>, new_value: u8) -> Rect<i32> {
    let rows = image.rows() as i32;
    let cols = image.cols() as i32;
    if seed.x < 0 || seed.y < 0 || seed.x >= cols || seed.y >= rows {
        return Rect::new(0, 0, 0, 0);
    }

    let target = image.at(seed.y as usize, seed.x as usize, 0);
    if target == new_value {
        return Rect::new(seed.x, seed.y, 1, 1);
    }

    let mut queue: VecDeque<(i32, i32)> = VecDeque::new();
    queue.push_back((seed.x, seed.y));
    *image.at_mut(seed.y as usize, seed.x as usize, 0) = new_value;

    let mut min_x = seed.x;
    let mut min_y = seed.y;
    let mut max_x = seed.x;
    let mut max_y = seed.y;

    while let Some((x, y)) = queue.pop_front() {
        min_x = min(min_x, x);
        min_y = min(min_y, y);
        max_x = max(max_x, x);
        max_y = max(max_y, y);
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= cols || ny >= rows {
                continue;
            }
            if image.at(ny as usize, nx as usize, 0) == target {
                *image.at_mut(ny as usize, nx as usize, 0) = new_value;
                queue.push_back((nx, ny));
            }
        }
    }

    Rect::new(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
}

/// Exact city-block (L1) distance transform via multi-source BFS.
///
/// Non-zero pixels are foreground; the distance at every pixel is the L1
/// distance to the nearest zero pixel. Zero pixels get distance `0`.
pub fn distance_transform(src: &Mat<u8>) -> Mat<f32> {
    let rows = src.rows();
    let cols = src.cols();
    let mut dist = Mat::<f32>::zeros(rows, cols, 1);
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();

    for r in 0..rows {
        for c in 0..cols {
            if src.at(r, c, 0) == 0 {
                *dist.at_mut(r, c, 0) = 0.0;
                queue.push_back((r, c));
            } else {
                *dist.at_mut(r, c, 0) = f32::INFINITY;
            }
        }
    }
    // Foreground pixels on the image border are one step away from the
    // background outside the image; seed them as distance 1.
    for r in 0..rows {
        for c in 0..cols {
            let on_border = r == 0 || c == 0 || r == rows - 1 || c == cols - 1;
            if on_border && src.at(r, c, 0) != 0 && dist.at(r, c, 0).is_infinite() {
                *dist.at_mut(r, c, 0) = 1.0;
                queue.push_back((r, c));
            }
        }
    }

    while let Some((r, c)) = queue.pop_front() {
        let d = dist.at(r, c, 0);
        for (dr, dc) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let nr = r as i32 + dr;
            let nc = c as i32 + dc;
            if nr < 0 || nc < 0 || nr >= rows as i32 || nc >= cols as i32 {
                continue;
            }
            let (nr, nc) = (nr as usize, nc as usize);
            if dist.at(nr, nc, 0) > d + 1.0 {
                *dist.at_mut(nr, nc, 0) = d + 1.0;
                queue.push_back((nr, nc));
            }
        }
    }

    // If the image had no zero pixel, finite distances cannot exist; leave 0.
    for v in dist.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    dist
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_template_finds_location_sqdiff() {
        let mut img = Mat::<u8>::zeros(20, 20, 1);
        let templ = Mat::from_fn(5, 5, 1, |r, c, _| (50 + r * 5 + c) as u8);
        for r in 0..5 {
            for c in 0..5 {
                *img.at_mut(9 + r, 7 + c, 0) = templ.at(r, c, 0);
            }
        }
        let res = match_template(&img, &templ, TemplateMatchMethod::SqDiff).unwrap();
        assert_eq!((res.rows(), res.cols()), (16, 16));
        let mut min = f32::INFINITY;
        let mut min_pos = (0, 0);
        for r in 0..res.rows() {
            for c in 0..res.cols() {
                let v = res.at(r, c, 0);
                if v < min {
                    min = v;
                    min_pos = (r, c);
                }
            }
        }
        assert_eq!(min_pos, (9, 7));
        assert!(min < 1e-3);
    }

    #[test]
    fn match_template_ccorr_normed_peaks_at_template() {
        let mut img = Mat::<u8>::zeros(20, 20, 1);
        let templ = Mat::from_fn(5, 5, 1, |r, c, _| (80 + r * 3 + c) as u8);
        for r in 0..5 {
            for c in 0..5 {
                *img.at_mut(10 + r, 6 + c, 0) = templ.at(r, c, 0);
            }
        }
        let res = match_template(&img, &templ, TemplateMatchMethod::CcorrNormed).unwrap();
        let mut max = -f32::INFINITY;
        let mut max_pos = (0, 0);
        for r in 0..res.rows() {
            for c in 0..res.cols() {
                let v = res.at(r, c, 0);
                if v > max {
                    max = v;
                    max_pos = (r, c);
                }
            }
        }
        assert_eq!(max_pos, (10, 6));
        assert!(max > 0.99);
    }

    #[test]
    fn integral_rectangle_sum() {
        let data = (1..=9).map(|v| v as u8).collect::<Vec<_>>();
        let img = Mat::from_slice(3, 3, 1, data).unwrap();
        let sat = integral(&img);
        // Whole-image sum: 1+2+...+9 = 45.
        assert_eq!(sat.at(3, 3, 0), 45);
        // Bottom-right 2x2: 5+6+8+9 = 28.
        let sum = sat.at(3, 3, 0) - sat.at(1, 3, 0) - sat.at(3, 1, 0) + sat.at(1, 1, 0);
        assert_eq!(sum, 28);
        // Top-left 1x1: 1.
        assert_eq!(sat.at(1, 1, 0), 1);
    }

    #[test]
    fn flood_fill_bounded_region() {
        // Border of zeros, inner region of 128.
        let mut img = Mat::from_fn(7, 7, 1, |r, c, _| {
            if r == 0 || c == 0 || r == 6 || c == 6 {
                0
            } else {
                128
            }
        });
        let rect = flood_fill(&mut img, Point::new(3, 3), 200);
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (1, 1, 5, 5));
        assert_eq!(img.at(3, 3, 0), 200);
        assert_eq!(img.at(1, 1, 0), 200);
        // Outside the boundary is untouched.
        assert_eq!(img.at(0, 3, 0), 0);
        assert_eq!(img.at(6, 3, 0), 0);
    }

    #[test]
    fn distance_transform_single_pixel() {
        let mut img = Mat::<u8>::zeros(5, 5, 1);
        *img.at_mut(2, 2, 0) = 255;
        let dt = distance_transform(&img);
        assert!((dt.at(2, 2, 0) - 1.0).abs() < 1e-6);
        assert_eq!(dt.at(0, 0, 0), 0.0);
        assert_eq!(dt.at(4, 4, 0), 0.0);
    }

    #[test]
    fn distance_transform_filled_block() {
        let img = Mat::from_fn(5, 5, 1, |_, _, _| 255u8);
        let dt = distance_transform(&img);
        // Border foreground pixels are one step from the zero outside.
        assert!((dt.at(0, 2, 0) - 1.0).abs() < 1e-6);
        // The ring one step inside the border is two steps out.
        assert!((dt.at(1, 2, 0) - 2.0).abs() < 1e-6);
        // Center is three steps from the outside.
        assert!((dt.at(2, 2, 0) - 3.0).abs() < 1e-6);
    }
}
