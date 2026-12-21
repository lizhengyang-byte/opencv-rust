//! Pyramidal Lucas-Kanade sparse optical flow.
//!
//! Ports `modules/video/src/lkpyramid.cpp` (`cv::calcOpticalFlowPyrLK`).

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Point2f, Size2i, TermCriteria};

/// Flags for [`calc_optical_flow_pyr_lk`], matching the OpenCV
/// `OPTFLOW_*` constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum OpticalFlowPyrLKFlags {
    /// Use the entries of `next_pts` as the initial flow estimate
    /// (`OPTFLOW_USE_INITIAL_FLOW`).
    UseInitialFlow = 4,
    /// Return the minimal eigenvalue of the gradient matrix in `err` instead
    /// of the registration error (`OPTFLOW_LK_GET_MIN_EIGENVALS`).
    LkGetMinEigenvals = 8,
}

impl OpticalFlowPyrLKFlags {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Whether `flags` contains the given flag bit.
    #[inline]
    pub const fn has(flags: i32, bit: Self) -> bool {
        (flags & bit.as_i32()) != 0
    }
}

/// A single pyramid level kept as a contiguous float buffer.
struct PyramidLevel {
    data: Vec<f32>,
    cols: usize,
    rows: usize,
    cn: usize,
}

fn to_float(img: &Mat<u8>) -> PyramidLevel {
    let data: Vec<f32> = img.as_slice().iter().map(|v| *v as f32).collect();
    PyramidLevel {
        data,
        cols: img.cols(),
        rows: img.rows(),
        cn: img.channels(),
    }
}

/// Bilinear sample with border replication.
fn sample(level: &PyramidLevel, x: f32, y: f32, ch: usize) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let a = x - x0 as f32;
    let b = y - y0 as f32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let get = |xx: i32, yy: i32| -> f32 {
        let xx = xx.clamp(0, level.cols as i32 - 1) as usize;
        let yy = yy.clamp(0, level.rows as i32 - 1) as usize;
        level.data[(yy * level.cols + xx) * level.cn + ch]
    };
    let v00 = get(x0, y0);
    let v10 = get(x1, y0);
    let v01 = get(x0, y1);
    let v11 = get(x1, y1);
    (1.0 - a) * (1.0 - b) * v00 + a * (1.0 - b) * v10 + (1.0 - a) * b * v01 + a * b * v11
}

/// Scharr 3x3 derivatives, returned as `(gx, gy)` buffers with the same
/// channel interleaving as the input level.
fn scharr_deriv(level: &PyramidLevel) -> (Vec<f32>, Vec<f32>) {
    let cols = level.cols;
    let rows = level.rows;
    let cn = level.cn;
    let mut gx = vec![0.0f32; level.data.len()];
    let mut gy = vec![0.0f32; level.data.len()];
    let inv = 1.0 / 16.0;

    for y in 0..rows {
        for x in 0..cols {
            for ch in 0..cn {
                let mut dx = 0.0f32;
                let mut dy = 0.0f32;
                for ky in -1..=1i32 {
                    for kx in -1..=1i32 {
                        let xx = (x as i32 + kx).clamp(0, cols as i32 - 1) as usize;
                        let yy = (y as i32 + ky).clamp(0, rows as i32 - 1) as usize;
                        let v = level.data[(yy * cols + xx) * cn + ch];
                        // Scharr horizontal weights on the middle column pair.
                        let wx = match (ky, kx) {
                            (-1, -1) => -3.0,
                            (-1, 1) => 3.0,
                            (0, -1) => -10.0,
                            (0, 1) => 10.0,
                            (1, -1) => -3.0,
                            (1, 1) => 3.0,
                            _ => 0.0,
                        };
                        let wy = match (ky, kx) {
                            (-1, -1) => -3.0,
                            (-1, 0) => -10.0,
                            (-1, 1) => -3.0,
                            (1, -1) => 3.0,
                            (1, 0) => 10.0,
                            (1, 1) => 3.0,
                            _ => 0.0,
                        };
                        dx += v * wx;
                        dy += v * wy;
                    }
                }
                gx[(y * cols + x) * cn + ch] = dx * inv;
                gy[(y * cols + x) * cn + ch] = dy * inv;
            }
        }
    }
    (gx, gy)
}

/// Downscale a level by factor two using a 2x2 box average.
fn pyr_down(level: &PyramidLevel) -> PyramidLevel {
    let cols = level.cols.div_ceil(2);
    let rows = level.rows.div_ceil(2);
    let cn = level.cn;
    let mut data = vec![0.0f32; rows * cols * cn];
    for y in 0..rows {
        for x in 0..cols {
            let x0 = 2 * x;
            let y0 = 2 * y;
            let x1 = (x0 + 1).min(level.cols - 1);
            let y1 = (y0 + 1).min(level.rows - 1);
            for ch in 0..cn {
                let v00 = level.data[(y0 * level.cols + x0) * cn + ch];
                let v10 = level.data[(y0 * level.cols + x1) * cn + ch];
                let v01 = level.data[(y1 * level.cols + x0) * cn + ch];
                let v11 = level.data[(y1 * level.cols + x1) * cn + ch];
                data[(y * cols + x) * cn + ch] = (v00 + v10 + v01 + v11) * 0.25;
            }
        }
    }
    PyramidLevel { data, cols, rows, cn }
}

fn build_pyramid(img: &Mat<u8>, max_level: i32) -> Vec<PyramidLevel> {
    let mut levels = vec![to_float(img)];
    for _ in 0..max_level.max(0) {
        let last = levels.last().expect("pyramid non-empty");
        if last.cols < 2 || last.rows < 2 {
            break;
        }
        levels.push(pyr_down(last));
    }
    levels
}

#[inline]
fn mul(p: Point2f, s: f32) -> Point2f {
    Point2f::new(p.x * s, p.y * s)
}

fn sample_grad(
    g: &[f32],
    level: &PyramidLevel,
    x: f32,
    y: f32,
    ch: usize,
) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let a = x - x0 as f32;
    let b = y - y0 as f32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let get = |xx: i32, yy: i32| -> f32 {
        let xx = xx.clamp(0, level.cols as i32 - 1) as usize;
        let yy = yy.clamp(0, level.rows as i32 - 1) as usize;
        g[(yy * level.cols + xx) * level.cn + ch]
    };
    let v00 = get(x0, y0);
    let v10 = get(x1, y0);
    let v01 = get(x0, y1);
    let v11 = get(x1, y1);
    (1.0 - a) * (1.0 - b) * v00 + a * (1.0 - b) * v10 + (1.0 - a) * b * v01 + a * b * v11
}

/// Computes the optical flow for a sparse set of points using the pyramidal
/// Lucas-Kanade method, matching `cv::calcOpticalFlowPyrLK`.
///
/// # Arguments
/// * `prev` — first frame, 8-bit single- or three-channel image.
/// * `next` — second frame, same size and channels as `prev`.
/// * `prev_pts` — points tracked in `prev`.
/// * `next_pts` — estimated points in `next`; on input it may carry the
///   initial flow estimate when [`OpticalFlowPyrLKFlags::UseInitialFlow`] is
///   set. On output it holds the refined locations.
/// * `status` — per-point flag: `1` when the point was tracked, `0` otherwise.
/// * `err` — per-point error (minimal eigenvalue or mean registration error,
///   depending on the flags).
/// * `win_size` — size of the search window at each pyramid level.
/// * `max_level` — zero-based maximal pyramid level; `0` disables pyramids.
/// * `criteria` — termination criteria of the iterative LK search.
/// * `flags` — combination of [`OpticalFlowPyrLKFlags`] bits.
/// * `min_eig_threshold` — minimum accepted eigenvalue of the second-moment
///   matrix; weaker points are marked untracked.
///
/// # Defaults (OpenCV reference)
/// `win_size = Size(21, 21)`, `max_level = 3`,
/// `criteria = TermCriteria(COUNT | EPS, 30, 0.01)`, `flags = 0`,
/// `min_eig_threshold = 1e-4`.
///
/// # Errors
/// * [`ErrorCode::BadSize`] if the frames differ in size or channels, or the
///   point/status/error slices have unequal lengths.
/// * [`ErrorCode::OutOfRange`] if `win_size` is smaller than 2 in any side.
pub fn calc_optical_flow_pyr_lk(
    prev: &Mat<u8>,
    next: &Mat<u8>,
    prev_pts: &[Point2f],
    next_pts: &mut [Point2f],
    status: &mut [u8],
    err: &mut [f32],
    win_size: Size2i,
    max_level: i32,
    criteria: TermCriteria,
    flags: i32,
    min_eig_threshold: f32,
) -> CvResult<()> {
    if prev.rows() != next.rows()
        || prev.cols() != next.cols()
        || prev.channels() != next.channels()
    {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "prev and next must have equal size and channels",
        ));
    }
    let n = prev_pts.len();
    if next_pts.len() != n || status.len() != n || err.len() != n {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "prev_pts, next_pts, status and err must have equal lengths",
        ));
    }
    if win_size.width < 2 || win_size.height < 2 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "win_size sides must be at least 2",
        ));
    }

    let prev_pyr = build_pyramid(prev, max_level);
    let next_pyr = build_pyramid(next, max_level);
    let top_level = (prev_pyr.len() - 1) as i32;

    let max_count = if criteria.is_count() {
        criteria.max_count.clamp(1, 100)
    } else {
        30
    };
    let eps = if criteria.is_eps() {
        criteria.epsilon.clamp(0.0, 10.0).powi(2)
    } else {
        0.01f64.powi(2)
    };

    let half_win = Point2f::new(
        (win_size.width - 1) as f32 * 0.5,
        (win_size.height - 1) as f32 * 0.5,
    );
    let area = (win_size.width * win_size.height) as f32;

    for i in 0..n {
        status[i] = 1;
        err[i] = 0.0;
    }

    for level in (0..=top_level).rev() {
        let p_level = &prev_pyr[level as usize];
        let n_level = &next_pyr[level as usize];
        let (gx, gy) = scharr_deriv(p_level);
        let scale = 1.0 / (1 << level) as f32;

        for i in 0..n {
            if status[i] == 0 {
                continue;
            }
            let prev_pt = mul(prev_pts[i], scale);
            let mut next_pt = if level == top_level {
                if OpticalFlowPyrLKFlags::has(flags, OpticalFlowPyrLKFlags::UseInitialFlow) {
                    mul(next_pts[i], scale)
                } else {
                    prev_pt
                }
            } else {
                mul(next_pts[i], 2.0)
            };
            next_pts[i] = next_pt;

            // Out-of-bounds check on the previous patch location.
            if prev_pt.x < -win_size.width as f32
                || prev_pt.x >= p_level.cols as f32
                || prev_pt.y < -win_size.height as f32
                || prev_pt.y >= p_level.rows as f32
            {
                if level == 0 {
                    status[i] = 0;
                }
                continue;
            }

            // Accumulate the gradient second-moment matrix over the window.
            let mut a11 = 0.0f32;
            let mut a12 = 0.0f32;
            let mut a22 = 0.0f32;
            for wy in 0..win_size.height {
                for wx in 0..win_size.width {
                    let x = prev_pt.x - half_win.x + wx as f32;
                    let y = prev_pt.y - half_win.y + wy as f32;
                    for ch in 0..p_level.cn {
                        let ix = sample_grad(&gx, p_level, x, y, ch);
                        let iy = sample_grad(&gy, p_level, x, y, ch);
                        a11 += ix * ix;
                        a12 += ix * iy;
                        a22 += iy * iy;
                    }
                }
            }

            let det = a11 * a22 - a12 * a12;
            let min_eig = (a22 + a11 - ((a11 - a22) * (a11 - a22) + 4.0 * a12 * a12).sqrt())
                / (2.0 * area);

            if OpticalFlowPyrLKFlags::has(flags, OpticalFlowPyrLKFlags::LkGetMinEigenvals) {
                err[i] = min_eig;
            }

            if min_eig < min_eig_threshold || det < f32::EPSILON {
                if level == 0 {
                    status[i] = 0;
                }
                continue;
            }

            let inv_det = 1.0 / det;
            let mut prev_delta = Point2f::new(0.0, 0.0);

            for j in 0..max_count {
                let mut b1 = 0.0f32;
                let mut b2 = 0.0f32;
                for wy in 0..win_size.height {
                    for wx in 0..win_size.width {
                        let ox = wx as f32 - half_win.x;
                        let oy = wy as f32 - half_win.y;
                        let xp = prev_pt.x + ox;
                        let yp = prev_pt.y + oy;
                        let xn = next_pt.x + ox;
                        let yn = next_pt.y + oy;
                        for ch in 0..p_level.cn {
                            let i_val = sample(p_level, xp, yp, ch);
                            let j_val = sample(n_level, xn, yn, ch);
                            let diff = j_val - i_val;
                            let ix = sample_grad(&gx, p_level, xp, yp, ch);
                            let iy = sample_grad(&gy, p_level, xp, yp, ch);
                            b1 += ix * diff;
                            b2 += iy * diff;
                        }
                    }
                }

                let delta = Point2f::new(
                    (a12 * b2 - a22 * b1) * inv_det,
                    (a12 * b1 - a11 * b2) * inv_det,
                );
                next_pt = next_pt + delta;
                next_pts[i] = next_pt;

                if delta.x * delta.x + delta.y * delta.y <= eps as f32 {
                    break;
                }
                if j > 0
                    && (delta.x + prev_delta.x).abs() < 0.01
                    && (delta.y + prev_delta.y).abs() < 0.01
                {
                    next_pts[i] = next_pt - mul(delta, 0.5);
                    break;
                }
                prev_delta = delta;
            }

            if level == 0
                && status[i] == 1
                && !OpticalFlowPyrLKFlags::has(flags, OpticalFlowPyrLKFlags::LkGetMinEigenvals)
            {
                let inext_x = next_pt.x.floor() as i32;
                let inext_y = next_pt.y.floor() as i32;
                if inext_x < -win_size.width
                    || inext_x >= n_level.cols as i32
                    || inext_y < -win_size.height
                    || inext_y >= n_level.rows as i32
                {
                    status[i] = 0;
                    continue;
                }
                let mut errval = 0.0f32;
                for wy in 0..win_size.height {
                    for wx in 0..win_size.width {
                        let ox = wx as f32 - half_win.x;
                        let oy = wy as f32 - half_win.y;
                        for ch in 0..p_level.cn {
                            let i_val = sample(p_level, prev_pt.x + ox, prev_pt.y + oy, ch);
                            let j_val = sample(n_level, next_pt.x + ox, next_pt.y + oy, ch);
                            errval += (j_val - i_val).abs();
                        }
                    }
                }
                err[i] = errval / (32.0 * win_size.width as f32 * p_level.cn as f32 * area);
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv_core::TermCriteria;

    #[test]
    fn flag_constants_match_opencv() {
        assert_eq!(OpticalFlowPyrLKFlags::UseInitialFlow.as_i32(), 4);
        assert_eq!(OpticalFlowPyrLKFlags::LkGetMinEigenvals.as_i32(), 8);
    }

    #[test]
    fn tracks_small_translation() {
        // Deterministic texture with gradients in both directions.
        let rows = 30usize;
        let cols = 40usize;
        let prev = Mat::<u8>::from_fn(rows, cols, 1, |r, c, _| {
            ((r * 3 + c * 5 + ((r * c) % 11) * 7) % 256) as u8
        });
        // Next frame is prev shifted by (dx=2, dy=1): next(r,c) = prev(r-dy, c-dx).
        let dx = 2f32;
        let dy = 1f32;
        let next = Mat::<u8>::from_fn(rows, cols, 1, |r, c, _| {
            let sr = (r as i32 - dy as i32).clamp(0, rows as i32 - 1) as usize;
            let sc = (c as i32 - dx as i32).clamp(0, cols as i32 - 1) as usize;
            prev.at(sr, sc, 0)
        });

        let prev_pts = vec![
            Point2f::new(12.0, 10.0),
            Point2f::new(20.0, 15.0),
            Point2f::new(28.0, 20.0),
        ];
        let mut next_pts = prev_pts.clone();
        let mut status = vec![0u8; 3];
        let mut err = vec![0.0f32; 3];

        calc_optical_flow_pyr_lk(
            &prev,
            &next,
            &prev_pts,
            &mut next_pts,
            &mut status,
            &mut err,
            Size2i::new(11, 11),
            2,
            TermCriteria::eps(20, 0.01),
            0,
            1e-4,
        )
        .unwrap();

        for i in 0..3 {
            assert_eq!(status[i], 1, "point {i} rejected");
            let flow = next_pts[i] - prev_pts[i];
            assert!(
                (flow.x - dx).abs() <= 1.5 && (flow.y - dy).abs() <= 1.5,
                "point {i} flow = {:?}, expected ~ ({dx}, {dy})",
                flow
            );
        }
    }

    #[test]
    fn rejects_mismatched_dimensions() {
        let prev = Mat::<u8>::zeros(5, 5, 1);
        let next = Mat::<u8>::zeros(5, 6, 1);
        let pts = vec![Point2f::new(1.0, 1.0)];
        let mut npts = pts.clone();
        let mut status = vec![0u8; 1];
        let mut err = vec![0.0f32; 1];
        assert!(calc_optical_flow_pyr_lk(
            &prev,
            &next,
            &pts,
            &mut npts,
            &mut status,
            &mut err,
            Size2i::new(5, 5),
            0,
            TermCriteria::count(10),
            0,
            1e-4,
        )
        .is_err());
    }
}
