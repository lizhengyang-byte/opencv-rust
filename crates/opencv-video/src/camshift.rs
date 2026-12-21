//! Mean-shift and CamShift object tracking on probability maps.
//!
//! Ports `modules/video/src/camshift.cpp` (`cv::meanShift`, `cv::CamShift`).

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Point, Rect, TermCriteria};

use crate::geometry::RotatedRect;

/// Image moments computed over a region of interest, relative to the ROI
/// origin.
#[derive(Debug, Default, Clone, Copy)]
struct Moments {
    m00: f64,
    m10: f64,
    m01: f64,
    mu20: f64,
    mu11: f64,
    mu02: f64,
}

fn compute_moments(roi: &Mat<u8>) -> Moments {
    let mut m = Moments::default();
    if roi.is_empty() {
        return m;
    }
    for r in 0..roi.rows() {
        for c in 0..roi.cols() {
            let v = roi.at(r, c, 0) as f64;
            if v == 0.0 {
                continue;
            }
            let x = c as f64;
            let y = r as f64;
            m.m00 += v;
            m.m10 += x * v;
            m.m01 += y * v;
        }
    }
    if m.m00.abs() < f64::EPSILON {
        return m;
    }
    let cx = m.m10 / m.m00;
    let cy = m.m01 / m.m00;
    for r in 0..roi.rows() {
        for c in 0..roi.cols() {
            let v = roi.at(r, c, 0) as f64;
            if v == 0.0 {
                continue;
            }
            let dx = c as f64 - cx;
            let dy = r as f64 - cy;
            m.mu20 += dx * dx * v;
            m.mu11 += dx * dy * v;
            m.mu02 += dy * dy * v;
        }
    }
    m
}

fn intersect(a: Rect<i32>, b: Rect<i32>) -> Rect<i32> {
    let x = a.x.max(b.x);
    let y = a.y.max(b.y);
    let right = a.right().min(b.right());
    let bottom = a.bottom().min(b.bottom());
    Rect::new(x, y, (right - x).max(0), (bottom - y).max(0))
}

/// Iteratively shift `window` toward the centroid of the probability mass,
/// matching `cv::meanShift`.
///
/// # Arguments
/// * `prob_image` — single-channel probability image.
/// * `window` — initial search window; updated in place to the final window.
/// * `criteria` — termination criteria (iteration count and/or epsilon).
///
/// # Returns
/// The number of iterations performed.
///
/// # Errors
/// * [`ErrorCode::BadNumChannels`] if the image has more than one channel.
/// * [`ErrorCode::OutOfRange`] if the window has non-positive dimensions.
pub fn mean_shift(
    prob_image: &Mat<u8>,
    window: &mut Rect<i32>,
    criteria: TermCriteria,
) -> CvResult<i32> {
    if prob_image.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "prob_image must be single-channel",
        ));
    }
    if window.height <= 0 || window.width <= 0 {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "window has non-positive sizes",
        ));
    }

    let cols = prob_image.cols() as i32;
    let rows = prob_image.rows() as i32;
    let image_rect = Rect::new(0, 0, cols, rows);
    *window = intersect(*window, image_rect);

    let eps = if criteria.is_eps() {
        criteria.epsilon.max(0.0)
    } else {
        1.0
    };
    let eps2 = (eps * eps).round() as i32;
    let niters = if criteria.is_count() {
        criteria.max_count.max(1)
    } else {
        100
    };

    let mut cur = *window;
    let mut i = 0;
    while i < niters {
        cur = intersect(cur, image_rect);
        if cur.empty() {
            cur.x = cols / 2;
            cur.y = rows / 2;
        }
        cur.width = cur.width.max(1);
        cur.height = cur.height.max(1);

        let roi = prob_image.roi(cur).unwrap_or_else(|_| Mat::<u8>::zeros(0, 0, 1));
        let m = compute_moments(&roi);
        if m.m00.abs() < f64::EPSILON {
            break;
        }

        let dx = (m.m10 / m.m00 - cur.width as f64 * 0.5).round() as i32;
        let dy = (m.m01 / m.m00 - cur.height as f64 * 0.5).round() as i32;

        let nx = (cur.x + dx).clamp(0, cols - cur.width);
        let ny = (cur.y + dy).clamp(0, rows - cur.height);

        let dx = nx - cur.x;
        let dy = ny - cur.y;
        cur.x = nx;
        cur.y = ny;

        if dx * dx + dy * dy < eps2 {
            break;
        }
        i += 1;
    }

    *window = cur;
    Ok(i)
}

/// Track the probability blob with the CamShift algorithm, matching
/// `cv::CamShift`.
///
/// # Arguments
/// * `prob_image` — single-channel probability image.
/// * `window` — initial search window; updated in place.
/// * `criteria` — termination criteria forwarded to [`mean_shift`].
///
/// # Returns
/// The oriented bounding [`RotatedRect`] of the tracked blob.
///
/// # Errors
/// Propagates the errors of [`mean_shift`].
pub fn cam_shift(
    prob_image: &Mat<u8>,
    window: &mut Rect<i32>,
    criteria: TermCriteria,
) -> CvResult<RotatedRect> {
    const TOLERANCE: i32 = 10;

    mean_shift(prob_image, window, criteria)?;

    let cols = prob_image.cols() as i32;
    let rows = prob_image.rows() as i32;

    window.x = (window.x - TOLERANCE).max(0);
    window.y = (window.y - TOLERANCE).max(0);
    window.width += 2 * TOLERANCE;
    if window.x + window.width > cols {
        window.width = cols - window.x;
    }
    window.height += 2 * TOLERANCE;
    if window.y + window.height > rows {
        window.height = rows - window.y;
    }

    let roi = prob_image.roi(*window).unwrap_or_else(|_| Mat::<u8>::zeros(0, 0, 1));
    let m = compute_moments(&roi);
    if m.m00.abs() < f64::EPSILON {
        return Ok(RotatedRect::default());
    }

    let inv_m00 = 1.0 / m.m00;
    let xc = (m.m10 * inv_m00 + window.x as f64).round() as i32;
    let yc = (m.m01 * inv_m00 + window.y as f64).round() as i32;

    let a = m.mu20 * inv_m00;
    let b = m.mu11 * inv_m00;
    let c = m.mu02 * inv_m00;

    let square = (4.0 * b * b + (a - c) * (a - c)).sqrt();
    let theta = (2.0 * b).atan2(a - c + square);

    let cs = theta.cos();
    let sn = theta.sin();

    let rotate_a = (cs * cs * m.mu20 + 2.0 * cs * sn * m.mu11 + sn * sn * m.mu02).max(0.0);
    let rotate_c = (sn * sn * m.mu20 - 2.0 * cs * sn * m.mu11 + cs * cs * m.mu02).max(0.0);

    let mut length = (rotate_a * inv_m00).sqrt() * 4.0;
    let mut width = (rotate_c * inv_m00).sqrt() * 4.0;

    let mut cs = cs;
    let mut sn = sn;
    let mut theta = theta;
    if length < width {
        std::mem::swap(&mut length, &mut width);
        std::mem::swap(&mut cs, &mut sn);
        theta = std::f64::consts::PI * 0.5 - theta;
    }

    let mut t0 = (length.abs() * cs).round() as i32;
    let mut t1 = (width.abs() * sn).round() as i32;
    t0 = t0.max(t1) + 2;
    window.width = t0.min((cols - xc) * 2);

    t0 = (length.abs() * sn).round() as i32;
    t1 = (width.abs() * cs).round() as i32;
    t0 = t0.max(t1) + 2;
    window.height = t0.min((rows - yc) * 2);

    window.x = (xc - window.width / 2).max(0);
    window.y = (yc - window.height / 2).max(0);
    window.width = (cols - window.x).min(window.width);
    window.height = (rows - window.y).min(window.height);

    let mut angle = ((std::f64::consts::PI * 0.5 + theta) * 180.0 / std::f64::consts::PI) as f32;
    while angle < 0.0 {
        angle += 360.0;
    }
    while angle >= 360.0 {
        angle -= 360.0;
    }
    if angle >= 180.0 {
        angle -= 180.0;
    }

    let center = Point::new(
        window.x as f32 + window.width as f32 * 0.5,
        window.y as f32 + window.height as f32 * 0.5,
    );
    let size = opencv_core::Size2f::new(width as f32, length as f32);
    Ok(RotatedRect::new(center, size, angle))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob_image(cols: usize, rows: usize, cx: i32, cy: i32, radius: i32) -> Mat<u8> {
        Mat::<u8>::from_fn(rows, cols, 1, |r, c, _| {
            let dx = c as i32 - cx;
            let dy = r as i32 - cy;
            if dx * dx + dy * dy <= radius * radius {
                255
            } else {
                0
            }
        })
    }

    #[test]
    fn mean_shift_converges_to_blob() {
        let img = blob_image(40, 30, 20, 15, 5);
        let mut window = Rect::new(10, 8, 10, 10);
        let iters = mean_shift(&img, &mut window, TermCriteria::eps(20, 1.0)).unwrap();
        assert!(iters >= 1);
        let center_x = window.x + window.width / 2;
        let center_y = window.y + window.height / 2;
        assert!((center_x - 20).abs() <= 3, "x = {center_x}");
        assert!((center_y - 15).abs() <= 3, "y = {center_y}");
    }

    #[test]
    fn cam_shift_returns_rect_around_blob() {
        let img = blob_image(40, 30, 20, 15, 5);
        let mut window = Rect::new(10, 8, 10, 10);
        let rect = cam_shift(&img, &mut window, TermCriteria::eps(20, 1.0)).unwrap();
        assert!((rect.center.x - 20.0).abs() <= 4.0, "center.x = {}", rect.center.x);
        assert!((rect.center.y - 15.0).abs() <= 4.0, "center.y = {}", rect.center.y);
        assert!(rect.size.width > 0.0 && rect.size.height > 0.0);
        assert!((0.0..180.0).contains(&rect.angle));
    }

    #[test]
    fn mean_shift_rejects_multi_channel() {
        let img = Mat::<u8>::zeros(5, 5, 3);
        let mut window = Rect::new(0, 0, 5, 5);
        assert!(mean_shift(&img, &mut window, TermCriteria::count(5)).is_err());
    }
}
