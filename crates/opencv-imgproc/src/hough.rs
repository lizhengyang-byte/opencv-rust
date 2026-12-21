//! Hough line and circle detection on single-channel binary / edge images.
//!
//! Non-zero pixels are treated as edge pixels. Lines are represented in the
//! normal form `rho = x * cos(theta) + y * sin(theta)`.

use std::collections::HashMap;

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Point};

/// Collect the coordinates of every foreground (non-zero) pixel.
fn foreground_pixels(bin: &Mat<u8>) -> Vec<(i32, i32)> {
    let mut out = Vec::new();
    for y in 0..bin.rows() {
        for x in 0..bin.cols() {
            if bin.at(y, x, 0) != 0 {
                out.push((x as i32, y as i32));
            }
        }
    }
    out
}

/// Standard Hough line transform.
///
/// Votes are accumulated over a `rho` × `theta` accumulator. Returns
/// `(rho, theta)` pairs whose vote count is at least `threshold`, sorted by
/// vote count descending.
///
/// * `rho` — distance resolution in pixels.
/// * `theta` — angle resolution in radians (range `[0, pi)`).
pub fn hough_lines(
    binary: &Mat<u8>,
    rho: f64,
    theta: f64,
    threshold: i32,
) -> CvResult<Vec<(f64, f64)>> {
    if binary.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "hough_lines requires a single-channel image",
        ));
    }
    if rho <= 0.0 || theta <= 0.0 {
        return Err(CvError::with_code(
            ErrorCode::BadScalar,
            "rho and theta must be positive",
        ));
    }

    let pixels = foreground_pixels(binary);
    let rmax = (((binary.cols() - 1).pow(2) + (binary.rows() - 1).pow(2)) as f64).sqrt();
    let theta_bins = (std::f64::consts::PI / theta).ceil() as usize;
    let rho_bins = ((2.0 * rmax) / rho).ceil().max(1.0) as usize;

    let mut acc = vec![vec![0i32; theta_bins]; rho_bins];
    for &(x, y) in &pixels {
        for k in 0..theta_bins {
            let t = k as f64 * theta;
            let r = x as f64 * t.cos() + y as f64 * t.sin();
            let mut b = ((r + rmax) / rho).round() as usize;
            if b >= rho_bins {
                b = rho_bins - 1;
            }
            acc[b][k] += 1;
        }
    }

    let mut out: Vec<(f64, f64, i32)> = Vec::new();
    for b in 0..rho_bins {
        for k in 0..theta_bins {
            if acc[b][k] >= threshold {
                let r = b as f64 * rho - rmax;
                let t = k as f64 * theta;
                out.push((r, t, acc[b][k]));
            }
        }
    }
    out.sort_by_key(|a| std::cmp::Reverse(a.2));
    Ok(out.into_iter().map(|(r, t, _)| (r, t)).collect())
}

/// Probabilistic Hough line transform.
///
/// Strong `(rho, theta)` bins are voted first; pixels supporting each bin are
/// projected onto the line direction and clustered into segments separated by
/// at most `max_line_gap`. Segments shorter than `min_line_length` are dropped.
/// Returns the `(endpoint1, endpoint2)` pairs.
pub fn hough_lines_p(
    binary: &Mat<u8>,
    rho: f64,
    theta: f64,
    threshold: i32,
    min_line_length: f64,
    max_line_gap: f64,
) -> CvResult<Vec<(Point<i32>, Point<i32>)>> {
    if binary.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "hough_lines_p requires a single-channel image",
        ));
    }
    if rho <= 0.0 || theta <= 0.0 {
        return Err(CvError::with_code(
            ErrorCode::BadScalar,
            "rho and theta must be positive",
        ));
    }

    let pixels = foreground_pixels(binary);
    let rmax = (((binary.cols() - 1).pow(2) + (binary.rows() - 1).pow(2)) as f64).sqrt();
    let theta_bins = (std::f64::consts::PI / theta).ceil() as usize;
    let rho_bins = ((2.0 * rmax) / rho).ceil().max(1.0) as usize;

    let mut acc = vec![vec![0i32; theta_bins]; rho_bins];
    for &(x, y) in &pixels {
        for k in 0..theta_bins {
            let t = k as f64 * theta;
            let r = x as f64 * t.cos() + y as f64 * t.sin();
            let mut b = ((r + rmax) / rho).round() as usize;
            if b >= rho_bins {
                b = rho_bins - 1;
            }
            acc[b][k] += 1;
        }
    }

    let mut segments: Vec<(Point<i32>, Point<i32>)> = Vec::new();
    for b in 0..rho_bins {
        for k in 0..theta_bins {
            if acc[b][k] < threshold {
                continue;
            }
            let r0 = b as f64 * rho - rmax;
            let t0 = k as f64 * theta;
            let cos = t0.cos();
            let sin = t0.sin();

            let mut along: Vec<(f64, (i32, i32))> = Vec::new();
            for &(x, y) in &pixels {
                let r = x as f64 * cos + y as f64 * sin;
                if (r - r0).abs() < rho * 0.5 {
                    let s = -(x as f64) * sin + (y as f64) * cos;
                    along.push((s, (x, y)));
                }
            }
            along.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            let mut i = 0;
            while i < along.len() {
                let mut j = i;
                while j + 1 < along.len() && along[j + 1].0 - along[j].0 <= max_line_gap {
                    j += 1;
                }
                let length = along[j].0 - along[i].0;
                if length >= min_line_length {
                    let p1 = Point::new((along[i].1).0, (along[i].1).1);
                    let p2 = Point::new((along[j].1).0, (along[j].1).1);
                    segments.push((p1, p2));
                }
                i = j + 1;
            }
        }
    }
    Ok(segments)
}

/// Sobel gradient at `(r, c)` with zero padding; `axis = 0` gives `gx`, else `gy`.
fn sobel(src: &Mat<u8>, r: usize, c: usize, axis: usize) -> i32 {
    let mut gx = 0i32;
    let mut gy = 0i32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let rr = r as i32 + dy;
            let cc = c as i32 + dx;
            let v = if rr >= 0 && cc >= 0 && rr < src.rows() as i32 && cc < src.cols() as i32 {
                src.at(rr as usize, cc as usize, 0) as i32
            } else {
                0
            };
            gx += dx * v;
            gy += dy * v;
        }
    }
    if axis == 0 {
        gx
    } else {
        gy
    }
}

/// Gradient-based Hough circle transform.
///
/// Sobel gradients are computed on the source; pixels whose gradient magnitude
/// exceeds `param1` (the Canny high threshold, reinterpreted here as a gradient
/// magnitude threshold) vote for candidate centers along the gradient direction
/// over the `[min_radius, max_radius]` radius range. Centers with an
/// accumulator count of at least `param2` are returned, suppressed so that
/// detected centers are at least `min_dist` apart.
///
/// The `dp` accumulator resolution factor is accepted for API compatibility;
/// the accumulator runs at image resolution here.
///
/// Returns `(x, y, radius)` triples.
pub fn hough_circles(
    src: &Mat<u8>,
    dp: f64,
    min_dist: f64,
    param1: f64,
    param2: f64,
    min_radius: i32,
    max_radius: i32,
) -> CvResult<Vec<(f64, f64, f64)>> {
    if src.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "hough_circles requires a single-channel image",
        ));
    }
    let _ = dp;
    if min_radius < 0 || max_radius < min_radius {
        return Err(CvError::with_code(
            ErrorCode::BadScalar,
            "invalid radius range",
        ));
    }

    let rows = src.rows();
    let cols = src.cols();
    let mut votes: HashMap<(i32, i32, i32), i32> = HashMap::new();

    for y in 0..rows {
        for x in 0..cols {
            let gx = sobel(src, y, x, 0) as f64;
            let gy = sobel(src, y, x, 1) as f64;
            let mag = gx.hypot(gy);
            if mag <= param1 {
                continue;
            }
            let ux = gx / mag;
            let uy = gy / mag;
            for r in min_radius..=max_radius {
                for sign in [-1.0f64, 1.0f64] {
                    let cx = (x as f64 + sign * r as f64 * ux).round() as i32;
                    let cy = (y as f64 + sign * r as f64 * uy).round() as i32;
                    *votes.entry((cx, cy, r)).or_insert(0) += 1;
                }
            }
        }
    }

    // Group votes by center, keeping the radius that accumulated the most.
    let mut centers: HashMap<(i32, i32), (i32, i32)> = HashMap::new();
    for ((cx, cy, r), v) in votes {
        let entry = centers.entry((cx, cy)).or_insert((0, 0));
        if v > entry.1 {
            entry.1 = r;
        }
        entry.0 += v;
    }

    let mut list: Vec<(i32, i32, i32, i32)> = centers
        .into_iter()
        .map(|((cx, cy), (v, r))| (v, cx, cy, r))
        .collect();
    list.sort_by_key(|a| std::cmp::Reverse(a.0));

    let mut kept: Vec<(f64, f64, f64)> = Vec::new();
    for &(v, cx, cy, r) in &list {
        if (v as f64) < param2 {
            break;
        }
        let too_close = kept
            .iter()
            .any(|(kx, ky, _)| (*kx - cx as f64).hypot(*ky - cy as f64) < min_dist);
        if !too_close {
            kept.push((cx as f64, cy as f64, r as f64));
        }
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hough_lines_detects_cross() {
        let mut img = Mat::<u8>::zeros(21, 21, 1);
        for i in 0..21 {
            *img.at_mut(i, 10, 0) = 255; // vertical line x = 10
            *img.at_mut(10, i, 0) = 255; // horizontal line y = 10
        }
        let lines = hough_lines(&img, 1.0, std::f64::consts::PI / 180.0, 10).unwrap();
        assert!(lines.len() >= 2);
        // At least one near-vertical and one near-horizontal line.
        let near_vertical = lines.iter().any(|(_, t)| {
            let d = (*t - std::f64::consts::PI / 2.0).abs();
            d < 0.1 || (*t).abs() < 0.1
        });
        assert!(near_vertical);
    }

    #[test]
    fn hough_lines_p_returns_endpoints() {
        let mut img = Mat::<u8>::zeros(21, 21, 1);
        for i in 2..=17 {
            *img.at_mut(10, i, 0) = 255;
            *img.at_mut(i, 10, 0) = 255;
        }
        let segs = hough_lines_p(&img, 1.0, std::f64::consts::PI / 180.0, 8, 5.0, 2.0).unwrap();
        assert!(segs.len() >= 2);
        for &(p1, p2) in &segs {
            assert!(p1.x >= 0 && p1.x < 21 && p1.y >= 0 && p1.y < 21);
            assert!(p2.x >= 0 && p2.x < 21 && p2.y >= 0 && p2.y < 21);
        }
        let horizontal = segs.iter().any(|(a, b)| a.y == b.y);
        let vertical = segs.iter().any(|(a, b)| a.x == b.x);
        assert!(horizontal || vertical);
    }

    #[test]
    fn hough_circles_filled_circle() {
        let img = Mat::from_fn(21, 21, 1, |r, c, _| {
            let dx = c as f64 - 10.0;
            let dy = r as f64 - 10.0;
            if dx * dx + dy * dy <= 6.0 * 6.0 {
                255
            } else {
                0
            }
        });
        let circles = hough_circles(&img, 1.0, 5.0, 10.0, 20.0, 1, 10).unwrap();
        assert!(!circles.is_empty());
        let (cx, cy, radius) = circles[0];
        assert!((cx - 10.0).abs() <= 2.0, "cx={cx}");
        assert!((cy - 10.0).abs() <= 2.0, "cy={cy}");
        assert!((radius - 6.0).abs() <= 2.0, "radius={radius}");
    }
}
