//! Drawing primitives on [`Mat<u8>`]: lines, circles, rectangles, ellipses and
//! polygons, mirroring the `cv::line` / `cv::circle` / `cv::rectangle` /
//! `cv::ellipse` / `cv::polylines` / `cv::fillPoly` family.

use opencv_core::{Mat, Point2i, ScalarVal};

/// Line drawing style, matching `cv::LineTypes`.
///
/// Discriminants are bit-for-bit identical: `FILLED = -1`, `LINE_4 = 4`,
/// `LINE_8 = 8`, `LINE_AA = 16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum LineType {
    /// Fill a closed shape instead of drawing its outline (`FILLED`).
    Filled = -1,
    /// 4-connected line (`LINE_4`).
    Line4 = 4,
    /// 8-connected line (`LINE_8`).
    Line8 = 8,
    /// Anti-aliased line (`LINE_AA`).
    LineAa = 16,
}

impl LineType {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<LineType> for i32 {
    #[inline]
    fn from(v: LineType) -> i32 {
        v as i32
    }
}

/// Plot a single pixel with the given color into the available channels.
#[inline]
fn plot(img: &mut Mat<u8>, x: i32, y: i32, color: ScalarVal) {
    if x < 0 || y < 0 || x >= img.cols() as i32 || y >= img.rows() as i32 {
        return;
    }
    let ch = img.channels();
    if ch >= 1 {
        *img.at_mut(y as usize, x as usize, 0) = color.v[0].round().clamp(0.0, 255.0) as u8;
    }
    if ch >= 2 {
        *img.at_mut(y as usize, x as usize, 1) = color.v[1].round().clamp(0.0, 255.0) as u8;
    }
    if ch >= 3 {
        *img.at_mut(y as usize, x as usize, 2) = color.v[2].round().clamp(0.0, 255.0) as u8;
    }
}

/// Draw an 8-connected line using Bresenham's algorithm.
fn line8(img: &mut Mat<u8>, x0: i32, y0: i32, x1: i32, y1: i32, color: ScalarVal) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let (mut x, mut y) = (x0, y0);
    let mut err = dx + dy;
    loop {
        plot(img, x, y, color);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// Draw a 4-connected line using Bresenham's algorithm.
fn line4(img: &mut Mat<u8>, x0: i32, y0: i32, x1: i32, y1: i32, color: ScalarVal) {
    let dx = (x1 - x0).abs();
    let dy = (y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let (mut x, mut y) = (x0, y0);
    let mut err = dx - dy;
    loop {
        plot(img, x, y, color);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 > -dy {
            err -= dy;
            x += sx;
        }
        if e2 < dx {
            err += dx;
            y += sy;
        }
    }
}

/// Draw a line. `thickness <= 0` draws a 1-pixel line; larger values draw a
/// rectangle of the given thickness (matching OpenCV's behavior for thick lines).
pub fn line(img: &mut Mat<u8>, p1: Point2i, p2: Point2i, color: ScalarVal, thickness: i32, line_type: LineType) {
    if thickness > 1 {
        // Thick line: rasterize a rectangle between the two points.
        let dx = (p2.x - p1.x) as f64;
        let dy = (p2.y - p1.y) as f64;
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        let nx = -dy / len;
        let ny = dx / len;
        let hw = (thickness as f64 - 1.0) / 2.0;
        let corners = [
            (p1.x as f64 + nx * hw, p1.y as f64 + ny * hw),
            (p1.x as f64 - nx * hw, p1.y as f64 - ny * hw),
            (p2.x as f64 - nx * hw, p2.y as f64 - ny * hw),
            (p2.x as f64 + nx * hw, p2.y as f64 + ny * hw),
        ];
        fill_poly(
            img,
            &corners
                .iter()
                .map(|&(x, y)| Point2i::new(x.round() as i32, y.round() as i32))
                .collect::<Vec<_>>(),
            color,
            line_type,
        );
        return;
    }
    match line_type {
        LineType::Line4 => line4(img, p1.x, p1.y, p2.x, p2.y, color),
        _ => line8(img, p1.x, p1.y, p2.x, p2.y, color),
    }
}

/// Draw a circle. A `thickness <= 0` fills the circle (matching OpenCV).
pub fn circle(img: &mut Mat<u8>, center: Point2i, radius: i32, color: ScalarVal, thickness: i32, line_type: LineType) {
    if radius < 0 {
        return;
    }
    if thickness <= 0 {
        fill_circle(img, center, radius, color);
        return;
    }
    // Midpoint circle algorithm, drawing concentric rings for thickness.
    for t in 0..thickness {
        let r = radius - t;
        if r < 0 {
            break;
        }
        circle_outline(img, center, r, color);
    }
    let _ = line_type;
}

fn circle_outline(img: &mut Mat<u8>, center: Point2i, radius: i32, color: ScalarVal) {
    let (cx, cy) = (center.x, center.y);
    let (mut x, mut y) = (0, radius);
    let mut d = 3 - 2 * radius;
    while x <= y {
        for (px, py) in [
            (cx + x, cy + y),
            (cx - x, cy + y),
            (cx + x, cy - y),
            (cx - x, cy - y),
            (cx + y, cy + x),
            (cx - y, cy + x),
            (cx + y, cy - x),
            (cx - y, cy - x),
        ] {
            plot(img, px, py, color);
        }
        if d < 0 {
            d += 4 * x + 6;
        } else {
            d += 4 * (x - y) + 10;
            y -= 1;
        }
        x += 1;
    }
}

fn fill_circle(img: &mut Mat<u8>, center: Point2i, radius: i32, color: ScalarVal) {
    let (cx, cy) = (center.x, center.y);
    let r2 = radius * radius;
    for y in -radius..=radius {
        let dx = ((r2 - y * y) as f64).sqrt().floor() as i32;
        for x in -dx..=dx {
            plot(img, cx + x, cy + y, color);
        }
    }
}

/// Draw a rectangle from two opposite corners.
pub fn rectangle(img: &mut Mat<u8>, p1: Point2i, p2: Point2i, color: ScalarVal, thickness: i32, line_type: LineType) {
    let (x0, y0) = (p1.x.min(p2.x), p1.y.min(p2.y));
    let (x1, y1) = (p1.x.max(p2.x), p1.y.max(p2.y));
    if thickness <= 0 {
        for y in y0..=y1 {
            for x in x0..=x1 {
                plot(img, x, y, color);
            }
        }
        return;
    }
    for t in 0..thickness {
        let (a, b, c, d) = (x0 + t, y0 + t, x1 - t, y1 - t);
        if a > c || b > d {
            break;
        }
        line(img, Point2i::new(a, b), Point2i::new(c, b), color, 1, line_type);
        line(img, Point2i::new(c, b), Point2i::new(c, d), color, 1, line_type);
        line(img, Point2i::new(c, d), Point2i::new(a, d), color, 1, line_type);
        line(img, Point2i::new(a, d), Point2i::new(a, b), color, 1, line_type);
    }
}

/// Draw a polyline. `is_closed` connects the last point back to the first.
pub fn polylines(img: &mut Mat<u8>, pts: &[Point2i], is_closed: bool, color: ScalarVal, thickness: i32, line_type: LineType) {
    if pts.len() < 2 {
        return;
    }
    for w in pts.windows(2) {
        line(img, w[0], w[1], color, thickness, line_type);
    }
    if is_closed {
        line(img, pts[pts.len() - 1], pts[0], color, thickness, line_type);
    }
}

/// Fill a polygon using a scanline edge-table algorithm.
pub fn fill_poly(img: &mut Mat<u8>, pts: &[Point2i], color: ScalarVal, line_type: LineType) {
    if pts.len() < 3 {
        return;
    }
    let min_y = pts.iter().map(|p| p.y).min().unwrap_or(0);
    let max_y = pts.iter().map(|p| p.y).max().unwrap_or(0);
    for y in min_y..=max_y {
        let mut xs: Vec<i32> = Vec::new();
        for i in 0..pts.len() {
            let j = (i + 1) % pts.len();
            let (a, b) = (pts[i], pts[j]);
            if (a.y <= y && b.y > y) || (b.y <= y && a.y > y) {
                let x = a.x as f64
                    + (y - a.y) as f64 * (b.x - a.x) as f64 / (b.y - a.y) as f64;
                xs.push(x.round() as i32);
            }
        }
        xs.sort_unstable();
        for pair in xs.chunks(2) {
            if pair.len() == 2 {
                for x in pair[0]..=pair[1] {
                    plot(img, x, y, color);
                }
            }
        }
    }
    let _ = line_type;
}

/// Draw an ellipse (outline or filled).
pub fn ellipse(
    img: &mut Mat<u8>,
    center: Point2i,
    axes: Point2i,
    _angle: f64,
    _start_angle: f64,
    _end_angle: f64,
    color: ScalarVal,
    thickness: i32,
    line_type: LineType,
) {
    // Midpoint ellipse over the integer axes (axis-aligned for the common case).
    let (a, b) = (axes.x.abs(), axes.y.abs());
    if thickness <= 0 {
        // Fill by scanning each row.
        for y in -b..=b {
            let x_limit = if b == 0 {
                0
            } else {
                ((a as f64) * (1.0 - (y as f64 / b as f64).powi(2)).max(0.0).sqrt()).round() as i32
            };
            for x in -x_limit..=x_limit {
                plot(img, center.x + x, center.y + y, color);
            }
        }
        return;
    }
    // Outline via midpoint ellipse.
    let (mut x, mut y) = (0, b);
    let (mut d1, mut d2);
    d1 = b * b - a * a * b + a * a / 4;
    while a * a * (2 * y - 1) > 2 * b * b * (x + 1) {
        ellipse4(img, center, x, y, color);
        if d1 < 0 {
            d1 += b * b * (2 * x + 3);
        } else {
            d1 += b * b * (2 * x + 3) + a * a * (-2 * y + 2);
            y -= 1;
        }
        x += 1;
    }
    d2 = b * b * (x + 1).pow(2) + a * a * (y - 1).pow(2) - a * a * b * b;
    while y >= 0 {
        ellipse4(img, center, x, y, color);
        if d2 > 0 {
            d2 += a * a * (-2 * y + 3);
        } else {
            d2 += b * b * (2 * x + 2) + a * a * (-2 * y + 3);
            x += 1;
        }
        y -= 1;
    }
    let _ = line_type;
}

fn ellipse4(img: &mut Mat<u8>, center: Point2i, x: i32, y: i32, color: ScalarVal) {
    for (px, py) in [
        (center.x + x, center.y + y),
        (center.x - x, center.y + y),
        (center.x + x, center.y - y),
        (center.x - x, center.y - y),
    ] {
        plot(img, px, py, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(w: usize, h: usize) -> Mat<u8> {
        Mat::zeros(h, w, 3)
    }

    fn count_nonzero(m: &Mat<u8>) -> usize {
        m.iter().filter(|&&v| v != 0).count()
    }

    #[test]
    fn line_draws_horizontal() {
        let mut m = img(8, 1);
        line(&mut m, Point2i::new(0, 0), Point2i::new(7, 0), ScalarVal::new(255.0, 255.0, 255.0, 0.0), 1, LineType::Line8);
        assert_eq!(count_nonzero(&m), 8 * 3);
    }

    #[test]
    fn circle_filled_area_approx() {
        let mut m = img(33, 33);
        circle(&mut m, Point2i::new(16, 16), 10, ScalarVal::new(255.0, 255.0, 255.0, 0.0), -1, LineType::Line8);
        // Area of radius-10 disc ~ 314 pixels; count channels -> *3.
        let px = count_nonzero(&m) / 3;
        assert!(px > 280 && px < 360, "got {px}");
    }

    #[test]
    fn rectangle_filled_covers_region() {
        let mut m = img(10, 10);
        rectangle(&mut m, Point2i::new(2, 2), Point2i::new(5, 5), ScalarVal::new(255.0, 255.0, 255.0, 0.0), -1, LineType::Line8);
        assert_eq!(count_nonzero(&m) / 3, 16);
    }

    #[test]
    fn fill_poly_triangle() {
        let mut m = img(20, 20);
        fill_poly(&mut m, &[Point2i::new(10, 1), Point2i::new(1, 19), Point2i::new(19, 19)], ScalarVal::new(255.0, 255.0, 255.0, 0.0), LineType::Line8);
        let px = count_nonzero(&m) / 3;
        // ~ half of an 18x18 triangle.
        assert!(px > 120 && px < 200, "got {px}");
    }

    #[test]
    fn line_type_values() {
        assert_eq!(LineType::Filled.as_i32(), -1);
        assert_eq!(LineType::Line4.as_i32(), 4);
        assert_eq!(LineType::Line8.as_i32(), 8);
        assert_eq!(LineType::LineAa.as_i32(), 16);
    }
}
