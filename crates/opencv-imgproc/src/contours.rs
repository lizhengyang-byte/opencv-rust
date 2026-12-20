//! Contour extraction, approximation and geometric analysis.
//!
//! A contour is an ordered list of boundary points of a connected foreground
//! region in a single-channel binary image. Non-zero pixels are treated as
//! foreground.

use std::cmp::{max, min};

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Point, Rect, Scalar, ScalarVal};

/// A closed polygon boundary: ordered 2D integer points.
pub type Contour = Vec<Point<i32>>;

/// Contour retrieval hierarchy mode, matching `cv::RetrievalModes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetrievalMode {
    /// Only the extreme outer contours; holes are discarded.
    External,
    /// All contours (outer and holes) with no hierarchy grouping.
    List,
    /// Contours organized into a two-level hierarchy (outer / holes).
    CComp,
    /// Contours organized into a full tree hierarchy.
    Tree,
}

/// Contour approximation method, matching `cv::ContourApproximationModes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContourApproximation {
    /// Keep every boundary pixel.
    ChainApproxNone,
    /// Compress horizontal, vertical and diagonal runs to their endpoints.
    ChainApproxSimple,
}

/// Eight-neighbour offsets in clockwise order (used for boundary tracing).
const DIRS: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

fn is_foreground(bin: &Mat<u8>, x: i32, y: i32) -> bool {
    if x < 0 || y < 0 || x >= bin.cols() as i32 || y >= bin.rows() as i32 {
        return false;
    }
    bin.at(y as usize, x as usize, 0) != 0
}

/// Check whether `p` is a boundary pixel: foreground with at least one
/// background 8-neighbour.
fn is_boundary(bin: &Mat<u8>, x: i32, y: i32) -> bool {
    if !is_foreground(bin, x, y) {
        return false;
    }
    DIRS.iter()
        .any(|(dx, dy)| !is_foreground(bin, x + dx, y + dy))
}

/// Trace one closed boundary loop starting at `start`, following foreground
/// 8-neighbours. Returns the ordered pixel loop.
fn trace_loop(bin: &Mat<u8>, start: (i32, i32)) -> Contour {
    let mut pts: Contour = Vec::new();
    // Sentinel previous pixel: a background neighbour above the start point.
    let mut prev = (start.0, start.1 - 1);
    let mut cur = start;

    loop {
        // Stop as soon as the walk returns to the starting pixel.
        if !pts.is_empty() && cur == start {
            break;
        }
        pts.push(Point::new(cur.0, cur.1));

        // Direction from the current pixel back to the previous pixel.
        let back = (prev.0 - cur.0, prev.1 - cur.1);
        let start_idx = DIRS.iter().position(|d| *d == back).unwrap_or(0);

        let mut found: Option<(i32, i32)> = None;
        for k in 1..=8 {
            let (dx, dy) = DIRS[(start_idx + k) % 8];
            let nx = cur.0 + dx;
            let ny = cur.1 + dy;
            if is_foreground(bin, nx, ny) {
                found = Some((nx, ny));
                break;
            }
        }

        match found {
            Some(n) => {
                prev = cur;
                cur = n;
            }
            None => break,
        }
        if pts.len() > bin.total() + 8 {
            break;
        }
    }
    pts
}

/// Collapse consecutive collinear pixels in an ordered loop to endpoints.
fn approx_simple(loop_pts: &Contour) -> Contour {
    let n = loop_pts.len();
    if n <= 2 {
        return loop_pts.clone();
    }
    let mut out: Contour = Vec::with_capacity(n);
    for i in 0..n {
        let a = loop_pts[(i + n - 1) % n];
        let b = loop_pts[i];
        let c = loop_pts[(i + 1) % n];
        let d1 = (b.x - a.x, b.y - a.y);
        let d2 = (c.x - b.x, c.y - b.y);
        if d1 != d2 {
            out.push(b);
        }
    }
    out
}

/// Signed shoelace area (positive according to the vertex winding order).
fn signed_area(pts: &Contour) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        s += p.x as f64 * q.y as f64 - q.x as f64 * p.y as f64;
    }
    s / 2.0
}

/// Classify a traced loop as a hole by its winding orientation.
///
/// Outer boundaries are traced with positive signed area; hole boundaries
/// wind the opposite way and get a negative signed area.
fn is_hole(loop_pts: &Contour) -> bool {
    signed_area(loop_pts) < 0.0
}

/// Extract contours from a binary image.
///
/// Non-zero pixels are foreground. Boundaries are traced with 8-connectivity.
/// For [`RetrievalMode::External`] only outermost contours are returned; holes
/// are dropped. For [`RetrievalMode::List`] every contour is returned without
/// hierarchy grouping. The other two modes behave like `List` here.
///
/// With [`ContourApproximation::ChainApproxSimple`] straight runs are compressed
/// to their endpoints (a solid rectangle yields four corners); with
/// [`ContourApproximation::ChainApproxNone`] every boundary pixel is kept.
pub fn find_contours(
    binary: &Mat<u8>,
    mode: RetrievalMode,
    method: ContourApproximation,
) -> CvResult<Vec<Contour>> {
    if binary.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "find_contours requires a single-channel image",
        ));
    }
    let rows = binary.rows();
    let cols = binary.cols();
    let mut visited = vec![false; rows * cols];
    let mut contours: Vec<Contour> = Vec::new();

    for y in 0..rows {
        for x in 0..cols {
            let idx = y * cols + x;
            if visited[idx] || !is_boundary(binary, x as i32, y as i32) {
                continue;
            }
            let loop_pts = trace_loop(binary, (x as i32, y as i32));
            for p in &loop_pts {
                if p.x >= 0 && p.y >= 0 && p.x < cols as i32 && p.y < rows as i32 {
                    visited[p.y as usize * cols + p.x as usize] = true;
                }
            }
            if loop_pts.is_empty() {
                continue;
            }
            let hole = is_hole(&loop_pts);
            if matches!(mode, RetrievalMode::External) && hole {
                continue;
            }
            let kept = match method {
                ContourApproximation::ChainApproxNone => loop_pts,
                ContourApproximation::ChainApproxSimple => approx_simple(&loop_pts),
            };
            if kept.len() >= 2 {
                contours.push(kept);
            }
        }
    }
    Ok(contours)
}

/// Draw contours on an image.
///
/// * `contour_idx < 0` draws every contour; otherwise only the indexed contour.
/// * `thickness < 0` fills the polygon (even-odd scanline fill).
/// * `thickness >= 1` strokes the polyline with a square brush of that size.
///
/// Channel 0 is set to `color.c0()`; the remaining channels are set to the
/// corresponding components of `color`.
pub fn draw_contours(
    img: &mut Mat<u8>,
    contours: &[Contour],
    contour_idx: i32,
    color: ScalarVal,
    thickness: i32,
) {
    let targets: Vec<&Contour> = if contour_idx < 0 {
        contours.iter().collect()
    } else if let Some(c) = contours.get(contour_idx as usize) {
        vec![c]
    } else {
        Vec::new()
    };

    for contour in targets {
        if thickness < 0 {
            fill_polygon(img, contour, color);
        } else {
            let radius = thickness / 2;
            let n = contour.len();
            for i in 0..n {
                let a = contour[i];
                let b = contour[(i + 1) % n];
                stroke_line(img, a, b, color, radius);
            }
        }
    }
}

/// Stamp a filled square brush centered at `(x, y)`.
fn stamp(img: &mut Mat<u8>, x: i32, y: i32, color: ScalarVal, radius: i32) {
    let rows = img.rows() as i32;
    let cols = img.cols() as i32;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let nx = x + dx;
            let ny = y + dy;
            if nx >= 0 && ny >= 0 && nx < cols && ny < rows {
                *img.at_mut(ny as usize, nx as usize, 0) = u8::from_f64(color.c0());
                for ch in 1..img.channels() {
                    *img.at_mut(ny as usize, nx as usize, ch) = u8::from_f64(color.v[ch]);
                }
            }
        }
    }
}

/// Bresenham line with a square brush.
fn stroke_line(img: &mut Mat<u8>, p1: Point<i32>, p2: Point<i32>, color: ScalarVal, radius: i32) {
    let dx = (p2.x - p1.x).abs();
    let dy = -(p2.y - p1.y).abs();
    let sx = if p1.x < p2.x { 1 } else { -1 };
    let sy = if p1.y < p2.y { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = p1.x;
    let mut y = p1.y;
    loop {
        stamp(img, x, y, color, radius);
        if x == p2.x && y == p2.y {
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

/// Even-odd scanline polygon fill.
fn fill_polygon(img: &mut Mat<u8>, contour: &Contour, color: ScalarVal) {
    let n = contour.len();
    if n < 3 {
        return;
    }
    let mut min_y = contour[0].y;
    let mut max_y = contour[0].y;
    for p in contour {
        min_y = min(min_y, p.y);
        max_y = max(max_y, p.y);
    }
    let rows = img.rows() as i32;
    let cols = img.cols() as i32;

    for y in min_y..=max_y {
        let y_mid = y as f64 + 0.5;
        let mut xs: Vec<f64> = Vec::new();
        for i in 0..n {
            let a = contour[i];
            let b = contour[(i + 1) % n];
            let (y1, y2) = (a.y as f64, b.y as f64);
            if (y1 <= y_mid && y_mid < y2) || (y2 <= y_mid && y_mid < y1) {
                let t = (y_mid - y1) / (y2 - y1);
                let x = a.x as f64 + t * (b.x - a.x) as f64;
                xs.push(x);
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        for pair in xs.chunks(2) {
            if pair.len() == 2 {
                let x0 = pair[0].ceil() as i32;
                let x1 = pair[1].floor() as i32;
                for x in x0..=x1 {
                    if x >= 0 && x < cols && y >= 0 && y < rows {
                        *img.at_mut(y as usize, x as usize, 0) = u8::from_f64(color.c0());
                        for ch in 1..img.channels() {
                            *img.at_mut(y as usize, x as usize, ch) = u8::from_f64(color.v[ch]);
                        }
                    }
                }
            }
        }
    }
}

/// Contour area via the shoelace formula.
///
/// When `oriented` is false the absolute value is returned; when true the
/// signed value keeps the winding sign.
pub fn contour_area(contour: &Contour, oriented: bool) -> f64 {
    let s = signed_area(contour);
    if oriented {
        s
    } else {
        s.abs()
    }
}

/// Perimeter: sum of segment lengths.
///
/// When `closed` the closing segment (last point back to first) is included.
pub fn arc_length(contour: &Contour, closed: bool) -> f64 {
    let n = contour.len();
    if n < 2 {
        return 0.0;
    }
    let mut total = 0.0;
    let limit = if closed { n } else { n - 1 };
    for i in 0..limit {
        let a = contour[i];
        let b = contour[(i + 1) % n];
        let dx = (b.x - a.x) as f64;
        let dy = (b.y - a.y) as f64;
        total += dx.hypot(dy);
    }
    total
}

/// Axis-aligned bounding rectangle of the contour.
pub fn bounding_rect(contour: &Contour) -> Rect<i32> {
    if contour.is_empty() {
        return Rect::new(0, 0, 0, 0);
    }
    let mut min_x = contour[0].x;
    let mut min_y = contour[0].y;
    let mut max_x = contour[0].x;
    let mut max_y = contour[0].y;
    for p in contour {
        min_x = min(min_x, p.x);
        min_y = min(min_y, p.y);
        max_x = max(max_x, p.x);
        max_y = max(max_y, p.y);
    }
    Rect::new(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
}

/// Douglas–Peucker polygon approximation with tolerance `epsilon`.
///
/// Vertices farther than `epsilon` from the simplified segment are kept; when
/// `closed` the polygon wraps from the last point back to the first.
pub fn approx_poly_dp(contour: &Contour, epsilon: f64, closed: bool) -> Contour {
    let n = contour.len();
    if n < 3 || epsilon <= 0.0 {
        return contour.clone();
    }

    let mut pts: Contour = contour.clone();
    if closed {
        pts.push(contour[0]);
    }
    let m = pts.len();

    let mut keep = vec![false; m];
    keep[0] = true;
    keep[m - 1] = true;
    let mut stack: Vec<(usize, usize)> = vec![(0, m - 1)];

    while let Some((a, b)) = stack.pop() {
        let pa = pts[a];
        let pb = pts[b];
        let dx = pb.x - pa.x;
        let dy = pb.y - pa.y;
        let len2 = (dx * dx + dy * dy) as f64;
        let mut max_dist = -1.0;
        let mut idx = a;
        for i in (a + 1)..b {
            let p = pts[i];
            let dist = if len2 == 0.0 {
                ((p.x - pa.x).pow(2) + (p.y - pa.y).pow(2)) as f64
            } else {
                let cross = (p.x - pa.x) as f64 * dy as f64 - (p.y - pa.y) as f64 * dx as f64;
                cross.abs() / len2.sqrt()
            };
            if dist > max_dist {
                max_dist = dist;
                idx = i;
            }
        }
        if max_dist > epsilon {
            keep[idx] = true;
            stack.push((a, idx));
            stack.push((idx, b));
        }
    }

    let mut out: Contour = Vec::new();
    for i in 0..m {
        if keep[i] {
            out.push(pts[i]);
        }
    }
    // The duplicated closing endpoint is not a real vertex.
    if closed && out.len() > 1 && out[0] == out[out.len() - 1] {
        out.pop();
    }
    out
}

/// Convex hull of a point set using Andrew's monotone chain algorithm.
///
/// The hull is returned in counter-clockwise order; collinear interior points
/// on hull edges are excluded.
pub fn convex_hull(points: &Contour) -> Contour {
    let mut pts = points.clone();
    pts.sort_by(|a, b| a.x.cmp(&b.x).then(a.y.cmp(&b.y)));
    if pts.len() <= 1 {
        return pts;
    }

    let cross = |o: Point<i32>, a: Point<i32>, b: Point<i32>| -> i64 {
        (a.x - o.x) as i64 * (b.y - o.y) as i64 - (a.y - o.y) as i64 * (b.x - o.x) as i64
    };

    let mut lower: Contour = Vec::new();
    for p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 0 {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper: Contour = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 0 {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.append(&mut upper);
    lower
}

/// Connected-component labeling with 8-connectivity.
///
/// Background is label `0`; foreground labels start at `1`. Returns
/// `(number_of_labels, label_image)`.
pub fn connected_components(binary: &Mat<u8>) -> CvResult<(i32, Mat<i32>)> {
    if binary.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "connected_components requires a single-channel image",
        ));
    }
    let rows = binary.rows();
    let cols = binary.cols();
    let mut labels = Mat::<i32>::zeros(rows, cols, 1);
    let mut next_label = 1i32;

    for y in 0..rows {
        for x in 0..cols {
            if binary.at(y, x, 0) == 0 || labels.at(y, x, 0) != 0 {
                continue;
            }
            let mut queue: Vec<(usize, usize)> = vec![(y, x)];
            *labels.at_mut(y, x, 0) = next_label;
            while let Some((cy, cx)) = queue.pop() {
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as i32 + dx;
                        let ny = cy as i32 + dy;
                        if nx < 0 || ny < 0 || nx >= cols as i32 || ny >= rows as i32 {
                            continue;
                        }
                        let (nx, ny) = (nx as usize, ny as usize);
                        if binary.at(ny, nx, 0) != 0 && labels.at(ny, nx, 0) == 0 {
                            *labels.at_mut(ny, nx, 0) = next_label;
                            queue.push((ny, nx));
                        }
                    }
                }
            }
            next_label += 1;
        }
    }
    Ok((next_label - 1, labels))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square_binary(rows: usize, cols: usize, x0: i32, y0: i32, x1: i32, y1: i32) -> Mat<u8> {
        Mat::from_fn(rows, cols, 1, |r, c, _| {
            if c as i32 >= x0 && c as i32 <= x1 && r as i32 >= y0 && r as i32 <= y1 {
                255
            } else {
                0
            }
        })
    }

    #[test]
    fn square_yields_four_corners_simple() {
        let img = square_binary(20, 20, 4, 4, 15, 15);
        let contours = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximation::ChainApproxSimple,
        )
        .unwrap();
        assert_eq!(contours.len(), 1);
        assert_eq!(contours[0].len(), 4);
        let rect = bounding_rect(&contours[0]);
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (4, 4, 12, 12));
    }

    #[test]
    fn area_of_rectangle() {
        let contour = vec![
            Point::new(2, 3),
            Point::new(8, 3),
            Point::new(8, 9),
            Point::new(2, 9),
        ];
        assert!((contour_area(&contour, false) - 6.0 * 6.0).abs() < 1e-9);
    }

    #[test]
    fn perimeter_of_rectangle() {
        let contour = vec![
            Point::new(2, 3),
            Point::new(8, 3),
            Point::new(8, 9),
            Point::new(2, 9),
        ];
        let w = 6.0;
        let h = 6.0;
        assert!((arc_length(&contour, true) - 2.0 * (w + h)).abs() < 1e-9);
    }

    #[test]
    fn hull_of_square_plus_center() {
        let contour = vec![
            Point::new(0, 0),
            Point::new(10, 0),
            Point::new(10, 10),
            Point::new(0, 10),
            Point::new(5, 5),
        ];
        let hull = convex_hull(&contour);
        assert_eq!(hull.len(), 4);
        for p in [
            Point::new(0, 0),
            Point::new(10, 0),
            Point::new(10, 10),
            Point::new(0, 10),
        ] {
            assert!(hull.contains(&p));
        }
    }

    #[test]
    fn two_blobs_two_labels() {
        let mut data = vec![0u8; 20 * 20];
        for r in 2..6 {
            for c in 2..6 {
                data[r * 20 + c] = 255;
            }
        }
        for r in 12..16 {
            for c in 12..16 {
                data[r * 20 + c] = 255;
            }
        }
        let img = Mat::from_slice(20, 20, 1, data).unwrap();
        let (n, labels) = connected_components(&img).unwrap();
        assert_eq!(n, 2);
        assert_eq!(labels.at(0, 0, 0), 0);
        assert_ne!(labels.at(3, 3, 0), 0);
        assert_ne!(labels.at(13, 13, 0), 0);
    }

    #[test]
    fn approx_poly_dp_reduces_rectangle() {
        let img = square_binary(20, 20, 4, 4, 15, 15);
        let contours = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximation::ChainApproxNone,
        )
        .unwrap();
        assert_eq!(contours.len(), 1);
        let approx = approx_poly_dp(&contours[0], 1.0, true);
        assert_eq!(approx.len(), 4);
    }

    #[test]
    fn list_mode_keeps_holes() {
        // Ring: outer square minus an inner square hole.
        let img = Mat::from_fn(20, 20, 1, |r, c, _| {
            let outer = c >= 2 && c <= 17 && r >= 2 && r <= 17;
            let hole = c >= 7 && c <= 12 && r >= 7 && r <= 12;
            if outer && !hole {
                255
            } else {
                0
            }
        });
        let external = find_contours(
            &img,
            RetrievalMode::External,
            ContourApproximation::ChainApproxSimple,
        )
        .unwrap();
        let list = find_contours(
            &img,
            RetrievalMode::List,
            ContourApproximation::ChainApproxSimple,
        )
        .unwrap();
        assert_eq!(external.len(), 1);
        assert!(list.len() >= 2);
    }

    #[test]
    fn draw_fill_and_stroke() {
        let mut img = Mat::<u8>::zeros(20, 20, 1);
        let contour = vec![
            Point::new(3, 3),
            Point::new(15, 3),
            Point::new(15, 15),
            Point::new(3, 15),
        ];
        draw_contours(
            &mut img,
            &[contour.clone()],
            -1,
            ScalarVal::from_f64(200.0),
            -1,
        );
        assert_eq!(img.at(9, 9, 0), 200);
        let mut img2 = Mat::<u8>::zeros(20, 20, 1);
        draw_contours(&mut img2, &[contour], -1, ScalarVal::from_f64(120.0), 1);
        assert_eq!(img2.at(3, 9, 0), 120);
    }
}
