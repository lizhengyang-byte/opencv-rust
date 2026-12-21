//! Contour extraction, approximation and geometric analysis.
//!
//! A contour is an ordered list of boundary points of a connected foreground
//! region in a single-channel binary image. Non-zero pixels are treated as
//! foreground.

use std::cmp::{max, min};

use opencv_core::{
    CvError, CvResult, ErrorCode, Mat, Point, Point2f, Point2i, Rect2i, Scalar, ScalarVal, Size2f,
};

/// A closed polygon boundary: ordered 2D integer points.
pub type Contour = Vec<Point2i>;

/// A rotated rectangle, matching `cv::RotatedRect`.
pub use opencv_core::RotatedRect;

/// Contour retrieval hierarchy mode, matching `cv::RetrievalModes`.
/// Contour retrieval mode, matching `cv::RetrievalModes`.
///
/// Discriminants are bit-for-bit identical: `RETR_EXTERNAL = 0`, `RETR_LIST = 1`,
/// `RETR_CCOMP = 2`, `RETR_TREE = 3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum RetrievalMode {
    /// Only the extreme outer contours; holes are discarded (`RETR_EXTERNAL`).
    #[default]
    External = 0,
    /// All contours (outer and holes) with no hierarchy grouping (`RETR_LIST`).
    List = 1,
    /// Contours organized into a two-level hierarchy (`RETR_CCOMP`).
    CComp = 2,
    /// Contours organized into a full tree hierarchy (`RETR_TREE`).
    Tree = 3,
}

impl RetrievalMode {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<RetrievalMode> for i32 {
    #[inline]
    fn from(v: RetrievalMode) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for RetrievalMode {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(RetrievalMode::External),
            1 => Ok(RetrievalMode::List),
            2 => Ok(RetrievalMode::CComp),
            3 => Ok(RetrievalMode::Tree),
            other => Err(other),
        }
    }
}

/// Contour approximation method, matching `cv::ContourApproximationModes`.
/// Contour approximation mode, matching `cv::ContourApproximationModes`.
///
/// Discriminants are bit-for-bit identical: `CHAIN_APPROX_NONE = 1`,
/// `CHAIN_APPROX_SIMPLE = 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum ContourApproximation {
    /// Keep every boundary pixel (`CHAIN_APPROX_NONE`).
    ChainApproxNone = 1,
    /// Compress horizontal, vertical and diagonal runs to their endpoints (`CHAIN_APPROX_SIMPLE`).
    #[default]
    ChainApproxSimple = 2,
}

impl ContourApproximation {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<ContourApproximation> for i32 {
    #[inline]
    fn from(v: ContourApproximation) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for ContourApproximation {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            1 => Ok(ContourApproximation::ChainApproxNone),
            2 => Ok(ContourApproximation::ChainApproxSimple),
            other => Err(other),
        }
    }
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
fn signed_area(pts: &[Point2i]) -> f64 {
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
pub fn contour_area(points: &[Point2i], oriented: bool) -> f64 {
    let s = signed_area(points);
    if oriented {
        s
    } else {
        s.abs()
    }
}

/// Perimeter: sum of segment lengths.
///
/// When `closed` the closing segment (last point back to first) is included.
pub fn arc_length(points: &[Point2i], closed: bool) -> f64 {
    let n = points.len();
    if n < 2 {
        return 0.0;
    }
    let mut total = 0.0;
    let limit = if closed { n } else { n - 1 };
    for i in 0..limit {
        let a = points[i];
        let b = points[(i + 1) % n];
        let dx = (b.x - a.x) as f64;
        let dy = (b.y - a.y) as f64;
        total += dx.hypot(dy);
    }
    total
}

/// Axis-aligned bounding rectangle of the point set.
pub fn bounding_rect(points: &[Point2i]) -> Rect2i {
    if points.is_empty() {
        return Rect2i::new(0, 0, 0, 0);
    }
    let mut min_x = points[0].x;
    let mut min_y = points[0].y;
    let mut max_x = points[0].x;
    let mut max_y = points[0].y;
    for p in points {
        min_x = min(min_x, p.x);
        min_y = min(min_y, p.y);
        max_x = max(max_x, p.x);
        max_y = max(max_y, p.y);
    }
    Rect2i::new(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
}

/// Douglas–Peucker polygon approximation with tolerance `epsilon`.
///
/// Vertices farther than `epsilon` from the simplified segment are kept; when
/// `closed` the polygon wraps from the last point back to the first.
pub fn approx_poly_dp(points: &[Point2i], epsilon: f64, closed: bool) -> Vec<Point2i> {
    let n = points.len();
    if n < 3 || epsilon <= 0.0 {
        return points.to_vec();
    }

    let mut pts: Vec<Point2i> = points.to_vec();
    if closed {
        pts.push(points[0]);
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

    let mut out: Vec<Point2i> = Vec::new();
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
/// Collinear interior points on hull edges are excluded. When `clockwise` is
/// false the hull is counter-clockwise; otherwise it is clockwise.
pub fn convex_hull(points: &[Point2i], clockwise: bool) -> Vec<Point2i> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a.x.cmp(&b.x).then(a.y.cmp(&b.y)));
    if pts.len() <= 1 {
        return pts;
    }

    let cross = |o: Point2i, a: Point2i, b: Point2i| -> i64 {
        (a.x - o.x) as i64 * (b.y - o.y) as i64 - (a.y - o.y) as i64 * (b.x - o.x) as i64
    };

    let mut lower: Vec<Point2i> = Vec::new();
    for p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 0 {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper: Vec<Point2i> = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 0 {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.append(&mut upper);
    if clockwise {
        lower.reverse();
    }
    lower
}

/// Minimum-area enclosing rotated rectangle via the rotating-calipers method.
///
/// For every edge of the convex hull the point set is projected onto the edge
/// direction and its normal; the tightest axis-aligned rectangle in that frame
/// is the candidate. The candidate with the smallest area is returned, matching
/// `cv::minAreaRect`.
pub fn min_area_rect(points: &[Point2i]) -> RotatedRect {
    if points.is_empty() {
        return RotatedRect::default();
    }
    if points.len() == 1 {
        return RotatedRect {
            center: Point2f::new(points[0].x as f32, points[0].y as f32),
            size: Size2f::new(0.0, 0.0),
            angle: 0.0,
        };
    }
    if points.len() == 2 {
        let a = points[0];
        let b = points[1];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = (dx * dx + dy * dy) as f64;
        let angle = (dy as f64).atan2(dx as f64).to_degrees() as f32;
        return RotatedRect {
            center: Point2f::new(((a.x + b.x) as f32) / 2.0, ((a.y + b.y) as f32) / 2.0),
            size: Size2f::new(len.sqrt() as f32, 0.0),
            angle,
        };
    }

    let hull = convex_hull(points, false);
    let n = hull.len();
    let mut best_area = f64::INFINITY;
    let mut best = RotatedRect::default();

    for i in 0..n {
        let p = hull[i];
        let q = hull[(i + 1) % n];
        let dx = q.x - p.x;
        let dy = q.y - p.y;
        let len = (dx * dx + dy * dy) as f64;
        if len < 1e-12 {
            continue;
        }
        let len = len.sqrt();
        let ux = dx as f64 / len;
        let uy = dy as f64 / len;
        let vx = -uy;
        let vy = ux;

        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for pt in &hull {
            let x = pt.x as f64;
            let y = pt.y as f64;
            let pu = x * ux + y * uy;
            let pv = x * vx + y * vy;
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
        }
        let w = max_u - min_u;
        let h = max_v - min_v;
        let area = w * h;
        if area < best_area {
            best_area = area;
            let cu = (min_u + max_u) / 2.0;
            let cv = (min_v + max_v) / 2.0;
            let cx = cu * ux + cv * vx;
            let cy = cu * uy + cv * vy;
            let angle = uy.atan2(ux).to_degrees() as f32;
            best = RotatedRect {
                center: Point2f::new(cx as f32, cy as f32),
                size: Size2f::new(w as f32, h as f32),
                angle,
            };
        }
    }
    best
}

/// 3×3 row-major matrix used by the algebraic ellipse fit.
type Mat3 = [f64; 9];

fn m3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += a[i * 3 + k] * b[k * 3 + j];
            }
            out[i * 3 + j] = s;
        }
    }
    out
}

fn m3_add(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [0.0; 9];
    for i in 0..9 {
        out[i] = a[i] + b[i];
    }
    out
}

fn m3_transpose(a: &Mat3) -> Mat3 {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

fn m3_inv(a: &Mat3) -> Option<Mat3> {
    let det = a[0] * (a[4] * a[8] - a[5] * a[7])
        - a[1] * (a[3] * a[8] - a[5] * a[6])
        + a[2] * (a[3] * a[7] - a[4] * a[6]);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let out = [
        (a[4] * a[8] - a[5] * a[7]) * inv,
        (a[2] * a[7] - a[1] * a[8]) * inv,
        (a[1] * a[5] - a[2] * a[4]) * inv,
        (a[5] * a[6] - a[3] * a[8]) * inv,
        (a[0] * a[8] - a[2] * a[6]) * inv,
        (a[2] * a[3] - a[0] * a[5]) * inv,
        (a[3] * a[7] - a[4] * a[6]) * inv,
        (a[4] * a[6] - a[0] * a[7]) * inv,
        (a[0] * a[4] - a[1] * a[3]) * inv,
    ];
    Some(out)
}

/// Symmetric 3×3 Jacobi eigen-decomposition. Returns eigenvalues and columns
/// of eigenvectors.
fn jacobi3(a: &Mat3) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut mat = *a;
    let mut evec = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..60 {
        let mut p = 0;
        let mut q = 1;
        let mut maxv = mat[1].abs();
        for i in 0..3 {
            for j in i + 1..3 {
                let v = mat[i * 3 + j].abs();
                if v > maxv {
                    maxv = v;
                    p = i;
                    q = j;
                }
            }
        }
        if maxv < 1e-12 {
            break;
        }
        let app = mat[p * 3 + p];
        let aqq = mat[q * 3 + q];
        let apq = mat[p * 3 + q];
        let phi = 0.5 * (aqq - app) / apq;
        let t = if phi >= 0.0 {
            1.0 / (phi + (1.0 + phi * phi).sqrt())
        } else {
            -1.0 / (-phi + (1.0 + phi * phi).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        for k in 0..3 {
            let akp = mat[k * 3 + p];
            let akq = mat[k * 3 + q];
            mat[k * 3 + p] = c * akp - s * akq;
            mat[k * 3 + q] = s * akp + c * akq;
        }
        for k in 0..3 {
            let apk = mat[p * 3 + k];
            let aqk = mat[q * 3 + k];
            mat[p * 3 + k] = c * apk - s * aqk;
            mat[q * 3 + k] = s * apk + c * aqk;
        }
        for k in 0..3 {
            let ekp = evec[k][p];
            let ekq = evec[k][q];
            evec[k][p] = c * ekp - s * ekq;
            evec[k][q] = s * ekp + c * ekq;
        }
    }
    ([mat[0], mat[4], mat[8]], evec)
}

/// Least-squares algebraic ellipse fit (Fitzgibbon), matching `cv::fitEllipse`.
///
/// Fits the conic `a x² + b x y + c y² + d x + e y + f = 0` under the
/// ellipse constraint `b² - 4ac = -1`, then converts the conic to a
/// [`RotatedRect`] (center, full axis lengths, angle in degrees). Requires at
/// least five points.
pub fn fit_ellipse(points: &[Point2i]) -> CvResult<RotatedRect> {
    let n = points.len();
    if n < 5 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "fit_ellipse needs at least 5 points",
        ));
    }

    let mut sx = 0.0;
    let mut sy = 0.0;
    for p in points {
        sx += p.x as f64;
        sy += p.y as f64;
    }
    let mean_x = sx / n as f64;
    let mean_y = sy / n as f64;

    let mut s11 = [0.0; 9];
    let mut s12 = [0.0; 9];
    let mut s22 = [0.0; 9];
    for p in points {
        let x = p.x as f64 - mean_x;
        let y = p.y as f64 - mean_y;
        let d1 = [x * x, x * y, y * y];
        let d2 = [x, y, 1.0];
        for i in 0..3 {
            for j in 0..3 {
                s11[i * 3 + j] += d1[i] * d1[j];
                s12[i * 3 + j] += d1[i] * d2[j];
                s22[i * 3 + j] += d2[i] * d2[j];
            }
        }
    }

    // Constraint matrix for the quadratic part: b^2 - 4ac = -1.
    let c1 = [0.0, 0.0, -2.0, 0.0, 1.0, 0.0, -2.0, 0.0, 0.0];
    let s22inv = m3_inv(&s22)
        .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "fit_ellipse: singular scatter matrix"))?;
    let t_raw = m3_mul(&s22inv, &m3_transpose(&s12));
    let t: Mat3 = t_raw.map(|v| -v);
    let m = m3_add(&s11, &m3_mul(&s12, &t));
    let c1inv = m3_inv(&c1)
        .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "fit_ellipse: singular constraint"))?;
    let m = m3_mul(&c1inv, &m);
    // Symmetrize before the eigen-decomposition.
    let mt = m3_transpose(&m);
    let mut msym = [0.0; 9];
    for i in 0..9 {
        msym[i] = (m[i] + mt[i]) / 2.0;
    }
    let (_eval, evec) = jacobi3(&msym);

    // Pick the eigenvector whose quadratic form is positive definite
    // (an ellipse rather than a hyperbola).
    let mut best = 0;
    let mut found = false;
    for i in 0..3 {
        let av = [evec[0][i], evec[1][i], evec[2][i]];
        let q00 = av[0];
        let q01 = av[1] / 2.0;
        let q11 = av[2];
        if q00 > 0.0 && q00 * q11 - q01 * q01 > 0.0 {
            best = i;
            found = true;
            break;
        }
    }
    if !found {
        best = 0;
    }
    let a = [evec[0][best], evec[1][best], evec[2][best]];
    let d = [
        t[0] * a[0] + t[1] * a[1] + t[2] * a[2],
        t[3] * a[0] + t[4] * a[1] + t[5] * a[2],
        t[6] * a[0] + t[7] * a[1] + t[8] * a[2],
    ];

    // Refine the center by solving the linear system from the gradient.
    let det = 4.0 * a[0] * a[2] - a[1] * a[1];
    let (dcx, dcy) = if det.abs() > 1e-12 {
        let dx = (-2.0 * a[2] * d[0] + a[1] * d[1]) / det;
        let dy = (-2.0 * a[0] * d[1] + a[1] * d[0]) / det;
        (dx, dy)
    } else {
        (0.0, 0.0)
    };
    let cx = mean_x + dcx;
    let cy = mean_y + dcy;

    // Constant after translating to the refined center.
    let fp = d[2]
        + d[0] * dcx
        + d[1] * dcy
        + a[0] * dcx * dcx
        + a[1] * dcx * dcy
        + a[2] * dcy * dcy;

    // Eigen-decompose the quadratic form Q = [[a0, a1/2], [a1/2, a2]].
    let q00 = a[0];
    let q01 = a[1] / 2.0;
    let q11 = a[2];
    let trace = q00 + q11;
    let disc = ((q00 - q11).powi(2) + 4.0 * q01 * q01).sqrt();
    let l1 = (trace + disc) / 2.0;
    let l2 = (trace - disc) / 2.0;
    let semi1 = if -fp / l1 > 0.0 { (-fp / l1).sqrt() } else { 0.0 };
    let semi2 = if -fp / l2 > 0.0 { (-fp / l2).sqrt() } else { 0.0 };

    let angle = if q01.abs() > 1e-12 {
        0.5 * ((l1 - q11) / q01).atan()
    } else if q00 >= q11 {
        0.0
    } else {
        std::f64::consts::PI / 2.0
    };

    Ok(RotatedRect {
        center: Point2f::new(cx as f32, cy as f32),
        size: Size2f::new((2.0 * semi1) as f32, (2.0 * semi2) as f32),
        angle: angle.to_degrees() as f32,
    })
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
        let hull = convex_hull(&contour, false);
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
            let outer = (2..=17).contains(&c) && (2..=17).contains(&r);
            let hole = (7..=12).contains(&c) && (7..=12).contains(&r);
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
            std::slice::from_ref(&contour),
            -1,
            ScalarVal::from_f64(200.0),
            -1,
        );
        assert_eq!(img.at(9, 9, 0), 200);
        let mut img2 = Mat::<u8>::zeros(20, 20, 1);
        draw_contours(&mut img2, &[contour], -1, ScalarVal::from_f64(120.0), 1);
        assert_eq!(img2.at(3, 9, 0), 120);
    }

    #[test]
    fn min_area_rect_axis_aligned_square() {
        let pts = vec![
            Point::new(0, 0),
            Point::new(10, 0),
            Point::new(10, 10),
            Point::new(0, 10),
        ];
        let rect = min_area_rect(&pts);
        assert!((rect.center.x - 5.0).abs() < 1e-3);
        assert!((rect.center.y - 5.0).abs() < 1e-3);
        assert!((rect.size.width - 10.0).abs() < 1e-3);
        assert!((rect.size.height - 10.0).abs() < 1e-3);
    }

    #[test]
    fn hull_clockwise_is_reverse_of_ccw() {
        let pts = vec![
            Point::new(0, 0),
            Point::new(10, 0),
            Point::new(10, 10),
            Point::new(0, 10),
            Point::new(5, 5),
        ];
        let ccw = convex_hull(&pts, false);
        let cw = convex_hull(&pts, true);
        assert_eq!(ccw.len(), cw.len());
        let mut rev = cw.clone();
        rev.reverse();
        assert_eq!(ccw, rev);
    }

    #[test]
    fn bounding_rect_of_scattered_points() {
        let pts = vec![
            Point::new(2, 3),
            Point::new(7, 1),
            Point::new(4, 6),
            Point::new(2, 6),
        ];
        let rect = bounding_rect(&pts);
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (2, 1, 6, 6));
    }

    #[test]
    fn empty_slice_geometry() {
        let empty: &[Point2i] = &[];
        assert_eq!(contour_area(empty, false), 0.0);
        assert_eq!(arc_length(empty, true), 0.0);
        let rect = bounding_rect(empty);
        assert_eq!((rect.width, rect.height), (0, 0));
        assert!(convex_hull(empty, false).is_empty());
    }

    #[test]
    fn fit_ellipse_recovers_circle() {
        let mut pts = Vec::new();
        for k in 0..32 {
            let t = 2.0 * std::f64::consts::PI * k as f64 / 32.0;
            pts.push(Point::new(
                (10.0 + 6.0 * t.cos()).round() as i32,
                (10.0 + 6.0 * t.sin()).round() as i32,
            ));
        }
        let ellipse = fit_ellipse(&pts).unwrap();
        assert!((ellipse.center.x - 10.0).abs() <= 3.0, "cx={}", ellipse.center.x);
        assert!((ellipse.center.y - 10.0).abs() <= 3.0, "cy={}", ellipse.center.y);
        assert!(ellipse.size.width > 3.0 && ellipse.size.width < 18.0);
        assert!(ellipse.size.height > 3.0 && ellipse.size.height < 18.0);
    }

    #[test]
    fn fit_ellipse_needs_five_points() {
        let pts = vec![Point::new(0, 0), Point::new(1, 1), Point::new(2, 0), Point::new(1, 2)];
        assert!(fit_ellipse(&pts).is_err());
    }
}
