//! Fundamental value types and enums used throughout the library.

use std::fmt;

/// A 2D point with generic coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Point<T> {
    /// Horizontal coordinate.
    pub x: T,
    /// Vertical coordinate.
    pub y: T,
}

impl<T> Point<T> {
    /// Construct a point.
    pub const fn new(x: T, y: T) -> Self {
        Self { x, y }
    }
}

impl<T: Copy + std::ops::Add<Output = T>> std::ops::Add for Point<T> {
    type Output = Point<T>;
    fn add(self, rhs: Self) -> Self::Output {
        Point::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl<T: Copy + std::ops::Sub<Output = T>> std::ops::Sub for Point<T> {
    type Output = Point<T>;
    fn sub(self, rhs: Self) -> Self::Output {
        Point::new(self.x - rhs.x, self.y - rhs.y)
    }
}

/// A 2D size (width and height).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Size<T> {
    /// Width.
    pub width: T,
    /// Height.
    pub height: T,
}

impl<T> Size<T> {
    /// Construct a size.
    pub const fn new(width: T, height: T) -> Self {
        Self { width, height }
    }
}

/// An axis-aligned rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Rect<T> {
    /// Left-most coordinate.
    pub x: T,
    /// Top-most coordinate.
    pub y: T,
    /// Width.
    pub width: T,
    /// Height.
    pub height: T,
}

impl<T> Rect<T> {
    /// Construct a rectangle from its top-left corner and size.
    pub const fn new(x: T, y: T, width: T, height: T) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

impl Rect<i32> {
    /// The right-most coordinate (exclusive).
    pub fn right(&self) -> i32 {
        self.x + self.width
    }
    /// The bottom-most coordinate (exclusive).
    pub fn bottom(&self) -> i32 {
        self.y + self.height
    }
    /// The top-left corner.
    pub fn tl(&self) -> Point<i32> {
        Point::new(self.x, self.y)
    }
    /// The bottom-right corner.
    pub fn br(&self) -> Point<i32> {
        Point::new(self.right(), self.bottom())
    }
    /// Whether the rectangle is empty (non-positive width or height).
    pub fn empty(&self) -> bool {
        self.width <= 0 || self.height <= 0
    }
    /// The rectangle area.
    pub fn area(&self) -> i32 {
        self.width * self.height
    }
    /// Whether the rectangle contains the given point.
    pub fn contains(&self, p: Point<i32>) -> bool {
        p.x >= self.x && p.x < self.right() && p.y >= self.y && p.y < self.bottom()
    }
}

/// Termination criteria for iterative algorithms, matching `cv::TermCriteria`.
///
/// The numeric type constants are bit-for-bit identical to OpenCV:
/// `TermCriteria::COUNT = 1`, `TermCriteria::EPS = 2`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TermCriteria {
    /// Combination of [`TermCriteria::COUNT`] and/or [`TermCriteria::EPS`].
    pub type_: i32,
    /// Maximum number of iterations / elements.
    pub max_count: i32,
    /// Desired accuracy.
    pub epsilon: f64,
}

impl TermCriteria {
    /// `cv::TermCriteria::COUNT`: stop after `max_count` iterations.
    pub const COUNT: i32 = 1;
    /// `cv::TermCriteria::EPS`: stop when the accuracy `epsilon` is reached.
    pub const EPS: i32 = 2;

    /// Stop after exactly `count` iterations.
    pub const fn count(count: i32) -> Self {
        Self {
            type_: Self::COUNT,
            max_count: count,
            epsilon: 0.0,
        }
    }

    /// Stop when the accuracy `epsilon` is reached, or after `count` iterations
    /// (whichever comes first).
    pub const fn eps(count: i32, epsilon: f64) -> Self {
        Self {
            type_: Self::COUNT | Self::EPS,
            max_count: count,
            epsilon,
        }
    }

    /// Whether the iteration count is a stopping condition.
    #[inline]
    pub const fn is_count(&self) -> bool {
        (self.type_ & Self::COUNT) != 0
    }

    /// Whether the accuracy is a stopping condition.
    #[inline]
    pub const fn is_eps(&self) -> bool {
        (self.type_ & Self::EPS) != 0
    }
}

/// A four-component scalar value (double precision), matching `cv::Scalar`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ScalarVal {
    /// The four components.
    pub v: [f64; 4],
}

impl ScalarVal {
    /// All components set to `v0` (the remaining three are zero).
    pub const fn from_f64(v0: f64) -> Self {
        Self {
            v: [v0, 0.0, 0.0, 0.0],
        }
    }

    /// Construct from four components.
    pub const fn new(v0: f64, v1: f64, v2: f64, v3: f64) -> Self {
        Self {
            v: [v0, v1, v2, v3],
        }
    }

    /// First component.
    pub fn c0(&self) -> f64 {
        self.v[0]
    }
    /// Second component.
    pub fn c1(&self) -> f64 {
        self.v[1]
    }
    /// Third component.
    pub fn c2(&self) -> f64 {
        self.v[2]
    }
    /// Fourth component.
    pub fn c3(&self) -> f64 {
        self.v[3]
    }
}

impl fmt::Display for ScalarVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}, {}, {}, {}]",
            self.v[0], self.v[1], self.v[2], self.v[3]
        )
    }
}

/// Alias for integer points.
pub type Point2i = Point<i32>;
/// Alias for 32-bit float points.
pub type Point2f = Point<f32>;
/// Alias for double points.
pub type Point2d = Point<f64>;
/// Alias for integer sizes.
pub type Size2i = Size<i32>;
/// Alias for 32-bit float sizes.
pub type Size2f = Size<f32>;
/// Alias for integer rectangles.
pub type Rect2i = Rect<i32>;
/// Alias for 32-bit float rectangles.
pub type Rect2f = Rect<f32>;

/// A rotated rectangle, matching `cv::RotatedRect`.
///
/// The rectangle is described by its center, its unrotated size and the
/// orientation angle in degrees (in the range `[0, 180)`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RotatedRect {
    /// Center of the rectangle.
    pub center: Point2f,
    /// Size (width, height) before rotation.
    pub size: Size2f,
    /// Rotation angle in degrees.
    pub angle: f32,
}

impl RotatedRect {
    /// Construct a rotated rectangle.
    pub const fn new(center: Point2f, size: Size2f, angle: f32) -> Self {
        Self { center, size, angle }
    }

    /// The four corner points of the rectangle, in cyclic order.
    ///
    /// Mirrors `cv::RotatedRect::points`.
    pub fn points(&self) -> [Point2f; 4] {
        let half_w = self.size.width * 0.5;
        let half_h = self.size.height * 0.5;
        let rad = self.angle.to_radians();
        let cos = rad.cos();
        let sin = rad.sin();

        let corners = [
            (-half_w, -half_h),
            (half_w, -half_h),
            (half_w, half_h),
            (-half_w, half_h),
        ];

        corners.map(|(x, y)| {
            let rx = x * cos - y * sin;
            let ry = x * sin + y * cos;
            Point2f::new(self.center.x + rx, self.center.y + ry)
        })
    }

    /// The axis-aligned bounding rectangle, matching `cv::RotatedRect::boundingRect`.
    pub fn bounding_rect(&self) -> Rect<i32> {
        let pts = self.points();
        let xs: Vec<f32> = pts.iter().map(|p| p.x).collect();
        let ys: Vec<f32> = pts.iter().map(|p| p.y).collect();
        let xmin = xs.iter().cloned().fold(f32::INFINITY, f32::min);
        let xmax = xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let ymin = ys.iter().cloned().fold(f32::INFINITY, f32::min);
        let ymax = ys.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        Rect::new(
            xmin.floor() as i32,
            ymin.floor() as i32,
            (xmax - xmin).ceil() as i32,
            (ymax - ymin).ceil() as i32,
        )
    }
}

/// Border extrapolation mode, matching `cv::BorderTypes`.
///
/// The discriminants are bit-for-bit identical to OpenCV:
/// `BORDER_CONSTANT = 0`, `BORDER_REPLICATE = 1`, `BORDER_REFLECT = 2`,
/// `BORDER_WRAP = 3`, `BORDER_REFLECT_101 = 4`, `BORDER_TRANSPARENT = 5`.
/// The `BORDER_ISOLATED = 16` flag is exposed as [`BORDER_ISOLATED`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum BorderType {
    /// `abcdefgh|abcdefgh|...` \u2014 tiles the image (`BORDER_CONSTANT`).
    Constant = 0,
    /// Repeats the edge pixel (`BORDER_REPLICATE`).
    Replicate = 1,
    /// Reflects without repeating the edge pixel (`BORDER_REFLECT`).
    Reflect = 2,
    /// Wraps around (`BORDER_WRAP`).
    Wrap = 3,
    /// Reflects with the edge pixel repeated, OpenCV's default (`BORDER_REFLECT_101`).
    #[default]
    Reflect101 = 4,
    /// Uses zeros outside the border, overriding the border value (`BORDER_TRANSPARENT`).
    Transparent = 5,
}

/// `BORDER_ISOLATED` flag: treat the border as if the region of interest is isolated.
pub const BORDER_ISOLATED: i32 = 16;

impl BorderType {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Reads a pixel at `(x, y)` applying this border policy to an image of
    /// the given size. Returns `None` only when the policy is `Transparent`
    /// and the coordinate is out of bounds.
    #[inline]
    pub fn map(self, x: i32, y: i32, cols: i32, rows: i32) -> Option<(i32, i32)> {
        if x >= 0 && x < cols && y >= 0 && y < rows {
            return Some((x, y));
        }
        if matches!(self, BorderType::Transparent) {
            return None;
        }
        if cols <= 0 || rows <= 0 {
            return None;
        }
        let (cx, cy) = match self {
            BorderType::Constant => return Some((-1, -1)), // sentinel: caller uses border value
            BorderType::Replicate => (x.clamp(0, cols - 1), y.clamp(0, rows - 1)),
            BorderType::Reflect => {
                let rx = reflect_index(x, cols, false);
                let ry = reflect_index(y, rows, false);
                (rx, ry)
            }
            BorderType::Reflect101 => {
                let rx = reflect_index(x, cols, true);
                let ry = reflect_index(y, rows, true);
                (rx, ry)
            }
            BorderType::Wrap => {
                let rx = ((x % cols) + cols) % cols;
                let ry = ((y % rows) + rows) % rows;
                (rx, ry)
            }
            BorderType::Transparent => return None,
        };
        Some((cx, cy))
    }
}

fn reflect_index(i: i32, len: i32, include_edge: bool) -> i32 {
    // Reflect like OpenCV's borderInterpolate with BORDER_REFLECT / BORDER_REFLECT_101.
    let len = len.max(1);
    if include_edge {
        // BORDER_REFLECT_101 (default): edges are not repeated.
        let period = (len - 1) * 2;
        let period = period.max(1);
        let mut idx = ((i % period) + period) % period;
        if idx >= len {
            idx = period - idx;
        }
        idx
    } else {
        // BORDER_REFLECT: edges are repeated.
        let period = len * 2;
        let mut idx = ((i % period) + period) % period;
        if idx >= len {
            idx = period - idx - 1;
        }
        idx
    }
}

/// Interpolation methods for geometric transforms, matching `cv::InterpolationFlags`.
///
/// The discriminants are bit-for-bit identical to OpenCV:
/// `INTER_NEAREST = 0`, `INTER_LINEAR = 1`, `INTER_CUBIC = 2`,
/// `INTER_AREA = 3`, `INTER_LANCZOS4 = 4`. The additional interpolation and
/// warp flags (`INTER_LINEAR_EXACT = 5`, `INTER_NEAREST_EXACT = 6`,
/// `WARP_FILL_OUTLIERS = 8`, `WARP_INVERSE_MAP = 16`, `WARP_RELATIVE_MAP = 32`)
/// are exposed as the constants [`INTER_LINEAR_EXACT`], [`INTER_NEAREST_EXACT`],
/// [`WARP_FILL_OUTLIERS`], [`WARP_INVERSE_MAP`] and [`WARP_RELATIVE_MAP`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum Interpolation {
    /// Nearest neighbour (`INTER_NEAREST`).
    Nearest = 0,
    /// Bilinear (`INTER_LINEAR`).
    #[default]
    Linear = 1,
    /// Bicubic over a 4x4 neighbourhood (`INTER_CUBIC`).
    Cubic = 2,
    /// Area (decimation) resampling (`INTER_AREA`).
    Area = 3,
    /// Lanczos over an 8x8 neighbourhood (`INTER_LANCZOS4`).
    Lanczos4 = 4,
}

/// `INTER_LINEAR_EXACT`: bit-exact bilinear interpolation.
pub const INTER_LINEAR_EXACT: i32 = 5;
/// `INTER_NEAREST_EXACT`: bit-exact nearest-neighbour interpolation.
pub const INTER_NEAREST_EXACT: i32 = 6;
/// `INTER_MAX`: one past the largest interpolation code.
pub const INTER_MAX: i32 = 7;
/// `WARP_FILL_OUTLIERS`: fill all destination pixels; outliers are zeroed.
pub const WARP_FILL_OUTLIERS: i32 = 8;
/// `WARP_INVERSE_MAP`: the transformation is the inverse mapping.
pub const WARP_INVERSE_MAP: i32 = 16;
/// `WARP_RELATIVE_MAP`: the map coordinates are relative to the source.
pub const WARP_RELATIVE_MAP: i32 = 32;

impl Interpolation {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<Interpolation> for i32 {
    #[inline]
    fn from(v: Interpolation) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for Interpolation {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Interpolation::Nearest),
            1 => Ok(Interpolation::Linear),
            2 => Ok(Interpolation::Cubic),
            3 => Ok(Interpolation::Area),
            4 => Ok(Interpolation::Lanczos4),
            other => Err(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect101_matches_opencv() {
        // For width 3: valid indices are 0,1,2. Index -1 -> 1, 3 -> 1, 4 -> 0.
        assert_eq!(BorderType::Reflect101.map(-1, 0, 3, 3), Some((1, 0)));
        assert_eq!(BorderType::Reflect101.map(3, 0, 3, 3), Some((1, 0)));
        assert_eq!(BorderType::Reflect101.map(4, 0, 3, 3), Some((0, 0)));
        assert_eq!(BorderType::Reflect101.map(2, 2, 3, 3), Some((2, 2)));
    }

    #[test]
    fn replicate_clamps() {
        assert_eq!(BorderType::Replicate.map(-5, 0, 3, 3), Some((0, 0)));
        assert_eq!(BorderType::Replicate.map(9, 9, 3, 3), Some((2, 2)));
    }

    #[test]
    fn rect_helpers() {
        let r = Rect::new(2, 3, 4, 5);
        assert_eq!(r.right(), 6);
        assert_eq!(r.bottom(), 8);
        assert_eq!(r.area(), 20);
        assert!(r.contains(Point::new(2, 3)));
        assert!(!r.contains(Point::new(6, 3)));
    }
}
