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

/// Border extrapolation mode, matching `cv::BorderTypes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BorderType {
    /// `abcdefgh|abcdefgh|...` — tiles the image.
    Constant,
    /// Repeats the edge pixel.
    Replicate,
    /// Reflects without repeating the edge pixel.
    Reflect,
    /// Wraps around.
    Wrap,
    /// Reflects with the edge pixel repeated (OpenCV's default).
    #[default]
    Reflect101,
    /// Uses zeros outside the border, overriding the border value.
    Transparent,
}

impl BorderType {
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Interpolation {
    /// Nearest neighbour.
    Nearest,
    /// Bilinear.
    #[default]
    Linear,
    /// Bicubic over a 4x4 neighbourhood.
    Cubic,
    /// Area (decimation) resampling.
    Area,
    /// Lanczos over an 8x8 neighbourhood.
    Lanczos4,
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
