//! Base geometry and container types, corresponding to OpenCV `core/types.hpp`.
//!
//! Naming aligns with OpenCV's `Point_<T>` / `Size_<T>` / `Rect_<T>` / `Vec<T,N>` /
//! `Scalar_<T>` / `Range` and their aliases.

use std::ops::{Add, Div, Index, IndexMut, Mul, Neg, Sub};

// ================= Point =================

/// 2D point, corresponding to OpenCV `Point_<T>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Point<T> {
    pub x: T,
    pub y: T,
}

impl<T> Point<T> {
    pub const fn new(x: T, y: T) -> Self {
        Self { x, y }
    }
}

impl<T> Point<T>
where
    T: Copy + Add<Output = T> + Mul<Output = T>,
{
    /// Dot product, corresponding to `Point_::dot`.
    pub fn dot(self, p: Point<T>) -> T {
        self.x * p.x + self.y * p.y
    }
}

impl<T> Point<T>
where
    T: Copy + Mul<Output = T> + Sub<Output = T>,
{
    /// The z component of the 2D cross product, corresponding to `Point_::cross`.
    pub fn cross(self, p: Point<T>) -> T {
        self.x * p.y - self.y * p.x
    }
}

impl<T> Point<T>
where
    T: PartialOrd + Copy + Add<Output = T>,
{
    /// Whether the point is inside the rectangle, corresponding to `Point_::inside`.
    pub fn inside(self, r: Rect<T>) -> bool {
        r.x <= self.x && self.x < r.x + r.width && r.y <= self.y && self.y < r.y + r.height
    }
}

impl<T: Add<Output = T>> Add for Point<T> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl<T: Sub<Output = T>> Sub for Point<T> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl<T: Copy + Mul<Output = T>> Mul<T> for Point<T> {
    type Output = Self;
    fn mul(self, rhs: T) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl<T: Copy + Div<Output = T>> Div<T> for Point<T> {
    type Output = Self;
    fn div(self, rhs: T) -> Self {
        Self::new(self.x / rhs, self.y / rhs)
    }
}

impl<T> From<Size<T>> for Point<T> {
    fn from(s: Size<T>) -> Self {
        Self::new(s.width, s.height)
    }
}

/// 3D point, corresponding to OpenCV `Point3_<T>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Point3<T> {
    pub x: T,
    pub y: T,
    pub z: T,
}

impl<T> Point3<T> {
    pub const fn new(x: T, y: T, z: T) -> Self {
        Self { x, y, z }
    }
}

// ================= Size =================

/// Size (width × height), corresponding to OpenCV `Size_<T>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Size<T> {
    pub width: T,
    pub height: T,
}

impl<T> Size<T> {
    pub const fn new(width: T, height: T) -> Self {
        Self { width, height }
    }
}

impl<T: Copy + Mul<Output = T>> Size<T> {
    /// Area, corresponding to `Size_::area`.
    pub fn area(self) -> T {
        self.width * self.height
    }
}

impl<T: PartialOrd + Default> Size<T> {
    /// Whether the size is empty, corresponding to `Size_::empty`.
    pub fn empty(self) -> bool {
        let zero = T::default();
        self.width <= zero || self.height <= zero
    }
}

impl<T: Add<Output = T>> Add for Size<T> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.width + rhs.width, self.height + rhs.height)
    }
}

impl<T: Sub<Output = T>> Sub for Size<T> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.width - rhs.width, self.height - rhs.height)
    }
}

impl<T: Copy + Mul<Output = T>> Mul<T> for Size<T> {
    type Output = Self;
    fn mul(self, rhs: T) -> Self {
        Self::new(self.width * rhs, self.height * rhs)
    }
}

impl<T: Copy + Div<Output = T>> Div<T> for Size<T> {
    type Output = Self;
    fn div(self, rhs: T) -> Self {
        Self::new(self.width / rhs, self.height / rhs)
    }
}

impl<T> From<Point<T>> for Size<T> {
    fn from(p: Point<T>) -> Self {
        Self::new(p.x, p.y)
    }
}

// ================= Rect =================

/// Rectangle, corresponding to OpenCV `Rect_<T>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Rect<T> {
    pub x: T,
    pub y: T,
    pub width: T,
    pub height: T,
}

impl<T> Rect<T> {
    pub const fn new(x: T, y: T, width: T, height: T) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

impl<T: Copy> Rect<T> {
    /// Size, corresponding to `Rect_::size`.
    pub fn size(self) -> Size<T> {
        Size::new(self.width, self.height)
    }

    /// Top-left corner, corresponding to `Rect_::tl`.
    pub fn tl(self) -> Point<T> {
        Point::new(self.x, self.y)
    }

    /// Bottom-right corner, corresponding to `Rect_::br`.
    pub fn br(self) -> Point<T>
    where
        T: Add<Output = T>,
    {
        Point::new(self.x + self.width, self.y + self.height)
    }

    /// Area, corresponding to `Rect_::area`.
    pub fn area(self) -> T
    where
        T: Mul<Output = T>,
    {
        self.width * self.height
    }
}

impl<T: PartialOrd + Default> Rect<T> {
    /// Whether the rectangle is empty, corresponding to `Rect_::empty`.
    pub fn empty(self) -> bool {
        let zero = T::default();
        self.width <= zero || self.height <= zero
    }
}

impl<T> Rect<T>
where
    T: PartialOrd + Add<Output = T> + Copy,
{
    /// Whether the rectangle contains the point, corresponding to `Rect_::contains`.
    pub fn contains(self, p: Point<T>) -> bool {
        p.inside(self)
    }
}

// ================= Vec =================

/// Fixed-length vector, corresponding to OpenCV `Vec<T,N>`. Named `Vec_` to avoid clashing
/// with `std::vec::Vec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Vec_<T, const N: usize>(pub [T; N]);

impl<T, const N: usize> Vec_<T, N> {
    pub const fn new(arr: [T; N]) -> Self {
        Self(arr)
    }
}

impl<T: Copy, const N: usize> Vec_<T, N> {
    /// Convert to an array, corresponding to `Vec::val`.
    pub fn to_array(self) -> [T; N] {
        self.0
    }
}

impl<T, const N: usize> From<[T; N]> for Vec_<T, N> {
    fn from(arr: [T; N]) -> Self {
        Self(arr)
    }
}

impl<T, const N: usize> Index<usize> for Vec_<T, N> {
    type Output = T;
    fn index(&self, i: usize) -> &T {
        &self.0[i]
    }
}

impl<T, const N: usize> IndexMut<usize> for Vec_<T, N> {
    fn index_mut(&mut self, i: usize) -> &mut T {
        &mut self.0[i]
    }
}

impl<T, const N: usize> Vec_<T, N>
where
    T: Copy + Default + Add<Output = T> + Mul<Output = T>,
{
    /// Dot product, corresponding to `Vec::dot`.
    pub fn dot(self, other: Self) -> T {
        let mut sum = T::default();
        for i in 0..N {
            sum = sum + self.0[i] * other.0[i];
        }
        sum
    }
}

impl<T> Vec_<T, 3>
where
    T: Copy + Mul<Output = T> + Sub<Output = T>,
{
    /// 3D cross product, corresponding to `Vec3_::cross`.
    pub fn cross(self, other: Self) -> Self {
        Self([
            self.0[1] * other.0[2] - self.0[2] * other.0[1],
            self.0[2] * other.0[0] - self.0[0] * other.0[2],
            self.0[0] * other.0[1] - self.0[1] * other.0[0],
        ])
    }
}

impl<T: Copy + Add<Output = T>, const N: usize> Add for Vec_<T, N> {
    type Output = Self;
    fn add(mut self, rhs: Self) -> Self {
        for (a, b) in self.0.iter_mut().zip(rhs.0.iter()) {
            *a = *a + *b;
        }
        self
    }
}

impl<T: Copy + Sub<Output = T>, const N: usize> Sub for Vec_<T, N> {
    type Output = Self;
    fn sub(mut self, rhs: Self) -> Self {
        for (a, b) in self.0.iter_mut().zip(rhs.0.iter()) {
            *a = *a - *b;
        }
        self
    }
}

impl<T: Copy + Mul<Output = T>, const N: usize> Mul<T> for Vec_<T, N> {
    type Output = Self;
    fn mul(self, rhs: T) -> Self {
        let mut out = self;
        for item in out.0.iter_mut() {
            *item = *item * rhs;
        }
        out
    }
}

impl<T: Copy + Div<Output = T>, const N: usize> Div<T> for Vec_<T, N> {
    type Output = Self;
    fn div(self, rhs: T) -> Self {
        let mut out = self;
        for item in out.0.iter_mut() {
            *item = *item / rhs;
        }
        out
    }
}

impl<T: Copy + Neg<Output = T>, const N: usize> Neg for Vec_<T, N> {
    type Output = Self;
    fn neg(mut self) -> Self {
        for item in self.0.iter_mut() {
            *item = -*item;
        }
        self
    }
}

// Vec type aliases (aligned with OpenCV: b=u8, s=i16, w=u16, i=i32, f=f32, d=f64)
pub type Vec2b = Vec_<u8, 2>;
pub type Vec3b = Vec_<u8, 3>;
pub type Vec4b = Vec_<u8, 4>;
pub type Vec2s = Vec_<i16, 2>;
pub type Vec3s = Vec_<i16, 3>;
pub type Vec4s = Vec_<i16, 4>;
pub type Vec2w = Vec_<u16, 2>;
pub type Vec3w = Vec_<u16, 3>;
pub type Vec4w = Vec_<u16, 4>;
pub type Vec2i = Vec_<i32, 2>;
pub type Vec3i = Vec_<i32, 3>;
pub type Vec4i = Vec_<i32, 4>;
pub type Vec2f = Vec_<f32, 2>;
pub type Vec3f = Vec_<f32, 3>;
pub type Vec4f = Vec_<f32, 4>;
pub type Vec6f = Vec_<f32, 6>;
pub type Vec2d = Vec_<f64, 2>;
pub type Vec3d = Vec_<f64, 3>;
pub type Vec4d = Vec_<f64, 4>;
pub type Vec6d = Vec_<f64, 6>;

// Point / Size / Rect type aliases
pub type Point2i = Point<i32>;
pub type Point2l = Point<i64>;
pub type Point2f = Point<f32>;
pub type Point2d = Point<f64>;
/// OpenCV's default `Point` = `Point2i`.
pub type Point2 = Point<i32>;
pub type Point3i = Point3<i32>;
pub type Point3f = Point3<f32>;
pub type Point3d = Point3<f64>;

pub type Size2i = Size<i32>;
pub type Size2l = Size<i64>;
pub type Size2f = Size<f32>;
pub type Size2d = Size<f64>;
/// OpenCV's default `Size` = `Size2i`.
pub type Size2 = Size<i32>;

pub type Rect2i = Rect<i32>;
pub type Rect2f = Rect<f32>;
pub type Rect2d = Rect<f64>;
/// OpenCV's default `Rect` = `Rect2i`.
pub type Rect2 = Rect<i32>;

// ================= Scalar =================

/// Four-element scalar, corresponding to OpenCV `Scalar_<double>`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Scalar(pub [f64; 4]);

impl Scalar {
    pub const fn new(v0: f64, v1: f64, v2: f64, v3: f64) -> Self {
        Self([v0, v1, v2, v3])
    }

    /// Four channels with the same value, corresponding to `Scalar::all`.
    pub const fn all(v: f64) -> Self {
        Self([v, v, v, v])
    }
}

impl Index<usize> for Scalar {
    type Output = f64;
    fn index(&self, i: usize) -> &f64 {
        &self.0[i]
    }
}

impl IndexMut<usize> for Scalar {
    fn index_mut(&mut self, i: usize) -> &mut f64 {
        &mut self.0[i]
    }
}

impl Add for Scalar {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }
}

impl Sub for Scalar {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
        ])
    }
}

impl Mul<f64> for Scalar {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self([
            self.0[0] * rhs,
            self.0[1] * rhs,
            self.0[2] * rhs,
            self.0[3] * rhs,
        ])
    }
}

impl Neg for Scalar {
    type Output = Self;
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }
}

// ================= Range =================

/// Half-open interval, corresponding to OpenCV `Range`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Range {
    pub start: i32,
    pub end: i32,
}

impl Range {
    pub const fn new(start: i32, end: i32) -> Self {
        Self { start, end }
    }

    /// The full range, corresponding to `Range::all`.
    pub const fn all() -> Self {
        Self {
            start: i32::MIN,
            end: i32::MAX,
        }
    }

    /// Number of elements, corresponding to `Range::size`.
    pub fn size(self) -> i32 {
        self.end - self.start
    }

    /// Whether the range is empty, corresponding to `Range::empty`.
    pub fn empty(self) -> bool {
        self.end <= self.start
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_dot_cross_inside() {
        let a = Point::new(1, 2);
        let b = Point::new(3, 4);
        assert_eq!(a.dot(b), 11);
        assert_eq!(a.cross(b), -2); // 1*4 - 2*3
        let r = Rect::new(0, 0, 10, 10);
        assert!(Point::new(5, 5).inside(r));
        assert!(!Point::new(10, 5).inside(r));
    }

    #[test]
    fn point_ops() {
        let a = Point::new(1, 2);
        let b = Point::new(10, 20);
        assert_eq!(a + b, Point::new(11, 22));
        assert_eq!(b - a, Point::new(9, 18));
        assert_eq!(a * 3, Point::new(3, 6));
        assert_eq!(b / 2, Point::new(5, 10));
    }

    #[test]
    fn size_area_empty() {
        assert_eq!(Size::new(3, 4).area(), 12);
        assert!(Size::new(0, 4).empty());
        assert!(!Size::new(3, 4).empty());
    }

    #[test]
    fn rect_area_contains() {
        let r = Rect::new(5, 5, 10, 20);
        assert_eq!(r.area(), 200);
        assert_eq!(r.tl(), Point::new(5, 5));
        assert_eq!(r.br(), Point::new(15, 25));
        assert_eq!(r.size(), Size::new(10, 20));
        assert!(r.contains(Point::new(5, 5)));
        assert!(!r.contains(Point::new(15, 25)));
    }

    #[test]
    fn vec_dot_cross_index() {
        let a = Vec3f::new([1.0, 2.0, 3.0]);
        let b = Vec3f::new([4.0, 5.0, 6.0]);
        assert_eq!(a.dot(b), 32.0);
        assert_eq!(a.cross(b).to_array(), [-3.0, 6.0, -3.0]);
        assert_eq!(a[0], 1.0);
    }

    #[test]
    fn vec_ops() {
        let a = Vec2i::new([1, 2]);
        let b = Vec2i::new([10, 20]);
        assert_eq!(a + b, Vec2i::new([11, 22]));
        assert_eq!(a * 3, Vec2i::new([3, 6]));
    }

    #[test]
    fn scalar_basic() {
        let s = Scalar::all(1.5);
        assert_eq!(s[0], 1.5);
        assert_eq!(s[3], 1.5);
        let t = Scalar::new(1.0, 2.0, 3.0, 4.0) + Scalar::all(1.0);
        assert_eq!(t.0, [2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn range_basic() {
        let r = Range::new(2, 7);
        assert_eq!(r.size(), 5);
        assert!(!r.empty());
        assert!(Range::new(5, 5).empty());
    }
}
