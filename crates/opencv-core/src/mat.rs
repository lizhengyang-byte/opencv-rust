//! `Mat` core data structure, corresponding to `cv::Mat` in `core/mat.hpp`.
//!
//! Memory model (see P3 §2): a lightweight header + an `Arc<Vec<u8>>` sharing the
//! underlying buffer. This module is the M0 minimal-viable version: allocation, element
//! access, strides, and channels for contiguous matrices; ROI and arithmetic operations are
//! deferred to M1 (full `core`).

use std::sync::Arc;

// ================= Depth =================

/// Pixel depth, corresponding to OpenCV `CV_8U`..`CV_16F`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum Depth {
    CV_8U = 0,
    CV_8S = 1,
    CV_16U = 2,
    CV_16S = 3,
    CV_32S = 4,
    CV_32F = 5,
    CV_64F = 6,
    CV_16F = 7,
}

impl Depth {
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::CV_8U),
            1 => Some(Self::CV_8S),
            2 => Some(Self::CV_16U),
            3 => Some(Self::CV_16S),
            4 => Some(Self::CV_32S),
            5 => Some(Self::CV_32F),
            6 => Some(Self::CV_64F),
            7 => Some(Self::CV_16F),
            _ => None,
        }
    }

    /// Byte size of a single element.
    pub fn byte_size(self) -> usize {
        match self {
            Self::CV_8U | Self::CV_8S => 1,
            Self::CV_16U | Self::CV_16S | Self::CV_16F => 2,
            Self::CV_32S | Self::CV_32F => 4,
            Self::CV_64F => 8,
        }
    }
}

// ================= MatType =================

/// Matrix type encoding, corresponding to OpenCV `CV_MAKETYPE(depth, cn)` / `CV_MAT_DEPTH` /
/// `CV_MAT_CN`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatType(pub i32);

impl MatType {
    /// `CV_MAKETYPE(depth, channels)`.
    pub const fn new(depth: Depth, channels: i32) -> Self {
        Self(depth as i32 + ((channels - 1) << 3))
    }

    pub fn depth(self) -> Depth {
        Depth::from_i32(self.0 & 7).expect("invalid depth bits")
    }

    pub fn channels(self) -> i32 {
        ((self.0 >> 3) & 63) + 1
    }

    // Common types
    pub const CV_8UC1: Self = Self::new(Depth::CV_8U, 1);
    pub const CV_8UC3: Self = Self::new(Depth::CV_8U, 3);
    pub const CV_32SC1: Self = Self::new(Depth::CV_32S, 1);
    pub const CV_32FC1: Self = Self::new(Depth::CV_32F, 1);
    pub const CV_32FC3: Self = Self::new(Depth::CV_32F, 3);
    pub const CV_64FC1: Self = Self::new(Depth::CV_64F, 1);
}

// ================= Mat =================

/// Matrix, corresponding to OpenCV `cv::Mat`.
#[derive(Debug)]
pub struct Mat {
    rows: i32,
    cols: i32,
    mat_type: MatType,
    /// Bytes per row (including padding; contiguous matrix = cols * elem_size).
    step: usize,
    /// Shared underlying buffer.
    data: Arc<Vec<u8>>,
}

impl Mat {
    /// Create a zero-initialized `rows × cols` matrix.
    pub fn new(rows: i32, cols: i32, mat_type: MatType) -> Self {
        assert!(rows >= 0 && cols >= 0, "negative matrix size");
        let elem_size = mat_type.depth().byte_size() * mat_type.channels() as usize;
        let step = cols as usize * elem_size;
        let data = vec![0u8; rows as usize * step];
        Self {
            rows,
            cols,
            mat_type,
            step,
            data: Arc::new(data),
        }
    }

    /// `Mat::zeros`.
    pub fn zeros(rows: i32, cols: i32, mat_type: MatType) -> Self {
        Self::new(rows, cols, mat_type)
    }

    // —— Accessors ——

    pub fn rows(&self) -> i32 {
        self.rows
    }

    pub fn cols(&self) -> i32 {
        self.cols
    }

    pub fn channels(&self) -> i32 {
        self.mat_type.channels()
    }

    pub fn depth(&self) -> Depth {
        self.mat_type.depth()
    }

    pub fn mat_type(&self) -> MatType {
        self.mat_type
    }

    /// Byte size of a single pixel (all channels).
    pub fn elem_size(&self) -> usize {
        self.depth().byte_size() * self.channels() as usize
    }

    /// Byte size of a single-channel element.
    pub fn elem_size1(&self) -> usize {
        self.depth().byte_size()
    }

    /// Total number of elements (rows * cols).
    pub fn total(&self) -> usize {
        (self.rows as usize) * (self.cols as usize)
    }

    /// Bytes per row.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Whether the storage is contiguous.
    pub fn is_continuous(&self) -> bool {
        self.step == self.cols as usize * self.elem_size()
    }

    /// Whether the matrix is empty.
    pub fn empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// Pointer to the underlying data (read-only).
    pub fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }

    // —— Element access ——

    /// Read a single-channel element `(row, col)`, corresponding to `Mat::at<T>()`.
    pub fn at<T: Copy + 'static>(&self, row: i32, col: i32) -> T {
        assert_eq!(self.channels(), 1, "use at2 for multi-channel Mat");
        self.check_bounds(row, col);
        self.check_type_size::<T>();
        let off = self.offset(row, col, 0);
        // SAFETY: the offset is within `data`'s length by `check_bounds`, and `T`'s byte size
        // matches the depth.
        unsafe { *(self.data.as_ptr().add(off) as *const T) }
    }

    /// Read channel `ch` of a multi-channel element.
    pub fn at2<T: Copy + 'static>(&self, row: i32, col: i32, ch: i32) -> T {
        self.check_bounds(row, col);
        assert!(ch >= 0 && ch < self.channels(), "channel out of range");
        self.check_type_size::<T>();
        let off = self.offset(row, col, ch);
        // SAFETY: as above.
        unsafe { *(self.data.as_ptr().add(off) as *const T) }
    }

    /// Mutable access to a single-channel element.
    pub fn at_mut<T: Copy + 'static>(&mut self, row: i32, col: i32) -> &mut T {
        assert_eq!(self.channels(), 1, "use at2_mut for multi-channel Mat");
        self.check_bounds(row, col);
        self.check_type_size::<T>();
        let off = self.offset(row, col, 0);
        let data = Arc::make_mut(&mut self.data); // copy-on-write
                                                  // SAFETY: the offset is valid; `T`'s byte size matches the depth; the returned
                                                  // reference borrows `self`.
        unsafe { &mut *(data.as_mut_ptr().add(off) as *mut T) }
    }

    /// Mutable access to channel `ch` of a multi-channel element.
    pub fn at2_mut<T: Copy + 'static>(&mut self, row: i32, col: i32, ch: i32) -> &mut T {
        self.check_bounds(row, col);
        assert!(ch >= 0 && ch < self.channels(), "channel out of range");
        self.check_type_size::<T>();
        let off = self.offset(row, col, ch);
        let data = Arc::make_mut(&mut self.data);
        // SAFETY: as above.
        unsafe { &mut *(data.as_mut_ptr().add(off) as *mut T) }
    }

    // —— Internal helpers ——

    fn check_bounds(&self, row: i32, col: i32) {
        assert!(
            row >= 0 && row < self.rows && col >= 0 && col < self.cols,
            "index ({row},{col}) out of bounds for Mat {}x{}",
            self.rows,
            self.cols
        );
    }

    fn check_type_size<T: 'static>(&self) {
        assert_eq!(
            std::mem::size_of::<T>(),
            self.depth().byte_size(),
            "T byte size does not match Mat depth {}",
            self.depth() as i32
        );
    }

    fn offset(&self, row: i32, col: i32, ch: i32) -> usize {
        row as usize * self.step + col as usize * self.elem_size() + ch as usize * self.elem_size1()
    }
}

impl Clone for Mat {
    /// Deep copy, corresponding to `Mat::clone()`.
    fn clone(&self) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            mat_type: self.mat_type,
            step: self.step,
            data: Arc::new(self.data.as_ref().clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_byte_sizes() {
        assert_eq!(Depth::CV_8U.byte_size(), 1);
        assert_eq!(Depth::CV_16U.byte_size(), 2);
        assert_eq!(Depth::CV_32F.byte_size(), 4);
        assert_eq!(Depth::CV_64F.byte_size(), 8);
    }

    #[test]
    fn mat_type_encoding() {
        let t = MatType::new(Depth::CV_8U, 3);
        assert_eq!(t.0, 16); // CV_8UC3
        assert_eq!(t.depth(), Depth::CV_8U);
        assert_eq!(t.channels(), 3);
        assert_eq!(MatType::CV_8UC3.0, 16);
        assert_eq!(MatType::CV_32FC1.depth(), Depth::CV_32F);
    }

    #[test]
    fn zeros_and_accessors() {
        let m = Mat::zeros(2, 3, MatType::CV_8UC1);
        assert_eq!(m.rows(), 2);
        assert_eq!(m.cols(), 3);
        assert_eq!(m.channels(), 1);
        assert_eq!(m.elem_size(), 1);
        assert_eq!(m.total(), 6);
        assert!(m.is_continuous());
        assert!(!m.empty());
    }

    #[test]
    fn write_read_u8() {
        let mut m = Mat::zeros(2, 3, MatType::CV_8UC1);
        *m.at_mut::<u8>(0, 0) = 42;
        *m.at_mut::<u8>(1, 2) = 7;
        assert_eq!(m.at::<u8>(0, 0), 42);
        assert_eq!(m.at::<u8>(1, 2), 7);
        assert_eq!(m.at::<u8>(0, 1), 0);
    }

    #[test]
    fn multi_channel_access() {
        let mut m = Mat::zeros(1, 1, MatType::CV_8UC3);
        *m.at2_mut::<u8>(0, 0, 0) = 10;
        *m.at2_mut::<u8>(0, 0, 1) = 20;
        *m.at2_mut::<u8>(0, 0, 2) = 30;
        assert_eq!(m.at2::<u8>(0, 0, 0), 10);
        assert_eq!(m.at2::<u8>(0, 0, 1), 20);
        assert_eq!(m.at2::<u8>(0, 0, 2), 30);
    }

    #[test]
    fn f32_access() {
        let mut m = Mat::zeros(1, 2, MatType::CV_32FC1);
        *m.at_mut::<f32>(0, 0) = 1.5;
        *m.at_mut::<f32>(0, 1) = -2.25;
        assert_eq!(m.at::<f32>(0, 0), 1.5);
        assert_eq!(m.at::<f32>(0, 1), -2.25);
    }

    #[test]
    fn deep_clone_independent() {
        let mut a = Mat::zeros(1, 1, MatType::CV_8UC1);
        *a.at_mut::<u8>(0, 0) = 1;
        let mut b = a.clone();
        *b.at_mut::<u8>(0, 0) = 99;
        assert_eq!(a.at::<u8>(0, 0), 1);
        assert_eq!(b.at::<u8>(0, 0), 99);
    }
}
