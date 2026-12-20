//! `Mat` core data structure, corresponding to `cv::Mat` in `core/mat.hpp`.
//!
//! Memory model (see P3 §2): a lightweight header + an `Arc<Vec<u8>>` sharing the
//! underlying buffer. Header fields (`rows` / `cols` / `mat_type` / `step` / `data_offset`)
//! live on the outside; `data` is the full allocation. A submatrix view (ROI) shares the
//! same `Arc` and differs only in `rows` / `cols` / `data_offset`, mirroring how `cv::Mat`
//! shares `datastart`/`datalimit` and moves the `data` pointer.

use std::sync::Arc;

use crate::error::{CvError, CvResult};
use crate::saturate::SaturateCast;
use crate::types::{Rect, Scalar};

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
    pub const CV_8SC1: Self = Self::new(Depth::CV_8S, 1);
    pub const CV_16UC1: Self = Self::new(Depth::CV_16U, 1);
    pub const CV_16SC1: Self = Self::new(Depth::CV_16S, 1);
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
    /// Bytes per row of the underlying buffer (the *parent* stride for an ROI view;
    /// `cols * elem_size()` for a contiguous matrix).
    step: usize,
    /// Byte offset from `data[0]` to this header's element `(0, 0)`.
    data_offset: usize,
    /// Shared underlying buffer (the full allocation, shared by all ROI views).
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
            data_offset: 0,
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

    /// Total number of pixels (rows * cols).
    pub fn total(&self) -> usize {
        (self.rows as usize) * (self.cols as usize)
    }

    /// Bytes per row of the current header.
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

    /// Pointer to the first element `(0, 0)` of this header (read-only).
    pub fn as_ptr(&self) -> *const u8 {
        // SAFETY: `data_offset` is always within the buffer (all constructors validate it).
        unsafe { self.data.as_ptr().add(self.data_offset) }
    }

    // —— Submatrix views (ROI) ——

    /// Submatrix view over `rect`, corresponding to `Mat::operator()(const Rect&)`. Shares
    /// the underlying buffer; O(1).
    pub fn roi(&self, rect: Rect<i32>) -> CvResult<Mat> {
        if rect.x < 0
            || rect.y < 0
            || rect.width < 0
            || rect.height < 0
            || rect.x + rect.width > self.cols
            || rect.y + rect.height > self.rows
        {
            return Err(CvError::out_of_range(format!(
                "ROI {:?} out of bounds for Mat {}x{}",
                rect, self.rows, self.cols
            )));
        }
        let esz = self.elem_size();
        Ok(Mat {
            rows: rect.height,
            cols: rect.width,
            mat_type: self.mat_type,
            step: self.step,
            data_offset: self.data_offset + rect.y as usize * self.step + rect.x as usize * esz,
            data: Arc::clone(&self.data),
        })
    }

    /// A single-row view, corresponding to `Mat::row(y)`.
    pub fn row(&self, y: i32) -> CvResult<Mat> {
        if y < 0 || y >= self.rows {
            return Err(CvError::out_of_range(format!(
                "row {y} out of bounds for Mat with {} rows",
                self.rows
            )));
        }
        Ok(Mat {
            rows: 1,
            cols: self.cols,
            mat_type: self.mat_type,
            step: self.step,
            data_offset: self.data_offset + y as usize * self.step,
            data: Arc::clone(&self.data),
        })
    }

    /// A single-column view, corresponding to `Mat::col(x)`.
    pub fn col(&self, x: i32) -> CvResult<Mat> {
        if x < 0 || x >= self.cols {
            return Err(CvError::out_of_range(format!(
                "col {x} out of bounds for Mat with {} cols",
                self.cols
            )));
        }
        Ok(Mat {
            rows: self.rows,
            cols: 1,
            mat_type: self.mat_type,
            step: self.step,
            data_offset: self.data_offset + x as usize * self.elem_size(),
            data: Arc::clone(&self.data),
        })
    }

    /// Row range view `[start, end)`, corresponding to `Mat::rowRange(start, end)`.
    pub fn row_range(&self, start: i32, end: i32) -> CvResult<Mat> {
        if start < 0 || start > end || end > self.rows {
            return Err(CvError::out_of_range(format!(
                "row range [{start},{end}) out of bounds for Mat with {} rows",
                self.rows
            )));
        }
        Ok(Mat {
            rows: end - start,
            cols: self.cols,
            mat_type: self.mat_type,
            step: self.step,
            data_offset: self.data_offset + start as usize * self.step,
            data: Arc::clone(&self.data),
        })
    }

    /// Column range view `[start, end)`, corresponding to `Mat::colRange(start, end)`.
    pub fn col_range(&self, start: i32, end: i32) -> CvResult<Mat> {
        if start < 0 || start > end || end > self.cols {
            return Err(CvError::out_of_range(format!(
                "col range [{start},{end}) out of bounds for Mat with {} cols",
                self.cols
            )));
        }
        Ok(Mat {
            rows: self.rows,
            cols: end - start,
            mat_type: self.mat_type,
            step: self.step,
            data_offset: self.data_offset + start as usize * self.elem_size(),
            data: Arc::clone(&self.data),
        })
    }

    /// Adjust the ROI in place, corresponding to `Mat::adjustROI(dtop, dbottom, dleft,
    /// dright)`. Positive deltas grow the ROI toward the parent bounds (clamped), negative
    /// deltas shrink it.
    pub fn adjust_roi(&mut self, dtop: i32, dbottom: i32, dleft: i32, dright: i32) {
        assert!(self.step > 0, "adjust_roi requires a positive step");
        let esz = self.elem_size();
        // The full allocation is `data`; its dimensions are recoverable from the buffer
        // length and the parent stride (`step`), mirroring `locateROI` + `datastart` /
        // `datalimit`.
        let whole_rows = (self.data.len() / self.step) as i32;
        let whole_cols = (self.step / esz) as i32;
        let ofs_y = (self.data_offset / self.step) as i32;
        let ofs_x = ((self.data_offset % self.step) / esz) as i32;

        let row1 = (ofs_y - dtop).clamp(0, whole_rows);
        let row2 = (ofs_y + self.rows + dbottom).clamp(0, whole_rows);
        let col1 = (ofs_x - dleft).clamp(0, whole_cols);
        let col2 = (ofs_x + self.cols + dright).clamp(0, whole_cols);
        let (row1, row2) = if row1 > row2 {
            (row2, row1)
        } else {
            (row1, row2)
        };
        let (col1, col2) = if col1 > col2 {
            (col2, col1)
        } else {
            (col1, col2)
        };

        self.data_offset = row1 as usize * self.step + col1 as usize * esz;
        self.rows = row2 - row1;
        self.cols = col2 - col1;
    }

    /// Change the shape and/or number of channels without copying data, corresponding to
    /// `Mat::reshape(cn, rows)`. `cn == 0` keeps the channel count; `rows == 0` keeps the
    /// row count. Changing the row count requires a continuous matrix.
    pub fn reshape(&self, cn: i32, rows: i32) -> CvResult<Mat> {
        let old_cn = self.channels();
        if !(0..=512).contains(&cn) {
            return Err(CvError::bad_arg(format!("invalid channel count {cn}")));
        }
        let new_cn = if cn == 0 { old_cn } else { cn };

        // Total scalar width (cols * channels).
        let mut total_width = self.cols as i64 * old_cn as i64;
        let mut new_rows = if rows == 0 { self.rows } else { rows };

        // When only the channel count changes and it does not divide the width, default the
        // row count to keep the element total (mirrors OpenCV).
        if (new_cn as i64 > total_width || total_width % new_cn as i64 != 0) && rows == 0 {
            new_rows = (self.rows as i64 * total_width / new_cn as i64) as i32;
        }

        let mut new_step = self.step;
        if new_rows != 0 && new_rows != self.rows {
            let total_size = total_width * self.rows as i64;
            if !self.is_continuous() {
                return Err(CvError::new(
                    crate::error::Status::BadStep,
                    "The matrix is not continuous, thus its number of rows can not be changed",
                    "",
                    "",
                    0,
                ));
            }
            if new_rows as i64 > total_size {
                return Err(CvError::out_of_range("Bad new number of rows"));
            }
            total_width = total_size / new_rows as i64;
            if total_width * new_rows as i64 != total_size {
                return Err(CvError::bad_arg(
                    "The total number of matrix elements is not divisible by the new number of rows",
                ));
            }
            new_step = (total_width * self.elem_size1() as i64) as usize;
        }

        let new_width = total_width / new_cn as i64;
        if new_width * new_cn as i64 != total_width {
            return Err(CvError::new(
                crate::error::Status::BadNumChannels,
                "The total width is not divisible by the new number of channels",
                "",
                "",
                0,
            ));
        }

        Ok(Mat {
            rows: new_rows,
            cols: new_width as i32,
            mat_type: MatType::new(self.depth(), new_cn),
            step: new_step,
            data_offset: self.data_offset,
            data: Arc::clone(&self.data),
        })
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

    // —— Scalar fill / conversion ——

    /// Fill with a scalar, corresponding to `Mat::setTo(Scalar)` (no mask). Each channel `c`
    /// receives `saturate_cast<depth>(value[c])`.
    pub fn set_to(&mut self, value: Scalar) -> CvResult<()> {
        if self.empty() {
            return Ok(());
        }
        let cn = self.channels();
        if cn > 4 {
            return Err(CvError::bad_arg(
                "set_to with a Scalar requires at most 4 channels",
            ));
        }
        for r in 0..self.rows {
            for c in 0..self.cols {
                for ch in 0..cn {
                    self.write_from_f64(r, c, ch, value[ch as usize]);
                }
            }
        }
        Ok(())
    }

    /// `dst = saturate_cast<dst_depth>(alpha * src + beta)`, corresponding to
    /// `Mat::convertTo`. Channels are preserved from `self`; only the depth component of the
    /// target matters (mirrors OpenCV, which ignores the channel bits of `rtype`).
    pub fn convert_to(&self, dst_depth: Depth, alpha: f64, beta: f64) -> CvResult<Mat> {
        let sdepth = self.depth();
        let cn = self.channels();
        let rows = self.rows;
        let cols = self.cols;

        // Identity fast path (mirrors Mat::convertTo's noScale + copyTo branch).
        if sdepth == dst_depth && (alpha - 1.0).abs() < f64::EPSILON && beta.abs() < f64::EPSILON {
            return Ok(self.clone());
        }

        let mut out = Mat::zeros(rows, cols, MatType::new(dst_depth, cn));

        // Work type: OpenCV computes `alpha * src + beta` in `float` unless the conversion
        // table selects the `double` path (dst is 64F, or 32s→32s, or 64f→{32s,32f}).
        let use_f64 = dst_depth == Depth::CV_64F
            || (sdepth == Depth::CV_32S && dst_depth == Depth::CV_32S)
            || (sdepth == Depth::CV_64F
                && (dst_depth == Depth::CV_32S || dst_depth == Depth::CV_32F));

        for r in 0..rows {
            for c in 0..cols {
                for ch in 0..cn {
                    if use_f64 {
                        let w = self.read_f64(r, c, ch) * alpha + beta;
                        out.write_from_f64(r, c, ch, w);
                    } else {
                        // f32 work type: cast alpha/beta to f32 first (mirrors
                        // `(wtype)scale[0]`), then do the arithmetic in f32.
                        let a = alpha as f32;
                        let b = beta as f32;
                        let w = (self.read_f64(r, c, ch) as f32) * a + b;
                        out.write_from_f32(r, c, ch, w);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Deep-copy this matrix into `dst`, corresponding to `Mat::copyTo(dst)`.
    pub fn copy_to(&self, dst: &mut Mat) {
        *dst = self.clone();
    }

    // —— Internal helpers ——

    /// Read a scalar element (any depth) as `f64`. `CV_16F` is unsupported.
    pub(crate) fn read_f64(&self, row: i32, col: i32, ch: i32) -> f64 {
        match self.depth() {
            Depth::CV_8U => self.at2::<u8>(row, col, ch) as f64,
            Depth::CV_8S => self.at2::<i8>(row, col, ch) as f64,
            Depth::CV_16U => self.at2::<u16>(row, col, ch) as f64,
            Depth::CV_16S => self.at2::<i16>(row, col, ch) as f64,
            Depth::CV_32S => self.at2::<i32>(row, col, ch) as f64,
            Depth::CV_32F => self.at2::<f32>(row, col, ch) as f64,
            Depth::CV_64F => self.at2::<f64>(row, col, ch),
            Depth::CV_16F => unreachable!("CV_16F is not supported"),
        }
    }

    /// Write a scalar element from an `f32` work value (`saturate_cast` in f32 precision).
    pub(crate) fn write_from_f32(&mut self, row: i32, col: i32, ch: i32, v: f32) {
        match self.depth() {
            Depth::CV_8U => *self.at2_mut::<u8>(row, col, ch) = v.saturate_cast::<u8>(),
            Depth::CV_8S => *self.at2_mut::<i8>(row, col, ch) = v.saturate_cast::<i8>(),
            Depth::CV_16U => *self.at2_mut::<u16>(row, col, ch) = v.saturate_cast::<u16>(),
            Depth::CV_16S => *self.at2_mut::<i16>(row, col, ch) = v.saturate_cast::<i16>(),
            Depth::CV_32S => *self.at2_mut::<i32>(row, col, ch) = v.saturate_cast::<i32>(),
            Depth::CV_32F => *self.at2_mut::<f32>(row, col, ch) = v.saturate_cast::<f32>(),
            Depth::CV_64F => *self.at2_mut::<f64>(row, col, ch) = v.saturate_cast::<f64>(),
            Depth::CV_16F => unreachable!("CV_16F is not supported"),
        }
    }

    /// Write a scalar element from an `f64` work value (`saturate_cast` in f64 precision).
    pub(crate) fn write_from_f64(&mut self, row: i32, col: i32, ch: i32, v: f64) {
        match self.depth() {
            Depth::CV_8U => *self.at2_mut::<u8>(row, col, ch) = v.saturate_cast::<u8>(),
            Depth::CV_8S => *self.at2_mut::<i8>(row, col, ch) = v.saturate_cast::<i8>(),
            Depth::CV_16U => *self.at2_mut::<u16>(row, col, ch) = v.saturate_cast::<u16>(),
            Depth::CV_16S => *self.at2_mut::<i16>(row, col, ch) = v.saturate_cast::<i16>(),
            Depth::CV_32S => *self.at2_mut::<i32>(row, col, ch) = v.saturate_cast::<i32>(),
            Depth::CV_32F => *self.at2_mut::<f32>(row, col, ch) = v.saturate_cast::<f32>(),
            Depth::CV_64F => *self.at2_mut::<f64>(row, col, ch) = v.saturate_cast::<f64>(),
            Depth::CV_16F => unreachable!("CV_16F is not supported"),
        }
    }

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
        self.data_offset
            + row as usize * self.step
            + col as usize * self.elem_size()
            + ch as usize * self.elem_size1()
    }
}

impl Clone for Mat {
    /// Deep copy, corresponding to `Mat::clone()`. Copies only this header's region (the
    /// result is always contiguous).
    fn clone(&self) -> Self {
        let elem = self.elem_size();
        let row_bytes = self.cols as usize * elem;
        let mut buf = vec![0u8; self.rows as usize * row_bytes];
        for r in 0..self.rows {
            let src = self.data_offset + r as usize * self.step;
            let dst = r as usize * row_bytes;
            buf[dst..dst + row_bytes].copy_from_slice(&self.data[src..src + row_bytes]);
        }
        Self {
            rows: self.rows,
            cols: self.cols,
            mat_type: self.mat_type,
            step: row_bytes,
            data_offset: 0,
            data: Arc::new(buf),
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

    // —— ROI / view tests ——

    fn filled_3x3() -> Mat {
        let mut m = Mat::zeros(3, 3, MatType::CV_8UC1);
        for r in 0..3 {
            for c in 0..3 {
                *m.at_mut::<u8>(r, c) = (r * 3 + c) as u8;
            }
        }
        m
    }

    #[test]
    fn roi_shares_data() {
        let m = filled_3x3();
        let roi = m.roi(Rect::new(1, 1, 2, 2)).unwrap();
        assert_eq!(roi.rows(), 2);
        assert_eq!(roi.cols(), 2);
        assert_eq!(roi.at::<u8>(0, 0), 4); // (1,1)
        assert_eq!(roi.at::<u8>(0, 1), 5); // (1,2)
        assert_eq!(roi.at::<u8>(1, 0), 7); // (2,1)
        assert_eq!(roi.at::<u8>(1, 1), 8); // (2,2)
        assert!(!roi.is_continuous());
    }

    #[test]
    fn roi_write_cow_does_not_affect_parent() {
        let m = filled_3x3();
        let mut roi = m.roi(Rect::new(1, 1, 1, 1)).unwrap();
        *roi.at_mut::<u8>(0, 0) = 99; // copy-on-write
        assert_eq!(roi.at::<u8>(0, 0), 99);
        assert_eq!(m.at::<u8>(1, 1), 4); // parent unchanged
    }

    #[test]
    fn row_and_col_views() {
        let m = filled_3x3();
        let row1 = m.row(1).unwrap();
        assert_eq!((row1.rows(), row1.cols()), (1, 3));
        assert_eq!(row1.at::<u8>(0, 0), 3);
        assert_eq!(row1.at::<u8>(0, 2), 5);
        assert!(row1.is_continuous());

        let col2 = m.col(2).unwrap();
        assert_eq!((col2.rows(), col2.cols()), (3, 1));
        assert_eq!(col2.at::<u8>(0, 0), 2);
        assert_eq!(col2.at::<u8>(2, 0), 8);
    }

    #[test]
    fn row_range_and_col_range() {
        let m = filled_3x3();
        let rr = m.row_range(1, 3).unwrap();
        assert_eq!(rr.at::<u8>(0, 0), 3);
        assert_eq!(rr.at::<u8>(1, 2), 8);
        let cr = m.col_range(0, 2).unwrap();
        assert_eq!((cr.rows(), cr.cols()), (3, 2));
        assert_eq!(cr.at::<u8>(2, 1), 7);
    }

    #[test]
    fn roi_out_of_bounds_is_error() {
        let m = filled_3x3();
        assert!(m.roi(Rect::new(2, 2, 2, 2)).is_err());
        assert!(m.roi(Rect::new(-1, 0, 1, 1)).is_err());
        assert!(m.row(3).is_err());
        assert!(m.col(-1).is_err());
    }

    #[test]
    fn clone_of_roi_is_compact_and_continuous() {
        let m = filled_3x3();
        let roi = m.roi(Rect::new(1, 1, 2, 2)).unwrap();
        let c = roi.clone();
        assert!(c.is_continuous());
        assert_eq!(c.at::<u8>(0, 0), 4);
        assert_eq!(c.at::<u8>(1, 1), 8);
    }

    #[test]
    fn reshape_keeps_element_total() {
        // 2x3 CV_8UC1 (6 elements) -> reshape(0, 3): 3 rows, 2 cols.
        let mut m = Mat::zeros(2, 3, MatType::CV_8UC1);
        for i in 0..6 {
            *m.at_mut::<u8>(i / 3, i % 3) = i as u8;
        }
        let r = m.reshape(0, 3).unwrap();
        assert_eq!((r.rows(), r.cols()), (3, 2));
        assert_eq!(r.at::<u8>(0, 0), 0);
        assert_eq!(r.at::<u8>(2, 1), 5);
    }

    #[test]
    fn reshape_changes_channels() {
        let mut m = Mat::zeros(2, 3, MatType::CV_8UC1);
        for i in 0..6 {
            *m.at_mut::<u8>(i / 3, i % 3) = i as u8;
        }
        // 2x3 CV_8UC1 (6 scalars) -> reshape(3, 0): 3 channels, 2 rows -> 2x1 CV_8UC3
        let r = m.reshape(3, 0).unwrap();
        assert_eq!(r.channels(), 3);
        assert_eq!(r.rows(), 2);
        assert_eq!(r.cols(), 1);
        // The 6 scalars are now 2 pixels of 3 channels.
        assert_eq!(r.at2::<u8>(0, 0, 0), 0);
        assert_eq!(r.at2::<u8>(0, 0, 1), 1);
        assert_eq!(r.at2::<u8>(0, 0, 2), 2);
        assert_eq!(r.at2::<u8>(1, 0, 0), 3);
    }

    #[test]
    fn reshape_rows_change_requires_continuity() {
        let m = filled_3x3();
        let roi = m.roi(Rect::new(0, 0, 2, 2)).unwrap(); // non-continuous (cols 2, step 3)
        assert!(!roi.is_continuous());
        assert!(roi.reshape(0, 4).is_err()); // row change on non-continuous -> BadStep
                                             // Same-row reshape is allowed even on a non-continuous view.
        assert!(roi.reshape(1, 0).is_ok());
    }

    #[test]
    fn set_to_scalar_fill() {
        let mut m = Mat::zeros(2, 2, MatType::CV_8UC1);
        m.set_to(Scalar::new(7.0, 0.0, 0.0, 0.0)).unwrap();
        assert_eq!(m.at::<u8>(0, 0), 7);
        assert_eq!(m.at::<u8>(1, 1), 7);

        // Saturating: 300 clamps to 255 for u8.
        let mut n = Mat::zeros(1, 1, MatType::CV_8UC1);
        n.set_to(Scalar::all(300.0)).unwrap();
        assert_eq!(n.at::<u8>(0, 0), 255);
    }

    #[test]
    fn set_to_multi_channel() {
        let mut m = Mat::zeros(1, 1, MatType::CV_8UC3);
        m.set_to(Scalar::new(10.0, 20.0, 30.0, 0.0)).unwrap();
        assert_eq!(m.at2::<u8>(0, 0, 0), 10);
        assert_eq!(m.at2::<u8>(0, 0, 1), 20);
        assert_eq!(m.at2::<u8>(0, 0, 2), 30);
    }

    #[test]
    fn convert_to_identity_is_bit_exact() {
        let mut m = Mat::zeros(1, 3, MatType::CV_8UC1);
        *m.at_mut::<u8>(0, 0) = 200;
        *m.at_mut::<u8>(0, 1) = 255;
        *m.at_mut::<u8>(0, 2) = 1;
        let c = m.convert_to(Depth::CV_8U, 1.0, 0.0).unwrap();
        assert_eq!(c.at::<u8>(0, 0), 200);
        assert_eq!(c.at::<u8>(0, 1), 255);
        assert_eq!(c.at::<u8>(0, 2), 1);
    }

    #[test]
    fn convert_to_scale_offset() {
        let mut m = Mat::zeros(1, 3, MatType::CV_8UC1);
        *m.at_mut::<u8>(0, 0) = 100;
        *m.at_mut::<u8>(0, 1) = 200;
        *m.at_mut::<u8>(0, 2) = 0;
        // dst = 0.5*src + 10, saturating and rounding half away from zero.
        let c = m.convert_to(Depth::CV_8U, 0.5, 10.0).unwrap();
        assert_eq!(c.at::<u8>(0, 0), 60); // 50+10
        assert_eq!(c.at::<u8>(0, 1), 110); // 100+10
        assert_eq!(c.at::<u8>(0, 2), 10);
    }

    #[test]
    fn convert_to_u8_to_f32() {
        let mut m = Mat::zeros(1, 2, MatType::CV_8UC1);
        *m.at_mut::<u8>(0, 0) = 255;
        *m.at_mut::<u8>(0, 1) = 0;
        // dst = src / 255.0 (8u -> 32f)
        let c = m.convert_to(Depth::CV_32F, 1.0 / 255.0, 0.0).unwrap();
        assert!((c.at::<f32>(0, 0) - 1.0).abs() < 1e-6);
        assert!((c.at::<f32>(0, 1) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn convert_to_f32_to_u8_saturates_and_rounds() {
        let mut m = Mat::zeros(1, 3, MatType::CV_32FC1);
        *m.at_mut::<f32>(0, 0) = -1.0;
        *m.at_mut::<f32>(0, 1) = 2.5;
        *m.at_mut::<f32>(0, 2) = 300.0;
        let c = m.convert_to(Depth::CV_8U, 1.0, 0.0).unwrap();
        assert_eq!(c.at::<u8>(0, 0), 0); // negative clamps
        assert_eq!(c.at::<u8>(0, 1), 3); // 2.5 rounds half away -> 3
        assert_eq!(c.at::<u8>(0, 2), 255); // 300 clamps
    }

    #[test]
    fn adjust_roi_grows_and_shrinks() {
        let m = filled_3x3();
        let mut roi = m.roi(Rect::new(1, 1, 1, 1)).unwrap();
        assert_eq!(roi.at::<u8>(0, 0), 4);
        roi.adjust_roi(1, 1, 1, 1); // grow to 3x3, still within parent
        assert_eq!((roi.rows(), roi.cols()), (3, 3));
        assert_eq!(roi.at::<u8>(0, 0), 0);
        assert_eq!(roi.at::<u8>(2, 2), 8);
    }

    #[test]
    fn adjust_roi_clamped_to_parent() {
        let m = filled_3x3();
        let mut roi = m.roi(Rect::new(1, 1, 1, 1)).unwrap();
        roi.adjust_roi(10, 10, 10, 10); // grow far beyond parent -> clamped to full 3x3
        assert_eq!((roi.rows(), roi.cols()), (3, 3));
        roi.adjust_roi(-1, -1, -1, -1); // shrink back to center
        assert_eq!(roi.at::<u8>(0, 0), 4);
    }
}
