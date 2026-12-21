//! The [`Mat`] dense matrix type.

use crate::scalar::Scalar;
use crate::types::{Point, Rect, Size};
use crate::{CvError, CvResult, ErrorCode};

/// A dense, multi-channel, row-major matrix generic over its element type.
///
/// Data is stored contiguously in channel-interleaved order (the same layout
/// OpenCV uses for a continuous `Mat`): element `(row, col, ch)` lives at
/// `(row * cols + col) * channels + ch`.
///
/// All constructors currently produce continuous matrices; there is no row
/// padding, so [`Mat::is_continuous`] is always `true`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mat<T: Scalar> {
    rows: usize,
    cols: usize,
    channels: usize,
    step: usize,
    data: Vec<T>,
}

impl<T: Scalar> Mat<T> {
    /// Number of elements per row (`cols * channels`).
    #[inline]
    pub fn step(&self) -> usize {
        self.step
    }

    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of channels.
    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Size as a [`Size<i32>`] value.
    pub fn size(&self) -> Size<i32> {
        Size::new(self.cols as i32, self.rows as i32)
    }

    /// Total number of elements across all channels (`rows * cols * channels`).
    #[inline]
    pub fn total(&self) -> usize {
        self.data.len()
    }

    /// Number of elements per channel plane (`rows * cols`).
    #[inline]
    pub fn total_plane(&self) -> usize {
        self.rows * self.cols
    }

    /// Size in bytes of the underlying buffer.
    #[inline]
    pub fn elem_size(&self) -> usize {
        std::mem::size_of::<T>()
    }

    /// Whether the matrix has no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Whether the rows are stored without padding (always `true` here).
    #[inline]
    pub fn is_continuous(&self) -> bool {
        true
    }

    /// Borrow the raw element buffer.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutably borrow the raw element buffer.
    #[inline]
    pub fn as_slice_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Create a zero-initialized matrix.
    pub fn zeros(rows: usize, cols: usize, channels: usize) -> Self {
        Self::from_value(rows, cols, channels, T::ZERO)
    }

    /// Create a matrix filled with a constant value.
    pub fn from_value(rows: usize, cols: usize, channels: usize, value: T) -> Self {
        let step = cols * channels;
        let data = vec![value; rows * cols * channels];
        Self {
            rows,
            cols,
            channels,
            step,
            data,
        }
    }

    /// Create a matrix from a raw buffer.
    ///
    /// The buffer length must equal `rows * cols * channels`, otherwise
    /// [`ErrorCode::BadSize`] is returned.
    pub fn from_slice(rows: usize, cols: usize, channels: usize, data: Vec<T>) -> CvResult<Self> {
        let expected = rows * cols * channels;
        if data.len() != expected {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                format!("expected {} elements, got {}", expected, data.len()),
            ));
        }
        Ok(Self {
            rows,
            cols,
            channels,
            step: cols * channels,
            data,
        })
    }

    /// Create a matrix by evaluating a closure for every `(row, col, channel)`.
    pub fn from_fn<F>(rows: usize, cols: usize, channels: usize, mut f: F) -> Self
    where
        F: FnMut(usize, usize, usize) -> T,
    {
        let mut data = Vec::with_capacity(rows * cols * channels);
        for r in 0..rows {
            for c in 0..cols {
                for ch in 0..channels {
                    data.push(f(r, c, ch));
                }
            }
        }
        Self {
            rows,
            cols,
            channels,
            step: cols * channels,
            data,
        }
    }

    /// Create the `n x n` identity matrix (single channel).
    pub fn eye(n: usize) -> Self {
        Self::from_fn(n, n, 1, |r, c, _| if r == c { T::ONE } else { T::ZERO })
    }

    /// Create a single-channel matrix of all ones.
    pub fn ones(rows: usize, cols: usize, channels: usize) -> Self {
        Self::from_value(rows, cols, channels, T::ONE)
    }

    /// Linear element index for `(row, col, channel)`.
    #[inline]
    fn index(&self, row: usize, col: usize, ch: usize) -> usize {
        (row * self.cols + col) * self.channels + ch
    }

    /// Read the element at `(row, col, channel)`.
    ///
    /// # Panics
    /// Panics if any coordinate is out of bounds.
    #[inline]
    pub fn at(&self, row: usize, col: usize, ch: usize) -> T {
        let i = self.index(row, col, ch);
        self.data[i]
    }

    /// Mutably read the element at `(row, col, channel)`.
    ///
    /// # Panics
    /// Panics if any coordinate is out of bounds.
    #[inline]
    pub fn at_mut(&mut self, row: usize, col: usize, ch: usize) -> &mut T {
        let i = self.index(row, col, ch);
        &mut self.data[i]
    }

    /// Read the element at `(row, col, channel)`, returning `None` when out of bounds.
    #[inline]
    pub fn try_get(&self, row: usize, col: usize, ch: usize) -> Option<T> {
        if row >= self.rows || col >= self.cols || ch >= self.channels {
            return None;
        }
        Some(self.data[self.index(row, col, ch)])
    }

    /// Write the element at `(row, col, channel)`, returning `None` when out of bounds.
    #[inline]
    pub fn try_set(&mut self, row: usize, col: usize, ch: usize, value: T) -> Option<()> {
        if row >= self.rows || col >= self.cols || ch >= self.channels {
            return None;
        }
        let i = self.index(row, col, ch);
        self.data[i] = value;
        Some(())
    }

    /// Read the pixel value at `(row, col)` as a vector of channel components.
    pub fn pixel(&self, row: usize, col: usize) -> Vec<T> {
        (0..self.channels).map(|ch| self.at(row, col, ch)).collect()
    }

    /// Set every element to `value`.
    pub fn set_to(&mut self, value: T) {
        for v in self.data.iter_mut() {
            *v = value;
        }
    }

    /// Fill the matrix using a closure over the linear element index.
    pub fn set_from_fn<F>(&mut self, mut f: F)
    where
        F: FnMut(usize) -> T,
    {
        for (i, v) in self.data.iter_mut().enumerate() {
            *v = f(i);
        }
    }

    /// Immutable iterator over all elements in row-major, channel-interleaved order.
    pub fn iter(&self) -> MatIter<'_, T> {
        MatIter {
            inner: self.data.iter(),
        }
    }

    /// Mutable iterator over all elements.
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    /// Return a copy of a single row (shape `1 x cols`, same channels).
    pub fn row(&self, r: usize) -> CvResult<Mat<T>> {
        if r >= self.rows {
            return Err(CvError::with_code(
                ErrorCode::OutOfRange,
                "row index out of range",
            ));
        }
        let start = r * self.step;
        let end = start + self.step;
        Self::from_slice(
            1,
            self.cols,
            self.channels,
            self.data[start..end].to_vec(),
        )
    }

    /// Return a copy of a single column (shape `rows x 1`, same channels).
    pub fn col(&self, c: usize) -> CvResult<Mat<T>> {
        if c >= self.cols {
            return Err(CvError::with_code(
                ErrorCode::OutOfRange,
                "column index out of range",
            ));
        }
        let mut out = Vec::with_capacity(self.rows * self.channels);
        for r in 0..self.rows {
            for ch in 0..self.channels {
                out.push(self.at(r, c, ch));
            }
        }
        Self::from_slice(self.rows, 1, self.channels, out)
    }

    /// Extract a rectangular sub-matrix as an owned copy.
    ///
    /// Coordinates are clamped to the matrix bounds.
    pub fn roi(&self, rect: Rect<i32>) -> CvResult<Mat<T>> {
        let x0 = std::cmp::max(rect.x, 0) as usize;
        let y0 = std::cmp::max(rect.y, 0) as usize;
        let x1 = std::cmp::min(std::cmp::max(rect.right(), 0) as usize, self.cols);
        let y1 = std::cmp::min(std::cmp::max(rect.bottom(), 0) as usize, self.rows);
        if x1 <= x0 || y1 <= y0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "empty ROI"));
        }
        let w = x1 - x0;
        let h = y1 - y0;
        let mut out = Mat::zeros(h, w, self.channels);
        for r in 0..h {
            for c in 0..w {
                for ch in 0..self.channels {
                    *out.at_mut(r, c, ch) = self.at(y0 + r, x0 + c, ch);
                }
            }
        }
        Ok(out)
    }

    /// Convert the matrix to a different element type `U`.
    ///
    /// Applies `dst = saturate_cast<U>(alpha * src + beta)` per element.
    pub fn convert_to<U: Scalar>(&self, alpha: f64, beta: f64) -> Mat<U> {
        let mut out = Mat::<U>::zeros(self.rows, self.cols, self.channels);
        for i in 0..self.data.len() {
            out.data[i] = U::from_f64(alpha * self.data[i].to_f64() + beta);
        }
        out
    }

    /// Reinterpret the matrix with a different channel count.
    ///
    /// The total element count is preserved; the new channel count must divide
    /// `rows * cols * channels` for a non-empty matrix.
    pub fn reshape(&self, channels: usize, rows: usize) -> CvResult<Mat<T>> {
        let total = self.data.len();
        if channels == 0 {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "channels must be non-zero",
            ));
        }
        if !total.is_multiple_of(channels) {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "total elements not divisible by the new channel count",
            ));
        }
        let pixels = total / channels;
        let new_rows = if rows == 0 { pixels } else { rows };
        if !pixels.is_multiple_of(new_rows) {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "rows does not divide the matrix",
            ));
        }
        let new_cols = pixels / new_rows;
        Self::from_slice(new_rows, new_cols, channels, self.data.clone())
    }

    /// Split a multi-channel matrix into per-channel matrices.
    pub fn split(&self) -> Vec<Mat<T>> {
        let mut planes: Vec<Vec<T>> = (0..self.channels)
            .map(|_| Vec::with_capacity(self.rows * self.cols))
            .collect();
        for r in 0..self.rows {
            for c in 0..self.cols {
                for ch in 0..self.channels {
                    planes[ch].push(self.at(r, c, ch));
                }
            }
        }
        planes
            .into_iter()
            .map(|p| Self::from_slice(self.rows, self.cols, 1, p).expect("plane size invariant"))
            .collect()
    }

    /// Merge a slice of single-channel matrices into one multi-channel matrix.
    pub fn merge(planes: &[Mat<T>]) -> CvResult<Mat<T>> {
        if planes.is_empty() {
            return Err(CvError::with_code(ErrorCode::BadSize, "no planes to merge"));
        }
        let rows = planes[0].rows;
        let cols = planes[0].cols;
        for p in planes {
            if p.rows != rows || p.cols != cols || p.channels != 1 {
                return Err(CvError::with_code(
                    ErrorCode::BadSize,
                    "all planes must be single-channel and equally sized",
                ));
            }
        }
        let n = planes.len();
        let mut out = Mat::zeros(rows, cols, n);
        for r in 0..rows {
            for c in 0..cols {
                for (ch, p) in planes.iter().enumerate() {
                    *out.at_mut(r, c, ch) = p.at(r, c, 0);
                }
            }
        }
        Ok(out)
    }

    /// Create a new matrix sharing a copy of the data (deep copy).
    pub fn copy_to(&self) -> Mat<T> {
        self.clone()
    }

    /// Crop to the center of the given size (clamped).
    pub fn center_crop(&self, rows: usize, cols: usize) -> Mat<T> {
        let r0 = self.rows.saturating_sub(rows) / 2;
        let c0 = self.cols.saturating_sub(cols) / 2;
        let h = rows.min(self.rows);
        let w = cols.min(self.cols);
        let rect = Rect::new(c0 as i32, r0 as i32, w as i32, h as i32);
        self.roi(rect)
            .unwrap_or_else(|_| Mat::zeros(0, 0, self.channels))
    }

    /// The matrix as a (cols, rows) coordinate pair, matching `Mat::size()`.
    pub fn size_point(&self) -> Point<i32> {
        Point::new(self.cols as i32, self.rows as i32)
    }
}

/// Immutable iterator over a [`Mat`]'s raw element buffer.
pub struct MatIter<'a, T: Scalar> {
    inner: std::slice::Iter<'a, T>,
}

impl<'a, T: Scalar> Iterator for MatIter<'a, T> {
    type Item = &'a T;
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<'a, T: Scalar> ExactSizeIterator for MatIter<'a, T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_layout_is_interleaved() {
        let mut m = Mat::<u8>::zeros(2, 3, 3);
        *m.at_mut(1, 2, 0) = 7;
        assert_eq!(m.at(1, 2, 0), 7);
        assert_eq!(m.total(), 18);
        assert_eq!(m.step(), 9);
    }

    #[test]
    fn from_slice_validates_length() {
        assert!(Mat::<f32>::from_slice(2, 2, 1, vec![0.0; 3]).is_err());
        assert!(Mat::<f32>::from_slice(2, 2, 1, vec![0.0; 4]).is_ok());
    }

    #[test]
    fn split_merge_roundtrip() {
        let m = Mat::<u8>::from_fn(2, 2, 3, |r, c, ch| (r * 12 + c * 3 + ch) as u8);
        let planes = m.split();
        assert_eq!(planes.len(), 3);
        let merged = Mat::merge(&planes).unwrap();
        assert_eq!(merged, m);
    }

    #[test]
    fn convert_saturates() {
        let m = Mat::<f64>::from_value(1, 1, 1, 300.0);
        let c: Mat<u8> = m.convert_to(1.0, 0.0);
        assert_eq!(c.at(0, 0, 0), 255);
    }

    #[test]
    fn reshape_changes_shape() {
        let m = Mat::<u8>::from_fn(2, 3, 1, |r, c, _| (r * 3 + c) as u8);
        let r = m.reshape(1, 3).unwrap();
        assert_eq!(r.rows(), 3);
        assert_eq!(r.cols(), 2);
    }

    #[test]
    fn eye_is_identity() {
        let e = Mat::<f64>::eye(3);
        assert_eq!(e.at(0, 0, 0), 1.0);
        assert_eq!(e.at(0, 1, 0), 0.0);
        assert_eq!(e.at(2, 2, 0), 1.0);
    }
}
