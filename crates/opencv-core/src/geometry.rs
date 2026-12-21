//! Geometric transforms that operate on the matrix layout: transpose, flip,
//! rotate and repeat.

use crate::mat::Mat;
use crate::scalar::Scalar;

/// Rotation code for [`rotate`], matching `cv::RotateFlags`.
///
/// The discriminants are bit-for-bit identical to OpenCV:
/// `ROTATE_90_CLOCKWISE = 0`, `ROTATE_180 = 1`, `ROTATE_90_COUNTERCLOCKWISE = 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum RotateCode {
    /// Rotate 90 degrees clockwise (`ROTATE_90_CLOCKWISE`).
    Rotate90Clockwise = 0,
    /// Rotate 180 degrees (`ROTATE_180`).
    Rotate180 = 1,
    /// Rotate 90 degrees counter-clockwise (`ROTATE_90_COUNTERCLOCKWISE`).
    Rotate90CounterClockwise = 2,
}

impl RotateCode {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<RotateCode> for i32 {
    #[inline]
    fn from(v: RotateCode) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for RotateCode {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(RotateCode::Rotate90Clockwise),
            1 => Ok(RotateCode::Rotate180),
            2 => Ok(RotateCode::Rotate90CounterClockwise),
            other => Err(other),
        }
    }
}

/// Transpose the matrix (swap rows and columns), preserving channels.
pub fn transpose<T: Scalar>(m: &Mat<T>) -> Mat<T> {
    let mut out = Mat::zeros(m.cols(), m.rows(), m.channels());
    for r in 0..m.rows() {
        for c in 0..m.cols() {
            for ch in 0..m.channels() {
                *out.at_mut(c, r, ch) = m.at(r, c, ch);
            }
        }
    }
    out
}

/// Flip the matrix around one or both axes.
///
/// * `flip_code = 0` flips vertically (around the x-axis)
/// * `flip_code > 0` flips horizontally (around the y-axis)
/// * `flip_code < 0` flips both
pub fn flip<T: Scalar>(m: &Mat<T>, flip_code: i32) -> Mat<T> {
    let vertical = flip_code == 0;
    let horizontal = flip_code > 0;
    let both = flip_code < 0;
    let mut out = Mat::zeros(m.rows(), m.cols(), m.channels());
    for r in 0..m.rows() {
        for c in 0..m.cols() {
            let sr = if vertical || both {
                m.rows() - 1 - r
            } else {
                r
            };
            let sc = if horizontal || both {
                m.cols() - 1 - c
            } else {
                c
            };
            for ch in 0..m.channels() {
                *out.at_mut(r, c, ch) = m.at(sr, sc, ch);
            }
        }
    }
    out
}

/// Rotate the matrix by a multiple of 90 degrees.
pub fn rotate<T: Scalar>(m: &Mat<T>, code: RotateCode) -> Mat<T> {
    match code {
        RotateCode::Rotate180 => flip(m, -1),
        RotateCode::Rotate90Clockwise => {
            let t = transpose(m);
            flip(&t, 1)
        }
        RotateCode::Rotate90CounterClockwise => {
            let t = transpose(m);
            flip(&t, 0)
        }
    }
}

/// Tile the matrix `ny` times vertically and `nx` times horizontally.
pub fn repeat<T: Scalar>(m: &Mat<T>, ny: usize, nx: usize) -> Mat<T> {
    let ny = ny.max(1);
    let nx = nx.max(1);
    let mut out = Mat::zeros(m.rows() * ny, m.cols() * nx, m.channels());
    for r in 0..out.rows() {
        for c in 0..out.cols() {
            for ch in 0..m.channels() {
                *out.at_mut(r, c, ch) = m.at(r % m.rows(), c % m.cols(), ch);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_swaps_shape() {
        let m = Mat::<u8>::from_slice(2, 3, 1, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let t = transpose(&m);
        assert_eq!((t.rows(), t.cols()), (3, 2));
        assert_eq!(t.as_slice(), &[1, 4, 2, 5, 3, 6]);
    }

    #[test]
    fn flip_horizontal() {
        let m = Mat::<u8>::from_slice(1, 3, 1, vec![1, 2, 3]).unwrap();
        assert_eq!(flip(&m, 1).as_slice(), &[3, 2, 1]);
        assert_eq!(flip(&m, 0).as_slice(), &[1, 2, 3]);
    }

    #[test]
    fn rotate_90_clockwise() {
        let m = Mat::<u8>::from_slice(2, 2, 1, vec![1, 2, 3, 4]).unwrap();
        let r = rotate(&m, RotateCode::Rotate90Clockwise);
        // [1 2; 3 4] -> [3 1; 4 2]
        assert_eq!(r.as_slice(), &[3, 1, 4, 2]);
    }

    #[test]
    fn repeat_tiles() {
        let m = Mat::<u8>::from_slice(1, 2, 1, vec![1, 2]).unwrap();
        let r = repeat(&m, 2, 2);
        assert_eq!(r.as_slice(), &[1, 2, 1, 2, 1, 2, 1, 2]);
    }
}
