//! Geometric data-movement operations on `Mat`, corresponding to OpenCV `core/copy.cpp`
//! (`cv::flip`, `cv::rotate`, `cv::repeat`).
//!
//! These move whole pixels without arithmetic, so they are bit-exact for every supported
//! depth. `CV_16F` is not implemented yet (matching the rest of the crate).

use crate::cv_assert;
use crate::error::{CvError, CvResult};
use crate::mat::{Depth, Mat};

/// Rotate flags, matching OpenCV `RotateFlags`.
pub const ROTATE_90_CLOCKWISE: i32 = 0;
pub const ROTATE_180: i32 = 1;
pub const ROTATE_90_COUNTERCLOCKWISE: i32 = 2;

/// Flip around the horizontal (0), vertical (>0) or both (<0) axes, corresponding to
/// `cv::flip(src, dst, flipCode)`.
pub fn flip(src: &Mat, flip_code: i32) -> CvResult<Mat> {
    cv_assert!(src.depth() != Depth::CV_16F);
    let (rows, cols, cn) = (src.rows(), src.cols(), src.channels());
    let mut out = Mat::zeros(rows, cols, src.mat_type());
    for r in 0..rows {
        for c in 0..cols {
            let (sr, sc) = if flip_code == 0 {
                (rows - 1 - r, c)
            } else if flip_code > 0 {
                (r, cols - 1 - c)
            } else {
                (rows - 1 - r, cols - 1 - c)
            };
            for ch in 0..cn {
                let v = src.read_f64(sr, sc, ch);
                out.write_from_f64(r, c, ch, v);
            }
        }
    }
    Ok(out)
}

/// Rotate 90/180/270 degrees, corresponding to `cv::rotate(src, dst, rotateCode)`.
pub fn rotate(src: &Mat, rotate_code: i32) -> CvResult<Mat> {
    cv_assert!(src.depth() != Depth::CV_16F);
    let (rows, cols, cn) = (src.rows(), src.cols(), src.channels());
    let (drows, dcols) = match rotate_code {
        ROTATE_90_CLOCKWISE | ROTATE_90_COUNTERCLOCKWISE => (cols, rows),
        ROTATE_180 => (rows, cols),
        other => {
            return Err(CvError::bad_arg(format!(
                "rotate: unsupported rotateCode {other}"
            )))
        }
    };
    let mut out = Mat::zeros(drows, dcols, src.mat_type());
    for r in 0..drows {
        for c in 0..dcols {
            let (sr, sc) = match rotate_code {
                ROTATE_90_CLOCKWISE => (rows - 1 - c, r),
                ROTATE_180 => (rows - 1 - r, cols - 1 - c),
                ROTATE_90_COUNTERCLOCKWISE => (c, cols - 1 - r),
                _ => unreachable!(),
            };
            for ch in 0..cn {
                let v = src.read_f64(sr, sc, ch);
                out.write_from_f64(r, c, ch, v);
            }
        }
    }
    Ok(out)
}

/// Tile `src` `ny` times vertically and `nx` times horizontally, corresponding to
/// `cv::repeat(src, ny, nx, dst)`.
pub fn repeat(src: &Mat, ny: i32, nx: i32) -> CvResult<Mat> {
    cv_assert!(src.depth() != Depth::CV_16F);
    cv_assert!(ny > 0 && nx > 0);
    let (rows, cols, cn) = (src.rows(), src.cols(), src.channels());
    let mut out = Mat::zeros(rows * ny, cols * nx, src.mat_type());
    for r in 0..rows * ny {
        for c in 0..cols * nx {
            for ch in 0..cn {
                let v = src.read_f64(r % rows, c % cols, ch);
                out.write_from_f64(r, c, ch, v);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mat::{Depth, MatType};

    fn mat32s(rows: i32, cols: i32, vals: &[i32]) -> Mat {
        let mut m = Mat::zeros(rows, cols, MatType::CV_32SC1);
        for (i, &v) in vals.iter().enumerate() {
            *m.at_mut::<i32>((i as i32) / cols, (i as i32) % cols) = v;
        }
        m
    }

    #[test]
    fn flip_horizontal() {
        let m = mat32s(2, 3, &[1, 2, 3, 4, 5, 6]);
        let f = flip(&m, 1).unwrap();
        assert_eq!(
            (0..6)
                .map(|i| f.at::<i32>(i / 3, i % 3))
                .collect::<Vec<_>>(),
            vec![3, 2, 1, 6, 5, 4]
        );
    }

    #[test]
    fn flip_vertical_and_both() {
        let m = mat32s(2, 2, &[1, 2, 3, 4]);
        let v = flip(&m, 0).unwrap();
        assert_eq!(
            (0..4)
                .map(|i| v.at::<i32>(i / 2, i % 2))
                .collect::<Vec<_>>(),
            vec![3, 4, 1, 2]
        );
        let b = flip(&m, -1).unwrap();
        assert_eq!(
            (0..4)
                .map(|i| b.at::<i32>(i / 2, i % 2))
                .collect::<Vec<_>>(),
            vec![4, 3, 2, 1]
        );
    }

    #[test]
    fn rotate_clockwise_2x3() {
        let m = mat32s(2, 3, &[1, 2, 3, 4, 5, 6]);
        let r = rotate(&m, ROTATE_90_CLOCKWISE).unwrap();
        assert_eq!(r.rows(), 3);
        assert_eq!(r.cols(), 2);
        assert_eq!(
            (0..6)
                .map(|i| r.at::<i32>(i / 2, i % 2))
                .collect::<Vec<_>>(),
            vec![4, 1, 5, 2, 6, 3]
        );
    }

    #[test]
    fn rotate_180_and_ccw() {
        let m = mat32s(2, 3, &[1, 2, 3, 4, 5, 6]);
        let r180 = rotate(&m, ROTATE_180).unwrap();
        assert_eq!(r180.rows(), 2);
        assert_eq!(r180.cols(), 3);
        assert_eq!(
            (0..6)
                .map(|i| r180.at::<i32>(i / 3, i % 3))
                .collect::<Vec<_>>(),
            vec![6, 5, 4, 3, 2, 1]
        );
        let ccw = rotate(&m, ROTATE_90_COUNTERCLOCKWISE).unwrap();
        assert_eq!(ccw.rows(), 3);
        assert_eq!(ccw.cols(), 2);
        assert_eq!(
            (0..6)
                .map(|i| ccw.at::<i32>(i / 2, i % 2))
                .collect::<Vec<_>>(),
            vec![3, 6, 2, 5, 1, 4]
        );
    }

    #[test]
    fn repeat_tiles() {
        let m = mat32s(2, 2, &[1, 2, 3, 4]);
        let r = repeat(&m, 2, 3).unwrap();
        assert_eq!(r.rows(), 4);
        assert_eq!(r.cols(), 6);
        assert_eq!(r.at::<i32>(0, 0), 1);
        assert_eq!(r.at::<i32>(0, 3), 2);
        assert_eq!(r.at::<i32>(1, 0), 3);
        assert_eq!(r.at::<i32>(2, 0), 1); // second vertical tile
        assert_eq!(r.at::<i32>(3, 5), 4);
    }

    #[test]
    fn flip_multi_channel() {
        let mut m = Mat::zeros(1, 2, MatType::new(Depth::CV_32F, 2));
        *m.at2_mut::<f32>(0, 0, 0) = 1.0;
        *m.at2_mut::<f32>(0, 0, 1) = 2.0;
        *m.at2_mut::<f32>(0, 1, 0) = 3.0;
        *m.at2_mut::<f32>(0, 1, 1) = 4.0;
        let f = flip(&m, 1).unwrap();
        assert_eq!(f.at2::<f32>(0, 0, 0), 3.0);
        assert_eq!(f.at2::<f32>(0, 0, 1), 4.0);
        assert_eq!(f.at2::<f32>(0, 1, 0), 1.0);
        assert_eq!(f.at2::<f32>(0, 1, 1), 2.0);
    }
}
