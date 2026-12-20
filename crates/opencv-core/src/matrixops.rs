//! Structural matrix operations on `Mat`, corresponding to OpenCV
//! `core/matrix_operations.cpp` (`cv::transpose`, `cv::setIdentity`, `cv::trace`,
//! `cv::completeSymm`).
//!
//! These operations move or summarize existing data without introducing arithmetic, so they
//! are bit-exact for every supported depth. `CV_16F` is not implemented yet (matching the
//! rest of the crate).

use crate::cv_assert;
use crate::error::CvResult;
use crate::mat::{Depth, Mat};
use crate::types::Scalar;

/// Transpose, corresponding to `cv::transpose(src, dst)`. Swaps the pixel grid `(r, c)` →
/// `(c, r)` while keeping each pixel's channels together.
pub fn transpose(src: &Mat) -> CvResult<Mat> {
    cv_assert!(src.depth() != Depth::CV_16F);
    let (rows, cols, cn) = (src.rows(), src.cols(), src.channels());
    let mut out = Mat::zeros(cols, rows, src.mat_type());
    for r in 0..rows {
        for c in 0..cols {
            for ch in 0..cn {
                let v = src.read_f64(r, c, ch);
                out.write_from_f64(c, r, ch, v);
            }
        }
    }
    Ok(out)
}

/// Set the matrix to the identity multiplied by `s`, corresponding to `cv::setIdentity`
/// (`s` defaults to 1 in OpenCV). The diagonal has length `min(rows, cols)`; every channel
/// `c` of a diagonal pixel receives `saturate_cast<depth>(s[c])`.
pub fn set_identity(m: &mut Mat, s: Scalar) -> CvResult<()> {
    cv_assert!(m.depth() != Depth::CV_16F);
    let (rows, cols, cn) = (m.rows(), m.cols(), m.channels());
    m.set_to(Scalar::all(0.0))?;
    let n = rows.min(cols);
    for i in 0..n {
        for ch in 0..cn {
            m.write_from_f64(i, i, ch, s[ch as usize]);
        }
    }
    Ok(())
}

/// Sum of the main-diagonal elements, per channel, corresponding to `cv::trace`. Returns a
/// `Scalar` (one component per channel), accumulated in `f64` exactly like OpenCV.
pub fn trace(src: &Mat) -> CvResult<Scalar> {
    cv_assert!(src.depth() != Depth::CV_16F);
    cv_assert!(src.channels() <= 4);
    let cn = src.channels();
    let nm = src.rows().min(src.cols());
    let mut acc = [0.0f64; 4];
    for i in 0..nm {
        for ch in 0..cn {
            acc[ch as usize] += src.read_f64(i, i, ch);
        }
    }
    Ok(Scalar::new(acc[0], acc[1], acc[2], acc[3]))
}

/// Make the matrix symmetric by copying one triangle over the other, corresponding to
/// `cv::completeSymm(m, lowerToUpper)`. When `lower_to_upper` is false (OpenCV default) the
/// upper triangle is copied to the lower; when true the lower is copied to the upper.
pub fn complete_symm(m: &mut Mat, lower_to_upper: bool) -> CvResult<()> {
    cv_assert!(m.depth() != Depth::CV_16F);
    cv_assert!(m.rows() == m.cols());
    let rows = m.rows();
    let cn = m.channels();
    for i in 0..rows {
        let (j0, j1) = if lower_to_upper {
            (i + 1, rows)
        } else {
            (0, i)
        };
        for j in j0..j1 {
            for ch in 0..cn {
                let v = m.read_f64(j, i, ch);
                m.write_from_f64(i, j, ch, v);
            }
        }
    }
    Ok(())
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

    fn mat32f(rows: i32, cols: i32, vals: &[f32]) -> Mat {
        let mut m = Mat::zeros(rows, cols, MatType::CV_32FC1);
        for (i, &v) in vals.iter().enumerate() {
            *m.at_mut::<f32>((i as i32) / cols, (i as i32) % cols) = v;
        }
        m
    }

    #[test]
    fn transpose_int_bit_exact() {
        // 2x3 -> 3x2
        let m = mat32s(2, 3, &[1, 2, 3, 4, 5, 6]);
        let t = transpose(&m).unwrap();
        assert_eq!(t.rows(), 3);
        assert_eq!(t.cols(), 2);
        assert_eq!(t.at::<i32>(0, 0), 1);
        assert_eq!(t.at::<i32>(0, 1), 4);
        assert_eq!(t.at::<i32>(1, 0), 2);
        assert_eq!(t.at::<i32>(1, 1), 5);
        assert_eq!(t.at::<i32>(2, 0), 3);
        assert_eq!(t.at::<i32>(2, 1), 6);
    }

    #[test]
    fn transpose_multi_channel() {
        // 2x1 CV_32FC2: pixels (a,b) and (c,d) -> 1x2
        let mut m = Mat::zeros(2, 1, MatType::new(Depth::CV_32F, 2));
        *m.at2_mut::<f32>(0, 0, 0) = 1.0;
        *m.at2_mut::<f32>(0, 0, 1) = 2.0;
        *m.at2_mut::<f32>(1, 0, 0) = 3.0;
        *m.at2_mut::<f32>(1, 0, 1) = 4.0;
        let t = transpose(&m).unwrap();
        assert_eq!(t.rows(), 1);
        assert_eq!(t.cols(), 2);
        assert_eq!(t.at2::<f32>(0, 0, 0), 1.0);
        assert_eq!(t.at2::<f32>(0, 0, 1), 2.0);
        assert_eq!(t.at2::<f32>(0, 1, 0), 3.0);
        assert_eq!(t.at2::<f32>(0, 1, 1), 4.0);
    }

    #[test]
    fn set_identity_square_and_rect() {
        let mut m = Mat::zeros(3, 3, MatType::CV_32FC1);
        set_identity(&mut m, Scalar::all(1.0)).unwrap();
        for r in 0..3 {
            for c in 0..3 {
                assert_eq!(m.at::<f32>(r, c), if r == c { 1.0 } else { 0.0 });
            }
        }
        // rectangular: diagonal of length min(rows, cols)
        let mut r = Mat::zeros(2, 3, MatType::CV_8UC1);
        set_identity(&mut r, Scalar::all(7.0)).unwrap();
        assert_eq!(r.at::<u8>(0, 0), 7);
        assert_eq!(r.at::<u8>(1, 1), 7);
        assert_eq!(r.at::<u8>(0, 1), 0);
        assert_eq!(r.at::<u8>(0, 2), 0);
    }

    #[test]
    fn trace_per_channel() {
        let mut m = Mat::zeros(2, 2, MatType::new(Depth::CV_32F, 2));
        for r in 0..2 {
            for c in 0..2 {
                *m.at2_mut::<f32>(r, c, 0) = (r * 2 + c) as f32;
                *m.at2_mut::<f32>(r, c, 1) = (10 + r * 2 + c) as f32;
            }
        }
        // diag: (0,0)=(0,10), (1,1)=(3,13) -> (3, 23)
        let s = trace(&m).unwrap();
        assert_eq!(s[0], 3.0);
        assert_eq!(s[1], 23.0);
    }

    #[test]
    fn complete_symm_both_directions() {
        // upper -> lower (default, lower_to_upper = false)
        let mut m = mat32f(3, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        complete_symm(&mut m, false).unwrap();
        // lower triangle (row>col) now mirrors upper
        assert_eq!(m.at::<f32>(1, 0), 2.0);
        assert_eq!(m.at::<f32>(2, 0), 3.0);
        assert_eq!(m.at::<f32>(2, 1), 6.0);
        // upper unchanged
        assert_eq!(m.at::<f32>(0, 1), 2.0);
        assert_eq!(m.at::<f32>(0, 2), 3.0);

        // lower -> upper
        let mut n = mat32f(3, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        complete_symm(&mut n, true).unwrap();
        assert_eq!(n.at::<f32>(0, 1), 4.0);
        assert_eq!(n.at::<f32>(0, 2), 7.0);
        assert_eq!(n.at::<f32>(1, 2), 8.0);
        assert_eq!(n.at::<f32>(1, 0), 4.0);
    }
}
