//! Structural matrix operations on `Mat`, corresponding to OpenCV
//! `core/matrix_operations.cpp` (`cv::transpose`, `cv::setIdentity`, `cv::trace`,
//! `cv::completeSymm`).
//!
//! These operations move or summarize existing data without introducing arithmetic, so they
//! are bit-exact for every supported depth. `CV_16F` is not implemented yet (matching the
//! rest of the crate).

use crate::cv_assert;
use crate::error::{CvError, CvResult};
use crate::mat::{Depth, Mat, MatType};
use crate::types::Scalar;

/// Reduction operation codes, corresponding to OpenCV `ReduceTypes`.
pub const REDUCE_SUM: i32 = 0;
pub const REDUCE_AVG: i32 = 1;
pub const REDUCE_MAX: i32 = 2;
pub const REDUCE_MIN: i32 = 3;
pub const REDUCE_SUM2: i32 = 4;

/// Sort-axis codes, corresponding to OpenCV `SortFlags` (bit 0 selects rows vs. columns).
pub const SORT_EVERY_ROW: i32 = 0;
pub const SORT_EVERY_COLUMN: i32 = 1;
/// Sort-order codes, corresponding to OpenCV `SortFlags` (bit 4 selects descending).
pub const SORT_ASCENDING: i32 = 0;
pub const SORT_DESCENDING: i32 = 16;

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

/// Reduce a matrix to a single row or column, corresponding to `cv::reduce`.
///
/// * `dim == 0`: reduce each column to a single value → `1 × cols` output.
/// * `dim == 1`: reduce each row to a single value → `rows × 1` output.
///
/// `dtype < 0` keeps the source depth; otherwise `dtype & 7` selects the destination depth
/// (channels are always preserved from `src`). The accumulator work type matches OpenCV's
/// reduce kernels: `REDUCE_SUM`/`REDUCE_SUM2` accumulate 8U sources in `i32`, 16U/16S/32F in
/// `f32` or `f64` per the destination depth; `REDUCE_AVG` sums (in `CV_32S` when both depths
/// are below `CV_32S`) and then divides by the reduction length via `convertTo`.
pub fn reduce(src: &Mat, dim: i32, op: i32, dtype: i32) -> CvResult<Mat> {
    cv_assert!(src.depth() != Depth::CV_16F);
    cv_assert!(dim == 0 || dim == 1);
    cv_assert!(matches!(
        op,
        REDUCE_SUM | REDUCE_AVG | REDUCE_MAX | REDUCE_MIN | REDUCE_SUM2
    ));

    let op0 = op;
    let sdepth = src.depth();
    let final_depth = if dtype < 0 {
        sdepth
    } else {
        Depth::from_i32(dtype & 7)
            .ok_or_else(|| CvError::bad_arg(format!("invalid reduce dtype {dtype}")))?
    };

    // `REDUCE_AVG` accumulates the sum in CV_32S when both depths are integer below CV_32S.
    let mut op = op0;
    let mut acc_depth = final_depth;
    if op0 == REDUCE_AVG
        && (sdepth as i32) < Depth::CV_32S as i32
        && (final_depth as i32) < Depth::CV_32S as i32
    {
        op = REDUCE_SUM;
        acc_depth = Depth::CV_32S;
    }

    let temp = reduce_impl(src, dim, op, acc_depth)?;

    if op0 == REDUCE_AVG {
        let n = if dim == 0 {
            src.rows() as f64
        } else {
            src.cols() as f64
        };
        temp.convert_to(final_depth, 1.0 / n, 0.0)
    } else {
        Ok(temp)
    }
}

/// Accumulator work type, mirroring the `Op::rtype` of OpenCV's reduce kernels.
#[derive(Clone, Copy)]
enum Acc {
    I32(i32),
    F32(f32),
    F64(f64),
}

/// Select the accumulator type for `REDUCE_SUM` / `REDUCE_SUM2` given the source and
/// destination depths, and reject unsupported combinations.
fn sum_acc(sdepth: Depth, ddepth: Depth) -> CvResult<Acc> {
    use Depth::*;
    let acc = match (sdepth, ddepth) {
        (CV_8U, CV_32S) | (CV_8U, CV_32F) | (CV_8U, CV_64F) => Acc::I32(0),
        (CV_16U, CV_32F) | (CV_16S, CV_32F) | (CV_32F, CV_32F) => Acc::F32(0.0),
        (CV_16U, CV_64F) | (CV_16S, CV_64F) | (CV_32F, CV_64F) | (CV_64F, CV_64F) => {
            Acc::F64(0.0)
        }
        _ => {
            return Err(CvError::unsupported_format(format!(
                "Unsupported combination of input and output array formats (sdepth {sdepth:?}, ddepth {ddepth:?})"
            )))
        }
    };
    Ok(acc)
}

/// One accumulation step for `REDUCE_SUM` (add) or `REDUCE_SUM2` (add of squares).
fn acc_add(acc: Acc, v: f64, sum_squares: bool) -> Acc {
    match acc {
        Acc::I32(a) => {
            let x = v as i32;
            if sum_squares {
                Acc::I32(a.wrapping_add(x.wrapping_mul(x)))
            } else {
                Acc::I32(a.wrapping_add(x))
            }
        }
        Acc::F32(a) => {
            let x = v as f32;
            if sum_squares {
                Acc::F32(a + x * x)
            } else {
                Acc::F32(a + x)
            }
        }
        Acc::F64(a) => {
            if sum_squares {
                Acc::F64(a + v * v)
            } else {
                Acc::F64(a + v)
            }
        }
    }
}

fn reduce_impl(src: &Mat, dim: i32, op: i32, ddepth: Depth) -> CvResult<Mat> {
    let sdepth = src.depth();
    let cn = src.channels();
    let (out_rows, out_cols) = if dim == 0 {
        (1, src.cols())
    } else {
        (src.rows(), 1)
    };

    // Validate the (sdepth, ddepth) combination up front, mirroring OpenCV's dispatch table.
    let sum_init = match op {
        REDUCE_SUM | REDUCE_SUM2 => Some(sum_acc(sdepth, ddepth)?),
        REDUCE_MAX | REDUCE_MIN => {
            let ok = sdepth == ddepth
                && matches!(
                    sdepth,
                    Depth::CV_8U | Depth::CV_16U | Depth::CV_16S | Depth::CV_32F | Depth::CV_64F
                );
            if !ok {
                return Err(CvError::unsupported_format(format!(
                    "Unsupported combination of input and output array formats (sdepth {sdepth:?}, ddepth {ddepth:?})"
                )));
            }
            None
        }
        _ => return Err(CvError::bad_arg("unsupported reduce operation")),
    };

    let mut dst = Mat::zeros(out_rows, out_cols, MatType::new(ddepth, cn));
    // Reduction length: rows when collapsing rows (dim == 0), cols otherwise.
    let len = if dim == 0 { src.rows() } else { src.cols() };

    for or in 0..out_rows {
        for oc in 0..out_cols {
            for ch in 0..cn {
                let at = |k: i32| {
                    if dim == 0 {
                        src.read_f64(k, oc, ch)
                    } else {
                        src.read_f64(or, k, ch)
                    }
                };
                match op {
                    REDUCE_SUM | REDUCE_SUM2 => {
                        let mut acc = sum_init.expect("sum accumulator present");
                        for k in 0..len {
                            acc = acc_add(acc, at(k), op == REDUCE_SUM2);
                        }
                        match acc {
                            Acc::I32(x) => dst.write_from_f64(or, oc, ch, x as f64),
                            Acc::F32(x) => dst.write_from_f32(or, oc, ch, x),
                            Acc::F64(x) => dst.write_from_f64(or, oc, ch, x),
                        }
                    }
                    REDUCE_MAX | REDUCE_MIN => {
                        let take_max = op == REDUCE_MAX;
                        let mut acc = at(0);
                        for k in 1..len {
                            let v = at(k);
                            acc = if take_max {
                                // `std::max(a, b)` == `(a < b) ? b : a`.
                                if acc < v {
                                    v
                                } else {
                                    acc
                                }
                            } else {
                                // `std::min(a, b)` == `(b < a) ? b : a`.
                                if v < acc {
                                    v
                                } else {
                                    acc
                                }
                            };
                        }
                        dst.write_from_f64(or, oc, ch, acc);
                    }
                    _ => unreachable!("guarded above"),
                }
            }
        }
    }
    Ok(dst)
}

/// Sort each row or column of a single-channel matrix, corresponding to `cv::sort`.
///
/// `flags` combines the axis (`SORT_EVERY_ROW = 0` sorts each row; `SORT_EVERY_COLUMN = 1`
/// sorts each column) with the order (`SORT_ASCENDING = 0`; `SORT_DESCENDING = 16`). The
/// result is `std::sort`-equivalent (ascending) followed by a reversal for descending. Ties
/// are broken arbitrarily for equal values, but the resulting value sequence is identical to
/// OpenCV's.
pub fn sort(src: &Mat, flags: i32) -> CvResult<Mat> {
    cv_assert!(src.depth() != Depth::CV_16F);
    cv_assert!(src.channels() == 1);
    let sort_rows = (flags & 1) == SORT_EVERY_ROW;
    let descending = (flags & SORT_DESCENDING) != 0;

    let mut dst = src.clone();
    let (n, len) = if sort_rows {
        (src.rows(), src.cols())
    } else {
        (src.cols(), src.rows())
    };

    for i in 0..n {
        let mut vals: Vec<f64> = (0..len)
            .map(|j| {
                let (r, c) = if sort_rows { (i, j) } else { (j, i) };
                src.read_f64(r, c, 0)
            })
            .collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if descending {
            vals.reverse();
        }
        for (j, &v) in vals.iter().enumerate() {
            let (r, c) = if sort_rows {
                (i, j as i32)
            } else {
                (j as i32, i)
            };
            dst.write_from_f64(r, c, 0, v);
        }
    }
    Ok(dst)
}

/// Sort each row or column of a single-channel matrix and return the index permutation,
/// corresponding to `cv::sortIdx`. The output is `CV_32S` of the same size as `src`.
///
/// `flags` semantics are the same as [`sort`]. The index permutation is well-defined only when
/// the sorted values are distinct (OpenCV's `std::sort` leaves the order of equal-valued
/// indices unspecified).
pub fn sort_idx(src: &Mat, flags: i32) -> CvResult<Mat> {
    cv_assert!(src.depth() != Depth::CV_16F);
    cv_assert!(src.channels() == 1);
    let sort_rows = (flags & 1) == SORT_EVERY_ROW;
    let descending = (flags & SORT_DESCENDING) != 0;

    let mut dst = Mat::zeros(src.rows(), src.cols(), MatType::CV_32SC1);
    let (n, len) = if sort_rows {
        (src.rows(), src.cols())
    } else {
        (src.cols(), src.rows())
    };

    for i in 0..n {
        let vals: Vec<f64> = (0..len)
            .map(|j| {
                let (r, c) = if sort_rows { (i, j) } else { (j, i) };
                src.read_f64(r, c, 0)
            })
            .collect();
        let mut idx: Vec<i32> = (0..len).collect();
        idx.sort_by(|&a, &b| {
            vals[a as usize]
                .partial_cmp(&vals[b as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if descending {
            idx.reverse();
        }
        for (j, &v) in idx.iter().enumerate() {
            let (r, c) = if sort_rows {
                (i, j as i32)
            } else {
                (j as i32, i)
            };
            *dst.at_mut::<i32>(r, c) = v;
        }
    }
    Ok(dst)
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

    // —— reduce ——

    fn mat8u(rows: i32, cols: i32, vals: &[u8]) -> Mat {
        let mut m = Mat::zeros(rows, cols, MatType::CV_8UC1);
        for (i, &v) in vals.iter().enumerate() {
            *m.at_mut::<u8>((i as i32) / cols, (i as i32) % cols) = v;
        }
        m
    }

    #[test]
    fn reduce_sum_rows_8u_to_32s() {
        let m = mat8u(2, 3, &[1, 2, 3, 4, 5, 6]);
        let r = reduce(&m, 0, REDUCE_SUM, Depth::CV_32S as i32).unwrap();
        assert_eq!((r.rows(), r.cols()), (1, 3));
        assert_eq!(r.at::<i32>(0, 0), 5);
        assert_eq!(r.at::<i32>(0, 1), 7);
        assert_eq!(r.at::<i32>(0, 2), 9);
    }

    #[test]
    fn reduce_sum_cols_8u_to_32s() {
        let m = mat8u(2, 3, &[1, 2, 3, 4, 5, 6]);
        let r = reduce(&m, 1, REDUCE_SUM, Depth::CV_32S as i32).unwrap();
        assert_eq!((r.rows(), r.cols()), (2, 1));
        assert_eq!(r.at::<i32>(0, 0), 6);
        assert_eq!(r.at::<i32>(1, 0), 15);
    }

    #[test]
    fn reduce_sum_rows_8u_to_64f() {
        let m = mat8u(2, 3, &[1, 2, 3, 4, 5, 6]);
        let r = reduce(&m, 0, REDUCE_SUM, Depth::CV_64F as i32).unwrap();
        assert_eq!(r.depth(), Depth::CV_64F);
        assert_eq!(r.at::<f64>(0, 0), 5.0);
        assert_eq!(r.at::<f64>(0, 2), 9.0);
    }

    #[test]
    fn reduce_sum_rows_32f() {
        let m = mat32f(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let r = reduce(&m, 0, REDUCE_SUM, -1).unwrap();
        assert_eq!(r.depth(), Depth::CV_32F);
        assert_eq!(r.at::<f32>(0, 0), 5.0);
        assert_eq!(r.at::<f32>(0, 1), 7.0);
        assert_eq!(r.at::<f32>(0, 2), 9.0);
    }

    #[test]
    fn reduce_sum2_rows_8u_to_32s() {
        // [[1,2],[3,4]] -> column sums of squares: col0 = 1+9 = 10, col1 = 4+16 = 20.
        let m = mat8u(2, 2, &[1, 2, 3, 4]);
        let r = reduce(&m, 0, REDUCE_SUM2, Depth::CV_32S as i32).unwrap();
        assert_eq!(r.at::<i32>(0, 0), 10);
        assert_eq!(r.at::<i32>(0, 1), 20);
    }

    #[test]
    fn reduce_max_min_rows_8u() {
        let m = mat8u(2, 2, &[1, 4, 3, 2]);
        let mx = reduce(&m, 0, REDUCE_MAX, -1).unwrap();
        assert_eq!(mx.at::<u8>(0, 0), 3);
        assert_eq!(mx.at::<u8>(0, 1), 4);
        let mn = reduce(&m, 0, REDUCE_MIN, -1).unwrap();
        assert_eq!(mn.at::<u8>(0, 0), 1);
        assert_eq!(mn.at::<u8>(0, 1), 2);
    }

    #[test]
    fn reduce_avg_rows_8u() {
        // [[1,2],[3,4]] -> column averages [2, 3] (sums [4,6] / 2).
        let m = mat8u(2, 2, &[1, 2, 3, 4]);
        let r = reduce(&m, 0, REDUCE_AVG, -1).unwrap();
        assert_eq!(r.depth(), Depth::CV_8U);
        assert_eq!(r.at::<u8>(0, 0), 2);
        assert_eq!(r.at::<u8>(0, 1), 3);
    }

    #[test]
    fn reduce_avg_cols_8u() {
        // [[1,2,3],[4,5,6]] -> row averages [2, 5] (sums [6,15] / 3).
        let m = mat8u(2, 3, &[1, 2, 3, 4, 5, 6]);
        let r = reduce(&m, 1, REDUCE_AVG, -1).unwrap();
        assert_eq!(r.at::<u8>(0, 0), 2);
        assert_eq!(r.at::<u8>(1, 0), 5);
    }

    #[test]
    fn reduce_sum_multi_channel() {
        let mut m = Mat::zeros(2, 2, MatType::CV_8UC3);
        for r in 0..2 {
            for c in 0..2 {
                let b = (r * 2 + c) as u8;
                *m.at2_mut::<u8>(r, c, 0) = b + 1;
                *m.at2_mut::<u8>(r, c, 1) = b + 10;
                *m.at2_mut::<u8>(r, c, 2) = b + 100;
            }
        }
        let r = reduce(&m, 0, REDUCE_SUM, Depth::CV_32S as i32).unwrap();
        assert_eq!((r.rows(), r.cols(), r.channels()), (1, 2, 3));
        assert_eq!(r.at2::<i32>(0, 0, 0), 4);
        assert_eq!(r.at2::<i32>(0, 0, 1), 22);
        assert_eq!(r.at2::<i32>(0, 0, 2), 202);
        assert_eq!(r.at2::<i32>(0, 1, 0), 6);
        assert_eq!(r.at2::<i32>(0, 1, 1), 24);
        assert_eq!(r.at2::<i32>(0, 1, 2), 204);
    }

    #[test]
    fn reduce_sum_8u_default_dtype_is_unsupported() {
        // SUM of 8U with dtype < 0 resolves to 8U output, which OpenCV rejects.
        let m = mat8u(2, 2, &[1, 2, 3, 4]);
        assert!(reduce(&m, 0, REDUCE_SUM, -1).is_err());
    }

    #[test]
    fn sort_rows_ascending() {
        // [[4,1],[3,2]] → each row sorted → [[1,4],[2,3]].
        let m = mat8u(2, 2, &[4, 1, 3, 2]);
        let out = sort(&m, SORT_EVERY_ROW | SORT_ASCENDING).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 1);
        assert_eq!(out.at::<u8>(0, 1), 4);
        assert_eq!(out.at::<u8>(1, 0), 2);
        assert_eq!(out.at::<u8>(1, 1), 3);
    }

    #[test]
    fn sort_rows_descending() {
        let m = mat8u(2, 2, &[4, 1, 3, 2]);
        let out = sort(&m, SORT_EVERY_ROW | SORT_DESCENDING).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 4);
        assert_eq!(out.at::<u8>(0, 1), 1);
        assert_eq!(out.at::<u8>(1, 0), 3);
        assert_eq!(out.at::<u8>(1, 1), 2);
    }

    #[test]
    fn sort_columns_ascending() {
        // [[4,1],[3,2]] → each column sorted → [[3,1],[4,2]].
        let m = mat8u(2, 2, &[4, 1, 3, 2]);
        let out = sort(&m, SORT_EVERY_COLUMN | SORT_ASCENDING).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 3);
        assert_eq!(out.at::<u8>(0, 1), 1);
        assert_eq!(out.at::<u8>(1, 0), 4);
        assert_eq!(out.at::<u8>(1, 1), 2);
    }

    #[test]
    fn sort_idx_rows_distinct() {
        // [30, 10, 20] → sorted ascending indices [1, 2, 0].
        let m = mat8u(1, 3, &[30, 10, 20]);
        let out = sort_idx(&m, SORT_EVERY_ROW | SORT_ASCENDING).unwrap();
        assert_eq!(out.depth(), Depth::CV_32S);
        assert_eq!(out.at::<i32>(0, 0), 1);
        assert_eq!(out.at::<i32>(0, 1), 2);
        assert_eq!(out.at::<i32>(0, 2), 0);
    }

    #[test]
    fn sort_idx_descending() {
        // [30, 10, 20] → descending indices [0, 2, 1].
        let m = mat8u(1, 3, &[30, 10, 20]);
        let out = sort_idx(&m, SORT_EVERY_ROW | SORT_DESCENDING).unwrap();
        assert_eq!(out.at::<i32>(0, 0), 0);
        assert_eq!(out.at::<i32>(0, 1), 2);
        assert_eq!(out.at::<i32>(0, 2), 1);
    }
}
