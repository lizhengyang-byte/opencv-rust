//! Table-based conversion, corresponding to OpenCV `core/lut.cpp` / `convert_c.cpp`
//! (`cv::LUT`).
//!
//! `cv::LUT` is a data-movement transform (no arithmetic on the values), so it is bit-exact
//! for every supported depth combination. `CV_16F` is not implemented yet.

use crate::cv_assert;
use crate::error::CvResult;
use crate::mat::{Depth, Mat, MatType};

/// Performs a look-up table transform of an 8-bit array, corresponding to `cv::LUT`:
/// `dst[i] = lut[src[i]]`.
///
/// * `src` must be `CV_8U` or `CV_8S`.
/// * `lut` must be continuous with exactly 256 pixels (elements), and have either one channel
///   (the table is shared by every source channel) or the same channel count as `src` (a
///   per-channel table).
///
/// The output has the LUT's depth and the source's channel count and size. The LUT index is
/// the source element's raw byte value — a signed `CV_8S` element is reinterpreted as `u8`
/// (its two's-complement bits) — matching the CPU `LUT8u_` kernel, which reads the source
/// through a `const uchar*`.
pub fn lut(src: &Mat, lut: &Mat) -> CvResult<Mat> {
    let cn = src.channels();
    let depth = src.depth();
    let lutcn = lut.channels();
    cv_assert!(
        (lutcn == cn || lutcn == 1)
            && lut.total() == 256
            && lut.is_continuous()
            && (depth == Depth::CV_8U || depth == Depth::CV_8S)
    );
    cv_assert!(lut.depth() != Depth::CV_16F);

    let ddepth = lut.depth();
    let lut_cols = lut.cols();

    // Flatten the LUT into a table indexed by the source byte value (0..255); each entry
    // holds `lutcn` channel values laid out `value * lutcn + channel`.
    let mut table = vec![0.0f64; 256 * lutcn as usize];
    for v in 0..256usize {
        let r = (v / lut_cols as usize) as i32;
        let c = (v % lut_cols as usize) as i32;
        for k in 0..lutcn as usize {
            table[v * lutcn as usize + k] = lut.read_f64(r, c, k as i32);
        }
    }

    let mut dst = Mat::zeros(src.rows(), src.cols(), MatType::new(ddepth, cn));
    for r in 0..src.rows() {
        for c in 0..src.cols() {
            for k in 0..cn {
                let idx = match depth {
                    Depth::CV_8U => src.at2::<u8>(r, c, k) as usize,
                    Depth::CV_8S => src.at2::<i8>(r, c, k) as u8 as usize,
                    _ => unreachable!("guarded above"),
                };
                let v = if lutcn == 1 {
                    table[idx]
                } else {
                    table[idx * lutcn as usize + k as usize]
                };
                dst.write_from_f64(r, c, k, v);
            }
        }
    }
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_single_channel_invert() {
        let mut src = Mat::zeros(1, 4, MatType::CV_8UC1);
        for (i, v) in [0u8, 1, 2, 255].iter().enumerate() {
            *src.at_mut::<u8>(0, i as i32) = *v;
        }
        // LUT: invert each value (255 - index).
        let mut table = Mat::zeros(1, 256, MatType::CV_8UC1);
        for i in 0..256usize {
            *table.at_mut::<u8>(0, i as i32) = (255 - i) as u8;
        }
        let out = lut(&src, &table).unwrap();
        assert_eq!(out.mat_type(), MatType::CV_8UC1);
        assert_eq!(out.at::<u8>(0, 0), 255);
        assert_eq!(out.at::<u8>(0, 1), 254);
        assert_eq!(out.at::<u8>(0, 2), 253);
        assert_eq!(out.at::<u8>(0, 3), 0);
    }

    #[test]
    fn lut_depth_change_8u_to_32f() {
        let mut src = Mat::zeros(1, 3, MatType::CV_8UC1);
        for (i, v) in [0u8, 1, 2].iter().enumerate() {
            *src.at_mut::<u8>(0, i as i32) = *v;
        }
        let mut table = Mat::zeros(1, 256, MatType::CV_32FC1);
        for i in 0..256usize {
            *table.at_mut::<f32>(0, i as i32) = (i as f32) * 0.5;
        }
        let out = lut(&src, &table).unwrap();
        assert_eq!(out.depth(), Depth::CV_32F);
        assert_eq!(out.at::<f32>(0, 0), 0.0);
        assert_eq!(out.at::<f32>(0, 1), 0.5);
        assert_eq!(out.at::<f32>(0, 2), 1.0);
    }

    #[test]
    fn lut_per_channel() {
        // 2-channel src; per-channel LUT (256 pixels, 2 channels).
        let mut src = Mat::zeros(1, 2, MatType::new(Depth::CV_8U, 2));
        *src.at2_mut::<u8>(0, 0, 0) = 0;
        *src.at2_mut::<u8>(0, 0, 1) = 1;
        *src.at2_mut::<u8>(0, 1, 0) = 2;
        *src.at2_mut::<u8>(0, 1, 1) = 3;

        let mut table = Mat::zeros(1, 256, MatType::new(Depth::CV_8U, 2));
        // Channel 0: lut[v] = v * 10; channel 1: lut[v] = v * 20.
        for v in 0..256usize {
            *table.at2_mut::<u8>(0, v as i32, 0) = (v * 10) as u8;
            *table.at2_mut::<u8>(0, v as i32, 1) = (v * 20) as u8;
        }
        let out = lut(&src, &table).unwrap();
        assert_eq!(out.at2::<u8>(0, 0, 0), 0);
        assert_eq!(out.at2::<u8>(0, 0, 1), 20);
        assert_eq!(out.at2::<u8>(0, 1, 0), 20);
        assert_eq!(out.at2::<u8>(0, 1, 1), 60);
    }

    #[test]
    fn lut_signed_8s_reinterprets_bytes() {
        // -1 (0xFF) indexes 255; -128 (0x80) indexes 128; 1 indexes 1.
        let mut src = Mat::zeros(1, 3, MatType::CV_8SC1);
        *src.at_mut::<i8>(0, 0) = -1;
        *src.at_mut::<i8>(0, 1) = -128;
        *src.at_mut::<i8>(0, 2) = 1;
        let mut table = Mat::zeros(1, 256, MatType::CV_8UC1);
        for i in 0..256usize {
            *table.at_mut::<u8>(0, i as i32) = i as u8;
        }
        let out = lut(&src, &table).unwrap();
        assert_eq!(out.at::<u8>(0, 0), 255);
        assert_eq!(out.at::<u8>(0, 1), 128);
        assert_eq!(out.at::<u8>(0, 2), 1);
    }
}
