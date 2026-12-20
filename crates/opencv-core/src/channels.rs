//! Channel manipulation on `Mat`, corresponding to OpenCV `core`
//! (`split.dispatch.cpp` / `merge.dispatch.cpp` and `cv::mixChannels` from `copy.cpp`).
//!
//! `split` / `merge` / `mix_channels` only move whole scalar values between channel planes, so
//! they are bit-exact for every supported depth. `CV_16F` is not implemented yet (matching the
//! rest of the crate).

use crate::cv_assert;
use crate::error::{CvError, CvResult};
use crate::mat::{Depth, Mat, MatType};

/// Split a multi-channel matrix into its single-channel planes, corresponding to `cv::split`.
/// Returns `channels()` single-channel matrices, where `out[i][r][c] == src[r][c][i]`.
pub fn split(src: &Mat) -> CvResult<Vec<Mat>> {
    cv_assert!(src.depth() != Depth::CV_16F);
    let (rows, cols, cn) = (src.rows(), src.cols(), src.channels());
    let mut out = Vec::with_capacity(cn as usize);
    for ch in 0..cn {
        let mut m = Mat::zeros(rows, cols, MatType::new(src.depth(), 1));
        for r in 0..rows {
            for c in 0..cols {
                m.write_from_f64(r, c, 0, src.read_f64(r, c, ch));
            }
        }
        out.push(m);
    }
    Ok(out)
}

/// Merge single-channel planes into a multi-channel matrix, corresponding to `cv::merge`.
/// All sources must have the same size and depth; `dst[r][c][i] == sources[i][r][c]`.
pub fn merge(sources: &[Mat]) -> CvResult<Mat> {
    cv_assert!(!sources.is_empty());
    let (rows, cols) = (sources[0].rows(), sources[0].cols());
    let depth = sources[0].depth();
    for s in sources {
        cv_assert!(s.rows() == rows && s.cols() == cols);
        cv_assert!(s.depth() == depth && s.channels() == 1);
    }
    let cn = sources.len() as i32;
    let mut out = Mat::zeros(rows, cols, MatType::new(depth, cn));
    for r in 0..rows {
        for c in 0..cols {
            for (ch, s) in sources.iter().enumerate() {
                out.write_from_f64(r, c, ch as i32, s.read_f64(r, c, 0));
            }
        }
    }
    Ok(out)
}

/// Locate the array (by index) and local channel that a *global* channel index refers to.
fn locate_channel(mats: &[Mat], global: i32) -> CvResult<(usize, i32)> {
    let mut acc = 0i32;
    for (i, m) in mats.iter().enumerate() {
        let cn = m.channels();
        if global < acc + cn {
            return Ok((i, global - acc));
        }
        acc += cn;
    }
    Err(CvError::out_of_range(format!(
        "channel index {global} out of range"
    )))
}

/// Reorder/copy channels, corresponding to `cv::mixChannels`. `from_to` holds `(from, to)`
/// pairs of *global* channel indices (concatenating `src` then `dst` channel counts): channel
/// `from` of the input is copied to channel `to` of the output. All sources (and all
/// destinations) must share one size and depth, and source and destination depths must match.
pub fn mix_channels(src: &[Mat], dst: &mut [Mat], from_to: &[(i32, i32)]) -> CvResult<()> {
    cv_assert!(!src.is_empty() && !dst.is_empty() && !from_to.is_empty());
    let (rows, cols) = (src[0].rows(), src[0].cols());
    let sdepth = src[0].depth();
    for s in src {
        cv_assert!(s.rows() == rows && s.cols() == cols && s.depth() == sdepth);
    }
    let ddepth = dst[0].depth();
    for d in dst.iter() {
        cv_assert!(d.rows() == rows && d.cols() == cols && d.depth() == ddepth);
    }
    cv_assert!(sdepth == ddepth);

    for &(from, to) in from_to {
        let (si, sch) = locate_channel(src, from)?;
        let (di, dch) = locate_channel(dst, to)?;
        let sm = &src[si];
        let dm = &mut dst[di];
        for r in 0..rows {
            for c in 0..cols {
                let v = sm.read_f64(r, c, sch);
                dm.write_from_f64(r, c, dch, v);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_merge_roundtrip() {
        // 2x2 CV_32FC3
        let mut m = Mat::zeros(2, 2, MatType::new(Depth::CV_32F, 3));
        for r in 0..2i32 {
            for c in 0..2i32 {
                for ch in 0..3i32 {
                    *m.at2_mut::<f32>(r, c, ch) = (r * 6 + c * 3 + ch) as f32;
                }
            }
        }
        let planes = split(&m).unwrap();
        assert_eq!(planes.len(), 3);
        for ch in 0..3i32 {
            assert_eq!(planes[ch as usize].channels(), 1);
            for r in 0..2i32 {
                for c in 0..2i32 {
                    assert_eq!(
                        planes[ch as usize].at::<f32>(r, c),
                        (r * 6 + c * 3 + ch) as f32
                    );
                }
            }
        }
        let merged = merge(&planes).unwrap();
        assert_eq!(merged.channels(), 3);
        for r in 0..2i32 {
            for c in 0..2i32 {
                for ch in 0..3i32 {
                    assert_eq!(merged.at2::<f32>(r, c, ch), (r * 6 + c * 3 + ch) as f32);
                }
            }
        }
    }

    #[test]
    fn mix_channels_bgr_to_rgb() {
        // A single 1x1 CV_8UC3 pixel with (B, G, R) = (1, 2, 3).
        let mut src = Mat::zeros(1, 1, MatType::new(Depth::CV_8U, 3));
        *src.at2_mut::<u8>(0, 0, 0) = 1; // B
        *src.at2_mut::<u8>(0, 0, 1) = 2; // G
        *src.at2_mut::<u8>(0, 0, 2) = 3; // R

        let mut dst = Mat::zeros(1, 1, MatType::new(Depth::CV_8U, 3));
        // global src channels: 0=B, 1=G, 2=R -> global dst: 0=R, 1=G, 2=B
        mix_channels(
            &[src],
            std::slice::from_mut(&mut dst),
            &[(0, 2), (1, 1), (2, 0)],
        )
        .unwrap();
        assert_eq!(dst.at2::<u8>(0, 0, 0), 3); // R
        assert_eq!(dst.at2::<u8>(0, 0, 1), 2); // G
        assert_eq!(dst.at2::<u8>(0, 0, 2), 1); // B
    }

    #[test]
    fn mix_channels_two_sources() {
        // Two single-channel 1x2 sources -> one 2-channel dst, global indices.
        let mut a = Mat::zeros(1, 2, MatType::CV_8UC1);
        *a.at_mut::<u8>(0, 0) = 10;
        *a.at_mut::<u8>(0, 1) = 20;
        let mut b = Mat::zeros(1, 2, MatType::CV_8UC1);
        *b.at_mut::<u8>(0, 0) = 30;
        *b.at_mut::<u8>(0, 1) = 40;

        let mut dst = Mat::zeros(1, 2, MatType::new(Depth::CV_8U, 2));
        // global src: 0 = a, 1 = b. dst: 0 = ch0, 1 = ch1. Swap them.
        mix_channels(&[a, b], std::slice::from_mut(&mut dst), &[(1, 0), (0, 1)]).unwrap();
        assert_eq!(dst.at2::<u8>(0, 0, 0), 30);
        assert_eq!(dst.at2::<u8>(0, 0, 1), 10);
        assert_eq!(dst.at2::<u8>(0, 1, 0), 40);
        assert_eq!(dst.at2::<u8>(0, 1, 1), 20);
    }
}
