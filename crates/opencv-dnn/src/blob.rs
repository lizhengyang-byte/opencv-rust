//! Image-to-blob preprocessing, mirroring `cv::dnn::blobFromImage`.

use opencv_core::{CvError, CvResult, ErrorCode, Mat, ScalarVal, Size};
use opencv_imgproc::resize;

use crate::tensor::{tensor_from_vec, TensorShape};

/// Convert an image into a 4-D NCHW blob suitable as a network input.
///
/// This function mirrors `cv::dnn::blobFromImage`: it (optionally) resizes and
/// center-crops the image to `size`, subtracts the per-channel `mean`, scales
/// pixel values by `scalefactor`, and packs the result into a single-sample
/// NCHW `Mat<f32>` with shape `(1, C, H, W)`.
///
/// # Parameters
/// * `image`        \u2014 source image, single or three channel `u8`.
/// * `scalefactor` \u2014 multiplier applied to raw pixel values (`1.0` by default).
/// * `size`        \u2014 target blob size `(width, height)`.
/// * `mean`        \u2014 per-channel mean subtracted after scaling. Missing
///   channels fall back to the first component.
/// * `swap_rb`     \u2014 swap the first and third channels (OpenCV images are
///   BGR; set `true` for RGB-trained networks).
/// * `crop`        \u2014 when `true`, resize preserving the aspect ratio and
///   center-crop to `size`; when `false`, stretch the image directly to
///   `size`.
///
/// # Errors
/// Returns [`ErrorCode::BadSize`] for an empty image, non-positive target
/// size, or an unsupported channel count.
pub fn blob_from_image(
    image: &Mat<u8>,
    scalefactor: f64,
    size: Size<i32>,
    mean: ScalarVal,
    swap_rb: bool,
    crop: bool,
) -> CvResult<Mat<f32>> {
    if image.is_empty() {
        return Err(CvError::with_code(ErrorCode::BadSize, "source image is empty"));
    }
    if size.width <= 0 || size.height <= 0 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "blob target size must be positive",
        ));
    }
    let channels = image.channels();
    if channels != 1 && channels != 3 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "blobFromImage supports 1 or 3 channel images",
        ));
    }

    let target_w = size.width as usize;
    let target_h = size.height as usize;

    let resized = if crop {
        let sx = target_w as f64 / image.cols() as f64;
        let sy = target_h as f64 / image.rows() as f64;
        let scale = sx.max(sy);
        let sw = ((image.cols() as f64) * scale).round() as usize;
        let sh = ((image.rows() as f64) * scale).round() as usize;
        let scaled = resize(
            image,
            Size::new(sw as i32, sh as i32),
            0.0,
            0.0,
            opencv_core::Interpolation::Linear,
        )?;
        scaled.center_crop(target_h, target_w)
    } else {
        resize(image, size, 0.0, 0.0, opencv_core::Interpolation::Linear)?
    };

    let mut data = vec![0.0f32; channels * target_h * target_w];
    for h in 0..target_h {
        for w in 0..target_w {
            for ch in 0..channels {
                let src_ch = if swap_rb && channels == 3 {
                    match ch {
                        0 => 2,
                        2 => 0,
                        other => other,
                    }
                } else {
                    ch
                };
                let raw = resized.at(h, w, src_ch) as f64;
                let mean_c = if ch < 4 { mean.v[ch] } else { mean.v[0] };
                let value = (raw * scalefactor - mean_c) as f32;
                let index = (ch * target_h + h) * target_w + w;
                data[index] = value;
            }
        }
    }

    tensor_from_vec(
        TensorShape {
            n: 1,
            c: channels,
            h: target_h,
            w: target_w,
        },
        data,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv_core::{ScalarVal, Size};

    #[test]
    fn non_crop_blob_is_nchw() {
        // 2x2 single channel image with values 0, 1, 2, 3.
        let img = Mat::<u8>::from_slice(2, 2, 1, vec![0, 1, 2, 3]).unwrap();
        let blob = blob_from_image(&img, 1.0, Size::new(2, 2), ScalarVal::default(), false, false).unwrap();
        // Spatial slots: rows=H=2, cols=W=2, channels=C=1, N=1.
        assert_eq!((blob.rows(), blob.cols(), blob.channels()), (2, 2, 1));
        assert_eq!(blob.as_slice(), &[0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn scalefactor_and_mean_apply_per_channel() {
        let img = Mat::<u8>::from_slice(1, 2, 3, vec![10, 20, 30, 40, 50, 60]).unwrap();
        let mean = ScalarVal::new(1.0, 2.0, 3.0, 0.0);
        let blob = blob_from_image(&img, 0.5, Size::new(2, 1), mean, false, false).unwrap();
        // pixel 0: (10*0.5-1, 20*0.5-2, 30*0.5-3) = 4, 8, 12
        assert_eq!(blob.as_slice(), &[4.0, 19.0, 8.0, 23.0, 12.0, 27.0]);
    }

    #[test]
    fn swap_rb_reorders_channels() {
        let img = Mat::<u8>::from_slice(1, 1, 3, vec![10, 20, 30]).unwrap();
        let blob = blob_from_image(&img, 1.0, Size::new(1, 1), ScalarVal::default(), true, false).unwrap();
        assert_eq!(blob.as_slice(), &[30.0, 20.0, 10.0]);
    }
}
