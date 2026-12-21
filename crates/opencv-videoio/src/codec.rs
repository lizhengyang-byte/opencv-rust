//! Frame decode/encode helpers built on the `image` crate.
//!
//! Matrices kept inside this library follow the OpenCV BGR channel layout:
//! channel 0 is blue, channel 1 green, channel 2 red. The RGB/BGR swap is
//! performed at the boundary with the `image` crate.

use image::codecs::{jpeg::JpegEncoder, png::PngEncoder};
use image::{ColorType, ImageEncoder};
use opencv_core::{CvError, CvResult, ErrorCode, Mat};
use std::io::Cursor;

/// Decode an image frame from an in-memory byte buffer.
///
/// Supported containers are those decoded by the `image` crate: PNG, JPEG,
/// BMP, WebP and TIFF. A grayscale source yields a single-channel matrix; any
/// color source yields a three-channel BGR matrix.
///
/// # Errors
/// Returns [`ErrorCode::NotFound`] when the buffer cannot be decoded and
/// [`ErrorCode::BadSize`] when the decoded buffer is inconsistent.
pub fn decode_frame(buf: &[u8]) -> CvResult<Mat<u8>> {
    let img = image::load_from_memory(buf).map_err(|e| {
        CvError::with_code(ErrorCode::NotFound, format!("failed to decode frame: {}", e))
    })?;

    match img.color() {
        ColorType::L8 | ColorType::L16 => {
            let gray = img.to_luma8();
            let (h, w) = (gray.height(), gray.width());
            Mat::from_slice(h as usize, w as usize, 1, gray.into_raw())
        }
        ColorType::La8 | ColorType::La16 => {
            let gray = img.to_luma8();
            let (h, w) = (gray.height(), gray.width());
            Mat::from_slice(h as usize, w as usize, 1, gray.into_raw())
        }
        _ => {
            let rgb = img.to_rgb8();
            let (h, w) = (rgb.height(), rgb.width());
            let mut buf = rgb.into_raw();
            swap_bgr(&mut buf, 3);
            Mat::from_slice(h as usize, w as usize, 3, buf)
        }
    }
}

/// Encode a matrix as a PNG image in memory.
///
/// Channel mapping: 1 channel to `L8`, 3 channels from BGR to `Rgb8`,
/// 4 channels from BGRA to `Rgba8`.
///
/// # Errors
/// Returns [`ErrorCode::BadNumChannels`] for an unsupported channel count and
/// [`ErrorCode::Generic`] when the encoder rejects the buffer.
pub fn encode_png(img: &Mat<u8>) -> CvResult<Vec<u8>> {
    let (buf, color) = prepare_bgr(img)?;
    let mut cursor = Cursor::new(Vec::new());
    let encoder = PngEncoder::new(&mut cursor);
    encoder
        .write_image(&buf, img.cols() as u32, img.rows() as u32, color.into())
        .map_err(encode_error)?;
    Ok(cursor.into_inner())
}

/// Encode a matrix as a JPEG image in memory.
///
/// `quality` is clamped to `1..=100`. Channel mapping matches [`encode_png`].
///
/// # Errors
/// Returns [`ErrorCode::BadNumChannels`] for an unsupported channel count and
/// [`ErrorCode::Generic`] when the encoder rejects the buffer.
pub fn encode_jpeg(img: &Mat<u8>, quality: u8) -> CvResult<Vec<u8>> {
    let quality = quality.clamp(1, 100);
    let (buf, color) = prepare_bgr(img)?;
    let mut cursor = Cursor::new(Vec::new());
    let encoder = JpegEncoder::new_with_quality(&mut cursor, quality);
    encoder
        .write_image(&buf, img.cols() as u32, img.rows() as u32, color.into())
        .map_err(encode_error)?;
    Ok(cursor.into_inner())
}

/// Prepare an interleaved 8-bit buffer and a matching [`ColorType`] for
/// encoding, converting BGR/BGRA matrices to RGB/RGBA in place.
fn prepare_bgr(img: &Mat<u8>) -> CvResult<(Vec<u8>, ColorType)> {
    match img.channels() {
        1 => Ok((img.as_slice().to_vec(), ColorType::L8)),
        3 => {
            let mut buf = img.as_slice().to_vec();
            swap_bgr(&mut buf, 3);
            Ok((buf, ColorType::Rgb8))
        }
        4 => {
            let mut buf = img.as_slice().to_vec();
            swap_bgr(&mut buf, 4);
            Ok((buf, ColorType::Rgba8))
        }
        other => Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            format!("unsupported channel count {}", other),
        )),
    }
}

/// Swap the first and third channel of every pixel in place (RGB <-> BGR).
fn swap_bgr(buf: &mut [u8], channels: usize) {
    if channels != 3 && channels != 4 {
        return;
    }
    for pixel in buf.chunks_exact_mut(channels) {
        pixel.swap(0, 2);
    }
}

/// Map an encoder error to a [`CvError`] with [`ErrorCode::Generic`].
fn encode_error(e: image::ImageError) -> CvError {
    CvError::with_code(ErrorCode::Generic, format!("image encoding failed: {}", e))
}
