//! # opencv-imgcodecs
//!
//! Image file reading and writing (PNG, JPEG, BMP, GIF, TIFF, WebP) built on
//! the `image` crate.
//!
//! This module mirrors the OpenCV high-level I/O API:
//! * [`imread`] / [`imdecode`] \u2014 load an image from a file or from memory
//! * [`imwrite`] / [`imencode`] \u2014 save an image to a file or to an in-memory buffer
//! * [`ImreadModes`] \u2014 channel selection applied on load
//!
//! Color images follow the OpenCV BGR convention: channel 0 holds blue,
//! channel 1 green, channel 2 red. The RGB/BGR swap happens at the boundary
//! with the `image` crate; matrices kept inside this library stay in BGR.

use image::codecs::{bmp::BmpEncoder, jpeg::JpegEncoder, png::PngEncoder, webp::WebPEncoder};
use image::{ColorType, DynamicImage, ImageEncoder};
use opencv_core::{CvError, CvResult, ErrorCode, Mat};
use std::io::Cursor;

/// Channel policy applied when an image is loaded, mirroring OpenCV's
/// `cv::ImreadModes`.
///
/// Discriminants are bit-for-bit identical: `IMREAD_UNCHANGED = -1`,
/// `IMREAD_GRAYSCALE = 0`, `IMREAD_COLOR = 1`. The bit flags (`IMREAD_ANYDEPTH`,
/// `IMREAD_ANYCOLOR`, `IMREAD_IGNORE_ORIENTATION`, ...) are exposed as the
/// constants [`IMREAD_ANYDEPTH`], [`IMREAD_ANYCOLOR`] and [`IMREAD_IGNORE_ORIENTATION`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ImreadModes {
    /// `IMREAD_UNCHANGED`: preserve the channel count stored in the source file.
    Unchanged = -1,
    /// `IMREAD_GRAYSCALE`: load as a single-channel grayscale image.
    Grayscale = 0,
    /// `IMREAD_COLOR`: load as a three-channel BGR image; any alpha channel is discarded.
    Color = 1,
}

/// `IMREAD_ANYDEPTH`: return a 16/32-bit image when the input has that depth.
pub const IMREAD_ANYDEPTH: i32 = 2;
/// `IMREAD_ANYCOLOR`: read in any possible color format.
pub const IMREAD_ANYCOLOR: i32 = 4;
/// `IMREAD_LOAD_GDAL`: use the GDAL driver for loading.
pub const IMREAD_LOAD_GDAL: i32 = 8;
/// `IMREAD_REDUCED_GRAYSCALE_2`: grayscale, reduced to 1/2 size.
pub const IMREAD_REDUCED_GRAYSCALE_2: i32 = 16;
/// `IMREAD_REDUCED_COLOR_2`: color, reduced to 1/2 size.
pub const IMREAD_REDUCED_COLOR_2: i32 = 17;
/// `IMREAD_REDUCED_GRAYSCALE_4`: grayscale, reduced to 1/4 size.
pub const IMREAD_REDUCED_GRAYSCALE_4: i32 = 32;
/// `IMREAD_REDUCED_COLOR_4`: color, reduced to 1/4 size.
pub const IMREAD_REDUCED_COLOR_4: i32 = 33;
/// `IMREAD_REDUCED_GRAYSCALE_8`: grayscale, reduced to 1/8 size.
pub const IMREAD_REDUCED_GRAYSCALE_8: i32 = 64;
/// `IMREAD_REDUCED_COLOR_8`: color, reduced to 1/8 size.
pub const IMREAD_REDUCED_COLOR_8: i32 = 65;
/// `IMREAD_IGNORE_ORIENTATION`: do not rotate according to the EXIF orientation.
pub const IMREAD_IGNORE_ORIENTATION: i32 = 128;
/// `IMREAD_COLOR_RGB`: load as three-channel RGB (instead of BGR).
pub const IMREAD_COLOR_RGB: i32 = 256;

impl ImreadModes {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<ImreadModes> for i32 {
    #[inline]
    fn from(v: ImreadModes) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for ImreadModes {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            -1 => Ok(ImreadModes::Unchanged),
            0 => Ok(ImreadModes::Grayscale),
            1 => Ok(ImreadModes::Color),
            other => Err(other),
        }
    }
}

/// Read an image file from disk into a [`Mat<u8>`].
///
/// Supported containers are those decoded by the `image` crate: PNG, JPEG,
/// BMP, GIF, TIFF and WebP. The `flags` argument selects the channel layout
/// of the returned matrix.
///
/// # Errors
/// Returns [`ErrorCode::NotFound`] when the file cannot be opened or decoded,
/// and [`ErrorCode::BadSize`] when the decoded buffer is inconsistent.
pub fn imread(path: &str, flags: ImreadModes) -> CvResult<Mat<u8>> {
    let img = image::open(path).map_err(|e| {
        CvError::with_code(
            ErrorCode::NotFound,
            format!("failed to open image '{}': {}", path, e),
        )
    })?;
    decode_dynamic(img, flags)
}

/// Decode an image from an in-memory byte buffer using [`image::load_from_memory`].
///
/// The channel policy matches [`imread`].
///
/// # Errors
/// Returns [`ErrorCode::NotFound`] when the buffer does not contain a supported
/// image, and [`ErrorCode::BadSize`] when the decoded buffer is inconsistent.
pub fn imdecode(buf: &[u8], flags: ImreadModes) -> CvResult<Mat<u8>> {
    let img = image::load_from_memory(buf).map_err(|e| {
        CvError::with_code(
            ErrorCode::NotFound,
            format!("failed to decode image: {}", e),
        )
    })?;
    decode_dynamic(img, flags)
}

/// Write a matrix to an image file, inferring the container format from the
/// file extension.
///
/// Recognized extensions: `.png`, `.jpg` / `.jpeg`, `.bmp`, `.tif` /
/// `.tiff`, `.webp`, `.gif`. Channel mapping: 1 channel to `L8`, 2 channels
/// to `La8`, 3 channels from BGR to `Rgb8`, 4 channels from BGRA to `Rgba8`.
///
/// # Errors
/// Returns [`ErrorCode::BadNumChannels`] for an unsupported channel count, and
/// [`ErrorCode::Generic`] when the encoder or the file system rejects the write.
pub fn imwrite(path: &str, img: &Mat<u8>) -> CvResult<()> {
    let (buf, color) = prepare_encode(img)?;
    image::save_buffer(path, &buf, img.cols() as u32, img.rows() as u32, color).map_err(|e| {
        CvError::with_code(
            ErrorCode::Generic,
            format!("failed to write image '{}': {}", path, e),
        )
    })
}

/// Encode a matrix into an in-memory byte buffer in the requested format.
///
/// Supported formats: `png`, `jpg` / `jpeg`, `bmp`, `webp`. The channel
/// handling is identical to [`imwrite`].
///
/// # Errors
/// Returns [`ErrorCode::BadNumChannels`] for an unsupported channel count,
/// [`ErrorCode::NotImplemented`] for an unrecognized extension, and
/// [`ErrorCode::Generic`] when the encoder fails.
pub fn imencode(ext: &str, img: &Mat<u8>) -> CvResult<Vec<u8>> {
    let (buf, color) = prepare_encode(img)?;
    let w = img.cols() as u32;
    let h = img.rows() as u32;

    let normalized = ext.trim_start_matches('.').to_lowercase();
    match normalized.as_str() {
        "png" => {
            let mut cursor = Cursor::new(Vec::new());
            let encoder = PngEncoder::new(&mut cursor);
            encoder
                .write_image(&buf, w, h, color.into())
                .map_err(encode_error)?;
            Ok(cursor.into_inner())
        }
        "jpg" | "jpeg" => {
            let mut cursor = Cursor::new(Vec::new());
            let encoder = JpegEncoder::new(&mut cursor);
            encoder
                .write_image(&buf, w, h, color.into())
                .map_err(encode_error)?;
            Ok(cursor.into_inner())
        }
        "bmp" => {
            let mut cursor = Cursor::new(Vec::new());
            let encoder = BmpEncoder::new(&mut cursor);
            encoder
                .write_image(&buf, w, h, color.into())
                .map_err(encode_error)?;
            Ok(cursor.into_inner())
        }
        "webp" => {
            let mut cursor = Cursor::new(Vec::new());
            let encoder = WebPEncoder::new_lossless(&mut cursor);
            encoder
                .write_image(&buf, w, h, color.into())
                .map_err(encode_error)?;
            Ok(cursor.into_inner())
        }
        other => Err(CvError::with_code(
            ErrorCode::NotImplemented,
            format!("unsupported image format '{}'", other),
        )),
    }
}

/// Convert a decoded [`DynamicImage`] into a [`Mat<u8>`] applying the given
/// read mode.
fn decode_dynamic(img: DynamicImage, flags: ImreadModes) -> CvResult<Mat<u8>> {
    match flags {
        ImreadModes::Grayscale => {
            let gray = img.to_luma8();
            let (h, w) = (gray.height(), gray.width());
            Mat::from_slice(h as usize, w as usize, 1, gray.into_raw())
        }
        ImreadModes::Color => {
            let rgb = img.to_rgb8();
            let (h, w) = (rgb.height(), rgb.width());
            let mut buf = rgb.into_raw();
            swap_color_order(&mut buf, 3);
            Mat::from_slice(h as usize, w as usize, 3, buf)
        }
        ImreadModes::Unchanged => match img.color() {
            ColorType::L8 => {
                let gray = img.to_luma8();
                let (h, w) = (gray.height(), gray.width());
                Mat::from_slice(h as usize, w as usize, 1, gray.into_raw())
            }
            ColorType::La8 => {
                let gray_alpha = img.to_luma_alpha8();
                let (h, w) = (gray_alpha.height(), gray_alpha.width());
                Mat::from_slice(h as usize, w as usize, 2, gray_alpha.into_raw())
            }
            ColorType::Rgb8 => {
                let rgb = img.to_rgb8();
                let (h, w) = (rgb.height(), rgb.width());
                let mut buf = rgb.into_raw();
                swap_color_order(&mut buf, 3);
                Mat::from_slice(h as usize, w as usize, 3, buf)
            }
            ColorType::Rgba8 => {
                let rgba = img.to_rgba8();
                let (h, w) = (rgba.height(), rgba.width());
                let mut buf = rgba.into_raw();
                swap_color_order(&mut buf, 4);
                Mat::from_slice(h as usize, w as usize, 4, buf)
            }
            // 16-bit and float buffers are down-converted to 8-bit on load,
            // preserving the source channel count.
            ColorType::L16 => {
                let gray = img.to_luma8();
                let (h, w) = (gray.height(), gray.width());
                Mat::from_slice(h as usize, w as usize, 1, gray.into_raw())
            }
            ColorType::La16 => {
                let gray_alpha = img.to_luma_alpha8();
                let (h, w) = (gray_alpha.height(), gray_alpha.width());
                Mat::from_slice(h as usize, w as usize, 2, gray_alpha.into_raw())
            }
            ColorType::Rgb16 => {
                let rgb = img.to_rgb8();
                let (h, w) = (rgb.height(), rgb.width());
                let mut buf = rgb.into_raw();
                swap_color_order(&mut buf, 3);
                Mat::from_slice(h as usize, w as usize, 3, buf)
            }
            ColorType::Rgba16 => {
                let rgba = img.to_rgba8();
                let (h, w) = (rgba.height(), rgba.width());
                let mut buf = rgba.into_raw();
                swap_color_order(&mut buf, 4);
                Mat::from_slice(h as usize, w as usize, 4, buf)
            }
            other => Err(CvError::with_code(
                ErrorCode::NotImplemented,
                format!("unsupported source color type {:?}", other),
            )),
        },
    }
}

/// Prepare an interleaved 8-bit buffer and a matching [`ColorType`] for
/// encoding. BGR/BGRA matrices are converted to RGB/RGBA in place.
fn prepare_encode(img: &Mat<u8>) -> CvResult<(Vec<u8>, ColorType)> {
    match img.channels() {
        1 => Ok((img.as_slice().to_vec(), ColorType::L8)),
        2 => Ok((img.as_slice().to_vec(), ColorType::La8)),
        3 => {
            let mut buf = img.as_slice().to_vec();
            swap_color_order(&mut buf, 3);
            Ok((buf, ColorType::Rgb8))
        }
        4 => {
            let mut buf = img.as_slice().to_vec();
            swap_color_order(&mut buf, 4);
            Ok((buf, ColorType::Rgba8))
        }
        other => Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            format!("unsupported channel count {}", other),
        )),
    }
}

/// Swap the first and third channel of every pixel in place.
///
/// For three-channel images this converts RGB to BGR or vice versa; for
/// four-channel images it swaps RGB/BGR while leaving the alpha channel at
/// index 3 untouched.
fn swap_color_order(buf: &mut [u8], channels: usize) {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a small three-channel BGR matrix with distinct channel values.
    fn sample_bgr() -> Mat<u8> {
        Mat::from_fn(4, 5, 3, |r, c, ch| match ch {
            0 => (r * 20 + c * 5) as u8,
            1 => (100 + r * 10) as u8,
            _ => (200 - c * 10) as u8,
        })
    }

    #[test]
    fn png_three_channel_roundtrip_is_exact() {
        let src = sample_bgr();
        let encoded = imencode(".png", &src).expect("png encode should succeed");
        let decoded =
            imdecode(&encoded, ImreadModes::Unchanged).expect("png decode should succeed");

        assert_eq!(decoded.rows(), src.rows());
        assert_eq!(decoded.cols(), src.cols());
        assert_eq!(decoded.channels(), 3);
        for r in 0..src.rows() {
            for c in 0..src.cols() {
                assert_eq!(decoded.pixel(r, c), src.pixel(r, c));
            }
        }
    }

    #[test]
    fn grayscale_roundtrip_is_exact() {
        let src = Mat::from_fn(3, 4, 1, |r, c, _| (r * 20 + c * 7) as u8);
        let encoded = imencode(".png", &src).expect("png encode should succeed");
        let decoded =
            imdecode(&encoded, ImreadModes::Grayscale).expect("png decode should succeed");

        assert_eq!(decoded.channels(), 1);
        assert_eq!(decoded.as_slice(), src.as_slice());
    }

    #[test]
    fn four_channel_roundtrip_is_exact() {
        let src = Mat::from_fn(2, 3, 4, |r, c, ch| ((r + c + ch) * 40) as u8);
        let encoded = imencode(".png", &src).expect("png encode should succeed");
        let decoded =
            imdecode(&encoded, ImreadModes::Unchanged).expect("png decode should succeed");

        assert_eq!(decoded.channels(), 4);
        assert_eq!(decoded.as_slice(), src.as_slice());
    }

    #[test]
    fn bmp_three_channel_roundtrip_is_exact() {
        let src = sample_bgr();
        let encoded = imencode(".bmp", &src).expect("bmp encode should succeed");
        let decoded = imdecode(&encoded, ImreadModes::Color).expect("bmp decode should succeed");

        assert_eq!(decoded.rows(), src.rows());
        assert_eq!(decoded.cols(), src.cols());
        assert_eq!(decoded.channels(), 3);
        assert_eq!(decoded.as_slice(), src.as_slice());
    }

    #[test]
    fn imwrite_then_imread() {
        let path = "/home/user/Doubao/chats/38461253480961282/opencv-rust/target/tmp_test.png";
        let src = sample_bgr();
        imwrite(path, &src).expect("file write should succeed");
        let decoded = imread(path, ImreadModes::Color).expect("file read should succeed");

        assert_eq!(decoded.rows(), src.rows());
        assert_eq!(decoded.cols(), src.cols());
        assert_eq!(decoded.channels(), 3);
        for r in 0..src.rows() {
            for c in 0..src.cols() {
                assert_eq!(decoded.pixel(r, c), src.pixel(r, c));
            }
        }
    }

    #[test]
    fn imdecode_rejects_garbage() {
        let garbage = b"not an image at all";
        assert!(imdecode(garbage, ImreadModes::Color).is_err());
    }
}
