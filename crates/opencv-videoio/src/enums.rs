//! Property and backend identifiers, mirroring the OpenCV `videoio` enums.
//!
//! Every discriminant matches the OpenCV 4.x numeric value bit-for-bit; the
//! `.as_i32()` accessor exposes the raw integer for FFI or protocol use.

/// Camera/video capture properties, mirroring `cv::VideoCaptureProperties`.
///
/// Only the subset supported by the pure-Rust backends is documented here;
/// discriminants that exist in upstream OpenCV are out of scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum VideoCaptureProperties {
    /// `CAP_PROP_POS_MSEC`: current position in milliseconds.
    PosMsec = 0,
    /// `CAP_PROP_POS_FRAMES`: 0-based index of the frame to be decoded next.
    PosFrames = 1,
    /// `CAP_PROP_POS_AVI_RATIO`: relative position, `0.0` = start, `1.0` = end.
    PosAviRatio = 2,
    /// `CAP_PROP_FRAME_WIDTH`: width of the frames in the stream.
    FrameWidth = 3,
    /// `CAP_PROP_FRAME_HEIGHT`: height of the frames in the stream.
    FrameHeight = 4,
    /// `CAP_PROP_FPS`: frame rate.
    Fps = 5,
    /// `CAP_PROP_FOURCC`: 4-character codec code.
    Fourcc = 6,
    /// `CAP_PROP_FRAME_COUNT`: number of frames in the stream.
    FrameCount = 7,
    /// `CAP_PROP_FORMAT`: format of the returned `Mat`.
    Format = 8,
    /// `CAP_PROP_MODE`: backend-specific capture mode.
    Mode = 9,
    /// `CAP_PROP_BRIGHTNESS`: image brightness (camera backends only).
    Brightness = 10,
    /// `CAP_PROP_CONTRAST`: image contrast (camera backends only).
    Contrast = 11,
    /// `CAP_PROP_SATURATION`: image saturation (camera backends only).
    Saturation = 12,
    /// `CAP_PROP_HUE`: image hue (camera backends only).
    Hue = 13,
    /// `CAP_PROP_GAIN`: image gain (camera backends only).
    Gain = 14,
    /// `CAP_PROP_EXPOSURE`: image exposure (camera backends only).
    Exposure = 15,
    /// `CAP_PROP_CONVERT_RGB`: whether images are converted to BGR.
    ConvertRgb = 16,
}

/// Capture backend selector, mirroring `cv::VideoCaptureAPIs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum VideoCaptureAPIs {
    /// `CAP_ANY`: auto-detect the backend from the source.
    Any = 0,
    /// `CAP_GSTREAMER`: GStreamer pipeline (not available in this pure-Rust build).
    Gstreamer = 1800,
    /// `CAP_FFMPEG`: FFmpeg container/stream backend (not available in this pure-Rust build).
    Ffmpeg = 1900,
    /// `CAP_IMAGES`: read a directory or glob prefix of sequentially named image frames.
    Images = 2000,
    /// `CAP_OPENCV_MJPEG`: built-in Motion-JPEG AVI decoder.
    OpencvMjpeg = 2200,
    /// `CAP_DSHOW`: DirectShow (Windows, not available in this pure-Rust build).
    Dshow = 700,
}

/// Writer properties, mirroring `cv::VideoWriterProperties`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum VideoWriterProperties {
    /// `VIDEOWRITER_PROP_QUALITY`: encode quality, `0..=100` percent.
    Quality = 1,
    /// `VIDEOWRITER_PROP_FRAMEBYTES`: read-only, size of the just-encoded frame.
    FrameBytes = 2,
    /// `VIDEOWRITER_PROP_NSTRIPES`: number of parallel encoding stripes.
    Nstripes = 3,
    /// `VIDEOWRITER_PROP_IS_COLOR`: non-zero for color frames, zero for grayscale.
    IsColor = 4,
}

macro_rules! impl_enum_code {
    ($ty:ident) => {
        impl $ty {
            /// Return the OpenCV-compatible integer code.
            #[inline]
            pub const fn as_i32(self) -> i32 {
                self as i32
            }
        }

        impl From<$ty> for i32 {
            #[inline]
            fn from(v: $ty) -> i32 {
                v as i32
            }
        }
    };
}

impl_enum_code!(VideoCaptureProperties);
impl_enum_code!(VideoCaptureAPIs);
impl_enum_code!(VideoWriterProperties);

impl TryFrom<i32> for VideoCaptureProperties {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(VideoCaptureProperties::PosMsec),
            1 => Ok(VideoCaptureProperties::PosFrames),
            2 => Ok(VideoCaptureProperties::PosAviRatio),
            3 => Ok(VideoCaptureProperties::FrameWidth),
            4 => Ok(VideoCaptureProperties::FrameHeight),
            5 => Ok(VideoCaptureProperties::Fps),
            6 => Ok(VideoCaptureProperties::Fourcc),
            7 => Ok(VideoCaptureProperties::FrameCount),
            8 => Ok(VideoCaptureProperties::Format),
            9 => Ok(VideoCaptureProperties::Mode),
            10 => Ok(VideoCaptureProperties::Brightness),
            11 => Ok(VideoCaptureProperties::Contrast),
            12 => Ok(VideoCaptureProperties::Saturation),
            13 => Ok(VideoCaptureProperties::Hue),
            14 => Ok(VideoCaptureProperties::Gain),
            15 => Ok(VideoCaptureProperties::Exposure),
            16 => Ok(VideoCaptureProperties::ConvertRgb),
            other => Err(other),
        }
    }
}

impl TryFrom<i32> for VideoCaptureAPIs {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(VideoCaptureAPIs::Any),
            1800 => Ok(VideoCaptureAPIs::Gstreamer),
            1900 => Ok(VideoCaptureAPIs::Ffmpeg),
            2000 => Ok(VideoCaptureAPIs::Images),
            2200 => Ok(VideoCaptureAPIs::OpencvMjpeg),
            700 => Ok(VideoCaptureAPIs::Dshow),
            other => Err(other),
        }
    }
}

impl TryFrom<i32> for VideoWriterProperties {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            1 => Ok(VideoWriterProperties::Quality),
            2 => Ok(VideoWriterProperties::FrameBytes),
            3 => Ok(VideoWriterProperties::Nstripes),
            4 => Ok(VideoWriterProperties::IsColor),
            other => Err(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_property_discriminants_match_opencv() {
        assert_eq!(VideoCaptureProperties::PosMsec.as_i32(), 0);
        assert_eq!(VideoCaptureProperties::PosFrames.as_i32(), 1);
        assert_eq!(VideoCaptureProperties::PosAviRatio.as_i32(), 2);
        assert_eq!(VideoCaptureProperties::FrameWidth.as_i32(), 3);
        assert_eq!(VideoCaptureProperties::FrameHeight.as_i32(), 4);
        assert_eq!(VideoCaptureProperties::Fps.as_i32(), 5);
        assert_eq!(VideoCaptureProperties::Fourcc.as_i32(), 6);
        assert_eq!(VideoCaptureProperties::FrameCount.as_i32(), 7);
        assert_eq!(VideoCaptureProperties::Format.as_i32(), 8);
        assert_eq!(VideoCaptureProperties::Mode.as_i32(), 9);
        assert_eq!(VideoCaptureProperties::Brightness.as_i32(), 10);
        assert_eq!(VideoCaptureProperties::Contrast.as_i32(), 11);
        assert_eq!(VideoCaptureProperties::Saturation.as_i32(), 12);
        assert_eq!(VideoCaptureProperties::Hue.as_i32(), 13);
        assert_eq!(VideoCaptureProperties::Gain.as_i32(), 14);
        assert_eq!(VideoCaptureProperties::Exposure.as_i32(), 15);
        assert_eq!(VideoCaptureProperties::ConvertRgb.as_i32(), 16);
    }

    #[test]
    fn capture_api_discriminants_match_opencv() {
        assert_eq!(VideoCaptureAPIs::Any.as_i32(), 0);
        assert_eq!(VideoCaptureAPIs::Gstreamer.as_i32(), 1800);
        assert_eq!(VideoCaptureAPIs::Ffmpeg.as_i32(), 1900);
        assert_eq!(VideoCaptureAPIs::Images.as_i32(), 2000);
        assert_eq!(VideoCaptureAPIs::OpencvMjpeg.as_i32(), 2200);
        assert_eq!(VideoCaptureAPIs::Dshow.as_i32(), 700);
    }

    #[test]
    fn writer_property_discriminants_match_opencv() {
        assert_eq!(VideoWriterProperties::Quality.as_i32(), 1);
        assert_eq!(VideoWriterProperties::FrameBytes.as_i32(), 2);
        assert_eq!(VideoWriterProperties::Nstripes.as_i32(), 3);
        assert_eq!(VideoWriterProperties::IsColor.as_i32(), 4);
    }

    #[test]
    fn try_from_roundtrips_known_codes() {
        assert_eq!(
            VideoCaptureProperties::try_from(7),
            Ok(VideoCaptureProperties::FrameCount)
        );
        assert_eq!(
            VideoCaptureAPIs::try_from(2200),
            Ok(VideoCaptureAPIs::OpencvMjpeg)
        );
        assert_eq!(
            VideoWriterProperties::try_from(4),
            Ok(VideoWriterProperties::IsColor)
        );
        assert!(VideoCaptureAPIs::try_from(9999).is_err());
    }
}
