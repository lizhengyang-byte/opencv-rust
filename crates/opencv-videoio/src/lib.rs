//! # opencv-videoio
//!
//! Pure-Rust port of the OpenCV `videoio` module: video capture and writing
//! built on the `image` crate, with no FFmpeg, GStreamer or native platform
//! backend linked in.
//!
//! ## Supported backends
//!
//! | Backend | Capture | Writing |
//! |---|---|---|
//! | Image sequence (`CAP_IMAGES = 2000`) | Read a directory or prefix of numbered frames | Write `frame_000001.png`, ... |
//! | Motion-JPEG AVI (`CAP_OPENCV_MJPEG = 2200`) | Parse a minimal RIFF/`MJPG` AVI | Assemble a valid RIFF AVI with one `00dc` JPEG chunk per frame |
//! | GStreamer (`CAP_GSTREAMER = 1800`) | Not implemented (native dependency) | — |
//! | FFmpeg (`CAP_FFMPEG = 1900`) | Not implemented (native dependency) | — |
//! | DirectShow (`CAP_DSHOW = 700`) | Not implemented (native dependency) | — |
//! | Live camera index | Not implemented (native platform backend) | — |
//!
//! ## Main types
//!
//! * [`VideoCapture`] — grab and decode frames from an image sequence or AVI.
//! * [`VideoWriter`] — encode frames to an image sequence or Motion-JPEG AVI.
//! * [`VideoCaptureProperties`], [`VideoCaptureAPIs`], [`VideoWriterProperties`]
//!   — OpenCV-compatible property and backend identifiers.
//! * [`fourcc`] — build a codec fourcc value matching `CV_FOURCC`.

#![warn(missing_docs)]

mod avi;
mod capture;
mod codec;
mod enums;
mod writer;

#[cfg(test)]
mod tests;

pub use capture::VideoCapture;
pub use enums::{VideoCaptureAPIs, VideoCaptureProperties, VideoWriterProperties};
pub use writer::VideoWriter;

/// Compose a fourcc codec code, matching OpenCV's `CV_FOURCC(c1, c2, c3, c4)`.
///
/// The code is `c1 | (c2 << 8) | (c3 << 16) | (c4 << 24)` and returned as a
/// signed 32-bit integer, exactly as OpenCV stores it.
///
/// # Examples
///
/// ```
/// use opencv_videoio::fourcc;
///
/// let mjpg = fourcc(b'M', b'J', b'P', b'G');
/// assert_eq!(mjpg & 0xFF, b'M' as i32);
/// assert_eq!((mjpg >> 8) & 0xFF, b'J' as i32);
/// assert_eq!((mjpg >> 16) & 0xFF, b'P' as i32);
/// assert_eq!((mjpg >> 24) & 0xFF, b'G' as i32);
/// ```
pub const fn fourcc(c1: u8, c2: u8, c3: u8, c4: u8) -> i32 {
    let code = (c1 as u32) | ((c2 as u32) << 8) | ((c3 as u32) << 16) | ((c4 as u32) << 24);
    code as i32
}

/// Commonly used items, re-exported for convenience.
pub mod prelude {
    pub use crate::{
        fourcc, VideoCapture, VideoCaptureAPIs, VideoCaptureProperties, VideoWriter,
        VideoWriterProperties,
    };
}
