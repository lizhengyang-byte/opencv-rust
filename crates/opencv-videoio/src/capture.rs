//! [`VideoCapture`] — pure-Rust frame grabbing from image sequences and
//! Motion-JPEG AVI files.

use crate::avi::{parse_mjpeg_avi, MjpegAvi};
use crate::codec::decode_frame;
use crate::enums::{VideoCaptureAPIs, VideoCaptureProperties};
use opencv_core::{CvError, CvResult, ErrorCode, Mat};
use std::fs;
use std::path::{Path, PathBuf};

/// Extensions recognized by the image-sequence backend.
const IMAGE_EXTS: [&str; 6] = ["png", "jpg", "jpeg", "bmp", "webp", "tiff"];

/// Internal state of the active capture backend.
#[derive(Debug)]
enum CaptureInner {
    /// Ordered list of image files on disk, with a read cursor.
    Images { paths: Vec<PathBuf>, cursor: usize },
    /// In-memory JPEG frames parsed from an AVI container, with a read cursor.
    Mjpeg { frames: Vec<Vec<u8>>, cursor: usize },
    /// No source has been opened.
    Empty,
}

/// Video capture reader, mirroring `cv::VideoCapture`.
///
/// Two backends are implemented in pure Rust:
///
/// * [`VideoCaptureAPIs::Images`] — read a directory or glob-style prefix of
///   sequentially named frames (e.g. `frame_000001.png`, `frame_000002.png`, ...).
/// * [`VideoCaptureAPIs::OpencvMjpeg`] — parse a minimal Motion-JPEG AVI
///   (RIFF/`MJPG`) container and extract one JPEG per `00dc` chunk.
///
/// Live camera indices and the GStreamer/FFmpeg/DirectShow backends are not
/// available in this build; opening them returns
/// [`ErrorCode::NotImplemented`], because they require native platform
/// libraries that the pure-Rust crate intentionally does not link against.
#[derive(Debug)]
pub struct VideoCapture {
    opened: bool,
    backend: VideoCaptureAPIs,
    source: String,
    inner: CaptureInner,
    width: u32,
    height: u32,
    fps: f64,
    fourcc: i32,
    frame_count: usize,
    channels: usize,
}

impl VideoCapture {
    /// Create an empty capture object; call [`open_file`](Self::open_file) or
    /// [`open_index`](Self::open_index) to attach a source.
    pub fn new() -> Self {
        Self {
            opened: false,
            backend: VideoCaptureAPIs::Any,
            source: String::new(),
            inner: CaptureInner::Empty,
            width: 0,
            height: 0,
            fps: 0.0,
            fourcc: 0,
            frame_count: 0,
            channels: 0,
        }
    }

    /// Open a video file or image-sequence directory.
    ///
    /// When `api` is [`VideoCaptureAPIs::Any`], the backend is inferred from
    /// the source path: AVI/MJPEG containers use the Motion-JPEG backend,
    /// directories and image files use the image-sequence backend.
    ///
    /// # Errors
    /// * [`ErrorCode::NotImplemented`] for camera backends that need native
    ///   platform libraries (GStreamer, FFmpeg, DirectShow).
    /// * [`ErrorCode::NotFound`] when the source does not exist or contains no
    ///   readable frames.
    pub fn open_file(filename: &str, api: VideoCaptureAPIs) -> CvResult<Self> {
        let backend = match api {
            VideoCaptureAPIs::Any => detect_file_backend(filename),
            other => other,
        };
        match backend {
            VideoCaptureAPIs::Images => Self::open_images(filename),
            VideoCaptureAPIs::OpencvMjpeg => Self::open_mjpeg(filename),
            VideoCaptureAPIs::Gstreamer
            | VideoCaptureAPIs::Ffmpeg
            | VideoCaptureAPIs::Dshow => Err(CvError::with_code(
                ErrorCode::NotImplemented,
                format!(
                    "backend {:?} requires a native platform library unavailable in this pure-Rust build",
                    backend
                ),
            )),
            VideoCaptureAPIs::Any => unreachable!("backend resolved above"),
        }
    }

    /// Open a live camera by index.
    ///
    /// # Errors
    /// Always returns [`ErrorCode::NotImplemented`]: live camera capture needs
    /// a native platform backend (V4L2, DirectShow, AVFoundation, ...) that is
    /// not linked against by this pure-Rust crate.
    pub fn open_index(_index: i32, _api: VideoCaptureAPIs) -> CvResult<Self> {
        Err(CvError::with_code(
            ErrorCode::NotImplemented,
            "live camera capture requires a native platform backend; the pure-Rust build has none",
        ))
    }

    /// Whether a source is currently opened.
    pub fn is_opened(&self) -> bool {
        self.opened
    }

    /// Close the source and release all buffers.
    pub fn release(&mut self) {
        self.opened = false;
        self.inner = CaptureInner::Empty;
        self.width = 0;
        self.height = 0;
        self.fps = 0.0;
        self.fourcc = 0;
        self.frame_count = 0;
        self.channels = 0;
    }

    /// Grab and decode the next frame into `dst`.
    ///
    /// Returns `Ok(true)` when a frame was decoded, `Ok(false)` at end of
    /// stream. `dst` must already be sized to the decoded frame dimensions;
    /// use [`read_frame`](Self::read_frame) to receive an allocated matrix,
    /// or query [`VideoCaptureProperties::FrameWidth`] /
    /// [`VideoCaptureProperties::FrameHeight`] beforehand.
    ///
    /// # Errors
    /// * [`ErrorCode::BadSize`] when `dst` does not match the frame layout.
    /// * [`ErrorCode::NotFound`] when the frame cannot be read or decoded.
    pub fn read(&mut self, dst: &mut Mat<u8>) -> CvResult<bool> {
        let frame = match self.read_frame()? {
            Some(frame) => frame,
            None => return Ok(false),
        };
        if dst.channels() != frame.channels() || dst.total() != frame.total() {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                format!(
                    "destination Mat is {}x{}x{}, frame is {}x{}x{}",
                    dst.rows(),
                    dst.cols(),
                    dst.channels(),
                    frame.rows(),
                    frame.cols(),
                    frame.channels(),
                ),
            ));
        }
        dst.as_slice_mut().copy_from_slice(frame.as_slice());
        Ok(true)
    }

    /// Grab and decode the next frame, returning a newly allocated matrix.
    ///
    /// Returns `Ok(None)` at end of stream.
    ///
    /// # Errors
    /// * [`ErrorCode::NotFound`] when the frame cannot be read or decoded.
    pub fn read_frame(&mut self) -> CvResult<Option<Mat<u8>>> {
        if !self.opened {
            return Ok(None);
        }

        let raw: Option<Vec<u8>> = match &mut self.inner {
            CaptureInner::Images { paths, cursor } => {
                if *cursor >= paths.len() {
                    return Ok(None);
                }
                let bytes = fs::read(&paths[*cursor]).map_err(|e| {
                    CvError::with_code(
                        ErrorCode::NotFound,
                        format!("failed to read frame '{}': {}", paths[*cursor].display(), e),
                    )
                })?;
                *cursor += 1;
                Some(bytes)
            }
            CaptureInner::Mjpeg { frames, cursor } => {
                if *cursor >= frames.len() {
                    return Ok(None);
                }
                let bytes = frames[*cursor].clone();
                *cursor += 1;
                Some(bytes)
            }
            CaptureInner::Empty => None,
        };

        match raw {
            Some(bytes) => Ok(Some(decode_frame(&bytes)?)),
            None => Ok(None),
        }
    }

    /// Query a capture property, mirroring `cv::VideoCapture::get`.
    ///
    /// Supported properties: [`VideoCaptureProperties::PosMsec`],
    /// [`VideoCaptureProperties::PosFrames`], [`VideoCaptureProperties::PosAviRatio`],
    /// [`VideoCaptureProperties::FrameWidth`], [`VideoCaptureProperties::FrameHeight`],
    /// [`VideoCaptureProperties::Fps`], [`VideoCaptureProperties::Fourcc`],
    /// [`VideoCaptureProperties::FrameCount`], [`VideoCaptureProperties::ConvertRgb`].
    /// Unsupported properties return `0.0`.
    pub fn get(&self, prop: VideoCaptureProperties) -> f64 {
        match prop {
            VideoCaptureProperties::PosMsec => {
                if self.fps > 0.0 {
                    self.position_frames() as f64 / self.fps * 1000.0
                } else {
                    0.0
                }
            }
            VideoCaptureProperties::PosFrames => self.position_frames() as f64,
            VideoCaptureProperties::PosAviRatio => {
                if self.frame_count > 0 {
                    self.position_frames() as f64 / self.frame_count as f64
                } else {
                    0.0
                }
            }
            VideoCaptureProperties::FrameWidth => self.width as f64,
            VideoCaptureProperties::FrameHeight => self.height as f64,
            VideoCaptureProperties::Fps => self.fps,
            VideoCaptureProperties::Fourcc => self.fourcc as f64,
            VideoCaptureProperties::FrameCount => self.frame_count as f64,
            VideoCaptureProperties::ConvertRgb => 1.0,
            _ => 0.0,
        }
    }

    /// Set a capture property, mirroring `cv::VideoCapture::set`.
    ///
    /// Only [`VideoCaptureProperties::PosFrames`] is supported: it seeks to
    /// the given 0-based frame index (clamped to the valid range). Other
    /// properties return `Ok(false)` without changing the capture.
    pub fn set(&mut self, prop: VideoCaptureProperties, value: f64) -> CvResult<bool> {
        match prop {
            VideoCaptureProperties::PosFrames => {
                if !self.opened {
                    return Ok(false);
                }
                let target = (value.max(0.0) as usize).min(self.frame_count);
                match &mut self.inner {
                    CaptureInner::Images { cursor, .. } => *cursor = target,
                    CaptureInner::Mjpeg { cursor, .. } => *cursor = target,
                    CaptureInner::Empty => return Ok(false),
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Backend actually in use for this capture.
    pub fn backend(&self) -> VideoCaptureAPIs {
        self.backend
    }

    /// Source path or index this capture was opened from.
    pub fn source(&self) -> &str {
        &self.source
    }

    fn position_frames(&self) -> usize {
        match &self.inner {
            CaptureInner::Images { cursor, .. } => *cursor,
            CaptureInner::Mjpeg { cursor, .. } => *cursor,
            CaptureInner::Empty => 0,
        }
    }

    /// Open the image-sequence backend.
    fn open_images(filename: &str) -> CvResult<Self> {
        let (dir, prefix, ext) = split_sequence_path(filename)?;
        let entries = fs::read_dir(&dir).map_err(|e| {
            CvError::with_code(
                ErrorCode::NotFound,
                format!("cannot read directory '{}': {}", dir.display(), e),
            )
        })?;

        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| matches_sequence(p, &prefix, &ext))
            .collect();
        paths.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

        if paths.is_empty() {
            return Err(CvError::with_code(
                ErrorCode::NotFound,
                format!("no image frames matched sequence '{}'", filename),
            ));
        }

        let frame_count = paths.len();

        // Decode the first frame to learn dimensions and channel count.
        let first = fs::read(&paths[0]).map_err(|e| {
            CvError::with_code(
                ErrorCode::NotFound,
                format!("failed to read first frame: {}", e),
            )
        })?;
        let probe = decode_frame(&first)?;

        Ok(Self {
            opened: true,
            backend: VideoCaptureAPIs::Images,
            source: filename.to_string(),
            inner: CaptureInner::Images { paths, cursor: 0 },
            width: probe.cols() as u32,
            height: probe.rows() as u32,
            fps: 0.0,
            fourcc: 0,
            frame_count,
            channels: probe.channels(),
        })
    }

    /// Open the Motion-JPEG AVI backend.
    fn open_mjpeg(filename: &str) -> CvResult<Self> {
        let bytes = fs::read(filename).map_err(|e| {
            CvError::with_code(
                ErrorCode::NotFound,
                format!("failed to open video '{}': {}", filename, e),
            )
        })?;
        let avi: MjpegAvi = parse_mjpeg_avi(&bytes)?;

        let mut width = avi.width;
        let mut height = avi.height;
        let mut channels = 0usize;
        if let Some(first) = avi.frames.first() {
            let probe = decode_frame(first)?;
            if width == 0 {
                width = probe.cols() as u32;
            }
            if height == 0 {
                height = probe.rows() as u32;
            }
            channels = probe.channels();
        }

        Ok(Self {
            opened: true,
            backend: VideoCaptureAPIs::OpencvMjpeg,
            source: filename.to_string(),
            inner: CaptureInner::Mjpeg {
                frames: avi.frames,
                cursor: 0,
            },
            width,
            height,
            fps: avi.fps,
            fourcc: crate::fourcc(b'M', b'J', b'P', b'G'),
            frame_count: avi.frame_count,
            channels,
        })
    }
}

impl Default for VideoCapture {
    fn default() -> Self {
        Self::new()
    }
}

/// Infer the backend for a path when `api` is `CAP_ANY`.
fn detect_file_backend(filename: &str) -> VideoCaptureAPIs {
    let ext = Path::new(filename)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    if matches!(ext.as_str(), "avi" | "mjpeg" | "mjpg") {
        VideoCaptureAPIs::OpencvMjpeg
    } else {
        VideoCaptureAPIs::Images
    }
}

/// Split a sequence path into directory, filename prefix and extension.
///
/// Supports a `%0Nd` placeholder (e.g. `frames/frame_%06d.png`) and a plain
/// numbered prefix (e.g. `frames/frame_000001.png`).
fn split_sequence_path(filename: &str) -> CvResult<(PathBuf, String, String)> {
    let path = Path::new(filename);

    // Placeholder form: `prefix/%06d.suffix`.
    if let Some(percent) = filename.find('%') {
        let after = &filename[percent..];
        let digit = after.find('d').unwrap_or(after.len());
        let prefix = filename[..percent].to_string();
        let suffix = after[digit + 1..].to_string();
        let (dir, prefix_name) = split_dir_prefix(&prefix);
        let ext = suffix.trim_start_matches('.').to_string();
        return Ok((dir, prefix_name, ext));
    }

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    if IMAGE_EXTS.contains(&ext.as_str()) {
        let (dir, prefix_name) = split_dir_prefix(filename);
        return Ok((dir, prefix_name, ext));
    }

    // Bare directory: collect every recognized image inside.
    Ok((path.to_path_buf(), String::new(), String::new()))
}

/// Split a path into its parent directory and the file-name stem prefix.
fn split_dir_prefix(path: &str) -> (PathBuf, String) {
    let p = Path::new(path);
    let dir = p.parent().map(|d| d.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));
    let prefix = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    (dir, prefix)
}

/// Whether a candidate file matches the sequence prefix and extension.
fn matches_sequence(path: &Path, prefix: &str, ext: &str) -> bool {
    let name = match path.file_name().and_then(|s| s.to_str()) {
        Some(n) => n,
        None => return false,
    };

    if !ext.is_empty() {
        let expected = format!(".{}", ext);
        if !name.ends_with(&expected) {
            return false;
        }
    }
    if !prefix.is_empty() && !name.starts_with(prefix) {
        return false;
    }

    // Between prefix and extension the remainder should be a zero-padded
    // number, when both are present.
    if !prefix.is_empty() && !ext.is_empty() {
        let expected = format!(".{}", ext);
        let middle = &name[prefix.len()..name.len() - expected.len()];
        if !middle.chars().all(|c| c.is_ascii_digit()) {
            return false;
        }
    }
    true
}
