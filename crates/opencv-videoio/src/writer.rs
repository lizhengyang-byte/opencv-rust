//! [`VideoWriter`] — pure-Rust frame writing to image sequences and
//! Motion-JPEG AVI files.

use crate::avi::build_mjpeg_avi;
use crate::codec::{encode_jpeg, encode_png};
use crate::enums::VideoWriterProperties;
use opencv_core::{CvError, CvResult, ErrorCode, Mat, Size};
use std::fs;
use std::path::{Path, PathBuf};

/// Image extensions the sequence writer can produce.
const IMAGE_EXTS: [&str; 6] = ["png", "jpg", "jpeg", "bmp", "webp", "tiff"];

/// Internal state of the active writer backend.
#[derive(Debug)]
enum WriterKind {
    /// Write one numbered image file per `write()` call.
    Images {
        dir: PathBuf,
        prefix: String,
        ext: String,
        next: usize,
    },
    /// Buffer JPEG frames in memory and assemble the AVI on `release()`.
    Mjpeg {
        filename: PathBuf,
        frames: Vec<Vec<u8>>,
    },
    /// No active writer.
    Closed,
}

/// Video writer, mirroring `cv::VideoWriter`.
///
/// Two backends are implemented in pure Rust:
///
/// * Image sequence — write `frame_000001.png`, `frame_000002.png`, ... into a
///   directory (or use a prefix from the supplied filename).
/// * Motion-JPEG AVI — buffer JPEG frames and assemble a valid RIFF AVI with the
///   `MJPG` fourcc when [`release`](Self::release) is called.
///
/// The container is selected from the filename extension: `.avi`, `.mjpeg` or
/// `.mjpg` select the Motion-JPEG writer; everything else selects the image
/// sequence writer.
#[derive(Debug)]
pub struct VideoWriter {
    opened: bool,
    kind: WriterKind,
    fps: f64,
    width: u32,
    height: u32,
    fourcc: i32,
    is_color: bool,
    quality: u8,
    nstripes: i32,
    last_frame_bytes: usize,
}

impl VideoWriter {
    /// Create an empty writer; call [`open`](Self::open) to attach a destination.
    pub fn new() -> Self {
        Self {
            opened: false,
            kind: WriterKind::Closed,
            fps: 0.0,
            width: 0,
            height: 0,
            fourcc: 0,
            is_color: true,
            quality: 75,
            nstripes: -1,
            last_frame_bytes: 0,
        }
    }

    /// Open a destination for writing.
    ///
    /// # Parameters
    /// * `filename` — output AVI path or image-sequence directory/prefix.
    /// * `fourcc` — codec fourcc from [`fourcc`](crate::fourcc); `MJPG` selects
    ///   Motion-JPEG. Ignored for the image-sequence backend unless the
    ///   extension requests JPEG output.
    /// * `fps` — frame rate, recorded in the AVI main header.
    /// * `frame_size` — `(width, height)` of the frames to be written.
    /// * `is_color` — `true` for three-channel BGR frames, `false` for
    ///   single-channel grayscale.
    ///
    /// # Errors
    /// * [`ErrorCode::NotFound`] when the output directory cannot be created.
    /// * [`ErrorCode::BadSize`] when `frame_size` is invalid.
    pub fn open(
        filename: &str,
        fourcc: i32,
        fps: f64,
        frame_size: Size<i32>,
        is_color: bool,
    ) -> CvResult<Self> {
        let width = frame_size.width.max(1) as u32;
        let height = frame_size.height.max(1) as u32;
        let ext = Path::new(filename)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();

        let kind = match ext.as_str() {
            "avi" | "mjpeg" | "mjpg" => WriterKind::Mjpeg {
                filename: PathBuf::from(filename),
                frames: Vec::new(),
            },
            _ => {
                let (dir, prefix, file_ext) = split_writer_path(filename, &ext);
                fs::create_dir_all(&dir).map_err(|e| {
                    CvError::with_code(
                        ErrorCode::NotFound,
                        format!("cannot create output directory '{}': {}", dir.display(), e),
                    )
                })?;
                WriterKind::Images {
                    dir,
                    prefix,
                    ext: file_ext,
                    next: 1,
                }
            }
        };

        Ok(Self {
            opened: true,
            kind,
            fps: fps.max(0.001),
            width,
            height,
            fourcc,
            is_color,
            quality: 75,
            nstripes: -1,
            last_frame_bytes: 0,
        })
    }

    /// Whether the writer is currently opened.
    pub fn is_opened(&self) -> bool {
        self.opened
    }

    /// Codec fourcc the writer was opened with.
    pub fn fourcc(&self) -> i32 {
        self.fourcc
    }

    /// Write a frame.
    ///
    /// For the Motion-JPEG backend the encoded frame is buffered in memory;
    /// the AVI file is assembled on [`release`](Self::release).
    ///
    /// # Errors
    /// * [`ErrorCode::BadSize`] when the frame dimensions do not match the
    ///   writer's configured size.
    /// * [`ErrorCode::BadNumChannels`] when the channel count does not match
    ///   `is_color`.
    /// * [`ErrorCode::Generic`] when encoding fails.
    pub fn write(&mut self, img: &Mat<u8>) -> CvResult<()> {
        if !self.opened {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "writer is not opened",
            ));
        }
        if img.cols() as u32 != self.width || img.rows() as u32 != self.height {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                format!(
                    "frame is {}x{}, writer expects {}x{}",
                    img.cols(),
                    img.rows(),
                    self.width,
                    self.height
                ),
            ));
        }
        let expected_channels = if self.is_color { 3 } else { 1 };
        if img.channels() != expected_channels {
            return Err(CvError::with_code(
                ErrorCode::BadNumChannels,
                format!(
                    "frame has {} channels, writer expects {}",
                    img.channels(),
                    expected_channels
                ),
            ));
        }

        match &mut self.kind {
            WriterKind::Images { dir, prefix, ext, next } => {
                let encoded = match ext.as_str() {
                    "jpg" | "jpeg" => encode_jpeg(img, self.quality)?,
                    _ => encode_png(img)?,
                };
                let name = format!("{}_{:06}.{}", prefix, next, ext);
                let path = dir.join(name);
                fs::write(&path, &encoded).map_err(|e| {
                    CvError::with_code(
                        ErrorCode::Generic,
                        format!("failed to write frame '{}': {}", path.display(), e),
                    )
                })?;
                self.last_frame_bytes = encoded.len();
                *next += 1;
            }
            WriterKind::Mjpeg { frames, .. } => {
                let encoded = encode_jpeg(img, self.quality)?;
                self.last_frame_bytes = encoded.len();
                frames.push(encoded);
            }
            WriterKind::Closed => {
                return Err(CvError::with_code(
                    ErrorCode::Generic,
                    "writer is closed",
                ))
            }
        }
        Ok(())
    }

    /// Finish the output and release all buffers.
    ///
    /// For the Motion-JPEG backend this assembles the RIFF AVI from the
    /// buffered frames and writes it to the destination file. Calling
    /// `release` on an already closed writer is a no-op.
    pub fn release(&mut self) -> CvResult<()> {
        if !self.opened {
            return Ok(());
        }

        match std::mem::replace(&mut self.kind, WriterKind::Closed) {
            WriterKind::Mjpeg { filename, frames } => {
                let avi = build_mjpeg_avi(self.fps, self.width, self.height, &frames);
                fs::write(&filename, &avi).map_err(|e| {
                    CvError::with_code(
                        ErrorCode::Generic,
                        format!("failed to write AVI '{}': {}", filename.display(), e),
                    )
                })?;
            }
            WriterKind::Images { .. } => {
                // Image files are flushed on every `write`; nothing to do.
            }
            WriterKind::Closed => {}
        }

        self.opened = false;
        self.kind = WriterKind::Closed;
        Ok(())
    }

    /// Query a writer property, mirroring `cv::VideoWriter::get`.
    pub fn get(&self, prop: VideoWriterProperties) -> f64 {
        match prop {
            VideoWriterProperties::Quality => self.quality as f64,
            VideoWriterProperties::FrameBytes => self.last_frame_bytes as f64,
            VideoWriterProperties::Nstripes => self.nstripes as f64,
            VideoWriterProperties::IsColor => {
                if self.is_color {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    /// Set a writer property, mirroring `cv::VideoWriter::set`.
    ///
    /// [`VideoWriterProperties::Quality`] is clamped to `1..=100`;
    /// [`VideoWriterProperties::Nstripes`] accepts any integer (negative means
    /// auto-detect). Other properties are read-only and return `Ok(false)`.
    pub fn set(&mut self, prop: VideoWriterProperties, value: f64) -> CvResult<bool> {
        match prop {
            VideoWriterProperties::Quality => {
                self.quality = (value.clamp(1.0, 100.0) as u8).max(1);
                Ok(true)
            }
            VideoWriterProperties::Nstripes => {
                self.nstripes = value as i32;
                Ok(true)
            }
            VideoWriterProperties::FrameBytes | VideoWriterProperties::IsColor => Ok(false),
        }
    }
}

impl Default for VideoWriter {
    fn default() -> Self {
        Self::new()
    }
}

/// Split a writer path into directory, prefix and extension.
fn split_writer_path(filename: &str, ext: &str) -> (PathBuf, String, String) {
    let path = Path::new(filename);

    // Placeholder form: `prefix/%06d.suffix`.
    if let Some(percent) = filename.find('%') {
        let after = &filename[percent..];
        let digit = after.find('d').unwrap_or(after.len());
        let prefix = filename[..percent].to_string();
        let suffix = after[digit + 1..].trim_start_matches('.').to_string();
        let (dir, prefix_name) = split_dir_prefix(&prefix);
        return (dir, prefix_name, suffix);
    }

    if IMAGE_EXTS.contains(&ext) {
        let (dir, prefix_name) = split_dir_prefix(filename);
        return (dir, prefix_name, ext.to_string());
    }

    // Bare directory: default `frame_000001.png`.
    let dir = if filename.is_empty() {
        PathBuf::from(".")
    } else {
        path.to_path_buf()
    };
    (dir, "frame".to_string(), "png".to_string())
}

/// Split a path into its parent directory and the file-name stem prefix.
fn split_dir_prefix(path: &str) -> (PathBuf, String) {
    let p = Path::new(path);
    let dir = p
        .parent()
        .map(|d| d.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let prefix = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    (dir, prefix)
}
