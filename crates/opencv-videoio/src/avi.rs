//! Minimal Motion-JPEG AVI (RIFF) container parser and writer.
//!
//! This module implements only the subset of the AVI RIFF layout needed by the
//! pure-Rust video backends: one `vids` stream compressed with the `MJPG`
//! fourcc, one `00dc` data chunk per frame. No other codecs or index chunks
//! are supported.

use opencv_core::{CvError, CvResult, ErrorCode};

/// Decoded contents of a Motion-JPEG AVI file.
#[derive(Debug, Clone)]
pub struct MjpegAvi {
    /// Embedded JPEG frames, in playback order.
    pub frames: Vec<Vec<u8>>,
    /// Frame width reported by the AVI main header (0 when unknown).
    pub width: u32,
    /// Frame height reported by the AVI main header (0 when unknown).
    pub height: u32,
    /// Frame rate reported by the AVI main header (0 when unknown).
    pub fps: f64,
    /// Number of frames reported by the AVI main header.
    pub frame_count: usize,
}

fn read_u32_le(data: &[u8], off: usize) -> Option<u32> {
    data.get(off..off + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn fourcc(data: &[u8], off: usize) -> Option<[u8; 4]> {
    data.get(off..off + 4)
        .map(|b| [b[0], b[1], b[2], b[3]])
}

/// Parse a Motion-JPEG AVI container.
///
/// If the buffer does not start with a `RIFF`/`AVI ` header, it is treated as a
/// raw single-frame JPEG stream.
///
/// # Errors
/// Returns [`ErrorCode::NotFound`] when the buffer is empty or the RIFF header
/// is malformed.
pub fn parse_mjpeg_avi(data: &[u8]) -> CvResult<MjpegAvi> {
    if data.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::NotFound,
            "empty video buffer",
        ));
    }

    let is_riff = data.len() >= 12
        && &data[0..4] == b"RIFF"
        && &data[8..12] == b"AVI ";
    if !is_riff {
        return Ok(MjpegAvi {
            frames: vec![data.to_vec()],
            width: 0,
            height: 0,
            fps: 0.0,
            frame_count: 1,
        });
    }

    let riff_size = read_u32_le(data, 4).unwrap_or(0) as usize;
    let riff_end = (12 + riff_size).min(data.len());

    let mut width = 0u32;
    let mut height = 0u32;
    let mut fps = 0.0f64;
    let mut total_frames = 0usize;
    let mut frames: Vec<Vec<u8>> = Vec::new();

    let mut off = 12usize;
    while off + 8 <= riff_end {
        let tag = match fourcc(data, off) {
            Some(t) => t,
            None => break,
        };
        let size = match read_u32_le(data, off + 4) {
            Some(s) => s as usize,
            None => break,
        };
        let payload = off + 8;
        let payload_end = payload + size;
        if payload_end > riff_end {
            break;
        }

        if &tag == b"LIST" {
            let list_type = fourcc(data, payload).unwrap_or([0; 4]);
            let inner_start = payload + 4;
            if &list_type == b"movi" {
                collect_movi(data, inner_start, payload_end, &mut frames);
            } else if &list_type == b"hdrl" {
                parse_hdrl(data, inner_start, payload_end, &mut width, &mut height, &mut fps, &mut total_frames);
            }
        }

        // Chunks are word-aligned: a one-byte pad follows an odd-sized payload.
        off = payload_end + (size & 1);
    }

    if frames.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::NotFound,
            "no video data chunks found in AVI",
        ));
    }

    Ok(MjpegAvi {
        frame_count: if total_frames > 0 { total_frames } else { frames.len() },
        frames,
        width,
        height,
        fps,
    })
}

/// Walk the `movi` list and collect `00dc`/`01dc` video chunks.
fn collect_movi(
    data: &[u8],
    mut off: usize,
    end: usize,
    frames: &mut Vec<Vec<u8>>,
) {
    while off + 8 <= end {
        let tag = match fourcc(data, off) {
            Some(t) => t,
            None => break,
        };
        let size = match read_u32_le(data, off + 4) {
            Some(s) => s as usize,
            None => break,
        };
        let payload = off + 8;
        let payload_end = payload + size;
        if payload_end > end {
            break;
        }

        let is_video = tag[2] == b'd' && tag[3] == b'c' && (tag[0] == b'0' || tag[0] == b'1');
        if is_video && size > 0 {
            // The size field counts the JPEG bytes only; the optional alignment
            // pad byte lives after the payload and is skipped by the offset walk.
            frames.push(data[payload..payload_end].to_vec());
        }

        off = payload_end + (size & 1);
    }
}

/// Parse the `hdrl` list for main-header timing and dimensions.
#[allow(clippy::too_many_arguments)]
fn parse_hdrl(
    data: &[u8],
    mut off: usize,
    end: usize,
    width: &mut u32,
    height: &mut u32,
    fps: &mut f64,
    total_frames: &mut usize,
) {
    while off + 8 <= end {
        let tag = match fourcc(data, off) {
            Some(t) => t,
            None => break,
        };
        let size = match read_u32_le(data, off + 4) {
            Some(s) => s as usize,
            None => break,
        };
        let payload = off + 8;
        let payload_end = payload + size;
        if payload_end > end {
            break;
        }

        if &tag == b"avih" && size >= 40 {
            let microsec_per_frame = read_u32_le(data, payload).unwrap_or(0);
            *total_frames = read_u32_le(data, payload + 16).unwrap_or(0) as usize;
            *width = read_u32_le(data, payload + 32).unwrap_or(0);
            *height = read_u32_le(data, payload + 36).unwrap_or(0);
            if microsec_per_frame > 0 {
                *fps = 1_000_000.0 / microsec_per_frame as f64;
            }
        }

        off = payload_end + (size & 1);
    }
}

/// Append a fourcc tag, a little-endian u32 size and a payload to a buffer,
/// adding the mandatory word-alignment pad byte.
fn append_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(tag);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() & 1 == 1 {
        out.push(0);
    }
}

/// Append a `LIST` chunk wrapping the already-built sub-chunks.
fn append_list(out: &mut Vec<u8>, list_type: &[u8; 4], body: &[u8]) {
    let mut payload = Vec::with_capacity(4 + body.len());
    payload.extend_from_slice(list_type);
    payload.extend_from_slice(body);
    append_chunk(out, b"LIST", &payload);
}

/// Build a minimal valid Motion-JPEG AVI container around the given JPEG frames.
///
/// The resulting file contains one `vids` stream (`MJPG` handler), a main AVI
/// header, a stream header and a `BITMAPINFOHEADER`, and one `00dc` chunk per
/// frame in the `movi` list.
pub fn build_mjpeg_avi(fps: f64, width: u32, height: u32, frames: &[Vec<u8>]) -> Vec<u8> {
    let frame_count = frames.len() as u32;
    let fps = fps.max(0.001);
    let microsec_per_frame = (1_000_000.0 / fps).round().clamp(1.0, f64::MAX) as u32;
    let rate = fps.round().clamp(1.0, f64::MAX) as u32;

    // ---- avih: AVIMAINHEADER, 11 u32 values ----
    let mut avih = Vec::with_capacity(56);
    avih.extend_from_slice(&microsec_per_frame.to_le_bytes()); // dwMicroSecPerFrame
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwMaxBytesPerSec
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwPaddingGranularity
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwFlags
    avih.extend_from_slice(&frame_count.to_le_bytes()); // dwTotalFrames
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwInitialFrames
    avih.extend_from_slice(&1u32.to_le_bytes()); // dwStreams
    avih.extend_from_slice(&0u32.to_le_bytes()); // dwSuggestedBufferSize
    avih.extend_from_slice(&width.to_le_bytes()); // dwWidth
    avih.extend_from_slice(&height.to_le_bytes()); // dwHeight
    avih.extend_from_slice(&[0u8; 16]); // dwReserved[4]

    // ---- strh: AVISTREAMHEADER ----
    let mut strh = Vec::with_capacity(56);
    strh.extend_from_slice(b"vids"); // fccType
    strh.extend_from_slice(b"MJPG"); // fccHandler
    strh.extend_from_slice(&0u32.to_le_bytes()); // dwFlags
    strh.extend_from_slice(&0u16.to_le_bytes()); // wPriority
    strh.extend_from_slice(&0u16.to_le_bytes()); // wLanguage
    strh.extend_from_slice(&0u32.to_le_bytes()); // dwInitialFrames
    strh.extend_from_slice(&1u32.to_le_bytes()); // dwScale
    strh.extend_from_slice(&rate.to_le_bytes()); // dwRate
    strh.extend_from_slice(&0u32.to_le_bytes()); // dwStart
    strh.extend_from_slice(&frame_count.to_le_bytes()); // dwLength
    strh.extend_from_slice(&0u32.to_le_bytes()); // dwSuggestedBufferSize
    strh.extend_from_slice(&(-1i32).to_le_bytes()); // dwQuality
    strh.extend_from_slice(&0u32.to_le_bytes()); // dwFrameSize
    strh.extend_from_slice(&0i16.to_le_bytes()); // rcFrame.left
    strh.extend_from_slice(&0i16.to_le_bytes()); // rcFrame.top
    strh.extend_from_slice(&(width as i16).to_le_bytes()); // rcFrame.right
    strh.extend_from_slice(&(height as i16).to_le_bytes()); // rcFrame.bottom

    // ---- strf: BITMAPINFOHEADER ----
    let mut strf = Vec::with_capacity(40);
    strf.extend_from_slice(&40u32.to_le_bytes()); // biSize
    strf.extend_from_slice(&(width as i32).to_le_bytes()); // biWidth
    strf.extend_from_slice(&(height as i32).to_le_bytes()); // biHeight
    strf.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    strf.extend_from_slice(&24u16.to_le_bytes()); // biBitCount
    strf.extend_from_slice(b"MJPG"); // biCompression
    strf.extend_from_slice(&0u32.to_le_bytes()); // biSizeImage
    strf.extend_from_slice(&0i32.to_le_bytes()); // biXPelsPerMeter
    strf.extend_from_slice(&0i32.to_le_bytes()); // biYPelsPerMeter
    strf.extend_from_slice(&0u32.to_le_bytes()); // biClrUsed
    strf.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant

    let mut strl_body = Vec::new();
    append_chunk(&mut strl_body, b"strh", &strh);
    append_chunk(&mut strl_body, b"strf", &strf);

    let mut hdrl_body = Vec::new();
    append_chunk(&mut hdrl_body, b"avih", &avih);
    append_list(&mut hdrl_body, b"strl", &strl_body);

    let mut movi_body = Vec::new();
    for frame in frames {
        append_chunk(&mut movi_body, b"00dc", frame);
    }

    let mut avi = Vec::new();
    let mut riff_body = Vec::new();
    append_list(&mut riff_body, b"hdrl", &hdrl_body);
    append_list(&mut riff_body, b"movi", &movi_body);

    avi.extend_from_slice(b"RIFF");
    avi.extend_from_slice(&(riff_body.len() as u32).to_le_bytes());
    avi.extend_from_slice(b"AVI ");
    avi.extend_from_slice(&riff_body);
    avi
}
