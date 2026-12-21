//! Integration-style tests for the pure-Rust videoio backends.

use crate::{
    fourcc, VideoCapture, VideoCaptureAPIs, VideoCaptureProperties, VideoWriter,
    VideoWriterProperties,
};
use opencv_core::{ErrorCode, Mat, Size};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Create a fresh unique directory under the system temp dir.
fn temp_dir(label: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("videoio-{}-{}-{}", label, std::process::id(), n));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Build a three-channel BGR gradient frame with a per-channel offset.
fn sample_bgr(rows: usize, cols: usize, seed: u8) -> Mat<u8> {
    Mat::from_fn(rows, cols, 3, |r, c, ch| {
        ((seed as usize + r * 7 + c * 3 + ch * 31) % 256) as u8
    })
}

/// Build a single-channel grayscale frame.
fn sample_gray(rows: usize, cols: usize, seed: u8) -> Mat<u8> {
    Mat::from_fn(rows, cols, 1, |r, c, _| ((seed as usize + r * 11 + c * 5) % 256) as u8)
}

#[test]
fn fourcc_matches_opencv_layout() {
    let code = fourcc(b'M', b'J', b'P', b'G');
    assert_eq!(code, 0x4750_4A4D_i32);
    assert_eq!(code & 0xFF, b'M' as i32);
    assert_eq!((code >> 8) & 0xFF, b'J' as i32);
    assert_eq!((code >> 16) & 0xFF, b'P' as i32);
    assert_eq!((code >> 24) & 0xFF, b'G' as i32);
}

#[test]
fn image_sequence_roundtrip_is_lossless() {
    let dir = temp_dir("imgseq");
    let frames = [
        sample_bgr(3, 4, 1),
        sample_bgr(3, 4, 40),
        sample_bgr(3, 4, 90),
    ];

    let mut writer = VideoWriter::open(
        dir.to_str().unwrap(),
        0,
        10.0,
        Size::new(4, 3),
        true,
    )
    .expect("open writer");
    for frame in &frames {
        writer.write(frame).expect("write frame");
    }
    writer.release().expect("release writer");

    let on_disk: Vec<_> = fs::read_dir(&dir)
        .expect("read dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(on_disk.len(), 3);
    assert!(on_disk.iter().any(|n| n == "frame_000001.png"));
    assert!(on_disk.iter().any(|n| n == "frame_000002.png"));
    assert!(on_disk.iter().any(|n| n == "frame_000003.png"));

    let mut cap = VideoCapture::open_file(dir.to_str().unwrap(), VideoCaptureAPIs::Images)
        .expect("open capture");
    assert!(cap.is_opened());
    assert_eq!(cap.backend(), VideoCaptureAPIs::Images);
    assert_eq!(cap.get(VideoCaptureProperties::FrameWidth), 4.0);
    assert_eq!(cap.get(VideoCaptureProperties::FrameHeight), 3.0);
    assert_eq!(cap.get(VideoCaptureProperties::FrameCount), 3.0);

    for expected in &frames {
        let decoded = cap.read_frame().expect("decode").expect("frame present");
        assert_eq!(decoded.rows(), expected.rows());
        assert_eq!(decoded.cols(), expected.cols());
        assert_eq!(decoded.channels(), expected.channels());
        assert_eq!(decoded.as_slice(), expected.as_slice());
    }
    assert!(cap.read_frame().expect("eof read").is_none());

    // Seek back to the second frame and verify the `read` destination API.
    assert!(cap
        .set(VideoCaptureProperties::PosFrames, 1.0)
        .expect("seek"));
    assert_eq!(cap.get(VideoCaptureProperties::PosFrames), 1.0);
    let mut dst = Mat::<u8>::zeros(3, 4, 3);
    assert!(cap.read(&mut dst).expect("read into dst"));
    assert_eq!(dst.as_slice(), frames[1].as_slice());
}

#[test]
fn mjpeg_avi_roundtrip() {
    let dir = temp_dir("avi");
    let file = dir.join("clip.avi");
    let fourcc_mjpg = fourcc(b'M', b'J', b'P', b'G');
    let frames = [sample_bgr(4, 5, 5), sample_bgr(4, 5, 70)];

    let mut writer = VideoWriter::open(
        file.to_str().unwrap(),
        fourcc_mjpg,
        10.0,
        Size::new(5, 4),
        true,
    )
    .expect("open avi writer");
    writer
        .set(VideoWriterProperties::Quality, 95.0)
        .expect("set quality");
    for frame in &frames {
        writer.write(frame).expect("write frame");
    }
    writer.release().expect("release writer");

    let bytes = fs::read(&file).expect("read avi");
    assert!(&bytes[0..4] == b"RIFF");
    assert!(&bytes[8..12] == b"AVI ");
    assert!(bytes.windows(4).any(|w| w == b"MJPG"));
    assert!(bytes.windows(4).any(|w| w == b"00dc"));

    let mut cap = VideoCapture::open_file(file.to_str().unwrap(), VideoCaptureAPIs::OpencvMjpeg)
        .expect("open avi capture");
    assert!(cap.is_opened());
    assert_eq!(cap.backend(), VideoCaptureAPIs::OpencvMjpeg);
    assert_eq!(cap.get(VideoCaptureProperties::FrameWidth), 5.0);
    assert_eq!(cap.get(VideoCaptureProperties::FrameHeight), 4.0);
    assert_eq!(cap.get(VideoCaptureProperties::FrameCount), 2.0);
    assert!((cap.get(VideoCaptureProperties::Fps) - 10.0).abs() < 0.5);
    assert_eq!(cap.get(VideoCaptureProperties::Fourcc), fourcc_mjpg as f64);

    for expected in &frames {
        let decoded = cap.read_frame().expect("decode").expect("frame present");
        assert_eq!(decoded.rows(), expected.rows());
        assert_eq!(decoded.cols(), expected.cols());
        assert_eq!(decoded.channels(), expected.channels());
        let max_diff = decoded
            .as_slice()
            .iter()
            .zip(expected.as_slice())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(max_diff <= 16, "JPEG max pixel diff {}", max_diff);
    }
    assert!(cap.read_frame().expect("eof read").is_none());
}

#[test]
fn camera_index_is_not_implemented() {
    let err = VideoCapture::open_index(0, VideoCaptureAPIs::Any).expect_err("camera fails");
    assert_eq!(err.code(), ErrorCode::NotImplemented);
}

#[test]
fn native_backends_are_not_implemented() {
    for api in [
        VideoCaptureAPIs::Gstreamer,
        VideoCaptureAPIs::Ffmpeg,
        VideoCaptureAPIs::Dshow,
    ] {
        let err = VideoCapture::open_file("dummy", api).expect_err("backend fails");
        assert_eq!(err.code(), ErrorCode::NotImplemented);
    }
}

#[test]
fn writer_properties_roundtrip() {
    let dir = temp_dir("props");
    let mut writer = VideoWriter::open(
        dir.to_str().unwrap(),
        fourcc(b'M', b'J', b'P', b'G'),
        25.0,
        Size::new(2, 2),
        true,
    )
    .expect("open writer");

    assert!(writer
        .set(VideoWriterProperties::Quality, 80.0)
        .expect("set quality"));
    assert_eq!(writer.get(VideoWriterProperties::Quality), 80.0);
    assert!(writer
        .set(VideoWriterProperties::Nstripes, 4.0)
        .expect("set nstripes"));
    assert_eq!(writer.get(VideoWriterProperties::Nstripes), 4.0);
    assert_eq!(writer.get(VideoWriterProperties::IsColor), 1.0);
    assert!(!writer
        .set(VideoWriterProperties::IsColor, 0.0)
        .expect("is_color set"));
    writer.release().expect("release");
}

#[test]
fn grayscale_image_sequence_roundtrip() {
    let dir = temp_dir("gray");
    let frame = sample_gray(3, 3, 12);

    let mut writer = VideoWriter::open(
        dir.to_str().unwrap(),
        0,
        10.0,
        Size::new(3, 3),
        false,
    )
    .expect("open gray writer");
    writer.write(&frame).expect("write gray frame");
    writer.release().expect("release writer");

    let mut cap = VideoCapture::open_file(dir.to_str().unwrap(), VideoCaptureAPIs::Images)
        .expect("open gray capture");
    let decoded = cap.read_frame().expect("decode").expect("frame present");
    assert_eq!(decoded.channels(), 1);
    assert_eq!(decoded.rows(), 3);
    assert_eq!(decoded.cols(), 3);
    assert_eq!(decoded.as_slice(), frame.as_slice());
}
