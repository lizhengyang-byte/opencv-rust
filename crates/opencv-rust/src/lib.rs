//! # opencv-rust
//!
//! A pure-Rust computer vision library with a high-fidelity, OpenCV-compatible API.
//!
//! This umbrella crate re-exports the public API of every module crate:
//!
//! * [`opencv_core`] — matrices, scalar types and fundamental operations
//! * [`opencv_imgproc`] — color, filtering, geometry, drawing, morphology and contours
//! * [`opencv_imgcodecs`] — image file reading and writing
//! * [`opencv_videoio`] — image-sequence and MJPEG-AVI capture and writing
//! * [`opencv_highgui`] — headless window / trackbar registry
//! * [`opencv_video`] — optical flow, background subtraction, tracking, Kalman
//! * [`opencv_objdetect`] — HOG, cascade classifiers and QR detection
//! * [`opencv_features2d`] — ORB features, descriptors and matching
//! * [`opencv_calib3d`] — multi-view geometry and camera calibration
//! * [`opencv_photo`] — inpainting, seamless cloning and denoising
//! * [`opencv_ml`] — machine learning (SVM, k-NN, Bayes, trees, logistic regression)
//! * [`opencv_flann`] — approximate nearest-neighbour indexes
//! * [`opencv_stitching`] — panorama stitching
//! * [`opencv_dnn`] — a JSON-described neural network runtime
//!
//! ```no_run
//! use opencv_rust::prelude::*;
//! use opencv_rust::{imread, imwrite, ImreadModes, cvt_color, ColorConversion};
//!
//! # fn main() -> opencv_rust::CvResult<()> {
//! let img = imread("input.jpg", ImreadModes::Color)?;
//! let gray = cvt_color(&img, ColorConversion::BGR2GRAY)?;
//! imwrite("gray.png", &gray)?;
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]

pub use opencv_calib3d::*;
pub use opencv_core::*;
pub use opencv_dnn::*;
pub use opencv_features2d::*;
pub use opencv_flann::*;
pub use opencv_highgui::*;
pub use opencv_imgcodecs::*;
pub use opencv_imgproc::*;
pub use opencv_ml::*;
pub use opencv_objdetect::*;
pub use opencv_photo::*;
pub use opencv_stitching::*;
pub use opencv_video::*;
pub use opencv_videoio::*;

/// Convenient re-exports of the most commonly used items.
pub mod prelude {
    pub use crate::{
        CvError, CvResult, ImreadModes, KeyPoint, Mat, Point, Point2f, Point2i, Rect, Rect2i,
        RotatedRect, Scalar, ScalarVal, Size, Size2f, Size2i, TermCriteria,
    };
}

/// Return the crate version string (the workspace `0.1.x` release).
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
