//! # opencv-rust
//!
//! A pure-Rust computer vision library with an OpenCV-style API.
//!
//! This umbrella crate re-exports the public API of every module crate:
//!
//! * [`opencv_core`] — matrices, scalar types and fundamental operations
//! * [`opencv_imgproc`] — color, filtering, geometry, morphology and contours
//! * [`opencv_imgcodecs`] — image file reading and writing
//! * [`opencv_features2d`] — ORB features and matching
//! * [`opencv_calib3d`] — multi-view geometry and camera calibration
//! * [`opencv_photo`] — computational photography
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
pub use opencv_features2d::*;
pub use opencv_imgcodecs::*;
pub use opencv_imgproc::*;
pub use opencv_photo::*;

/// Convenient re-exports of the most commonly used items.
pub mod prelude {
    pub use crate::{
        CvError, CvResult, ImreadModes, KeyPoint, Mat, Point, Point2f, Point2i, Rect, Scalar,
        ScalarVal, Size,
    };
}

/// Return the crate version string (the workspace `0.1.x` release).
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
