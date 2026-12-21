//! # opencv-video
//!
//! Pure-Rust port of the OpenCV `video` module.
//!
//! This crate mirrors the C++ API of `opencv2/video.hpp` and provides:
//!
//! * [`calc_optical_flow_pyr_lk`] — pyramidal Lucas-Kanade sparse optical flow
//! * [`calc_optical_flow_farneback`] — Farneback dense optical flow
//! * [`BackgroundSubtractorMOG2`] and [`BackgroundSubtractorKNN`] — adaptive
//!   background/foreground segmentation
//! * [`mean_shift`] and [`cam_shift`] — object tracking on probability maps
//! * [`KalmanFilter`] — linear recursive state estimation
//!
//! Matrix and geometry types are reused from [`opencv_core`].

#![warn(missing_docs)]

pub mod bgfg;
pub mod camshift;
pub mod farneback;
pub mod geometry;
pub mod kalman;
pub mod lk;

pub use bgfg::{BackgroundSubtractorKNN, BackgroundSubtractorMOG2};
pub use camshift::{cam_shift, mean_shift};
pub use farneback::calc_optical_flow_farneback;
pub use geometry::RotatedRect;
pub use kalman::KalmanFilter;
pub use lk::{calc_optical_flow_pyr_lk, OpticalFlowPyrLKFlags};

/// Commonly used items, re-exported for convenience.
pub mod prelude {
    pub use crate::{
        calc_optical_flow_farneback, calc_optical_flow_pyr_lk, BackgroundSubtractorKNN,
        BackgroundSubtractorMOG2, KalmanFilter, RotatedRect,
    };
}
