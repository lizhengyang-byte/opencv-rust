//! # opencv-objdetect
//!
//! Pure-Rust port of OpenCV's `objdetect` module, built on [`opencv_core`]
//! types (`Mat`, `Point`, `Size`, `Rect`).
//!
//! ## Provided detectors
//!
//! * [`HOGDescriptor`] — Histogram-of-Oriented-Gradients descriptor and
//!   linear-SVM sliding-window / multi-scale detector (ported from
//!   `modules/objdetect/src/hog.cpp`).
//! * [`CascadeClassifier`] — Haar-like boosted cascade detector, with a JSON
//!   model format documented on [`CascadeModel`] (ported from
//!   `modules/objdetect/src/haar.cpp` and `cascadedetect.cpp`).
//! * [`QRCodeDetector`] — finder-pattern detection plus a limited Version 1
//!   byte-mode payload decoder (ported from `modules/objdetect/src/qrcode.cpp`).
//! * [`group_rectangles`] — overlapping-window grouping used by the cascade
//!   and HOG detectors.
//!
//! ## Honest limitations
//!
//! * The full OpenCV `<opencv_storage>` XML cascade parser is **not**
//!   included; cascade models use the JSON format described on
//!   [`CascadeModel`].
//! * The Haar evaluator omits OpenCV's area-contrast and per-window variance
//!   normalization; thresholds must be calibrated accordingly.
//! * The QR decoder supports Version 1, byte mode only; Reed-Solomon parity
//!   is not verified.
//! * HOG spatial bilinear vote interpolation and Gaussian windowing are
//!   accepted as parameters but not applied in this port.

#![warn(missing_docs)]

mod cascade;
mod group;
mod haar;
mod hog;
mod json;
mod qr;

pub use cascade::{
    CascadeClassifier, CASCADE_DO_CANNY_PRUNING, CASCADE_DO_ROUGH_SEARCH,
    CASCADE_FIND_BIGGEST_OBJECT, CASCADE_SCALE_IMAGE,
};
pub use group::group_rectangles;
pub use haar::{
    CascadeModel, CascadeStage, HaarFeature, HaarFeatureType, HaarRect, Stump,
};
pub use hog::{DescriptorStorageFormat, HOGDetection, HOGDescriptor};
pub use qr::QRCodeDetector;

use opencv_core::{Point, Rect};

/// Per-region-of-interest detection state, matching `cv::DetectionROI`.
///
/// Used to carry a pyramid scale, candidate window locations and the
/// processed ROI for a detection pass.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DetectionROI {
    /// Pyramid scale this ROI was processed at.
    pub scale: f64,
    /// Candidate window locations inside the ROI.
    pub locations: Vec<Point<i32>>,
    /// Processed region of interest.
    pub roi: Rect<i32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_roi_default_is_empty() {
        let roi = DetectionROI::default();
        assert_eq!(roi.scale, 0.0);
        assert!(roi.locations.is_empty());
        assert!(roi.roi.empty());
    }

    #[test]
    fn enum_codes_match_opencv() {
        assert_eq!(DescriptorStorageFormat::ColByCol as i32, 0);
        assert_eq!(DescriptorStorageFormat::RowByRow as i32, 1);
        assert_eq!(HaarFeatureType::Edge as i32, 0);
        assert_eq!(HaarFeatureType::Line as i32, 1);
        assert_eq!(HaarFeatureType::FourRect as i32, 2);
    }
}
