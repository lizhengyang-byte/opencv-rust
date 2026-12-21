//! Haar cascade classifier, ported from
//! `modules/objdetect/src/cascadedetect.cpp`.
//!
//! [`CascadeClassifier`] wraps a [`CascadeModel`] and runs the multi-scale
//! sliding-window detection loop: the image is progressively shrunk, every
//! base-size window is evaluated against the cascade, accepted windows are
//! rescaled back to the input image and overlapping detections are merged with
//! [`crate::group_rectangles`].

use opencv_core::{CvError, CvResult, ErrorCode, Interpolation, Mat, Rect, Size};
use opencv_imgproc::{cvt_color, resize, ColorConversion};

use crate::haar::{integral_f64, CascadeModel};

/// Flag: apply Canny edge pruning before evaluation (accepted, not applied).
pub const CASCADE_DO_CANNY_PRUNING: i32 = 1;
/// Flag: scale the image rather than the detector window (this port always
/// scales the image).
pub const CASCADE_SCALE_IMAGE: i32 = 2;
/// Flag: return only the largest detected object.
pub const CASCADE_FIND_BIGGEST_OBJECT: i32 = 4;
/// Flag: use a rough search on early stages (accepted, not applied).
pub const CASCADE_DO_ROUGH_SEARCH: i32 = 8;

/// Multi-scale Haar cascade detector.
pub struct CascadeClassifier {
    model: CascadeModel,
}

impl CascadeClassifier {
    /// Wrap an in-memory model.
    pub fn new(model: CascadeModel) -> Self {
        Self { model }
    }

    /// Load a model from a JSON file (see [`CascadeModel`] for the format).
    pub fn load(path: &str) -> CvResult<Self> {
        Ok(Self {
            model: CascadeModel::load(path)?,
        })
    }

    /// Whether the model has no stages.
    pub fn empty(&self) -> bool {
        self.model.is_empty()
    }

    /// Access the underlying model.
    pub fn model(&self) -> &CascadeModel {
        &self.model
    }

    /// Detect objects in a grayscale (or BGR) image.
    ///
    /// # Arguments
    /// * `image` — 1- or 3-channel 8-bit image.
    /// * `objects` — output list, cleared and filled with accepted rectangles.
    /// * `scale_factor` — pyramid scale between levels (OpenCV default `1.1`).
    /// * `min_neighbors` — minimum merged-group size; groups smaller than this
    ///   are dropped. `0` keeps every accepted window without grouping.
    /// * `flags` — combination of `CASCADE_*` constants above. Only
    ///   [`CASCADE_FIND_BIGGEST_OBJECT`] is acted on in this port.
    /// * `min_size` — smallest window to consider; `(0, 0)` uses the model
    ///   base size.
    /// * `max_size` — largest window to consider; `(0, 0)` uses the image size.
    pub fn detect_multi_scale(
        &self,
        image: &Mat<u8>,
        objects: &mut Vec<Rect<i32>>,
        scale_factor: f64,
        min_neighbors: i32,
        flags: i32,
        min_size: Size<i32>,
        max_size: Size<i32>,
    ) -> CvResult<()> {
        objects.clear();
        if self.model.is_empty() {
            return Err(CvError::with_code(ErrorCode::NotFound, "cascade model is empty"));
        }
        if scale_factor <= 1.0 {
            return Err(CvError::with_code(
                ErrorCode::OutOfRange,
                "scale_factor must be greater than 1.0",
            ));
        }

        let gray: Mat<u8> = match image.channels() {
            1 => image.clone(),
            3 => cvt_color(image, ColorConversion::BGR2GRAY)?,
            ch => {
                return Err(CvError::with_code(
                    ErrorCode::BadNumChannels,
                    format!("cascade expects 1 or 3 channels, got {ch}"),
                ));
            }
        };

        let base = self.model.base_size;
        if base.width <= 0 || base.height <= 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "model base size is empty"));
        }
        let min_w = if min_size.width > 0 {
            min_size.width
        } else {
            base.width
        };
        let min_h = if min_size.height > 0 {
            min_size.height
        } else {
            base.height
        };
        let max_w = if max_size.width > 0 {
            max_size.width
        } else {
            gray.cols() as i32
        };
        let max_h = if max_size.height > 0 {
            max_size.height
        } else {
            gray.rows() as i32
        };

        let mut scale = 1.0;
        let step = 2i32; // window step in scaled-image pixels

        while base.width as f64 * scale <= max_w as f64
            && base.height as f64 * scale <= max_h as f64
        {
            let win_w = base.width as f64 * scale;
            let win_h = base.height as f64 * scale;
            if win_w >= min_w as f64 && win_h >= min_h as f64 {
                let sw = (gray.cols() as f64 / scale).round() as usize;
                let sh = (gray.rows() as f64 / scale).round() as usize;
                let scaled = resize(
                    &gray,
                    Size::new(sw as i32, sh as i32),
                    0.0,
                    0.0,
                    Interpolation::Linear,
                )?;
                let ii = integral_f64(&scaled);

                let max_x = scaled.cols() as i32 - base.width;
                let max_y = scaled.rows() as i32 - base.height;
                let mut y = 0i32;
                while y <= max_y {
                    let mut x = 0i32;
                    while x <= max_x {
                        if self.model.passes(&ii, x, y, 1.0) {
                            objects.push(Rect::new(
                                (x as f64 * scale).round() as i32,
                                (y as f64 * scale).round() as i32,
                                win_w.round() as i32,
                                win_h.round() as i32,
                            ));
                        }
                        x += step;
                    }
                    y += step;
                }
            }
            scale *= scale_factor;
        }

        if min_neighbors > 0 {
            crate::group_rectangles(objects, min_neighbors, 0.2);
        }

        if (flags & CASCADE_FIND_BIGGEST_OBJECT) != 0 {
            if let Some(biggest) = objects.iter().max_by_key(|r| r.area()).copied() {
                *objects = vec![biggest];
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_image() -> Mat<u8> {
        // 60x60 white background with a 20x20 dark block at (10, 10).
        let mut img = Mat::<u8>::from_value(60, 60, 1, 255);
        for y in 10..30 {
            for x in 10..30 {
                *img.at_mut(y, x, 0) = 50;
            }
        }
        img
    }

    #[test]
    fn detects_synthetic_dark_block() {
        let model = CascadeModel::example_dark_block(Size::new(20, 20));
        let classifier = CascadeClassifier::new(model);
        let img = synthetic_image();
        let mut objects = Vec::new();
        classifier
            .detect_multi_scale(
                &img,
                &mut objects,
                1.1,
                0,
                0,
                Size::new(20, 20),
                Size::new(60, 60),
            )
            .unwrap();
        assert!(!objects.is_empty(), "expected at least one detection");
        let r = objects.iter().max_by_key(|r| r.area()).copied().unwrap();
        assert!(r.contains(opencv_core::Point::new(20, 20)));
        assert!(r.width >= 15 && r.height >= 15);
    }

    #[test]
    fn rejects_bright_image() {
        let model = CascadeModel::example_dark_block(Size::new(20, 20));
        let classifier = CascadeClassifier::new(model);
        let img = Mat::<u8>::from_value(60, 60, 1, 255);
        let mut objects = Vec::new();
        classifier
            .detect_multi_scale(
                &img,
                &mut objects,
                1.1,
                3,
                0,
                Size::new(20, 20),
                Size::new(60, 60),
            )
            .unwrap();
        assert!(objects.is_empty());
    }
}
