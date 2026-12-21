//! Haar-like cascade model: features, stumps, stages and JSON serialization.
//!
//! This module ports the feature evaluation from
//! `modules/objdetect/src/haar.cpp`. A cascade is a sequence of stages; each
//! stage is a boosted ensemble of decision stumps. A window passes the cascade
//! only when every stage accepts it.
//!
//! # Model serialization
//!
//! The model is stored as a hand-written JSON document (the full OpenCV
//! `<opencv_storage>` XML parser is **not** included). Document format:
//!
//! ```json
//! {
//!   "format": "opencv-objdetect-cascade",
//!   "version": 1,
//!   "base_size": [24, 24],
//!   "features": [
//!     {
//!       "type": "edge",
//!       "rects": [[0, 0, 12, 24], [12, 0, 12, 24]],
//!       "weights": [1.0, -1.0]
//!     }
//!   ],
//!   "stages": [
//!     {
//!       "threshold": 0.0,
//!       "stumps": [
//!         { "feature": 0, "threshold": 0.0, "left": -1.0, "right": 1.0 }
//!       ]
//!     }
//!   ]
//! }
//! ```
//!
//! * `features[].type` is `"edge"` (2 rectangles), `"line"` (2 rectangles) or
//!   `"four"` (4 rectangles).
//! * Feature rectangles are expressed in `base_size` pixel coordinates; they
//!   are scaled with the detection window at runtime.
//! * `stumps[].feature` indexes into `features`.
//!
//! # Simplifications versus OpenCV
//!
//! * Feature responses are raw weighted rectangle sums; the OpenCV
//!   area-normalized contrast and per-window variance normalization are not
//!   applied. Thresholds must be calibrated to this convention.
//! * Stumps are single-level decision trees with two constant outputs; tree
//!   depth beyond one level is not represented.

use std::fs;
use std::path::Path;

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Size};

use crate::json::{parse, JsonValue};

/// Haar feature family, matching the OpenCV feature kind codes.
///
/// The discriminants are bit-for-bit identical to OpenCV:
/// `EDGE = 0`, `LINE = 1`, `FOUR_RECT = 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum HaarFeatureType {
    /// Two-rectangle edge feature.
    Edge = 0,
    /// Two-rectangle line feature.
    Line = 1,
    /// Four-rectangle diagonal feature.
    FourRect = 2,
}

impl HaarFeatureType {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    fn as_str(self) -> &'static str {
        match self {
            HaarFeatureType::Edge => "edge",
            HaarFeatureType::Line => "line",
            HaarFeatureType::FourRect => "four",
        }
    }

    fn from_str(s: &str) -> Option<Self> {
        match s {
            "edge" => Some(HaarFeatureType::Edge),
            "line" => Some(HaarFeatureType::Line),
            "four" => Some(HaarFeatureType::FourRect),
            _ => None,
        }
    }
}

/// One weighted feature rectangle in base-size coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HaarRect {
    /// Left coordinate.
    pub x: f32,
    /// Top coordinate.
    pub y: f32,
    /// Width.
    pub width: f32,
    /// Height.
    pub height: f32,
}

/// A Haar-like feature: one or more weighted rectangles.
#[derive(Debug, Clone, PartialEq)]
pub struct HaarFeature {
    /// Feature family.
    pub type_: HaarFeatureType,
    /// Weighted rectangles.
    pub rects: Vec<HaarRect>,
    /// Per-rectangle weights.
    pub weights: Vec<f32>,
}

/// One boosted decision stump inside a stage.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Stump {
    /// Index into [`CascadeModel::features`].
    pub feature: usize,
    /// Split threshold on the feature response.
    pub threshold: f32,
    /// Output when `response <= threshold`.
    pub left: f32,
    /// Output when `response > threshold`.
    pub right: f32,
}

/// One cascade stage: an ensemble of stumps plus a stage acceptance threshold.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CascadeStage {
    /// Stage acceptance threshold; the stage passes when the stump ensemble
    /// output is strictly greater than this value.
    pub threshold: f64,
    /// Stumps in this stage.
    pub stumps: Vec<Stump>,
}

/// A trained cascade detector model.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CascadeModel {
    /// Detector window size in base coordinates.
    pub base_size: Size<i32>,
    /// Shared feature pool referenced by stumps.
    pub features: Vec<HaarFeature>,
    /// Acceptance stages, evaluated in order.
    pub stages: Vec<CascadeStage>,
}

impl CascadeModel {
    /// Whether the model has no stages.
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Evaluate one window against the whole cascade.
    ///
    /// `ii` is the summed-area table of the (possibly scaled) grayscale image,
    /// sized `(rows + 1) x (cols + 1)`. `(ox, oy)` is the window origin in
    /// scaled-image pixels and `scale` maps base-size feature coordinates to
    /// scaled-image pixels.
    pub fn passes(&self, ii: &Mat<f64>, ox: i32, oy: i32, scale: f64) -> bool {
        for stage in &self.stages {
            let mut acc = 0.0f64;
            for stump in &stage.stumps {
                let Some(feature) = self.features.get(stump.feature) else {
                    return false;
                };
                let response = feature_response(feature, ii, ox, oy, scale);
                acc += if response <= stump.threshold as f64 {
                    stump.left as f64
                } else {
                    stump.right as f64
                };
            }
            if acc <= stage.threshold {
                return false;
            }
        }
        true
    }

    /// Serialize the model to a JSON string.
    pub fn to_json(&self) -> String {
        let features: Vec<JsonValue> = self
            .features
            .iter()
            .map(|f| {
                let rects = f
                    .rects
                    .iter()
                    .map(|r| {
                        JsonValue::Arr(vec![
                            JsonValue::Num(r.x as f64),
                            JsonValue::Num(r.y as f64),
                            JsonValue::Num(r.width as f64),
                            JsonValue::Num(r.height as f64),
                        ])
                    })
                    .collect();
                let weights = f
                    .weights
                    .iter()
                    .map(|w| JsonValue::Num(*w as f64))
                    .collect();
                JsonValue::Obj(vec![
                    ("type".to_string(), JsonValue::Str(f.type_.as_str().to_string())),
                    ("rects".to_string(), JsonValue::Arr(rects)),
                    ("weights".to_string(), JsonValue::Arr(weights)),
                ])
            })
            .collect();

        let stages: Vec<JsonValue> = self
            .stages
            .iter()
            .map(|s| {
                let stumps = s
                    .stumps
                    .iter()
                    .map(|st| {
                        JsonValue::Obj(vec![
                            ("feature".to_string(), JsonValue::Num(st.feature as f64)),
                            ("threshold".to_string(), JsonValue::Num(st.threshold as f64)),
                            ("left".to_string(), JsonValue::Num(st.left as f64)),
                            ("right".to_string(), JsonValue::Num(st.right as f64)),
                        ])
                    })
                    .collect();
                JsonValue::Obj(vec![
                    ("threshold".to_string(), JsonValue::Num(s.threshold)),
                    ("stumps".to_string(), JsonValue::Arr(stumps)),
                ])
            })
            .collect();

        let root = JsonValue::Obj(vec![
            (
                "format".to_string(),
                JsonValue::Str("opencv-objdetect-cascade".to_string()),
            ),
            ("version".to_string(), JsonValue::Num(1.0)),
            (
                "base_size".to_string(),
                JsonValue::Arr(vec![
                    JsonValue::Num(self.base_size.width as f64),
                    JsonValue::Num(self.base_size.height as f64),
                ]),
            ),
            ("features".to_string(), JsonValue::Arr(features)),
            ("stages".to_string(), JsonValue::Arr(stages)),
        ]);
        root.to_string()
    }

    /// Parse a model from a JSON document.
    pub fn from_json(src: &str) -> CvResult<Self> {
        let root = parse(src)?;

        let base = root
            .get("base_size")
            .and_then(|v| v.as_arr())
            .and_then(|a| {
                if a.len() == 2 {
                    Some((a[0].as_f64()? as i32, a[1].as_f64()? as i32))
                } else {
                    None
                }
            })
            .ok_or_else(|| CvError::with_code(ErrorCode::BadSize, "missing base_size [w, h]"))?;

        let features = root
            .get("features")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| CvError::with_code(ErrorCode::NotFound, "missing features array"))?;
        let mut parsed_features = Vec::with_capacity(features.len());
        for f in features {
            let type_ = f
                .get("type")
                .and_then(|v| v.as_str())
                .and_then(HaarFeatureType::from_str)
                .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "invalid feature type"))?;
            let rects = f
                .get("rects")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "feature missing rects"))?;
            let weights = f
                .get("weights")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "feature missing weights"))?;
            if rects.len() != weights.len() {
                return Err(CvError::with_code(
                    ErrorCode::Generic,
                    "rects and weights length mismatch",
                ));
            }
            let mut parsed_rects = Vec::with_capacity(rects.len());
            for r in rects {
                let a = r.as_arr().ok_or_else(|| {
                    CvError::with_code(ErrorCode::Generic, "rectangle must be an array")
                })?;
                if a.len() != 4 {
                    return Err(CvError::with_code(
                        ErrorCode::Generic,
                        "rectangle must have 4 entries",
                    ));
                }
                let nums: CvResult<Vec<f32>> = a
                    .iter()
                    .map(|v| {
                        v.as_f64()
                            .map(|n| n as f32)
                            .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "rectangle number"))
                    })
                    .collect();
                let n = nums?;
                parsed_rects.push(HaarRect {
                    x: n[0],
                    y: n[1],
                    width: n[2],
                    height: n[3],
                });
            }
            let parsed_weights: CvResult<Vec<f32>> = weights
                .iter()
                .map(|v| {
                    v.as_f64()
                        .map(|n| n as f32)
                        .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "weight number"))
                })
                .collect();
            parsed_features.push(HaarFeature {
                type_,
                rects: parsed_rects,
                weights: parsed_weights?,
            });
        }

        let stages = root
            .get("stages")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| CvError::with_code(ErrorCode::NotFound, "missing stages array"))?;
        let mut parsed_stages = Vec::with_capacity(stages.len());
        for s in stages {
            let threshold = s
                .get("threshold")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let stumps = s
                .get("stumps")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "stage missing stumps"))?;
            let mut parsed_stumps = Vec::with_capacity(stumps.len());
            for st in stumps {
                let feature = st
                    .get("feature")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "stump feature index"))?
                    as usize;
                let threshold = st
                    .get("threshold")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32;
                let left = st
                    .get("left")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32;
                let right = st
                    .get("right")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32;
                parsed_stumps.push(Stump {
                    feature,
                    threshold,
                    left,
                    right,
                });
            }
            parsed_stages.push(CascadeStage {
                threshold,
                stumps: parsed_stumps,
            });
        }

        Ok(CascadeModel {
            base_size: Size::new(base.0, base.1),
            features: parsed_features,
            stages: parsed_stages,
        })
    }

    /// Load a model from a JSON file.
    pub fn load(path: &str) -> CvResult<Self> {
        let src = fs::read_to_string(Path::new(path)).map_err(|e| {
            CvError::with_code(ErrorCode::NotFound, format!("cannot read model: {e}"))
        })?;
        Self::from_json(&src)
    }

    /// Save the model to a JSON file.
    pub fn save(&self, path: &str) -> CvResult<()> {
        fs::write(Path::new(path), self.to_json()).map_err(|e| {
            CvError::with_code(ErrorCode::Generic, format!("cannot write model: {e}"))
        })
    }

    /// A tiny synthetic cascade for tests and examples.
    ///
    /// The single feature covers the whole base window with a positive weight;
    /// the stump accepts dark windows (low pixel sum) and rejects bright
    /// ones. It is deliberately calibrated for the synthetic test images in
    /// this crate, not for real detection.
    pub fn example_dark_block(base: Size<i32>) -> Self {
        let w = base.width as f32;
        let h = base.height as f32;
        let feature = HaarFeature {
            type_: HaarFeatureType::Edge,
            rects: vec![HaarRect {
                x: 0.0,
                y: 0.0,
                width: w,
                height: h,
            }],
            weights: vec![1.0],
        };
        let stage = CascadeStage {
            threshold: 0.0,
            stumps: vec![Stump {
                feature: 0,
                // Dark window sum ~= 50 * w * h; bright window sum ~= 255 * w * h.
                // Low response (dark) takes the left branch, which accepts.
                threshold: (150.0 * w * h),
                left: 1.0,
                right: -1.0,
            }],
        };
        CascadeModel {
            base_size: base,
            features: vec![feature],
            stages: vec![stage],
        }
    }
}

fn feature_response(
    feature: &HaarFeature,
    ii: &Mat<f64>,
    ox: i32,
    oy: i32,
    scale: f64,
) -> f64 {
    let mut response = 0.0f64;
    for (k, r) in feature.rects.iter().enumerate() {
        let weight = feature.weights.get(k).copied().unwrap_or(1.0) as f64;
        let x0 = ox + (r.x as f64 * scale).round() as i32;
        let y0 = oy + (r.y as f64 * scale).round() as i32;
        let x1 = x0 + (r.width as f64 * scale).round() as i32;
        let y1 = y0 + (r.height as f64 * scale).round() as i32;
        response += weight * rect_sum(ii, x0, y0, x1, y1);
    }
    response
}

/// Rectangle sum from a summed-area table.
pub(crate) fn rect_sum(ii: &Mat<f64>, x0: i32, y0: i32, x1: i32, y1: i32) -> f64 {
    let cols = ii.cols() as i32 - 1;
    let rows = ii.rows() as i32 - 1;
    let x0 = x0.clamp(0, cols);
    let y0 = y0.clamp(0, rows);
    let x1 = x1.clamp(0, cols);
    let y1 = y1.clamp(0, rows);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    ii.at(y1 as usize, x1 as usize, 0) - ii.at(y0 as usize, x1 as usize, 0)
        - ii.at(y1 as usize, x0 as usize, 0)
        + ii.at(y0 as usize, x0 as usize, 0)
}

/// Build a `(rows + 1) x (cols + 1)` summed-area table in `f64`.
pub(crate) fn integral_f64(gray: &Mat<u8>) -> Mat<f64> {
    let rows = gray.rows();
    let cols = gray.cols();
    let mut ii = Mat::<f64>::zeros(rows + 1, cols + 1, 1);
    for y in 0..rows {
        for x in 0..cols {
            let v = gray.at(y, x, 0) as f64;
            let acc = v + ii.at(y, x + 1, 0) + ii.at(y + 1, x, 0) - ii.at(y, x, 0);
            *ii.at_mut(y + 1, x + 1, 0) = acc;
        }
    }
    ii
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip() {
        let model = CascadeModel::example_dark_block(Size::new(20, 20));
        let json = model.to_json();
        let restored = CascadeModel::from_json(&json).unwrap();
        assert_eq!(restored, model);
    }

    #[test]
    fn parse_rejects_missing_fields() {
        assert!(CascadeModel::from_json("{}").is_err());
        assert!(CascadeModel::from_json(
            "{\"base_size\": [20, 20], \"features\": [], \"stages\": []}"
        )
        .is_ok());
    }

    #[test]
    fn passes_accepts_dark_window_rejects_bright() {
        let model = CascadeModel::example_dark_block(Size::new(20, 20));
        let mut dark = Mat::<u8>::from_value(20, 20, 1, 50);
        let mut bright = Mat::<u8>::from_value(20, 20, 1, 255);
        let _ = (&mut dark, &mut bright);
        let ii_dark = integral_f64(&dark);
        let ii_bright = integral_f64(&bright);
        assert!(model.passes(&ii_dark, 0, 0, 1.0));
        assert!(!model.passes(&ii_bright, 0, 0, 1.0));
    }
}
