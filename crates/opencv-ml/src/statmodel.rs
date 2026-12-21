//! Shared training data container, the [`StatModel`] trait and common flags.
//!
//! Port of the common interfaces declared in `opencv2/ml.hpp`:
//! `cv::ml::TrainData`, `cv::ml::StatModel` and the associated flag constants.

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

/// Each training sample occupies a row of the samples matrix (`cv::ml::ROW_SAMPLE`).
pub const ROW_SAMPLE: i32 = 0;
/// Each training sample occupies a column of the samples matrix (`cv::ml::COL_SAMPLE`).
pub const COL_SAMPLE: i32 = 1;

/// Re-train the model by appending the new data instead of replacing it
/// (`cv::ml::StatModel::UPDATE_MODEL`).
pub const UPDATE_MODEL: i32 = 1;
/// Return the raw accumulator instead of the resolved class label
/// (`cv::ml::StatModel::RAW_OUTPUT`).
pub const RAW_OUTPUT: i32 = 1;
/// The input vector is compressed (`cv::ml::StatModel::COMPRESSED_INPUT`).
pub const COMPRESSED_INPUT: i32 = 2;
/// The input vector has already been pre-processed (`cv::ml::StatModel::PREPROCESSED_INPUT`).
pub const PREPROCESSED_INPUT: i32 = 4;

/// Container for the training samples and their responses.
///
/// Samples are stored as an `N × d` 32-bit float matrix (one sample per row)
/// and responses as an `N × 1` 32-bit float matrix, matching
/// `cv::ml::TrainData`.
#[derive(Debug, Clone)]
pub struct TrainData {
    samples: Mat<f32>,
    responses: Mat<f32>,
}

impl TrainData {
    /// Wrap existing sample and response matrices.
    ///
    /// Returns [`ErrorCode::BadSize`] when the number of sample rows does not
    /// match the number of response rows, or the responses are not a single
    /// column.
    pub fn new(samples: Mat<f32>, responses: Mat<f32>) -> CvResult<Self> {
        if samples.rows() != responses.rows() {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                format!(
                    "samples have {} rows but responses have {} rows",
                    samples.rows(),
                    responses.rows()
                ),
            ));
        }
        if responses.cols() != 1 || responses.channels() != 1 {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "responses must be a single-column matrix",
            ));
        }
        Ok(Self { samples, responses })
    }

    /// Build a [`TrainData`] from raw slices.
    ///
    /// `samples` has `n_samples * n_vars` elements; `responses` has
    /// `n_samples` elements.
    pub fn from_slices(
        samples: &[f32],
        n_samples: usize,
        n_vars: usize,
        responses: &[f32],
    ) -> CvResult<Self> {
        if samples.len() != n_samples * n_vars {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                format!(
                    "expected {} sample elements, got {}",
                    n_samples * n_vars,
                    samples.len()
                ),
            ));
        }
        if responses.len() != n_samples {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                format!("expected {} responses, got {}", n_samples, responses.len()),
            ));
        }
        let samples = Mat::<f32>::from_slice(n_samples, n_vars, 1, samples.to_vec())?;
        let responses = Mat::<f32>::from_slice(n_samples, 1, 1, responses.to_vec())?;
        Self::new(samples, responses)
    }

    /// The samples matrix (`cv::ml::TrainData::getSamples`).
    pub fn get_samples(&self) -> &Mat<f32> {
        &self.samples
    }

    /// The responses matrix (`cv::ml::TrainData::getResponses`).
    pub fn get_responses(&self) -> &Mat<f32> {
        &self.responses
    }

    /// Training samples in the requested layout (`cv::ml::TrainData::getTrainSamples`).
    pub fn get_train_samples(&self, _layout: i32) -> &Mat<f32> {
        &self.samples
    }

    /// Training responses (`cv::ml::TrainData::getTrainResponses`).
    pub fn get_train_responses(&self) -> &Mat<f32> {
        &self.responses
    }

    /// Number of input variables (columns) (`cv::ml::TrainData::getNVars`).
    pub fn get_n_vars(&self) -> i32 {
        self.samples.cols() as i32
    }

    /// Number of training samples (`cv::ml::TrainData::getNSamples`).
    pub fn get_n_samples(&self) -> i32 {
        self.samples.rows() as i32
    }

    /// Responses rounded to integer category labels.
    pub fn responses_i32(&self) -> Vec<i32> {
        self.responses
            .as_slice()
            .iter()
            .map(|v| v.round() as i32)
            .collect()
    }
}

/// Common interface for all the machine-learning models, mirroring
/// `cv::ml::StatModel`.
pub trait StatModel {
    /// Train the model using the supplied training data
    /// (`cv::ml::StatModel::train`).
    fn train(&mut self, data: &TrainData, flags: i32) -> CvResult<bool>;

    /// Predict responses for the supplied samples (`cv::ml::StatModel::predict`).
    ///
    /// `results` receives one predicted value per sample; the returned float
    /// is the prediction of the first sample.
    fn predict(&self, samples: &Mat<f32>, results: &mut Mat<f32>, flags: i32) -> CvResult<f32>;

    /// Persist the trained model to `file_path` (`cv::ml::StatModel::save`).
    fn save(&self, file_path: &str) -> CvResult<()>;

    /// Restore a model previously written with [`StatModel::save`]
    /// (`cv::ml::StatModel::load`).
    fn load(&mut self, file_path: &str) -> CvResult<()>;

    /// Whether the model has been trained (`cv::ml::StatModel::isTrained`).
    fn is_trained(&self) -> bool;

    /// Number of input variables the model expects (`cv::ml::StatModel::getVarCount`).
    fn get_var_count(&self) -> i32;

    /// Whether the model is a classifier (`cv::ml::StatModel::isClassifier`).
    fn is_classifier(&self) -> bool;
}

/// Deterministic 64-bit xorshift pseudo-random generator used by the seeding
/// routines. The reference C++ code uses `cv::RNG`; this replacement keeps the
/// crate dependency-free.
#[derive(Debug, Clone)]
pub(crate) struct Rng(u64);

impl Rng {
    /// Create a generator seeded with `seed` (a zero seed is replaced by a
    /// fixed non-zero value, matching `cv::RNG` behaviour).
    pub(crate) fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }

    /// Return the next raw 64-bit value.
    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Return a uniform value in `[0, 1)`.
    pub(crate) fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Return a uniform index in `[0, n)`.
    pub(crate) fn modulo(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
}

/// Write a small internal key-value text file used by `save`/`load`.
pub(crate) fn write_kv_file(path: &str, kind: &str, lines: &[String]) -> CvResult<()> {
    let mut out = String::new();
    out.push_str("opencv-ml\n");
    out.push_str(kind);
    out.push('\n');
    for line in lines {
        out.push_str(line);
        out.push('\n');
    }
    std::fs::write(path, out)
        .map_err(|e| CvError::with_code(ErrorCode::NoMemory, format!("cannot write {path}: {e}")))
}

/// Read the header of a file written by [`write_kv_file`] and verify its kind.
pub(crate) fn read_kv_file(path: &str, expected_kind: &str) -> CvResult<Vec<(String, String)>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| CvError::with_code(ErrorCode::NotFound, format!("cannot read {path}: {e}")))?;
    let mut it = text.lines();
    let header = it.next().unwrap_or_default();
    if header != "opencv-ml" {
        return Err(CvError::with_code(
            ErrorCode::Generic,
            "not an opencv-ml model file",
        ));
    }
    let kind = it.next().unwrap_or_default();
    if kind != expected_kind {
        return Err(CvError::with_code(
            ErrorCode::Generic,
            format!("expected model kind {expected_kind}, found {kind}"),
        ));
    }
    let mut pairs = Vec::new();
    for line in it {
        if line.is_empty() {
            continue;
        }
        match line.split_once('=') {
            Some((k, v)) => pairs.push((k.trim().to_string(), v.trim().to_string())),
            None => pairs.push((line.trim().to_string(), String::new())),
        }
    }
    Ok(pairs)
}
