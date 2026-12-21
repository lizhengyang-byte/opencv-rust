//! K-Nearest Neighbors classifier / regressor.
//!
//! Port of `modules/ml/src/knearest.cpp` (brute-force neighbour search).

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

use crate::statmodel::{read_kv_file, write_kv_file, StatModel, TrainData, UPDATE_MODEL};

/// [`KNearest`] algorithm types (`cv::ml::KNearest::Types`).
pub mod knn_types {
    /// Brute-force neighbour search (`BRUTE_FORCE = 1`).
    pub const BRUTE_FORCE: i32 = 1;
    /// KD-tree neighbour search (`KDTREE = 2`). In this port only brute force
    /// is implemented; selecting `KDTREE` falls back to brute force.
    pub const KDTREE: i32 = 2;
}

/// K-Nearest Neighbors model, mirroring `cv::ml::KNearest`.
#[derive(Debug, Clone)]
pub struct KNearest {
    default_k: i32,
    is_classifier: bool,
    algorithm_type: i32,
    samples: Mat<f32>,
    responses: Mat<f32>,
}

impl Default for KNearest {
    fn default() -> Self {
        Self::create()
    }
}

impl KNearest {
    /// Create an empty model (`cv::ml::KNearest::create`).
    pub fn create() -> Self {
        Self {
            default_k: 10,
            is_classifier: true,
            algorithm_type: knn_types::BRUTE_FORCE,
            samples: Mat::<f32>::zeros(0, 0, 1),
            responses: Mat::<f32>::zeros(0, 0, 1),
        }
    }

    /// Set the default number of neighbours (`setDefaultK`).
    pub fn set_default_k(&mut self, val: i32) {
        self.default_k = val;
    }

    /// Return the default number of neighbours (`getDefaultK`).
    pub fn get_default_k(&self) -> i32 {
        self.default_k
    }

    /// Set whether the model acts as a classifier (`setIsClassifier`).
    pub fn set_is_classifier(&mut self, val: bool) {
        self.is_classifier = val;
    }

    /// Whether the model acts as a classifier (`getIsClassifier`).
    pub fn get_is_classifier(&self) -> bool {
        self.is_classifier
    }

    /// Set the neighbour search algorithm (`setAlgorithmType`).
    pub fn set_algorithm_type(&mut self, val: i32) {
        self.algorithm_type = if val == knn_types::KDTREE {
            knn_types::KDTREE
        } else {
            knn_types::BRUTE_FORCE
        };
    }

    /// Return the neighbour search algorithm (`getAlgorithmType`).
    pub fn get_algorithm_type(&self) -> i32 {
        self.algorithm_type
    }

    /// Number of stored training samples.
    pub fn get_sample_count(&self) -> usize {
        self.samples.rows()
    }

    /// Train the model (`cv::ml::KNearest::train`).
    pub fn train(&mut self, data: &TrainData, flags: i32) -> CvResult<bool> {
        let new_samples = data.get_train_samples(0).clone();
        let new_responses = data.get_train_responses().clone();
        if new_samples.channels() != 1 {
            return Err(CvError::with_code(
                ErrorCode::BadNumChannels,
                "samples must be single-channel",
            ));
        }
        let update = (flags & UPDATE_MODEL) != 0 && !self.samples.is_empty();
        if update {
            if new_samples.cols() != self.samples.cols() {
                return Err(CvError::with_code(
                    ErrorCode::BadSize,
                    "appended samples have a different dimensionality",
                ));
            }
            append_rows(&mut self.samples, &new_samples)?;
            append_rows(&mut self.responses, &new_responses)?;
        } else {
            self.samples = new_samples;
            self.responses = new_responses;
        }
        Ok(true)
    }

    /// Find the nearest neighbours of `samples`, mirroring
    /// `cv::ml::KNearest::findNearest`.
    ///
    /// * `k` — number of neighbours (clamped to the sample count).
    /// * `results` — optional `N × 1` predicted responses.
    /// * `neighbor_responses` — optional `N × k` neighbour responses.
    /// * `dists` — optional `N × k` squared distances to the neighbours.
    ///
    /// Returns the prediction for the first sample.
    pub fn find_nearest(
        &self,
        samples: &Mat<f32>,
        mut k: i32,
        results: Option<&mut Mat<f32>>,
        neighbor_responses: Option<&mut Mat<f32>>,
        dists: Option<&mut Mat<f32>>,
    ) -> CvResult<f32> {
        let nsamples = self.samples.rows();
        if k <= 0 {
            return Err(CvError::with_code(ErrorCode::OutOfRange, "k must be positive"));
        }
        k = k.min(nsamples as i32);
        let k = k as usize;
        let testcount = samples.rows();
        if samples.cols() != self.samples.cols() {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "test samples have a different dimensionality",
            ));
        }
        if testcount == 0 {
            return Ok(0.0);
        }

        let train = self.samples.as_slice();
        let dims = self.samples.cols();
        let resp = self.responses.as_slice();

        let mut out_results = Mat::<f32>::zeros(testcount, 1, 1);
        let mut out_nr = Mat::<f32>::zeros(testcount, k, 1);
        let mut out_dist = Mat::<f32>::zeros(testcount, k, 1);
        let mut first_result = 0.0f32;

        for t in 0..testcount {
            let test_row = &samples.as_slice()[t * dims..(t + 1) * dims];
            // Neighbour bookkeeping: distances and matching responses, kept in
            // ascending distance order, mirroring the insertion sort in the
            // C++ brute-force implementation.
            let mut dbuf = vec![f32::INFINITY; k];
            let mut rbuf = vec![0.0f32; k];

            for base in 0..nsamples {
                let train_row = &train[base * dims..(base + 1) * dims];
                let mut s = 0.0f32;
                for (u, v) in test_row.iter().zip(train_row.iter()) {
                    let t0 = u - v;
                    s += t0 * t0;
                }
                // Insert into the sorted k-list.
                let mut i = k;
                while i > 0 && s < dbuf[i - 1] {
                    i -= 1;
                }
                if i >= k {
                    continue;
                }
                for j in (i + 1..k).rev() {
                    dbuf[j] = dbuf[j - 1];
                    rbuf[j] = rbuf[j - 1];
                }
                dbuf[i] = s;
                rbuf[i] = resp[base];
            }

            for j in 0..k {
                out_nr.at_mut(t, j, 0).clone_from(&rbuf[j]);
                out_dist.at_mut(t, j, 0).clone_from(&dbuf[j]);
            }

            let result = if !self.is_classifier || k == 1 {
                let sum: f32 = rbuf.iter().sum();
                sum / k as f32
            } else {
                let mut sorted = rbuf.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let mut result = sorted[0];
                let mut prev_start = 0usize;
                let mut best_count = 0usize;
                for j in 1..=k {
                    if j == k || sorted[j] != sorted[j - 1] {
                        let count = j - prev_start;
                        if best_count < count {
                            best_count = count;
                            result = sorted[j - 1];
                        }
                        prev_start = j;
                    }
                }
                result
            };
            *out_results.at_mut(t, 0, 0) = result;
            if t == 0 {
                first_result = result;
            }
        }

        if let Some(r) = results {
            *r = out_results;
        }
        if let Some(nr) = neighbor_responses {
            *nr = out_nr;
        }
        if let Some(d) = dists {
            *d = out_dist;
        }
        Ok(first_result)
    }
}

fn append_rows(dst: &mut Mat<f32>, src: &Mat<f32>) -> CvResult<()> {
    let mut data = dst.as_slice().to_vec();
    data.extend_from_slice(src.as_slice());
    *dst = Mat::<f32>::from_slice(dst.rows() + src.rows(), dst.cols(), 1, data)?;
    Ok(())
}

impl StatModel for KNearest {
    fn train(&mut self, data: &TrainData, flags: i32) -> CvResult<bool> {
        Self::train(self, data, flags)
    }

    fn predict(&self, samples: &Mat<f32>, results: &mut Mat<f32>, _flags: i32) -> CvResult<f32> {
        self.find_nearest(samples, self.default_k, Some(results), None, None)
    }

    fn save(&self, file_path: &str) -> CvResult<()> {
        let mut lines = vec![
            format!("default_k={}", self.default_k),
            format!("is_classifier={}", self.is_classifier as i32),
            format!("algorithm_type={}", self.algorithm_type),
            format!("n={}", self.samples.rows()),
            format!("d={}", self.samples.cols()),
        ];
        lines.push(format!("samples={}", join_f32(self.samples.as_slice())));
        lines.push(format!("responses={}", join_f32(self.responses.as_slice())));
        write_kv_file(file_path, "knn", &lines)
    }

    fn load(&mut self, file_path: &str) -> CvResult<()> {
        let pairs = read_kv_file(file_path, "knn")?;
        let mut n = 0usize;
        let mut d = 0usize;
        let mut samples = Vec::new();
        let mut responses = Vec::new();
        for (k, v) in pairs {
            match k.as_str() {
                "default_k" => self.default_k = v.parse().unwrap_or(10),
                "is_classifier" => self.is_classifier = v != "0",
                "algorithm_type" => self.algorithm_type = v.parse().unwrap_or(1),
                "n" => n = v.parse().unwrap_or(0),
                "d" => d = v.parse().unwrap_or(0),
                "samples" => samples = split_f32(&v),
                "responses" => responses = split_f32(&v),
                _ => {}
            }
        }
        self.samples = Mat::<f32>::from_slice(n, d, 1, samples)?;
        self.responses = Mat::<f32>::from_slice(n, 1, 1, responses)?;
        Ok(())
    }

    fn is_trained(&self) -> bool {
        !self.samples.is_empty()
    }

    fn get_var_count(&self) -> i32 {
        self.samples.cols() as i32
    }

    fn is_classifier(&self) -> bool {
        self.is_classifier
    }
}

fn join_f32(v: &[f32]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn split_f32(v: &str) -> Vec<f32> {
    v.split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap_or(0.0))
        .collect()
}
