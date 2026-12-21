//! Normal Bayes classifier.
//!
//! Port of `modules/ml/src/nbayes.cpp`. The reference implementation fits a
//! full per-class Gaussian covariance (computed through SVD); this port uses
//! the diagonal covariance form (naive Bayes), which keeps the crate
//! dependency-free while preserving the class-conditional Gaussian model and
//! the maximum-a-posterior decision rule.

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

use crate::statmodel::{read_kv_file, write_kv_file, StatModel, TrainData};

/// Per-class Gaussian statistics stored by the model.
#[derive(Debug, Clone, Default)]
struct ClassModel {
    count: usize,
    mean: Vec<f64>,
    variance: Vec<f64>,
    log_prior: f64,
    log_det: f64,
}

/// Normal Bayes classifier, mirroring `cv::ml::NormalBayesClassifier`.
#[derive(Debug, Clone, Default)]
pub struct NormalBayesClassifier {
    n_all_vars: i32,
    class_labels: Vec<i32>,
    models: Vec<ClassModel>,
    trained: bool,
}

impl NormalBayesClassifier {
    /// Create an empty classifier (`cv::ml::NormalBayesClassifier::create`).
    pub fn create() -> Self {
        Self::default()
    }

    /// Train the classifier (`cv::ml::NormalBayesClassifier::train`).
    pub fn train(&mut self, data: &TrainData, _flags: i32) -> CvResult<bool> {
        let samples = data.get_samples();
        let responses = data.responses_i32();
        let n = samples.rows();
        let dims = samples.cols();
        if n == 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "no training samples"));
        }

        let mut labels: Vec<i32> = responses.clone();
        labels.sort_unstable();
        labels.dedup();
        self.class_labels = labels;
        let nclasses = self.class_labels.len();
        self.n_all_vars = dims as i32;

        let mut models: Vec<ClassModel> = (0..nclasses)
            .map(|_| ClassModel {
                count: 0,
                mean: vec![0.0; dims],
                variance: vec![f32::EPSILON as f64; dims],
                log_prior: 0.0,
                log_det: 0.0,
            })
            .collect();

        // Accumulate sums and sums of squares per class.
        let mut sum: Vec<Vec<f64>> = vec![vec![0.0; dims]; nclasses];
        let mut sum_sq: Vec<Vec<f64>> = vec![vec![0.0; dims]; nclasses];
        for i in 0..n {
            let c = self
                .class_labels
                .iter()
                .position(|l| *l == responses[i])
                .ok_or_else(|| {
                    CvError::with_code(ErrorCode::Generic, "response class not found")
                })?;
            models[c].count += 1;
            for j in 0..dims {
                let v = samples.at(i, j, 0) as f64;
                sum[c][j] += v;
                sum_sq[c][j] += v * v;
            }
        }

        for c in 0..nclasses {
            let count = models[c].count;
            if count == 0 {
                continue;
            }
            let inv_n = 1.0 / count as f64;
            for j in 0..dims {
                let mean = sum[c][j] * inv_n;
                models[c].mean[j] = mean;
                let mut var = if count > 1 {
                    (sum_sq[c][j] - sum[c][j] * mean) / (count - 1) as f64
                } else {
                    0.0
                };
                if var < f32::EPSILON as f64 {
                    var = f32::EPSILON as f64;
                }
                models[c].variance[j] = var;
            }
            models[c].log_prior = (count as f64 / n as f64).ln();
            models[c].log_det = 0.5 * models[c].variance.iter().map(|v| v.ln()).sum::<f64>();
        }

        self.models = models;
        self.trained = true;
        Ok(true)
    }

    /// Compute the per-class log posterior scores for one sample.
    fn scores(&self, sample: &[f32]) -> Vec<f64> {
        let two_pi = 2.0 * std::f64::consts::PI;
        self.models
            .iter()
            .map(|m| {
                let mut cur = m.log_prior + m.log_det;
                for (j, &x) in sample.iter().enumerate() {
                    let diff = x as f64 - m.mean[j];
                    let var = m.variance[j];
                    cur -= 0.5 * (two_pi * var).ln() + 0.5 * diff * diff / var;
                }
                cur
            })
            .collect()
    }

    /// Predict the class label for every sample (`cv::ml::NormalBayesClassifier::predict`).
    pub fn predict(
        &self,
        samples: &Mat<f32>,
        results: Option<&mut Mat<f32>>,
        _flags: i32,
    ) -> CvResult<f32> {
        if !self.trained {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "classifier should be trained first",
            ));
        }
        if samples.cols() != self.n_all_vars as usize {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "samples have a different dimensionality",
            ));
        }
        let n = samples.rows();
        let mut out = Mat::<f32>::zeros(n, 1, 1);
        let mut first = 0.0f32;
        for i in 0..n {
            let row = &samples.as_slice()[i * self.n_all_vars as usize..(i + 1) * self.n_all_vars as usize];
            let scores = self.scores(row);
            let best = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            let label = self.class_labels[best];
            *out.at_mut(i, 0, 0) = label as f32;
            if i == 0 {
                first = label as f32;
            }
        }
        if let Some(r) = results {
            *r = out;
        }
        Ok(first)
    }
}

impl StatModel for NormalBayesClassifier {
    fn train(&mut self, data: &TrainData, flags: i32) -> CvResult<bool> {
        Self::train(self, data, flags)
    }

    fn predict(&self, samples: &Mat<f32>, results: &mut Mat<f32>, flags: i32) -> CvResult<f32> {
        Self::predict(self, samples, Some(results), flags)
    }

    fn save(&self, file_path: &str) -> CvResult<()> {
        let mut lines = vec![
            format!("n_all_vars={}", self.n_all_vars),
            format!("n_classes={}", self.class_labels.len()),
            format!(
                "class_labels={}",
                self.class_labels
                    .iter()
                    .map(|l| l.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        ];
        for (c, m) in self.models.iter().enumerate() {
            lines.push(format!("model_{c}_count={}", m.count));
            lines.push(format!("model_{c}_mean={}", join(&m.mean)));
            lines.push(format!("model_{c}_var={}", join(&m.variance)));
            lines.push(format!("model_{c}_log_prior={}", m.log_prior));
            lines.push(format!("model_{c}_log_det={}", m.log_det));
        }
        write_kv_file(file_path, "nbayes", &lines)
    }

    fn load(&mut self, file_path: &str) -> CvResult<()> {
        let pairs = read_kv_file(file_path, "nbayes")?;
        let mut n_classes = 0usize;
        for (k, v) in &pairs {
            match k.as_str() {
                "n_all_vars" => self.n_all_vars = v.parse().unwrap_or(0),
                "n_classes" => n_classes = v.parse().unwrap_or(0),
                "class_labels" => {
                    self.class_labels = v
                        .split(',')
                        .filter(|s| !s.is_empty())
                        .map(|s| s.parse().unwrap_or(0))
                        .collect();
                }
                _ => {}
            }
        }
        self.models = (0..n_classes)
            .map(|c| {
                let mut model = ClassModel::default();
                for (k, v) in &pairs {
                    match k.as_str() {
                        key if key == format!("model_{c}_count") => model.count = v.parse().unwrap_or(0),
                        key if key == format!("model_{c}_mean") => model.mean = split(v),
                        key if key == format!("model_{c}_var") => model.variance = split(v),
                        key if key == format!("model_{c}_log_prior") => model.log_prior = v.parse().unwrap_or(0.0),
                        key if key == format!("model_{c}_log_det") => model.log_det = v.parse().unwrap_or(0.0),
                        _ => {}
                    }
                }
                model
            })
            .collect();
        self.trained = true;
        Ok(())
    }

    fn is_trained(&self) -> bool {
        self.trained
    }

    fn get_var_count(&self) -> i32 {
        self.n_all_vars
    }

    fn is_classifier(&self) -> bool {
        true
    }
}

fn join(v: &[f64]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn split(v: &str) -> Vec<f64> {
    v.split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap_or(0.0))
        .collect()
}
