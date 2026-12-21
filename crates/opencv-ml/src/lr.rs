//! Logistic regression classifier.
//!
//! Port of `modules/ml/src/lr.cpp`: batch and mini-batch gradient descent with
//! optional L1/L2 regularization, binary and one-vs-rest multiclass training.

use std::collections::BTreeMap;

use opencv_core::{CvError, CvResult, ErrorCode, Mat, TermCriteria};

use crate::statmodel::{read_kv_file, write_kv_file, StatModel, TrainData};

/// Training methods (`cv::ml::LogisticRegression::Methods`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum LogisticRegressionMethods {
    /// Batch gradient descent (`BATCH = 0`).
    BATCH = 0,
    /// Mini-batch gradient descent (`MINI_BATCH = 1`).
    MINI_BATCH = 1,
}

impl LogisticRegressionMethods {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Parse a training method code.
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(LogisticRegressionMethods::BATCH),
            1 => Some(LogisticRegressionMethods::MINI_BATCH),
            _ => None,
        }
    }
}

/// Regularization kinds (`cv::ml::LogisticRegression::RegKinds`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum LogisticRegressionRegKinds {
    /// Regularization disabled (`REG_DISABLE = -1`).
    REG_DISABLE = -1,
    /// L1 regularization (`REG_L1 = 0`).
    REG_L1 = 0,
    /// L2 regularization (`REG_L2 = 1`).
    REG_L2 = 1,
}

impl LogisticRegressionRegKinds {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Parse a regularization code.
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            -1 => Some(LogisticRegressionRegKinds::REG_DISABLE),
            0 => Some(LogisticRegressionRegKinds::REG_L1),
            1 => Some(LogisticRegressionRegKinds::REG_L2),
            _ => None,
        }
    }
}

/// Logistic regression classifier, mirroring `cv::ml::LogisticRegression`.
#[derive(Debug, Clone)]
pub struct LogisticRegression {
    alpha: f64,
    num_iters: i32,
    norm: i32,
    train_method: i32,
    mini_batch_size: i32,
    term_crit: TermCriteria,
    /// Learned coefficient matrix: `n_classes × (n_vars + 1)` (bias column first).
    thetas: Mat<f32>,
    forward: BTreeMap<i32, i32>,
    reverse: BTreeMap<i32, i32>,
    trained: bool,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self::create()
    }
}

impl LogisticRegression {
    /// Create an empty model with the OpenCV defaults: learning rate
    /// `0.001`, `1000` iterations, L2 regularization, batch descent
    /// (`cv::ml::LogisticRegression::create`).
    pub fn create() -> Self {
        Self {
            alpha: 0.001,
            num_iters: 1000,
            norm: LogisticRegressionRegKinds::REG_L2.as_i32(),
            train_method: LogisticRegressionMethods::BATCH.as_i32(),
            mini_batch_size: 1,
            term_crit: TermCriteria::eps(1000, 0.001),
            thetas: Mat::<f32>::zeros(0, 0, 1),
            forward: BTreeMap::new(),
            reverse: BTreeMap::new(),
            trained: false,
        }
    }

    /// Set the learning rate (`setLearningRate`).
    pub fn set_learning_rate(&mut self, val: f64) {
        self.alpha = val;
    }
    /// Return the learning rate (`getLearningRate`).
    pub fn get_learning_rate(&self) -> f64 {
        self.alpha
    }

    /// Set the iteration count (`setIterations`).
    pub fn set_iterations(&mut self, val: i32) {
        self.num_iters = val;
    }
    /// Return the iteration count (`getIterations`).
    pub fn get_iterations(&self) -> i32 {
        self.num_iters
    }

    /// Set the regularization kind (`setRegularization`).
    pub fn set_regularization(&mut self, val: LogisticRegressionRegKinds) {
        self.norm = val.as_i32();
    }
    /// Return the regularization kind (`getRegularization`).
    pub fn get_regularization(&self) -> i32 {
        self.norm
    }

    /// Set the training method (`setTrainMethod`).
    pub fn set_train_method(&mut self, val: LogisticRegressionMethods) {
        self.train_method = val.as_i32();
    }
    /// Return the training method (`getTrainMethod`).
    pub fn get_train_method(&self) -> i32 {
        self.train_method
    }

    /// Set the mini-batch size (`setMiniBatchSize`).
    pub fn set_mini_batch_size(&mut self, val: i32) {
        self.mini_batch_size = val;
    }
    /// Return the mini-batch size (`getMiniBatchSize`).
    pub fn get_mini_batch_size(&self) -> i32 {
        self.mini_batch_size
    }

    /// Set the termination criteria (`setTermCriteria`).
    pub fn set_term_criteria(&mut self, val: TermCriteria) {
        self.term_crit = val;
    }
    /// Return the termination criteria (`getTermCriteria`).
    pub fn get_term_criteria(&self) -> TermCriteria {
        self.term_crit
    }

    /// Return the learned coefficient matrix (`get_learnt_thetas`).
    pub fn get_learnt_thetas(&self) -> &Mat<f32> {
        &self.thetas
    }

    fn sigmoid(z: f64) -> f64 {
        let z = z.clamp(-60.0, 60.0);
        1.0 / (1.0 + (-z).exp())
    }

    /// Fit one binary logistic regression vector with gradient descent.
    fn fit_binary(&self, x: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
        let m = x.len();
        let d1 = x[0].len();
        let mut theta = vec![0.0f64; d1];
        let lambda = if self.norm != LogisticRegressionRegKinds::REG_DISABLE.as_i32() {
            1.0
        } else {
            0.0
        };
        let use_mini_batch = self.train_method == LogisticRegressionMethods::MINI_BATCH.as_i32();

        if !use_mini_batch {
            for _ in 0..self.num_iters.max(1) {
                let grad = Self::gradient(x, y, &theta, lambda);
                let step = self.alpha / m as f64;
                for j in 0..d1 {
                    theta[j] -= step * grad[j];
                }
            }
        } else {
            let batch = self.mini_batch_size.max(1) as usize;
            let mut j = 0usize;
            for _ in 0..self.term_crit.max_count.max(1) {
                let end = (j + batch).min(m);
                let xb: Vec<Vec<f64>> = x[j..end].to_vec();
                let yb: Vec<f64> = y[j..end].to_vec();
                let mb = xb.len();
                let grad = Self::gradient(&xb, &yb, &theta, lambda);
                let step = self.alpha / mb as f64;
                for jj in 0..d1 {
                    theta[jj] -= step * grad[jj];
                }
                j += batch;
                if j >= m {
                    j = 0;
                }
            }
        }
        theta
    }

    /// Gradient of the binary logistic loss, matching `compute_gradient`.
    fn gradient(x: &[Vec<f64>], y: &[f64], theta: &[f64], lambda: f64) -> Vec<f64> {
        let m = x.len();
        let d1 = theta.len();
        let mut residual = Vec::with_capacity(m);
        for (i, row) in x.iter().enumerate() {
            let z: f64 = row.iter().zip(theta.iter()).map(|(a, b)| a * b).sum();
            residual.push(Self::sigmoid(z) - y[i]);
        }
        let mut grad = vec![0.0f64; d1];
        for j in 0..d1 {
            let mut s = 0.0f64;
            for i in 0..m {
                s += residual[i] * x[i][j];
            }
            grad[j] = s / m as f64;
            if j > 0 {
                grad[j] += lambda / m as f64 * theta[j];
            }
        }
        grad
    }

    /// Train the model (`cv::ml::LogisticRegression::train`).
    pub fn train(&mut self, data: &TrainData, _flags: i32) -> CvResult<bool> {
        let samples = data.get_samples();
        let responses = data.responses_i32();
        let n = samples.rows();
        let dims = samples.cols();
        if n == 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "no training samples"));
        }

        // Build the sorted label map, exactly like set_label_map.
        let mut unique: Vec<i32> = responses.clone();
        unique.sort_unstable();
        unique.dedup();
        if unique.len() < 2 {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "data should have at least 2 classes",
            ));
        }
        self.forward = unique.iter().enumerate().map(|(i, &l)| (l, i as i32)).collect();
        self.reverse = self.forward.iter().map(|(&k, &v)| (v, k)).collect();

        // Append the bias column of ones.
        let x: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut row = Vec::with_capacity(dims + 1);
                row.push(1.0);
                for j in 0..dims {
                    row.push(samples.at(i, j, 0) as f64);
                }
                row
            })
            .collect();

        let n_classes = unique.len();
        let mut theta_rows = Vec::with_capacity(n_classes * (dims + 1));

        if n_classes == 2 {
            let y: Vec<f64> = responses
                .iter()
                .map(|r| *self.forward.get(r).unwrap_or(&0) as f64)
                .collect();
            let theta = self.fit_binary(&x, &y);
            theta_rows.extend(theta);
        } else {
            for &class in &unique {
                let y: Vec<f64> = responses.iter().map(|r| (*r == class) as u8 as f64).collect();
                let theta = self.fit_binary(&x, &y);
                theta_rows.extend(theta);
            }
        }

        let theta_rows_count = if n_classes == 2 { 1 } else { n_classes };
        self.thetas = Mat::<f32>::from_slice(theta_rows_count, dims + 1, 1, {
            theta_rows.into_iter().map(|v| v as f32).collect()
        })?;
        self.trained = true;
        Ok(true)
    }

    /// Predict class labels for the supplied samples
    /// (`cv::ml::LogisticRegression::predict`).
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
        let n = samples.rows();
        let dims = samples.cols();
        let n_classes = self.thetas.rows();
        let mut out = Mat::<f32>::zeros(n, 1, 1);
        let mut first = 0.0f32;

        for i in 0..n {
            let mut x = Vec::with_capacity(dims + 1);
            x.push(1.0);
            for j in 0..dims {
                x.push(samples.at(i, j, 0) as f64);
            }
            let probs: Vec<f64> = (0..n_classes)
                .map(|c| {
                    let z: f64 = x
                        .iter()
                        .zip(self.thetas.row(c).unwrap().as_slice().iter())
                        .map(|(a, b)| a * *b as f64)
                        .sum();
                    Self::sigmoid(z)
                })
                .collect();

            let internal = if n_classes == 1 {
                if probs[0] >= 0.5 { 1 } else { 0 }
            } else {
                probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            };
            let label = self.reverse.get(&(internal as i32)).copied().unwrap_or(internal as i32);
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

impl StatModel for LogisticRegression {
    fn train(&mut self, data: &TrainData, flags: i32) -> CvResult<bool> {
        Self::train(self, data, flags)
    }

    fn predict(&self, samples: &Mat<f32>, results: &mut Mat<f32>, flags: i32) -> CvResult<f32> {
        Self::predict(self, samples, Some(results), flags)
    }

    fn save(&self, file_path: &str) -> CvResult<()> {
        let lines = vec![
            format!("alpha={}", self.alpha),
            format!("num_iters={}", self.num_iters),
            format!("norm={}", self.norm),
            format!("train_method={}", self.train_method),
            format!("mini_batch_size={}", self.mini_batch_size),
            format!("n_classes={}", self.thetas.rows()),
            format!(
                "forward={}",
                self.forward
                    .iter()
                    .map(|(k, v)| format!("{k}:{v}"))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            format!(
                "thetas={}",
                self.thetas
                    .as_slice()
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        ];
        write_kv_file(file_path, "lr", &lines)
    }

    fn load(&mut self, file_path: &str) -> CvResult<()> {
        let pairs = read_kv_file(file_path, "lr")?;
        let mut n_classes = 0usize;
        let mut thetas = Vec::new();
        for (k, v) in &pairs {
            match k.as_str() {
                "alpha" => self.alpha = v.parse().unwrap_or(0.001),
                "num_iters" => self.num_iters = v.parse().unwrap_or(1000),
                "norm" => self.norm = v.parse().unwrap_or(1),
                "train_method" => self.train_method = v.parse().unwrap_or(0),
                "mini_batch_size" => self.mini_batch_size = v.parse().unwrap_or(1),
                "n_classes" => n_classes = v.parse().unwrap_or(0),
                "forward" => {
                    self.forward.clear();
                    self.reverse.clear();
                    for pair in v.split(',') {
                        if let Some((a, b)) = pair.split_once(':') {
                            let a: i32 = a.parse().unwrap_or(0);
                            let b: i32 = b.parse().unwrap_or(0);
                            self.forward.insert(a, b);
                            self.reverse.insert(b, a);
                        }
                    }
                }
                "thetas" => {
                    thetas = v
                        .split(',')
                        .filter(|s| !s.is_empty())
                        .map(|s| s.parse().unwrap_or(0.0))
                        .collect();
                }
                _ => {}
            }
        }
        let dims1 = thetas.len().checked_div(n_classes).unwrap_or(0);
        self.thetas = Mat::<f32>::from_slice(n_classes, dims1, 1, thetas)?;
        self.trained = true;
        Ok(())
    }

    fn is_trained(&self) -> bool {
        self.trained
    }

    fn get_var_count(&self) -> i32 {
        if self.thetas.cols() > 0 {
            self.thetas.cols() as i32 - 1
        } else {
            0
        }
    }

    fn is_classifier(&self) -> bool {
        true
    }
}
