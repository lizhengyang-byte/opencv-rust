//! Support Vector Machine.
//!
//! Simplified but correct SMO-trained SVM, porting the parameter model and
//! kernel definitions of `modules/ml/src/svm.cpp`. Binary C-SVC problems are
//! solved with a Platt-style SMO solver; multi-class problems are handled
//! one-vs-rest. Linear and RBF kernels are fully implemented; polynomial,
//! sigmoid, chi2 and intersection kernels follow the OpenCV formulas.

use opencv_core::{CvError, CvResult, ErrorCode, Mat, TermCriteria};

use crate::statmodel::{read_kv_file, write_kv_file, StatModel, TrainData};

/// SVM model types (`cv::ml::SVM::Types`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum SvmTypes {
    /// C-Support Vector Classification (`C_SVC = 100`).
    C_SVC = 100,
    /// nu-Support Vector Classification (`NU_SVC = 101`).
    NU_SVC = 101,
    /// Distribution estimation / one-class SVM (`ONE_CLASS = 102`).
    ONE_CLASS = 102,
    /// epsilon-Support Vector Regression (`EPS_SVR = 103`).
    EPS_SVR = 103,
    /// nu-Support Vector Regression (`NU_SVR = 104`).
    NU_SVR = 104,
}

impl SvmTypes {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Parse a model type code.
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            100 => Some(SvmTypes::C_SVC),
            101 => Some(SvmTypes::NU_SVC),
            102 => Some(SvmTypes::ONE_CLASS),
            103 => Some(SvmTypes::EPS_SVR),
            104 => Some(SvmTypes::NU_SVR),
            _ => None,
        }
    }
}

/// SVM kernel types (`cv::ml::SVM::KernelTypes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum SvmKernelTypes {
    /// Custom kernel supplied by the user (`CUSTOM = -1`).
    CUSTOM = -1,
    /// Linear kernel: `K(x, y) = xᵀy` (`LINEAR = 0`).
    LINEAR = 0,
    /// Polynomial kernel: `K(x, y) = (γ xᵀy + coef0)^degree` (`POLY = 1`).
    POLY = 1,
    /// RBF kernel: `K(x, y) = exp(-γ ‖x-y‖²)` (`RBF = 2`).
    RBF = 2,
    /// Sigmoid kernel: `K(x, y) = tanh(γ xᵀy + coef0)` (`SIGMOID = 3`).
    SIGMOID = 3,
    /// Exponential chi2 kernel (`CHI2 = 4`).
    CHI2 = 4,
    /// Histogram intersection kernel (`INTER = 5`).
    INTER = 5,
}

impl SvmKernelTypes {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Parse a kernel type code.
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            -1 => Some(SvmKernelTypes::CUSTOM),
            0 => Some(SvmKernelTypes::LINEAR),
            1 => Some(SvmKernelTypes::POLY),
            2 => Some(SvmKernelTypes::RBF),
            3 => Some(SvmKernelTypes::SIGMOID),
            4 => Some(SvmKernelTypes::CHI2),
            5 => Some(SvmKernelTypes::INTER),
            _ => None,
        }
    }
}

/// SVM parameter identifiers (`cv::ml::SVM::ParamTypes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum SvmParamTypes {
    /// C regularization parameter (`C = 0`).
    C = 0,
    /// Kernel gamma (`GAMMA = 1`).
    GAMMA = 1,
    /// epsilon-insensitive loss for SVR (`P = 2`).
    P = 2,
    /// nu parameter for nu-SVM / nu-SVR (`NU = 3`).
    NU = 3,
    /// Kernel coef0 (`COEF = 4`).
    COEF = 4,
    /// Kernel degree (`DEGREE = 5`).
    DEGREE = 5,
}

impl SvmParamTypes {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Parse a parameter identifier.
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(SvmParamTypes::C),
            1 => Some(SvmParamTypes::GAMMA),
            2 => Some(SvmParamTypes::P),
            3 => Some(SvmParamTypes::NU),
            4 => Some(SvmParamTypes::COEF),
            5 => Some(SvmParamTypes::DEGREE),
            _ => None,
        }
    }
}

/// One binary OvR model produced by the SMO solver.
#[derive(Debug, Clone, Default)]
struct BinarySvm {
    /// Lagrange multipliers for the support vectors.
    alpha: Vec<f64>,
    /// Binary labels `{-1, +1}` for the support vectors.
    y: Vec<f64>,
    /// Indices of the support vectors in the training set.
    sv_idx: Vec<usize>,
    /// Decision function bias `rho`.
    b: f64,
    /// Original class this model represents.
    class: i32,
}

/// Support Vector Machine, mirroring `cv::ml::SVM`.
#[derive(Debug, Clone)]
pub struct SVM {
    svm_type: i32,
    kernel_type: i32,
    gamma: f64,
    coef0: f64,
    degree: f64,
    c: f64,
    nu: f64,
    p: f64,
    term_crit: TermCriteria,
    /// Training samples retained for kernel evaluation.
    samples: Vec<Vec<f32>>,
    models: Vec<BinarySvm>,
    class_labels: Vec<i32>,
    var_count: i32,
    trained: bool,
}

impl Default for SVM {
    fn default() -> Self {
        Self::create()
    }
}

impl SVM {
    /// Create an empty SVM with the OpenCV defaults: C-SVC, RBF kernel,
    /// `C = 1`, `gamma = 1`, `coef0 = 0`, `degree = 0`
    /// (`cv::ml::SVM::create`).
    pub fn create() -> Self {
        Self {
            svm_type: SvmTypes::C_SVC.as_i32(),
            kernel_type: SvmKernelTypes::RBF.as_i32(),
            gamma: 1.0,
            coef0: 0.0,
            degree: 0.0,
            c: 1.0,
            nu: 0.0,
            p: 0.0,
            term_crit: TermCriteria::eps(1000, f32::EPSILON as f64),
            samples: Vec::new(),
            models: Vec::new(),
            class_labels: Vec::new(),
            var_count: 0,
            trained: false,
        }
    }

    /// Set the SVM model type (`setType`).
    pub fn set_type(&mut self, typ: SvmTypes) {
        self.svm_type = typ.as_i32();
    }

    /// Return the SVM model type (`getType`).
    pub fn get_type(&self) -> CvResult<SvmTypes> {
        SvmTypes::from_i32(self.svm_type)
            .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "unknown SVM type"))
    }

    /// Set the kernel type (`setKernel`).
    pub fn set_kernel(&mut self, kernel: SvmKernelTypes) {
        self.kernel_type = kernel.as_i32();
    }

    /// Return the kernel type (`getKernelType`).
    pub fn get_kernel_type(&self) -> CvResult<SvmKernelTypes> {
        SvmKernelTypes::from_i32(self.kernel_type)
            .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "unknown kernel type"))
    }

    /// Set the kernel degree (`setDegree`).
    pub fn set_degree(&mut self, val: f64) {
        self.degree = val;
    }
    /// Return the kernel degree (`getDegree`).
    pub fn get_degree(&self) -> f64 {
        self.degree
    }

    /// Set the kernel gamma (`setGamma`).
    pub fn set_gamma(&mut self, val: f64) {
        self.gamma = val;
    }
    /// Return the kernel gamma (`getGamma`).
    pub fn get_gamma(&self) -> f64 {
        self.gamma
    }

    /// Set the kernel coef0 (`setCoef0`).
    pub fn set_coef0(&mut self, val: f64) {
        self.coef0 = val;
    }
    /// Return the kernel coef0 (`getCoef0`).
    pub fn get_coef0(&self) -> f64 {
        self.coef0
    }

    /// Set the C regularization parameter (`setC`).
    pub fn set_c(&mut self, val: f64) {
        self.c = val;
    }
    /// Return the C regularization parameter (`getC`).
    pub fn get_c(&self) -> f64 {
        self.c
    }

    /// Set the nu parameter (`setNu`).
    pub fn set_nu(&mut self, val: f64) {
        self.nu = val;
    }
    /// Return the nu parameter (`getNu`).
    pub fn get_nu(&self) -> f64 {
        self.nu
    }

    /// Set the epsilon-insensitive loss p for SVR (`setP`).
    pub fn set_p(&mut self, val: f64) {
        self.p = val;
    }
    /// Return the p parameter (`getP`).
    pub fn get_p(&self) -> f64 {
        self.p
    }

    /// Set the termination criteria (`setTermCriteria`).
    pub fn set_term_criteria(&mut self, val: TermCriteria) {
        self.term_crit = val;
    }
    /// Return the termination criteria (`getTermCriteria`).
    pub fn get_term_criteria(&self) -> TermCriteria {
        self.term_crit
    }

    /// Set a scalar SVM parameter by identifier (`setType`).
    pub fn set_param(&mut self, param_id: SvmParamTypes, val: f64) {
        match param_id {
            SvmParamTypes::C => self.c = val,
            SvmParamTypes::GAMMA => self.gamma = val,
            SvmParamTypes::P => self.p = val,
            SvmParamTypes::NU => self.nu = val,
            SvmParamTypes::COEF => self.coef0 = val,
            SvmParamTypes::DEGREE => self.degree = val,
        }
    }

    /// Read a scalar SVM parameter by identifier (`getType`).
    pub fn get_param(&self, param_id: SvmParamTypes) -> f64 {
        match param_id {
            SvmParamTypes::C => self.c,
            SvmParamTypes::GAMMA => self.gamma,
            SvmParamTypes::P => self.p,
            SvmParamTypes::NU => self.nu,
            SvmParamTypes::COEF => self.coef0,
            SvmParamTypes::DEGREE => self.degree,
        }
    }

    /// Evaluate the configured kernel on two vectors.
    fn kernel(&self, x: &[f32], y: &[f32]) -> CvResult<f64> {
        let typ = SvmKernelTypes::from_i32(self.kernel_type)
            .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "unknown kernel type"))?;
        let dot: f64 = x.iter().zip(y.iter()).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        match typ {
            SvmKernelTypes::LINEAR => Ok(dot),
            SvmKernelTypes::RBF => {
                let mut s = 0.0f64;
                for (a, b) in x.iter().zip(y.iter()) {
                    let t = (*a - *b) as f64;
                    s += t * t;
                }
                Ok((-self.gamma * s).exp())
            }
            SvmKernelTypes::POLY => Ok((self.gamma * dot + self.coef0).powf(self.degree)),
            SvmKernelTypes::SIGMOID => Ok((self.gamma * dot + self.coef0).tanh()),
            SvmKernelTypes::CHI2 => {
                let mut chi2 = 0.0f64;
                for (a, b) in x.iter().zip(y.iter()) {
                    let divisor = (*a + *b) as f64;
                    if divisor != 0.0 {
                        let d = (*a - *b) as f64;
                        chi2 += d * d / divisor;
                    }
                }
                Ok((-self.gamma * chi2).exp())
            }
            SvmKernelTypes::INTER => Ok(x.iter().zip(y.iter()).map(|(a, b)| (*a).min(*b) as f64).sum()),
            SvmKernelTypes::CUSTOM => Err(CvError::with_code(
                ErrorCode::NotImplemented,
                "custom kernels are not supported in this port",
            )),
        }
    }

    /// Train the SVM (`cv::ml::SVM::train`).
    pub fn train(&mut self, data: &TrainData, _flags: i32) -> CvResult<bool> {
        let svm_type = SvmTypes::from_i32(self.svm_type)
            .ok_or_else(|| CvError::with_code(ErrorCode::Generic, "unknown SVM type"))?;
        match svm_type {
            SvmTypes::C_SVC | SvmTypes::NU_SVC => self.train_classification(data),
            SvmTypes::ONE_CLASS | SvmTypes::EPS_SVR | SvmTypes::NU_SVR => Err(CvError::with_code(
                ErrorCode::NotImplemented,
                "one-class and regression SVMs are not implemented in this port",
            )),
        }
    }

    fn train_classification(&mut self, data: &TrainData) -> CvResult<bool> {
        let samples_mat = data.get_samples();
        let responses = data.responses_i32();
        let n = samples_mat.rows();
        let dims = samples_mat.cols();
        if n == 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "no training samples"));
        }
        self.var_count = dims as i32;
        self.samples = (0..n)
            .map(|i| samples_mat.as_slice()[i * dims..(i + 1) * dims].to_vec())
            .collect();

        let mut labels: Vec<i32> = responses.clone();
        labels.sort_unstable();
        labels.dedup();
        self.class_labels = labels;

        let tol = 1e-3;
        let max_passes = self.term_crit.max_count.max(2);

        let mut models = Vec::new();
        for &class in &self.class_labels {
            let y: Vec<f64> = responses
                .iter()
                .map(|r| if *r == class { 1.0 } else { -1.0 })
                .collect();
            let (alpha, b) = self.solve_smo(&self.samples, &y, self.c, tol, max_passes)?;

            let mut sv_idx = Vec::new();
            let mut sv_alpha = Vec::new();
            let mut sv_y = Vec::new();
            for (i, &a) in alpha.iter().enumerate() {
                if a > 1e-6 {
                    sv_idx.push(i);
                    sv_alpha.push(a);
                    sv_y.push(y[i]);
                }
            }
            models.push(BinarySvm {
                alpha: sv_alpha,
                y: sv_y,
                sv_idx,
                b,
                class,
            });
        }
        self.models = models;
        self.trained = true;
        Ok(true)
    }

    /// Platt SMO solver for a binary C-SVC problem.
    fn solve_smo(
        &self,
        x: &[Vec<f32>],
        y: &[f64],
        c: f64,
        tol: f64,
        max_passes: i32,
    ) -> CvResult<(Vec<f64>, f64)> {
        let n = x.len();
        let mut alpha = vec![0.0f64; n];
        let mut b = 0.0f64;
        let mut passes = 0i32;

        let kernel_at = |i: usize, j: usize| self.kernel(&x[i], &x[j]);

        let f = |i: usize, alpha: &[f64], b: f64| -> CvResult<f64> {
            let mut s = 0.0f64;
            for (j, &a) in alpha.iter().enumerate() {
                if a != 0.0 {
                    s += a * y[j] * kernel_at(i, j)?;
                }
            }
            Ok(s + b)
        };

        while passes < max_passes {
            let mut changed = 0usize;
            for i in 0..n {
                let fi = f(i, &alpha, b)?;
                let ei = fi - y[i];
                let kkt_violated = (y[i] * ei < -tol && alpha[i] < c)
                    || (y[i] * ei > tol && alpha[i] > 0.0);
                if !kkt_violated {
                    continue;
                }
                // Pick a second index j != i.
                let mut j = (i + 1 + (i % 3)) % n;
                while j == i {
                    j = (j + 1) % n;
                }
                let fj = f(j, &alpha, b)?;
                let ej = fj - y[j];

                let kii = kernel_at(i, i)?;
                let kjj = kernel_at(j, j)?;
                let kij = kernel_at(i, j)?;
                let eta = 2.0 * kij - kii - kjj;
                if eta >= 0.0 {
                    continue;
                }

                let ai_old = alpha[i];
                let aj_old = alpha[j];
                let (low, high) = if y[i] != y[j] {
                    (0.0f64.max(aj_old - ai_old), c.min(c + aj_old - ai_old))
                } else {
                    (0.0f64.max(ai_old + aj_old - c), c.min(ai_old + aj_old))
                };
                if (low - high).abs() < f64::EPSILON {
                    continue;
                }

                let mut aj_new = aj_old - y[j] * (ei - ej) / eta;
                if aj_new > high {
                    aj_new = high;
                } else if aj_new < low {
                    aj_new = low;
                }
                if (aj_new - aj_old).abs() < 1e-5 {
                    continue;
                }
                let mut ai_new = ai_old + y[i] * y[j] * (aj_old - aj_new);
                if ai_new > c {
                    ai_new = c;
                } else if ai_new < 0.0 {
                    ai_new = 0.0;
                }

                let bi1 = b - ei
                    - (ai_new - ai_old) * y[i] * kii
                    - (aj_new - aj_old) * y[j] * kij;
                let bi2 = b - ej
                    - (ai_new - ai_old) * y[i] * kij
                    - (aj_new - aj_old) * y[j] * kjj;
                b = if ai_new > 0.0 && ai_new < c {
                    bi1
                } else if aj_new > 0.0 && aj_new < c {
                    bi2
                } else {
                    (bi1 + bi2) / 2.0
                };

                alpha[i] = ai_new;
                alpha[j] = aj_new;
                changed += 1;
            }
            if changed == 0 {
                passes += 1;
            } else {
                passes = 0;
            }
        }
        Ok((alpha, b))
    }

    /// Evaluate the decision function for one sample, returning one signed
    /// score per OvR model (`cv::ml::SVM::getDecisionFunction`).
    pub fn decision_function(&self, sample: &[f32]) -> CvResult<Vec<f64>> {
        if !self.trained {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "SVM should be trained first",
            ));
        }
        let mut scores = Vec::with_capacity(self.models.len());
        for model in &self.models {
            let mut s = 0.0f64;
            for (a, (sv, &yv)) in model.alpha.iter().zip(model.sv_idx.iter().zip(model.y.iter())) {
                s += a * yv * self.kernel(sample, &self.samples[*sv])?;
            }
            scores.push(s + model.b);
        }
        Ok(scores)
    }

    /// Return the support vectors as an `SV × d` matrix (`cv::ml::SVM::getSupportVectors`).
    pub fn get_support_vectors(&self) -> CvResult<Mat<f32>> {
        if !self.trained {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "SVM should be trained first",
            ));
        }
        let dims = self.var_count as usize;
        let mut rows = Vec::new();
        let mut count = 0usize;
        for model in &self.models {
            for &sv in &model.sv_idx {
                rows.extend_from_slice(&self.samples[sv]);
                count += 1;
            }
        }
        Mat::<f32>::from_slice(count, dims, 1, rows)
    }

    /// Predict class labels for the supplied samples (`cv::ml::SVM::predict`).
    pub fn predict(
        &self,
        samples: &Mat<f32>,
        results: Option<&mut Mat<f32>>,
        _flags: i32,
    ) -> CvResult<f32> {
        if !self.trained {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "SVM should be trained first",
            ));
        }
        let n = samples.rows();
        let dims = samples.cols();
        let mut out = Mat::<f32>::zeros(n, 1, 1);
        let mut first = 0.0f32;
        for i in 0..n {
            let row = &samples.as_slice()[i * dims..(i + 1) * dims];
            let scores = self.decision_function(row)?;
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

impl StatModel for SVM {
    fn train(&mut self, data: &TrainData, flags: i32) -> CvResult<bool> {
        Self::train(self, data, flags)
    }

    fn predict(&self, samples: &Mat<f32>, results: &mut Mat<f32>, flags: i32) -> CvResult<f32> {
        Self::predict(self, samples, Some(results), flags)
    }

    fn save(&self, file_path: &str) -> CvResult<()> {
        let mut lines = vec![
            format!("svm_type={}", self.svm_type),
            format!("kernel_type={}", self.kernel_type),
            format!("gamma={}", self.gamma),
            format!("coef0={}", self.coef0),
            format!("degree={}", self.degree),
            format!("c={}", self.c),
            format!("nu={}", self.nu),
            format!("p={}", self.p),
            format!("var_count={}", self.var_count),
            format!(
                "class_labels={}",
                self.class_labels
                    .iter()
                    .map(|l| l.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        ];
        for (m, model) in self.models.iter().enumerate() {
            lines.push(format!("model_{m}_class={}", model.class));
            lines.push(format!("model_{m}_b={}", model.b));
            lines.push(format!("model_{m}_alpha={}", join(&model.alpha)));
            lines.push(format!("model_{m}_y={}", join(&model.y)));
            lines.push(format!(
                "model_{m}_sv_idx={}",
                model.sv_idx
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ));
        }
        write_kv_file(file_path, "svm", &lines)
    }

    fn load(&mut self, file_path: &str) -> CvResult<()> {
        let pairs = read_kv_file(file_path, "svm")?;
        for (k, v) in &pairs {
            match k.as_str() {
                "svm_type" => self.svm_type = v.parse().unwrap_or(100),
                "kernel_type" => self.kernel_type = v.parse().unwrap_or(2),
                "gamma" => self.gamma = v.parse().unwrap_or(1.0),
                "coef0" => self.coef0 = v.parse().unwrap_or(0.0),
                "degree" => self.degree = v.parse().unwrap_or(0.0),
                "c" => self.c = v.parse().unwrap_or(1.0),
                "nu" => self.nu = v.parse().unwrap_or(0.0),
                "p" => self.p = v.parse().unwrap_or(0.0),
                "var_count" => self.var_count = v.parse().unwrap_or(0),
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
        // Reconstruct models from prefixed keys.
        let mut model_keys: Vec<usize> = pairs
            .iter()
            .filter_map(|(k, _)| k.strip_prefix("model_")?.split('_').next()?.parse().ok())
            .collect();
        model_keys.sort_unstable();
        model_keys.dedup();
        let mut models = Vec::new();
        for &m in &model_keys {
            let mut model = BinarySvm::default();
            for (k, v) in &pairs {
                match k.as_str() {
                    key if key == format!("model_{m}_class") => model.class = v.parse().unwrap_or(0),
                    key if key == format!("model_{m}_b") => model.b = v.parse().unwrap_or(0.0),
                    key if key == format!("model_{m}_alpha") => model.alpha = split(v),
                    key if key == format!("model_{m}_y") => model.y = split(v),
                    key if key == format!("model_{m}_sv_idx") => {
                        model.sv_idx = v
                            .split(',')
                            .filter(|s| !s.is_empty())
                            .map(|s| s.parse().unwrap_or(0))
                            .collect();
                    }
                    _ => {}
                }
            }
            models.push(model);
        }
        self.models = models;
        self.trained = true;
        Ok(())
    }

    fn is_trained(&self) -> bool {
        self.trained
    }

    fn get_var_count(&self) -> i32 {
        self.var_count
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
