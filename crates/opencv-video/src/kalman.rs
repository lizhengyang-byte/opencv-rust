//! Linear Kalman filter.
//!
//! Ports `modules/video/src/kalman.cpp` (`cv::KalmanFilter`).

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

fn mat_mul(a: &Mat<f32>, b: &Mat<f32>) -> CvResult<Mat<f32>> {
    if a.cols() != b.rows() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "matrix multiply dimension mismatch",
        ));
    }
    let (m, n, k) = (a.rows(), a.cols(), b.cols());
    let mut out = vec![0.0f32; m * k];
    for i in 0..m {
        for j in 0..k {
            let mut sum = 0.0f32;
            for p in 0..n {
                sum += a.at(i, p, 0) * b.at(p, j, 0);
            }
            out[i * k + j] = sum;
        }
    }
    Mat::from_slice(m, k, 1, out)
}

fn mat_add(a: &Mat<f32>, b: &Mat<f32>) -> CvResult<Mat<f32>> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "matrix addition dimension mismatch",
        ));
    }
    let data: Vec<f32> = a
        .as_slice()
        .iter()
        .zip(b.as_slice().iter())
        .map(|(x, y)| x + y)
        .collect();
    Mat::from_slice(a.rows(), a.cols(), 1, data)
}

fn mat_sub(a: &Mat<f32>, b: &Mat<f32>) -> CvResult<Mat<f32>> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "matrix subtraction dimension mismatch",
        ));
    }
    let data: Vec<f32> = a
        .as_slice()
        .iter()
        .zip(b.as_slice().iter())
        .map(|(x, y)| x - y)
        .collect();
    Mat::from_slice(a.rows(), a.cols(), 1, data)
}

fn mat_transpose(a: &Mat<f32>) -> Mat<f32> {
    let mut out = Mat::<f32>::zeros(a.cols(), a.rows(), 1);
    for r in 0..a.rows() {
        for c in 0..a.cols() {
            *out.at_mut(c, r, 0) = a.at(r, c, 0);
        }
    }
    out
}

/// Solve `A X = B` by Gaussian elimination with partial pivoting.
///
/// `A` is `n x n`, `B` is `n x k`; the result `X` is `n x k`.
fn mat_solve(a: &Mat<f32>, b: &Mat<f32>) -> CvResult<Mat<f32>> {
    let n = a.rows();
    if a.cols() != n || b.rows() != n {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "solve expects square A and matching rows in B",
        ));
    }
    let k = b.cols();
    let mut aug = vec![0.0f32; n * (n + k)];
    for r in 0..n {
        for c in 0..n {
            aug[r * (n + k) + c] = a.at(r, c, 0);
        }
        for c in 0..k {
            aug[r * (n + k) + n + c] = b.at(r, c, 0);
        }
    }

    for col in 0..n {
        let mut pivot = col;
        let mut best = aug[col * (n + k) + col].abs();
        for r in col + 1..n {
            let v = aug[r * (n + k) + col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best < 1e-10 {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "singular system in Kalman solve",
            ));
        }
        if pivot != col {
            for c in 0..n + k {
                aug.swap(col * (n + k) + c, pivot * (n + k) + c);
            }
        }
        let diag = aug[col * (n + k) + col];
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r * (n + k) + col] / diag;
            for c in col..n + k {
                aug[r * (n + k) + c] -= factor * aug[col * (n + k) + c];
            }
        }
    }

    let mut x = vec![0.0f32; n * k];
    for r in 0..n {
        let diag = aug[r * (n + k) + r];
        for c in 0..k {
            x[r * k + c] = aug[r * (n + k) + n + c] / diag;
        }
    }
    Mat::from_slice(n, k, 1, x)
}

/// Compute `A Bᵀ + C`.
fn gemm_2t(a: &Mat<f32>, b: &Mat<f32>, c: &Mat<f32>) -> CvResult<Mat<f32>> {
    let bt = mat_transpose(b);
    let abt = mat_mul(a, &bt)?;
    mat_add(&abt, c)
}

/// A linear Kalman filter, matching `cv::KalmanFilter`.
///
/// All public matrices are single-channel 32-bit floating point.
pub struct KalmanFilter {
    /// Predicted state estimate (`statePre`), `dynam_params x 1`.
    pub state_pre: Mat<f32>,
    /// Corrected state estimate (`statePost`), `dynam_params x 1`.
    pub state_post: Mat<f32>,
    /// State transition matrix (`transitionMatrix`), `dynam_params x dynam_params`.
    pub transition_matrix: Mat<f32>,
    /// Measurement projection matrix (`measurementMatrix`),
    /// `measure_params x dynam_params`.
    pub measurement_matrix: Mat<f32>,
    /// Process noise covariance (`processNoiseCov`),
    /// `dynam_params x dynam_params`.
    pub process_noise_cov: Mat<f32>,
    /// Measurement noise covariance (`measurementNoiseCov`),
    /// `measure_params x measure_params`.
    pub measurement_noise_cov: Mat<f32>,
    /// Kalman gain (`gain`), `dynam_params x measure_params`.
    pub gain: Mat<f32>,
    /// Posterior error covariance (`errorCovPost`),
    /// `dynam_params x dynam_params`.
    pub error_cov_post: Mat<f32>,

    error_cov_pre: Mat<f32>,
    control_matrix: Mat<f32>,
    control_params: i32,
    dynam_params: i32,
    measure_params: i32,
}

impl KalmanFilter {
    /// Initialize a new filter.
    ///
    /// # Arguments
    /// * `dynam_params` — number of state variables (`DP`).
    /// * `measure_params` — number of measured variables (`MP`).
    /// * `control_params` — number of control inputs (`CP`); zero disables the
    ///   control matrix.
    ///
    /// # Errors
    /// * [`ErrorCode::OutOfRange`] if `dynam_params` or `measure_params` is
    ///   not positive.
    pub fn new(dynam_params: i32, measure_params: i32, control_params: i32) -> CvResult<Self> {
        if dynam_params <= 0 || measure_params <= 0 {
            return Err(CvError::with_code(
                ErrorCode::OutOfRange,
                "dynam_params and measure_params must be positive",
            ));
        }
        let dp = dynam_params as usize;
        let mp = measure_params as usize;
        let cp = control_params.max(0) as usize;

        let state_pre = Mat::<f32>::zeros(dp, 1, 1);
        let state_post = Mat::<f32>::zeros(dp, 1, 1);
        let transition_matrix = Mat::<f32>::eye(dp);
        let process_noise_cov = Mat::<f32>::eye(dp);
        let measurement_matrix = Mat::<f32>::zeros(mp, dp, 1);
        let measurement_noise_cov = Mat::<f32>::eye(mp);
        let error_cov_pre = Mat::<f32>::zeros(dp, dp, 1);
        let error_cov_post = Mat::<f32>::zeros(dp, dp, 1);
        let gain = Mat::<f32>::zeros(dp, mp, 1);
        let control_matrix = if cp > 0 {
            Mat::<f32>::zeros(dp, cp, 1)
        } else {
            Mat::<f32>::zeros(0, 0, 1)
        };

        Ok(Self {
            state_pre,
            state_post,
            transition_matrix,
            measurement_matrix,
            process_noise_cov,
            measurement_noise_cov,
            gain,
            error_cov_post,
            error_cov_pre,
            control_matrix,
            control_params: control_params.max(0),
            dynam_params,
            measure_params,
        })
    }

    /// Number of state variables.
    pub fn dynam_params(&self) -> i32 {
        self.dynam_params
    }

    /// Number of measured variables.
    pub fn measure_params(&self) -> i32 {
        self.measure_params
    }

    /// Predict the next state, matching `cv::KalmanFilter::predict`.
    ///
    /// # Arguments
    /// * `control` — optional external control vector (`CP x 1`); ignored when
    ///   the filter was created without control parameters.
    pub fn predict(&mut self, control: Option<&Mat<f32>>) -> CvResult<&Mat<f32>> {
        // statePre = A * statePost
        self.state_pre = mat_mul(&self.transition_matrix, &self.state_post)?;

        if let Some(u) = control {
            if self.control_params > 0 && !self.control_matrix.is_empty() {
                let bu = mat_mul(&self.control_matrix, u)?;
                self.state_pre = mat_add(&self.state_pre, &bu)?;
            }
        }

        // temp1 = A * errorCovPost
        let temp1 = mat_mul(&self.transition_matrix, &self.error_cov_post)?;
        // errorCovPre = temp1 * Aᵀ + Q
        self.error_cov_pre = gemm_2t(&temp1, &self.transition_matrix, &self.process_noise_cov)?;

        // No measurement before the next predict: copy prediction to posterior.
        self.state_post = self.state_pre.clone();
        self.error_cov_post = self.error_cov_pre.clone();

        Ok(&self.state_pre)
    }

    /// Correct the predicted state with a measurement, matching
    /// `cv::KalmanFilter::correct`.
    ///
    /// # Arguments
    /// * `measurement` — observed vector (`MP x 1`).
    pub fn correct(&mut self, measurement: &Mat<f32>) -> CvResult<&Mat<f32>> {
        // temp2 = H * errorCovPre
        let temp2 = mat_mul(&self.measurement_matrix, &self.error_cov_pre)?;
        // temp3 = temp2 * Hᵀ + R
        let temp3 = gemm_2t(&temp2, &self.measurement_matrix, &self.measurement_noise_cov)?;
        // temp4 = inv(temp3) * temp2
        let temp4 = mat_solve(&temp3, &temp2)?;
        // gain = temp4ᵀ
        self.gain = mat_transpose(&temp4);

        // temp5 = z - H * statePre
        let hxp = mat_mul(&self.measurement_matrix, &self.state_pre)?;
        let temp5 = mat_sub(measurement, &hxp)?;

        // statePost = statePre + gain * temp5
        let g5 = mat_mul(&self.gain, &temp5)?;
        self.state_post = mat_add(&self.state_pre, &g5)?;

        // errorCovPost = errorCovPre - gain * temp2
        let g2 = mat_mul(&self.gain, &temp2)?;
        self.error_cov_post = mat_sub(&self.error_cov_pre, &g2)?;

        Ok(&self.state_post)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant_velocity_filter() -> KalmanFilter {
        // DP = 4: [x, y, vx, vy]; MP = 2: [x, y].
        let mut kf = KalmanFilter::new(4, 2, 0).unwrap();
        let a = [
            1.0, 0.0, 1.0, 0.0,
            0.0, 1.0, 0.0, 1.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        kf.transition_matrix = Mat::from_slice(4, 4, 1, a.to_vec()).unwrap();
        let h = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
        ];
        kf.measurement_matrix = Mat::from_slice(2, 4, 1, h.to_vec()).unwrap();
        for i in 0..4 {
            *kf.error_cov_post.at_mut(i, i, 0) = 1.0;
        }
        kf
    }

    #[test]
    fn predict_correct_shapes_and_converge() {
        let mut kf = constant_velocity_filter();
        // Initial state: position (10, 20), velocity zero.
        *kf.state_post.at_mut(0, 0, 0) = 10.0;
        *kf.state_post.at_mut(1, 0, 0) = 20.0;

        let measurement = Mat::from_slice(2, 1, 1, vec![12.0, 22.0]).unwrap();
        kf.predict(None).unwrap();
        let post = kf.correct(&measurement).unwrap();

        assert_eq!(post.rows(), 4);
        assert_eq!(post.cols(), 1);
        // Corrected position should sit between prediction and measurement.
        let x = post.at(0, 0, 0);
        let y = post.at(1, 0, 0);
        assert!(x > 10.0 && x < 12.0, "x = {x}");
        assert!(y > 20.0 && y < 22.0, "y = {y}");
        assert_eq!(kf.gain.rows(), 4);
        assert_eq!(kf.gain.cols(), 2);
    }

    #[test]
    fn multiple_cycles_track_constant_position() {
        let mut kf = constant_velocity_filter();
        for i in 0..20 {
            kf.predict(None).unwrap();
            let measurement = Mat::from_slice(2, 1, 1, vec![30.0, 40.0]).unwrap();
            kf.correct(&measurement).unwrap();
            let _ = i;
        }
        let x = kf.state_post.at(0, 0, 0);
        let y = kf.state_post.at(1, 0, 0);
        assert!((x - 30.0).abs() < 2.0, "x = {x}");
        assert!((y - 40.0).abs() < 2.0, "y = {y}");
    }

    #[test]
    fn rejects_nonpositive_dimensions() {
        assert!(KalmanFilter::new(0, 2, 0).is_err());
        assert!(KalmanFilter::new(4, 0, 0).is_err());
    }
}
