//! Adaptive background/foreground segmentation.
//!
//! Ports `modules/video/src/bgfg_gaussmix2.cpp` (`BackgroundSubtractorMOG2`)
//! and `modules/video/src/bgfg_KNN.cpp` (`BackgroundSubtractorKNN`).

use opencv_core::{saturate_cast, CvError, CvResult, ErrorCode, Mat};

const SHADOW_VALUE: u8 = 127;
const FOREGROUND_VALUE: u8 = 255;
const BACKGROUND_VALUE: u8 = 0;

/// A single Gaussian mixture component used by [`BackgroundSubtractorMOG2`].
#[derive(Debug, Clone)]
struct Mix {
    weight: f32,
    mean: Vec<f32>,
    var: f32,
    background: bool,
}

struct Mog2State {
    rows: usize,
    cols: usize,
    cn: usize,
    mixes: Vec<Vec<Mix>>,
}

/// Gaussian Mixture-based background/fg foreground subtractor (MOG2).
///
/// Mirrors `cv::BackgroundSubtractorMOG2`.
pub struct BackgroundSubtractorMOG2 {
    /// Number of frames used to build the background model.
    pub history: i32,
    /// Mahalanobis distance threshold for a background match.
    pub var_threshold: f64,
    /// Whether shadows are marked with [`SHADOW_VALUE`] in the mask.
    pub detect_shadows: bool,
    nmixtures: usize,
    background_ratio: f32,
    var_init: f32,
    var_min: f32,
    var_max: f32,
    tau: f32,
    state: Option<Mog2State>,
}

impl Default for BackgroundSubtractorMOG2 {
    fn default() -> Self {
        Self::new(500, 16.0, true)
    }
}

impl BackgroundSubtractorMOG2 {
    /// Construct a MOG2 subtractor.
    ///
    /// # Arguments
    /// * `history` — length of the training history (learning rate is
    ///   `1 / history`).
    /// * `var_threshold` — threshold on the squared Mahalanobis distance.
    /// * `detect_shadows` — mark shadows in the output mask.
    pub fn new(history: i32, var_threshold: f64, detect_shadows: bool) -> Self {
        Self {
            history: history.max(1),
            var_threshold,
            detect_shadows,
            nmixtures: 5,
            background_ratio: 0.9,
            var_init: 15.0,
            var_min: 4.0,
            var_max: 75.0,
            tau: 0.5,
            state: None,
        }
    }

    fn ensure_state(&mut self, rows: usize, cols: usize, cn: usize) -> CvResult<()> {
        match &self.state {
            Some(s) if s.rows == rows && s.cols == cols && s.cn == cn => Ok(()),
            Some(_) => Err(CvError::with_code(
                ErrorCode::BadSize,
                "frame size or channels changed since the previous call",
            )),
            None => {
                let mixes = (0..rows * cols).map(|_| Vec::new()).collect();
                self.state = Some(Mog2State { rows, cols, cn, mixes });
                Ok(())
            }
        }
    }

    /// Update the background model and produce a foreground mask.
    ///
    /// The mask uses [`BACKGROUND_VALUE`] (0) for background,
    /// [`FOREGROUND_VALUE`] (255) for foreground and [`SHADOW_VALUE`] (127)
    /// for shadows.
    ///
    /// # Arguments
    /// * `frame` — current 8-bit frame.
    /// * `learning_rate` — between 0 and 1; a negative value falls back to
    ///   `1 / history`.
    pub fn apply(&mut self, frame: &Mat<u8>, learning_rate: f64) -> CvResult<Mat<u8>> {
        let rows = frame.rows();
        let cols = frame.cols();
        let cn = frame.channels();
        self.ensure_state(rows, cols, cn)?;
        let alpha = if learning_rate < 0.0 {
            1.0 / self.history as f32
        } else {
            learning_rate.clamp(0.0, 1.0) as f32
        };
        let var_thresh = self.var_threshold as f32;
        let state = self.state.as_mut().expect("state initialized");
        let mut mask = Mat::<u8>::zeros(rows, cols, 1);

        for p in 0..rows * cols {
            let r = p / cols;
            let c = p % cols;
            let sample: Vec<f32> = (0..cn).map(|ch| frame.at(r, c, ch) as f32).collect();
            let mixes = &mut state.mixes[p];

            let mut match_idx = None;
            for (k, mix) in mixes.iter().enumerate() {
                let dist2: f32 = sample
                    .iter()
                    .zip(mix.mean.iter())
                    .map(|(x, m)| (x - m) * (x - m) / mix.var)
                    .sum();
                if dist2 < var_thresh {
                    match_idx = Some(k);
                    break;
                }
            }

            if let Some(k) = match_idx {
                let mix = &mut mixes[k];
                let w = mix.weight;
                mix.weight = w + alpha * (1.0 - w);
                let rho = alpha / mix.weight.max(1e-6);
                let new_mean: Vec<f32> = sample
                    .iter()
                    .zip(mix.mean.iter())
                    .map(|(x, m)| (1.0 - rho) * m + rho * x)
                    .collect();
                let v: f32 = sample
                    .iter()
                    .zip(new_mean.iter())
                    .map(|(x, m)| (x - m) * (x - m))
                    .sum::<f32>()
                    / cn as f32;
                mix.var = ((1.0 - rho) * mix.var + rho * v).clamp(self.var_min, self.var_max);
                mix.mean = new_mean;
                for (j, other) in mixes.iter_mut().enumerate() {
                    if j != k {
                        other.weight *= 1.0 - alpha;
                    }
                }
            } else {
                let new_mix = Mix {
                    weight: alpha,
                    mean: sample.clone(),
                    var: self.var_init,
                    background: false,
                };
                if mixes.len() < self.nmixtures {
                    mixes.push(new_mix);
                } else {
                    let min = mixes
                        .iter()
                        .enumerate()
                        .min_by(|a, b| a.1.weight.partial_cmp(&b.1.weight).unwrap())
                        .map(|(i, _)| i)
                        .expect("non-empty");
                    mixes[min] = new_mix;
                }
                for other in mixes.iter_mut() {
                    other.weight *= 1.0 - alpha;
                }
            }

            // Rank components by weight / variance and label background ones.
            mixes.sort_by(|a, b| {
                (b.weight / b.var)
                    .partial_cmp(&(a.weight / a.var))
                    .unwrap()
            });
            let mut cum = 0.0f32;
            for mix in mixes.iter_mut() {
                mix.background = cum <= self.background_ratio;
                cum += mix.weight;
            }

            // Decision: match against a background component?
            let mut matched_bg = false;
            let mut matched_shadow = false;
            for mix in mixes.iter() {
                let dist2: f32 = sample
                    .iter()
                    .zip(mix.mean.iter())
                    .map(|(x, m)| (x - m) * (x - m) / mix.var)
                    .sum();
                if dist2 < var_thresh {
                    if mix.background {
                        matched_bg = true;
                        if self.detect_shadows {
                            let sample_lum: f32 = sample.iter().sum();
                            let mean_lum: f32 = mix.mean.iter().sum();
                            let dot: f32 = sample
                                .iter()
                                .zip(mix.mean.iter())
                                .map(|(x, m)| x * m)
                                .sum();
                            let sample_norm2: f32 = sample.iter().map(|x| x * x).sum();
                            let ratio = if sample_norm2 > 1e-6 {
                                dot / sample_norm2
                            } else {
                                1.0
                            };
                            matched_shadow = sample_lum < mean_lum && self.tau < ratio && ratio <= 1.0;
                        }
                    }
                    break;
                }
            }

            let label = if matched_bg {
                if matched_shadow {
                    SHADOW_VALUE
                } else {
                    BACKGROUND_VALUE
                }
            } else {
                FOREGROUND_VALUE
            };
            *mask.at_mut(r, c, 0) = label;
        }

        Ok(mask)
    }

    /// Return the background model image.
    ///
    /// Each pixel is the mean of its strongest background component, or zero
    /// when the model has not been trained yet.
    pub fn get_background_image(&self) -> Mat<u8> {
        let Some(state) = &self.state else {
            return Mat::<u8>::zeros(0, 0, 1);
        };
        let mut out = Mat::<u8>::zeros(state.rows, state.cols, state.cn);
        for p in 0..state.rows * state.cols {
            let r = p / state.cols;
            let c = p % state.cols;
            let best = state.mixes[p].iter().filter(|m| m.background).max_by(|a, b| {
                a.weight
                    .partial_cmp(&b.weight)
                    .unwrap()
            });
            if let Some(mix) = best {
                for ch in 0..state.cn {
                    *out.at_mut(r, c, ch) = saturate_cast::<u8>(mix.mean[ch] as f64);
                }
            }
        }
        out
    }
}

/// A saved background sample used by [`BackgroundSubtractorKNN`].
#[derive(Debug, Clone)]
struct KnnSample {
    value: Vec<f32>,
    background: bool,
}

struct KnnState {
    rows: usize,
    cols: usize,
    cn: usize,
    samples: Vec<Vec<KnnSample>>,
}

/// K-nearest-neighbours background subtractor.
///
/// Mirrors `cv::BackgroundSubtractorKNN`.
pub struct BackgroundSubtractorKNN {
    /// Number of frames used to build the background model.
    pub history: i32,
    /// Squared distance threshold for a neighbour match.
    pub dist2_threshold: f64,
    /// Whether shadows are marked in the mask.
    pub detect_shadows: bool,
    n_samples: usize,
    knn: usize,
    tau: f32,
    state: Option<KnnState>,
}

impl Default for BackgroundSubtractorKNN {
    fn default() -> Self {
        Self::new(500, 400.0, true)
    }
}

impl BackgroundSubtractorKNN {
    /// Construct a KNN subtractor.
    ///
    /// # Arguments
    /// * `history` — training history length.
    /// * `dist2_threshold` — squared euclidean distance threshold for a
    ///   neighbour to count as matching.
    /// * `detect_shadows` — mark shadows in the output mask.
    pub fn new(history: i32, dist2_threshold: f64, detect_shadows: bool) -> Self {
        let n_samples = 7usize;
        let raw: f64 = 0.1 * n_samples as f64 * 3.0 + 0.40;
        let knn = (raw.round() as usize).max(1);
        Self {
            history: history.max(1),
            dist2_threshold,
            detect_shadows,
            n_samples,
            knn,
            tau: 0.5,
            state: None,
        }
    }

    fn ensure_state(&mut self, rows: usize, cols: usize, cn: usize) -> CvResult<()> {
        match &self.state {
            Some(s) if s.rows == rows && s.cols == cols && s.cn == cn => Ok(()),
            Some(_) => Err(CvError::with_code(
                ErrorCode::BadSize,
                "frame size or channels changed since the previous call",
            )),
            None => {
                let samples = (0..rows * cols).map(|_| Vec::new()).collect();
                self.state = Some(KnnState { rows, cols, cn, samples });
                Ok(())
            }
        }
    }

    /// Update the KNN model and produce a foreground mask.
    ///
    /// Labels are the same as [`BackgroundSubtractorMOG2::apply`].
    pub fn apply(&mut self, frame: &Mat<u8>, learning_rate: f64) -> CvResult<Mat<u8>> {
        let rows = frame.rows();
        let cols = frame.cols();
        let cn = frame.channels();
        self.ensure_state(rows, cols, cn)?;
        let alpha = if learning_rate < 0.0 {
            1.0 / self.history as f32
        } else {
            learning_rate.clamp(0.0, 1.0) as f32
        };
        let thresh2 = self.dist2_threshold as f32;
        let state = self.state.as_mut().expect("state initialized");
        let mut mask = Mat::<u8>::zeros(rows, cols, 1);

        for p in 0..rows * cols {
            let r = p / cols;
            let c = p % cols;
            let sample: Vec<f32> = (0..cn).map(|ch| frame.at(r, c, ch) as f32).collect();
            let samples = &mut state.samples[p];

            let mut bg_neighbors = 0usize;
            let mut matched_bg_value: Option<Vec<f32>> = None;
            for s in samples.iter() {
                let dist2: f32 = sample
                    .iter()
                    .zip(s.value.iter())
                    .map(|(x, m)| (x - m) * (x - m))
                    .sum();
                if dist2 < thresh2
                    && s.background {
                        bg_neighbors += 1;
                        matched_bg_value = Some(s.value.clone());
                    }
            }

            let is_background = bg_neighbors >= self.knn;

            // Reservoir update.
            if samples.len() < self.n_samples {
                samples.push(KnnSample {
                    value: sample.clone(),
                    background: is_background || samples.len() < self.knn,
                });
            } else if alpha > 0.0 && rand_like(p, r) < alpha {
                let oldest = p % self.n_samples;
                samples[oldest] = KnnSample {
                    value: sample.clone(),
                    background: is_background,
                };
            }

            let label = if is_background {
                let mut shadow = false;
                if self.detect_shadows {
                    if let Some(ms) = matched_bg_value.as_ref() {
                        let sample_lum: f32 = sample.iter().sum();
                        let mean_lum: f32 = ms.iter().sum();
                        let dot: f32 = sample
                            .iter()
                            .zip(ms.iter())
                            .map(|(x, m)| x * m)
                            .sum();
                        let norm2: f32 = sample.iter().map(|x| x * x).sum();
                        let ratio = if norm2 > 1e-6 { dot / norm2 } else { 1.0 };
                        shadow = sample_lum < mean_lum && self.tau < ratio && ratio <= 1.0;
                    }
                }
                if shadow {
                    SHADOW_VALUE
                } else {
                    BACKGROUND_VALUE
                }
            } else {
                FOREGROUND_VALUE
            };
            *mask.at_mut(r, c, 0) = label;
        }

        Ok(mask)
    }

    /// Return the background model image (average of stored background samples).
    pub fn get_background_image(&self) -> Mat<u8> {
        let Some(state) = &self.state else {
            return Mat::<u8>::zeros(0, 0, 1);
        };
        let mut out = Mat::<u8>::zeros(state.rows, state.cols, state.cn);
        for p in 0..state.rows * state.cols {
            let r = p / state.cols;
            let c = p % state.cols;
            let bg: Vec<&KnnSample> = state.samples[p].iter().filter(|s| s.background).collect();
            if !bg.is_empty() {
                for ch in 0..state.cn {
                    let mean: f32 = bg.iter().map(|s| s.value[ch]).sum::<f32>() / bg.len() as f32;
                    *out.at_mut(r, c, ch) = saturate_cast::<u8>(mean as f64);
                }
            }
        }
        out
    }
}

/// Deterministic pseudo-random in `[0, 1)` for the reservoir replacement
/// decision; avoids pulling in a dependency.
fn rand_like(seed: usize, salt: usize) -> f32 {
    let mut x = (seed as u64).wrapping_mul(6364136223846793005).wrapping_add(salt as u64);
    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
    ((x >> 33) as f32) / (1u32 << 31) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mog2_learns_static_background() {
        let rows = 12usize;
        let cols = 12usize;
        let frame = Mat::<u8>::from_value(rows, cols, 1, 120);
        let mut bg = BackgroundSubtractorMOG2::new(500, 16.0, true);
        for _ in 0..30 {
            let mask = bg.apply(&frame, -1.0).unwrap();
            assert_eq!(mask.rows(), rows);
            assert_eq!(mask.cols(), cols);
        }
        let mask = bg.apply(&frame, -1.0).unwrap();
        for i in 0..mask.total() {
            assert_eq!(mask.as_slice()[i], BACKGROUND_VALUE, "pixel {i} not background");
        }
        let image = bg.get_background_image();
        assert_eq!(image.rows(), rows);
        assert!((image.at(6, 6, 0) as i16 - 120).abs() <= 2);
    }

    #[test]
    fn mog2_detects_new_foreground() {
        let rows = 12usize;
        let cols = 12usize;
        let bg_frame = Mat::<u8>::from_value(rows, cols, 1, 120);
        let mut subtractor = BackgroundSubtractorMOG2::new(500, 16.0, true);
        for _ in 0..30 {
            subtractor.apply(&bg_frame, 0.1).unwrap();
        }
        let mut fg_frame = bg_frame.clone();
        *fg_frame.at_mut(6, 6, 0) = 200;
        let mask = subtractor.apply(&fg_frame, -1.0).unwrap();
        assert_eq!(mask.at(6, 6, 0), FOREGROUND_VALUE);
    }

    #[test]
    fn knn_learns_static_background() {
        let rows = 12usize;
        let cols = 12usize;
        let frame = Mat::<u8>::from_value(rows, cols, 1, 90);
        let mut bg = BackgroundSubtractorKNN::new(500, 400.0, true);
        for _ in 0..30 {
            bg.apply(&frame, 0.1).unwrap();
        }
        let mask = bg.apply(&frame, -1.0).unwrap();
        for i in 0..mask.total() {
            assert_eq!(mask.as_slice()[i], BACKGROUND_VALUE);
        }
        let image = bg.get_background_image();
        assert!((image.at(6, 6, 0) as i16 - 90).abs() <= 5);
    }

    #[test]
    fn knn_detects_new_foreground() {
        let rows = 12usize;
        let cols = 12usize;
        let bg_frame = Mat::<u8>::from_value(rows, cols, 1, 90);
        let mut subtractor = BackgroundSubtractorKNN::new(500, 400.0, true);
        for _ in 0..30 {
            subtractor.apply(&bg_frame, 0.1).unwrap();
        }
        let mut fg_frame = bg_frame.clone();
        *fg_frame.at_mut(6, 6, 0) = 220;
        let mask = subtractor.apply(&fg_frame, -1.0).unwrap();
        assert_eq!(mask.at(6, 6, 0), FOREGROUND_VALUE);
    }

    #[test]
    fn rejects_size_change() {
        let mut bg = BackgroundSubtractorMOG2::default();
        bg.apply(&Mat::<u8>::zeros(8, 8, 1), -1.0).unwrap();
        assert!(bg.apply(&Mat::<u8>::zeros(8, 9, 1), -1.0).is_err());
    }
}
