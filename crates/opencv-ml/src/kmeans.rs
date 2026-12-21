//! K-means clustering.
//!
//! Port of `modules/core/src/kmeans.cpp` (Lloyd's algorithm with random or
//! k-means++ initialization, multiple restarts and empty-cluster reassignment).

use opencv_core::{CvError, CvResult, ErrorCode, Mat, TermCriteria};

use crate::statmodel::Rng;

/// K-means initialization flags (`cv::KmeansFlags`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum KmeansFlags {
    /// Choose initial centers randomly (`KMEANS_RANDOM_CENTERS = 0`).
    KMEANS_RANDOM_CENTERS = 0,
    /// Use the labels supplied in `best_labels` as the initial assignment
    /// (`KMEANS_USE_INITIAL_LABELS = 1`).
    KMEANS_USE_INITIAL_LABELS = 1,
    /// Initialize centers with the k-means++ algorithm (`KMEANS_PP_CENTERS = 2`).
    KMEANS_PP_CENTERS = 2,
}

impl KmeansFlags {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Parse a flag code, defaulting to [`KmeansFlags::KMEANS_RANDOM_CENTERS`].
    #[inline]
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => KmeansFlags::KMEANS_USE_INITIAL_LABELS,
            2 => KmeansFlags::KMEANS_PP_CENTERS,
            _ => KmeansFlags::KMEANS_RANDOM_CENTERS,
        }
    }
}

const SPP_TRIALS: usize = 3;

fn l2_sqr(a: &[f32], b: &[f32]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        let t = (*x - *y) as f64;
        s += t * t;
    }
    s
}

/// K-means clustering, mirroring `cv::kmeans`.
///
/// * `data` — `N × d` matrix, one sample per row.
/// * `k` — number of clusters.
/// * `best_labels` — on entry may hold the initial labels when
///   [`KmeansFlags::KMEANS_USE_INITIAL_LABELS`] is set; on exit it receives the
///   best assignment found, as an `N × 1` matrix of integers.
/// * `criteria` — termination criteria.
/// * `attempts` — number of restarts with different initializations.
/// * `flags` — combination of [`KmeansFlags`] codes.
/// * `centers` — optional output receiving the `k × d` cluster centers.
///
/// Returns the compactness (sum of squared distances to the nearest center) of
/// the best partition.
pub fn kmeans(
    data: &Mat<f32>,
    k: i32,
    best_labels: &mut Mat<i32>,
    criteria: TermCriteria,
    attempts: i32,
    flags: i32,
    centers: Option<&mut Mat<f32>>,
) -> CvResult<f64> {
    let n = data.rows();
    let dims = data.cols();
    if data.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "k-means expects a single-channel samples matrix",
        ));
    }
    if k <= 0 {
        return Err(CvError::with_code(ErrorCode::OutOfRange, "k must be positive"));
    }
    if n < k as usize {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "there can't be more clusters than elements",
        ));
    }
    if best_labels.rows() != n || best_labels.cols() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "best_labels must be an N x 1 matrix",
        ));
    }

    let k = k as usize;
    let attempts = attempts.max(1);

    // Termination criteria, exactly as in cv::kmeans.
    let mut epsilon = if criteria.is_eps() {
        criteria.epsilon.max(0.0)
    } else {
        f32::EPSILON as f64
    };
    epsilon *= epsilon;
    let mut max_count = if criteria.is_count() {
        criteria.max_count.clamp(2, 100)
    } else {
        100
    };
    if k == 1 {
        max_count = 2;
    }

    let use_initial_labels = (flags & KmeansFlags::KMEANS_USE_INITIAL_LABELS.as_i32()) != 0;
    let use_pp = (flags & KmeansFlags::KMEANS_PP_CENTERS.as_i32()) != 0;

    if use_initial_labels {
        for i in 0..n {
            let label = best_labels.at(i, 0, 0);
            if label < 0 || label as usize >= k {
                return Err(CvError::with_code(
                    ErrorCode::OutOfRange,
                    "initial label out of range [0, k)",
                ));
            }
        }
    }

    let samples: Vec<Vec<f32>> = (0..n)
        .map(|i| data.as_slice()[i * dims..(i + 1) * dims].to_vec())
        .collect();

    // Bounding box for random center generation.
    let mut box_min = vec![f32::INFINITY; dims];
    let mut box_max = vec![f32::NEG_INFINITY; dims];
    if !use_pp {
        for s in &samples {
            for (j, v) in s.iter().enumerate() {
                box_min[j] = box_min[j].min(*v);
                box_max[j] = box_max[j].max(*v);
            }
        }
    }

    let mut rng = Rng::new(0);

    let mut labels = vec![0i32; n];
    if use_initial_labels {
        labels.copy_from_slice(best_labels.as_slice());
    }

    let mut best_compactness = f64::INFINITY;
    let mut best_out_labels = labels.clone();
    let mut best_centers: Vec<Vec<f32>> = vec![vec![0.0; dims]; k];

    for attempt in 0..attempts {
        let mut center = vec![vec![0.0f32; dims]; k];
        let mut old_center = vec![vec![0.0f32; dims]; k];
        let mut compactness = 0.0f64;
        let mut iter = 0;

        loop {
            std::mem::swap(&mut center, &mut old_center);

            if iter == 0 && (attempt > 0 || !use_initial_labels) {
                if use_pp {
                    generate_centers_pp(&samples, &mut center, k, &mut rng, SPP_TRIALS);
                } else {
                    generate_random_centers(dims, &box_min, &box_max, &mut center, &mut rng);
                }
            } else {
                // Recompute centers from the current assignment.
                for c in center.iter_mut() {
                    c.fill(0.0);
                }
                let mut counters = vec![0usize; k];
                for i in 0..n {
                    let c = labels[i] as usize;
                    counters[c] += 1;
                    for j in 0..dims {
                        center[c][j] += samples[i][j];
                    }
                }

                // Empty cluster reassignment.
                for k_empty in 0..k {
                    if counters[k_empty] != 0 {
                        continue;
                    }
                    let mut max_k = 0usize;
                    for k1 in 1..k {
                        if counters[max_k] < counters[k1] {
                            max_k = k1;
                        }
                    }
                    let scale = 1.0 / counters[max_k] as f32;
                    let base: Vec<f32> = center[max_k].iter().map(|v| v * scale).collect();
                    let mut max_dist = 0.0f64;
                    let mut farthest = 0usize;
                    for i in 0..n {
                        if labels[i] as usize != max_k {
                            continue;
                        }
                        let d = l2_sqr(&samples[i], &base);
                        if max_dist <= d {
                            max_dist = d;
                            farthest = i;
                        }
                    }
                    counters[max_k] -= 1;
                    counters[k_empty] += 1;
                    labels[farthest] = k_empty as i32;
                    for j in 0..dims {
                        center[max_k][j] -= samples[farthest][j];
                        center[k_empty][j] += samples[farthest][j];
                    }
                }

                for c in 0..k {
                    let scale = 1.0 / counters[c] as f32;
                    for j in 0..dims {
                        center[c][j] *= scale;
                    }
                }
            }

            let is_last = if iter == 0 {
                false
            } else {
                let mut shift = 0.0f64;
                for c in 0..k {
                    for j in 0..dims {
                        let t = (center[c][j] - old_center[c][j]) as f64;
                        shift += t * t;
                    }
                }
                shift <= epsilon
            };
            let stop = (iter + 1) >= max_count.max(2) || is_last;
            iter += 1;

            if stop {
                // Final assignment; do not re-assign afterwards to avoid empty clusters.
                for i in 0..n {
                    let (best, dist) = nearest_center(&samples[i], &center);
                    labels[i] = best as i32;
                    compactness += dist;
                }
                break;
            }

            // Assign every sample to the nearest center.
            for i in 0..n {
                let (best, _) = nearest_center(&samples[i], &center);
                labels[i] = best as i32;
            }
        }

        if compactness < best_compactness {
            best_compactness = compactness;
            best_out_labels.copy_from_slice(&labels);
            best_centers = center;
        }
    }

    best_labels
        .as_slice_mut()
        .copy_from_slice(&best_out_labels);
    if let Some(centers_out) = centers {
        let mut data_out = Vec::with_capacity(k * dims);
        for c in &best_centers {
            data_out.extend_from_slice(c);
        }
        *centers_out = Mat::<f32>::from_slice(k, dims, 1, data_out)?;
    }

    Ok(best_compactness)
}

fn nearest_center(sample: &[f32], centers: &[Vec<f32>]) -> (usize, f64) {
    let mut best = 0usize;
    let mut min_dist = f64::INFINITY;
    for (c, center) in centers.iter().enumerate() {
        let d = l2_sqr(sample, center);
        if min_dist > d {
            min_dist = d;
            best = c;
        }
    }
    (best, min_dist)
}

fn generate_random_centers(
    dims: usize,
    box_min: &[f32],
    box_max: &[f32],
    centers: &mut [Vec<f32>],
    rng: &mut Rng,
) {
    let margin = 1.0 / dims as f64;
    for center in centers.iter_mut() {
        for j in 0..dims {
            let range = (box_max[j] - box_min[j]) as f64;
            let v = (rng.next_f64() * (1.0 + margin * 2.0) - margin) * range + box_min[j] as f64;
            center[j] = v as f32;
        }
    }
}

/// k-means++ seeding (Arthur & Vassilvitskii, 2007), port of
/// `generateCentersPP`.
fn generate_centers_pp(
    samples: &[Vec<f32>],
    out_centers: &mut [Vec<f32>],
    k: usize,
    rng: &mut Rng,
    trials: usize,
) {
    let n = samples.len();
    let dims = samples[0].len();
    let mut centers_idx = vec![0usize; k];
    centers_idx[0] = rng.modulo(n);

    let mut dist = vec![0.0f64; n];
    let mut tdist = vec![0.0f64; n];
    let mut tdist2 = vec![0.0f64; n];

    let mut sum0 = 0.0f64;
    for i in 0..n {
        dist[i] = l2_sqr(&samples[i], &samples[centers_idx[0]]);
        sum0 += dist[i];
    }

    for kk in 1..k {
        let mut best_sum = f64::INFINITY;
        let mut best_center = usize::MAX;

        for _ in 0..trials {
            let mut p = rng.next_f64() * sum0;
            let mut ci = 0usize;
            while ci < n - 1 {
                p -= dist[ci];
                if p <= 0.0 {
                    break;
                }
                ci += 1;
            }
            for i in 0..n {
                tdist2[i] = l2_sqr(&samples[i], &samples[ci]).min(dist[i]);
            }
            let s: f64 = tdist2.iter().sum();
            if s < best_sum {
                best_sum = s;
                best_center = ci;
                std::mem::swap(&mut tdist, &mut tdist2);
            }
        }
        if best_center == usize::MAX {
            continue;
        }
        centers_idx[kk] = best_center;
        sum0 = best_sum;
        std::mem::swap(&mut dist, &mut tdist);
    }

    for (c, idx) in out_centers.iter_mut().zip(centers_idx.iter()) {
        c.copy_from_slice(&samples[*idx][..dims]);
    }
}
