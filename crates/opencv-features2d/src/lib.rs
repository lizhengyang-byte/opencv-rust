//! # opencv-features2d
//!
//! 2D feature detection and description for the `opencv-rust` family of crates.
//!
//! This crate provides a self-contained, single-scale ORB-style pipeline:
//!
//! * FAST-9 segment-test corner detection on a radius-3 Bresenham circle of 16
//!   pixels, scored by a Harris response and filtered with non-maximum
//!   suppression over a small radius;
//! * keypoint orientation from the intensity centroid;
//! * rotated BRIEF (rBRIEF) binary descriptors: a smoothed square window is
//!   sampled by a deterministic fixed 256-pair pattern, rotated by the negated
//!   keypoint orientation, yielding a 32-byte (256-bit) descriptor per keypoint;
//! * brute-force Hamming matching with Lowe's ratio test;
//! * a [`BFMatcher`] implementing the [`DescriptorMatcher`] trait (k-nearest
//!   and best-match search, optional cross-checking);
//! * [`draw_matches`] and [`draw_keypoints`] visualization helpers for grayscale
//!   images.
//!
//! **SIFT note:** a SIFT feature detector and descriptor extractor is not yet
//! available in this crate; only the ORB-style pipeline above is implemented.
//!
//! **Single-scale note:** this implementation processes one image level.
//! [`OrbParams::scale_factor`] and [`OrbParams::n_levels`] are kept for API
//! compatibility with OpenCV's `ORB` but do not build an image pyramid.

use opencv_core::{CvError, CvResult, ErrorCode, Mat, NormType, Point2f, ScalarVal};

/// Number of bits per BRIEF descriptor (256 bits = 32 bytes).
const DESCRIPTOR_BITS: usize = 256;
/// Number of bytes per BRIEF descriptor.
const DESCRIPTOR_BYTES: usize = DESCRIPTOR_BITS / 8;

// ---------------------------------------------------------------------------
// Parameter and value types
// ---------------------------------------------------------------------------

/// ORB detector/descriptor parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbParams {
    /// Maximum number of keypoints retained after scoring and suppression.
    pub n_features: usize,
    /// Scale factor between pyramid levels. Accepted for API compatibility;
    /// this single-scale implementation does not build a pyramid.
    pub scale_factor: f32,
    /// Number of pyramid levels. Accepted for API compatibility; only one
    /// level is processed.
    pub n_levels: usize,
    /// Edge margin used to exclude keypoints near the image border, and the
    /// reported keypoint diameter in pixels.
    pub edge_threshold: usize,
    /// FAST segment-test intensity threshold.
    pub fast_threshold: u8,
    /// Side length (in pixels) of the square BRIEF sampling window; should be
    /// odd so the keypoint sits at the window center.
    pub patch_size: usize,
}

impl Default for OrbParams {
    fn default() -> Self {
        Self {
            n_features: 500,
            scale_factor: 1.2,
            n_levels: 1,
            edge_threshold: 31,
            fast_threshold: 20,
            patch_size: 31,
        }
    }
}

/// A detected interest point, mirroring OpenCV's `cv::KeyPoint`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyPoint {
    /// Keypoint location in image coordinates (`x` = column, `y` = row).
    pub pt: Point2f,
    /// Keypoint diameter in pixels.
    pub size: f32,
    /// Orientation in degrees from the intensity centroid; `-1.0` when the
    /// centroid is undefined.
    pub angle: f32,
    /// Detector response (Harris score); larger values mean stronger corners.
    pub response: f32,
    /// Pyramid level the keypoint was detected on (always `0` here).
    pub octave: i32,
    /// Arbitrary class label assigned to the keypoint.
    pub class_id: i32,
}

/// A one-to-one feature match between two descriptor sets, mirroring
/// OpenCV's `cv::DMatch`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DMatch {
    /// Index into the query descriptor set; `-1` when unavailable.
    pub query_idx: i32,
    /// Index into the train descriptor set; `-1` when unavailable.
    pub train_idx: i32,
    /// Index of the train image in a multi-image collection; `0` for a single
    /// pair of images, `-1` when unset.
    pub img_idx: i32,
    /// Distance between the two descriptors (Hamming or norm value).
    pub distance: f32,
}

// ---------------------------------------------------------------------------
// Distance
// ---------------------------------------------------------------------------

/// Hamming distance between two byte slices: the number of differing bits.
///
/// If the slices have different lengths, the missing tail of the longer slice
/// contributes all of its set bits to the distance.
pub fn hamming(a: &[u8], b: &[u8]) -> u32 {
    let n = a.len().min(b.len());
    let mut dist: u32 = 0;
    for i in 0..n {
        dist += (a[i] ^ b[i]).count_ones();
    }
    for v in &a[n..] {
        dist += v.count_ones();
    }
    for v in &b[n..] {
        dist += v.count_ones();
    }
    dist
}

// ---------------------------------------------------------------------------
// FAST-9 corner detection
// ---------------------------------------------------------------------------

/// The 16 Bresenham-circle points at radius 3 around a center, ordered
/// cyclically. Each offset is `(dx, dy)` in pixels.
const FAST_CIRCLE: [(i32, i32); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];

/// Whether any run of 9 cyclically contiguous flags is set.
fn has_contiguous_9(flags: &[bool; 16]) -> bool {
    for start in 0..16 {
        let mut run = true;
        for k in 0..9 {
            if !flags[(start + k) % 16] {
                run = false;
                break;
            }
        }
        if run {
            return true;
        }
    }
    false
}

/// FAST-9 segment test: 9 contiguous circle pixels are all brighter than
/// `center + threshold`, or all darker than `center - threshold`.
fn is_fast_corner(src: &Mat<u8>, r: usize, c: usize, threshold: u8) -> bool {
    let center = src.at(r, c, 0) as i32;
    let t = threshold as i32;
    let mut brighter = [false; 16];
    let mut darker = [false; 16];
    for (i, (dx, dy)) in FAST_CIRCLE.iter().enumerate() {
        let y = (r as i32 + dy) as usize;
        let x = (c as i32 + dx) as usize;
        let v = src.at(y, x, 0) as i32;
        brighter[i] = v > center + t;
        darker[i] = v < center - t;
    }
    has_contiguous_9(&brighter) || has_contiguous_9(&darker)
}

/// Harris corner response over a 3x3 neighborhood around `(r, c)`.
fn harris_response(src: &Mat<u8>, r: usize, c: usize) -> f64 {
    let cols = src.cols() as i32;
    let rows = src.rows() as i32;
    let mut mxx = 0.0f64;
    let mut myy = 0.0f64;
    let mut mxy = 0.0f64;
    let mut weight = 0.0f64;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let x = c as i32 + dx;
            let y = r as i32 + dy;
            if x < 1 || y < 1 || x >= cols - 1 || y >= rows - 1 {
                continue;
            }
            let ix = src.at(y as usize, (x + 1) as usize, 0) as f64
                - src.at(y as usize, (x - 1) as usize, 0) as f64;
            let iy = src.at((y + 1) as usize, x as usize, 0) as f64
                - src.at((y - 1) as usize, x as usize, 0) as f64;
            mxx += ix * ix;
            myy += iy * iy;
            mxy += ix * iy;
            weight += 1.0;
        }
    }

    if weight == 0.0 {
        return 0.0;
    }
    let k = 0.04f64;
    let det = mxx * myy - mxy * mxy;
    let trace = mxx + myy;
    det - k * trace * trace
}

/// Keep only the strongest candidate per neighborhood: a candidate is
/// suppressed when a previously kept candidate lies within `radius` pixels.
fn non_max_suppression(
    candidates: Vec<(usize, usize, f64)>,
    radius: i32,
) -> Vec<(usize, usize, f64)> {
    let mut kept: Vec<(usize, usize, f64)> = Vec::new();
    for (r, c, response) in candidates {
        let mut suppressed = false;
        for &(kr, kc, _) in &kept {
            let dr = (r as i32 - kr as i32).abs();
            let dc = (c as i32 - kc as i32).abs();
            if dr <= radius && dc <= radius {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            kept.push((r, c, response));
        }
    }
    kept
}

/// Orientation from the first-order intensity centroid over a radius-3 patch.
/// Returns the angle in degrees; `-1.0` when the patch has zero mass.
fn keypoint_angle(src: &Mat<u8>, r: usize, c: usize) -> f32 {
    let mut m10 = 0.0f64;
    let mut m01 = 0.0f64;
    let mut m00 = 0.0f64;
    let radius = 3;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let y = r as i32 + dy;
            let x = c as i32 + dx;
            if y < 0 || x < 0 || y >= src.rows() as i32 || x >= src.cols() as i32 {
                continue;
            }
            let v = src.at(y as usize, x as usize, 0) as f64;
            m10 += dx as f64 * v;
            m01 += dy as f64 * v;
            m00 += v;
        }
    }
    if m00.abs() < 1e-6 {
        return -1.0;
    }
    m01.atan2(m10).to_degrees() as f32
}

/// Detect ORB-style keypoints in a single-channel grayscale image.
///
/// The pipeline runs FAST-9 corner detection, scores candidates with a Harris
/// response, suppresses non-maximum responses in a small radius, sorts by
/// response descending, and keeps the top [`OrbParams::n_features`] keypoints.
/// Keypoint `size` is set from [`OrbParams::edge_threshold`]; `angle` is the
/// intensity-centroid orientation.
pub fn detect(src: &Mat<u8>, params: &OrbParams) -> Vec<KeyPoint> {
    if src.channels() != 1 {
        return Vec::new();
    }
    let rows = src.rows();
    let cols = src.cols();
    let margin = params.edge_threshold.max(3);

    let mut candidates: Vec<(usize, usize, f64)> = Vec::new();
    for r in margin..rows.saturating_sub(margin) {
        for c in margin..cols.saturating_sub(margin) {
            if !is_fast_corner(src, r, c, params.fast_threshold) {
                continue;
            }
            let response = harris_response(src, r, c);
            candidates.push((r, c, response));
        }
    }

    candidates.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

    let kept = non_max_suppression(candidates, 3);

    let mut keypoints: Vec<KeyPoint> = kept
        .into_iter()
        .map(|(r, c, response)| KeyPoint {
            pt: Point2f::new(c as f32, r as f32),
            size: params.edge_threshold as f32,
            angle: keypoint_angle(src, r, c),
            response: response as f32,
            octave: 0,
            class_id: -1,
        })
        .collect();

    keypoints.truncate(params.n_features);
    keypoints
}

// ---------------------------------------------------------------------------
// rBRIEF descriptors
// ---------------------------------------------------------------------------

/// Deterministic pseudo-random BRIEF pair pattern, generated with a fixed-seed
/// LCG. The pattern is identical across runs and processes.
///
/// Returns `256` pairs of offsets `((dx1, dy1), (dx2, dy2))` sampled within
/// `\u00b1half` of the window center.
fn brief_pairs(patch_size: usize) -> Vec<((f32, f32), (f32, f32))> {
    let half = (patch_size / 2).max(1) as f32;
    const LCG_MULT: u32 = 1664525;
    const LCG_INC: u32 = 1013904223;
    const SEED: u32 = 0x9E3779B9;

    let mut state: u32 = SEED;
    let mut next_u32 = || {
        state = state.wrapping_mul(LCG_MULT).wrapping_add(LCG_INC);
        state
    };
    let mut next_offset = || -> f32 {
        let v = (next_u32() >> 8) as f32 / 65535.0;
        v * 2.0 * half - half
    };

    let mut pairs = Vec::with_capacity(DESCRIPTOR_BITS);
    for _ in 0..DESCRIPTOR_BITS {
        let p1 = (next_offset(), next_offset());
        let p2 = (next_offset(), next_offset());
        pairs.push((p1, p2));
    }
    pairs
}

/// Extract an `n x n` window around `(r, c)` (clamped borders) and smooth it
/// with a separable 3x3 Gaussian kernel. Returns a row-major `f32` patch.
fn blurred_patch(src: &Mat<u8>, r: i32, c: i32, n: usize) -> Vec<f32> {
    let half = n / 2;
    let rows = src.rows() as i32;
    let cols = src.cols() as i32;

    let mut raw = vec![0.0f32; n * n];
    for dy in 0..n {
        for dx in 0..n {
            let y = (r - half as i32 + dy as i32).clamp(0, rows - 1);
            let x = (c - half as i32 + dx as i32).clamp(0, cols - 1);
            raw[dy * n + dx] = src.at(y as usize, x as usize, 0) as f32;
        }
    }

    let kernel: [f32; 3] = [1.0, 2.0, 1.0];
    let mut tmp = vec![0.0f32; n * n];

    // Horizontal pass.
    for y in 0..n {
        for x in 0..n {
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for k in -1..=1 {
                let xx = (x as i32 + k).clamp(0, n as i32 - 1) as usize;
                let w = kernel[(k + 1) as usize];
                sum += raw[y * n + xx] * w;
                wsum += w;
            }
            tmp[y * n + x] = sum / wsum;
        }
    }

    // Vertical pass.
    let mut out = vec![0.0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for k in -1..=1 {
                let yy = (y as i32 + k).clamp(0, n as i32 - 1) as usize;
                let w = kernel[(k + 1) as usize];
                sum += tmp[yy * n + x] * w;
                wsum += w;
            }
            out[y * n + x] = sum / wsum;
        }
    }
    out
}

/// Sample the blurred patch at the rotated offset `(dx, dy)`, using nearest
/// neighbour interpolation with clamping.
fn sample_patch(
    patch: &[f32],
    n: usize,
    half: usize,
    dx: f32,
    dy: f32,
    cos_t: f32,
    sin_t: f32,
) -> f32 {
    // Rotate the offset by the pattern rotation angle.
    let rx = dx * cos_t - dy * sin_t;
    let ry = dx * sin_t + dy * cos_t;
    let col = (half as f32 + rx).round() as i32;
    let row = (half as f32 + ry).round() as i32;
    let col = col.clamp(0, n as i32 - 1) as usize;
    let row = row.clamp(0, n as i32 - 1) as usize;
    patch[row * n + col]
}

/// Compute rBRIEF descriptors for the given keypoints.
///
/// Each keypoint's square window is Gaussian-smoothed, the deterministic
/// 256-pair sampling pattern is rotated by the negated keypoint orientation,
/// and a 32-byte binary descriptor is produced: bit `i` is set when the
/// first sampled pixel is darker than the second.
///
/// Returns one `Vec<u8>` of length 32 per keypoint.
pub fn compute(
    src: &Mat<u8>,
    keypoints: &[KeyPoint],
    params: &OrbParams,
) -> CvResult<Vec<Vec<u8>>> {
    if src.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "compute requires a single-channel u8 image",
        ));
    }

    let pairs = brief_pairs(params.patch_size);
    let half = params.patch_size / 2;
    let mut descriptors = Vec::with_capacity(keypoints.len());

    for kp in keypoints {
        let r = kp.pt.y.round() as i32;
        let c = kp.pt.x.round() as i32;
        let blurred = blurred_patch(src, r, c, params.patch_size);

        // Rotate the pattern by -angle: theta = -angle.
        let theta = -kp.angle.to_radians();
        let cos_t = theta.cos();
        let sin_t = theta.sin();

        let mut desc = vec![0u8; DESCRIPTOR_BYTES];
        for (i, (p1, p2)) in pairs.iter().enumerate() {
            let s1 = sample_patch(&blurred, params.patch_size, half, p1.0, p1.1, cos_t, sin_t);
            let s2 = sample_patch(&blurred, params.patch_size, half, p2.0, p2.1, cos_t, sin_t);
            if s1 < s2 {
                desc[i / 8] |= 1 << (i % 8);
            }
        }
        descriptors.push(desc);
    }

    Ok(descriptors)
}

/// Run detection and descriptor computation in one pass.
pub fn detect_and_compute(
    src: &Mat<u8>,
    params: &OrbParams,
) -> CvResult<(Vec<KeyPoint>, Vec<Vec<u8>>)> {
    if src.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "detect_and_compute requires a single-channel u8 image",
        ));
    }
    let keypoints = detect(src, params);
    let descriptors = compute(src, &keypoints, params)?;
    Ok((keypoints, descriptors))
}

// ---------------------------------------------------------------------------
// Brute-force matching
// ---------------------------------------------------------------------------

/// Brute-force descriptor matching with Lowe's ratio test.
///
/// For every query descriptor, the best and second-best train descriptors are
/// found by Hamming distance. The best match is kept only when
/// `best_dist <= max_ratio * second_best_dist`. When there is only one train
/// descriptor, that match is kept unconditionally.
pub fn match_features(desc1: &[Vec<u8>], desc2: &[Vec<u8>], max_ratio: f32) -> Vec<DMatch> {
    let mut matches = Vec::new();
    if desc2.is_empty() {
        return matches;
    }

    for (query_idx, query) in desc1.iter().enumerate() {
        let mut best = u32::MAX;
        let mut best_idx = 0usize;
        let mut second = u32::MAX;

        for (train_idx, train) in desc2.iter().enumerate() {
            let dist = hamming(query, train);
            if dist < best {
                second = best;
                best = dist;
                best_idx = train_idx;
            } else if dist < second {
                second = dist;
            }
        }

        let accepted = second == u32::MAX || (best as f32) <= max_ratio * (second as f32);
        if accepted {
            matches.push(DMatch {
                query_idx: query_idx as i32,
                train_idx: best_idx as i32,
                img_idx: -1,
                distance: best as f32,
            });
        }
    }

    matches
}

// ---------------------------------------------------------------------------
// Descriptor matcher interface
// ---------------------------------------------------------------------------

/// Abstract descriptor matcher, mirroring OpenCV's `cv::DescriptorMatcher`.
///
/// Descriptors are passed as single-channel [`Mat<u8>`] matrices with one
/// descriptor per row: `rows` is the number of descriptors and `cols` is the
/// descriptor length.
pub trait DescriptorMatcher {
    /// For every query descriptor, return up to `k` nearest train descriptors,
    /// sorted by ascending distance.
    ///
    /// The outer vector has one inner vector per query row; an inner vector is
    /// shorter than `k` when fewer train descriptors are available.
    fn knn_match(
        &self,
        query: &Mat<u8>,
        train: &Mat<u8>,
        k: usize,
    ) -> CvResult<Vec<Vec<DMatch>>>;

    /// For every query descriptor, return the single nearest train descriptor.
    fn match_(&self, query: &Mat<u8>, train: &Mat<u8>) -> CvResult<Vec<DMatch>>;
}

/// Brute-force descriptor matcher, mirroring OpenCV's `cv::BFMatcher`.
///
/// Computes the pairwise distance between every query and every train
/// descriptor and keeps the nearest neighbors. The distance norm is configured
/// at construction; binary ORB descriptors are normally matched with Hamming
/// distance via [`hamming`], while float-style descriptors use an L1/L2 norm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BFMatcher {
    norm: NormType,
    cross_check: bool,
}

impl BFMatcher {
    /// Construct a brute-force matcher with the given distance norm and
    /// cross-check flag.
    ///
    /// When `cross_check` is `true`, a match is kept only if the nearest-neighbor
    /// relationship is mutual (the query is also the nearest train for its
    /// matched train descriptor).
    pub fn new(norm: NormType, cross_check: bool) -> Self {
        Self { norm, cross_check }
    }

    /// Distance between two descriptor rows under the configured norm.
    fn distance(&self, a: &[u8], b: &[u8]) -> f32 {
        match self.norm {
            NormType::L1 => a
                .iter()
                .zip(b)
                .map(|(x, y)| x.abs_diff(*y) as f32)
                .sum::<f32>(),
            NormType::L2 => {
                let sum: f64 = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x.abs_diff(*y) as f64).powi(2))
                    .sum();
                sum.sqrt() as f32
            }
            NormType::L2Sqr => a
                .iter()
                .zip(b)
                .map(|(x, y)| (x.abs_diff(*y) as f64).powi(2))
                .sum::<f64>() as f32,
            NormType::Inf => a
                .iter()
                .zip(b)
                .map(|(x, y)| x.abs_diff(*y) as f32)
                .fold(0.0, f32::max),
            NormType::MinMax => 0.0,
        }
    }

    /// Distance matrix between all query and train rows.
    fn pairwise(&self, query: &Mat<u8>, train: &Mat<u8>) -> Vec<Vec<f32>> {
        let cols = query.cols();
        let q = query.as_slice();
        let t = train.as_slice();
        (0..query.rows())
            .map(|qi| {
                let qrow = &q[qi * cols..(qi + 1) * cols];
                (0..train.rows())
                    .map(|ti| {
                        let trow = &t[ti * cols..(ti + 1) * cols];
                        self.distance(qrow, trow)
                    })
                    .collect()
            })
            .collect()
    }
}

impl Default for BFMatcher {
    /// Default matcher: L2 norm, no cross-check.
    fn default() -> Self {
        Self::new(NormType::L2, false)
    }
}

impl DescriptorMatcher for BFMatcher {
    fn knn_match(
        &self,
        query: &Mat<u8>,
        train: &Mat<u8>,
        k: usize,
    ) -> CvResult<Vec<Vec<DMatch>>> {
        if query.channels() != 1 || train.channels() != 1 {
            return Err(CvError::with_code(
                ErrorCode::BadNumChannels,
                "descriptor matrices must be single-channel",
            ));
        }
        if query.cols() != train.cols() {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "query and train descriptors have different lengths",
            ));
        }
        if train.rows() == 0 || k == 0 {
            return Ok(vec![Vec::new(); query.rows()]);
        }

        let pairwise = self.pairwise(query, train);
        let k = k.min(train.rows());

        Ok(pairwise
            .into_iter()
            .enumerate()
            .map(|(qi, dists)| {
                let mut order: Vec<(usize, f32)> = dists
                    .into_iter()
                    .enumerate()
                    .collect();
                order.sort_by(|a, b| {
                    a.1.partial_cmp(&b.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.0.cmp(&b.0))
                });
                order
                    .into_iter()
                    .take(k)
                    .map(|(ti, d)| DMatch {
                        query_idx: qi as i32,
                        train_idx: ti as i32,
                        img_idx: 0,
                        distance: d,
                    })
                    .collect()
            })
            .collect())
    }

    fn match_(&self, query: &Mat<u8>, train: &Mat<u8>) -> CvResult<Vec<DMatch>> {
        if query.channels() != 1 || train.channels() != 1 {
            return Err(CvError::with_code(
                ErrorCode::BadNumChannels,
                "descriptor matrices must be single-channel",
            ));
        }
        if query.cols() != train.cols() {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "query and train descriptors have different lengths",
            ));
        }
        if train.rows() == 0 {
            return Ok(Vec::new());
        }

        let pairwise = self.pairwise(query, train);

        // Nearest train index for every query.
        let query_best: Vec<(usize, usize, f32)> = pairwise
            .iter()
            .enumerate()
            .map(|(qi, dists)| {
                let (ti, d) = dists
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::INFINITY), |acc, (ti, d)| {
                        if *d < acc.1 {
                            (ti, *d)
                        } else {
                            acc
                        }
                    });
                (qi, ti, d)
            })
            .collect();

        if !self.cross_check {
            return Ok(query_best
                .into_iter()
                .map(|(qi, ti, d)| DMatch {
                    query_idx: qi as i32,
                    train_idx: ti as i32,
                    img_idx: 0,
                    distance: d,
                })
                .collect());
        }

        // Nearest query index for every train (for the mutual check).
        let train_best: Vec<usize> = (0..train.rows())
            .map(|ti| {
                pairwise
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::INFINITY), |acc, (qi, dists)| {
                        let d = dists[ti];
                        if d < acc.1 {
                            (qi, d)
                        } else {
                            acc
                        }
                    })
                    .0
            })
            .collect();

        Ok(query_best
            .into_iter()
            .filter(|(qi, ti, _)| train_best[*ti] == *qi)
            .map(|(qi, ti, d)| DMatch {
                query_idx: qi as i32,
                train_idx: ti as i32,
                img_idx: 0,
                distance: d,
            })
            .collect())
    }
}

// ---------------------------------------------------------------------------
// Keypoint and match visualization
// ---------------------------------------------------------------------------

/// Draw a filled disk of the given radius at `(cx, cy)` on a grayscale matrix.
fn draw_disk(out: &mut Mat<u8>, cx: i32, cy: i32, radius: i32, color: u8) {
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= radius * radius {
                let _ = out.try_set((cy + dy) as usize, (cx + dx) as usize, 0, color);
            }
        }
    }
}

/// Draw a line between two integer points with a simple DDA rasterizer.
fn draw_line(out: &mut Mat<u8>, x1: i32, y1: i32, x2: i32, y2: i32, color: u8) {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let steps = dx.abs().max(dy.abs()).max(1) as usize;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (x1 as f32 + dx as f32 * t).round() as i32;
        let y = (y1 as f32 + dy as f32 * t).round() as i32;
        let _ = out.try_set(y as usize, x as usize, 0, color);
    }
}

/// Copy a single-channel source image into a region of `out`, top-aligned.
fn copy_region(src: &Mat<u8>, out: &mut Mat<u8>, col_offset: usize) {
    let h = src.rows().min(out.rows());
    let w = src.cols().min(out.cols().saturating_sub(col_offset));
    for r in 0..h {
        for c in 0..w {
            let v = src.at(r, c, 0);
            let _ = out.try_set(r, col_offset + c, 0, v);
        }
    }
}

/// Draw matches between two images, porting the behavior of OpenCV's
/// `cv::drawMatches`.
///
/// The two grayscale images are concatenated horizontally: `img1` occupies the
/// left half, `img2` the right half. Every matched keypoint is marked with a
/// small disk and connected to its counterpart by a line; the train keypoint
/// coordinates are shifted right by the width of `img1`.
///
/// `out` must already be allocated with size `max(rows1, rows2) x (cols1 +
/// cols2)` and a single channel.
pub fn draw_matches(
    img1: &Mat<u8>,
    kp1: &[KeyPoint],
    img2: &Mat<u8>,
    kp2: &[KeyPoint],
    matches: &[DMatch],
    out: &mut Mat<u8>,
) -> CvResult<()> {
    if img1.channels() != 1 || img2.channels() != 1 || out.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "draw_matches requires single-channel u8 images",
        ));
    }
    let rows = img1.rows().max(img2.rows());
    let cols = img1.cols() + img2.cols();
    if out.rows() != rows || out.cols() != cols {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            format!(
                "out must be {} x {} (got {} x {})",
                rows,
                cols,
                out.rows(),
                out.cols()
            ),
        ));
    }

    out.set_to(255);
    copy_region(img1, out, 0);
    copy_region(img2, out, img1.cols());

    let line_color = 0u8;
    let kp_color = 64u8;

    // Mark matched keypoints on both sides.
    for m in matches {
        let q = kp1.get(m.query_idx as usize);
        let t = kp2.get(m.train_idx as usize);
        if let Some(q) = q {
            draw_disk(out, q.pt.x.round() as i32, q.pt.y.round() as i32, 2, kp_color);
        }
        if let Some(t) = t {
            draw_disk(
                out,
                t.pt.x.round() as i32 + img1.cols() as i32,
                t.pt.y.round() as i32,
                2,
                kp_color,
            );
        }
        if let (Some(q), Some(t)) = (q, t) {
            draw_line(
                out,
                q.pt.x.round() as i32,
                q.pt.y.round() as i32,
                t.pt.x.round() as i32 + img1.cols() as i32,
                t.pt.y.round() as i32,
                line_color,
            );
        }
    }

    // Mark unmatched keypoints on the query side.
    let matched_query: std::collections::HashSet<i32> =
        matches.iter().map(|m| m.query_idx).collect();
    for (i, kp) in kp1.iter().enumerate() {
        if !matched_query.contains(&(i as i32)) {
            draw_disk(out, kp.pt.x.round() as i32, kp.pt.y.round() as i32, 2, kp_color);
        }
    }
    let matched_train: std::collections::HashSet<i32> =
        matches.iter().map(|m| m.train_idx).collect();
    for (i, kp) in kp2.iter().enumerate() {
        if !matched_train.contains(&(i as i32)) {
            draw_disk(
                out,
                kp.pt.x.round() as i32 + img1.cols() as i32,
                kp.pt.y.round() as i32,
                2,
                kp_color,
            );
        }
    }

    Ok(())
}

/// Draw keypoints on a grayscale image, porting the behavior of OpenCV's
/// `cv::drawKeypoints`.
///
/// The source image is copied into `out`; every keypoint is marked with a
/// small disk of the given color (first scalar component). `out` must already
/// be allocated with the same size and a single channel as `img`.
pub fn draw_keypoints(
    img: &Mat<u8>,
    kp: &[KeyPoint],
    out: &mut Mat<u8>,
    color: ScalarVal,
) -> CvResult<()> {
    if img.channels() != 1 || out.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "draw_keypoints requires single-channel u8 images",
        ));
    }
    if out.rows() != img.rows() || out.cols() != img.cols() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            format!(
                "out must be {} x {} (got {} x {})",
                img.rows(),
                img.cols(),
                out.rows(),
                out.cols()
            ),
        ));
    }

    copy_region(img, out, 0);
    let disk_color = color.v[0].round().clamp(0.0, 255.0) as u8;
    for k in kp {
        let radius = (k.size * 0.15).round().clamp(2.0, 6.0) as i32;
        draw_disk(out, k.pt.x.round() as i32, k.pt.y.round() as i32, radius, disk_color);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a high-contrast synthetic image: isolated dark single-pixel dots
    /// on a white background, which give unambiguous FAST-9 corners.
    fn corner_image() -> Mat<u8> {
        let rows = 90usize;
        let cols = 90usize;
        let dots: [(usize, usize); 4] = [(15, 15), (35, 15), (15, 55), (55, 55)];
        Mat::from_fn(rows, cols, 1, |r, c, _| {
            let is_dot = dots.iter().any(|&(dr, dc)| dr == r && dc == c);
            if is_dot {
                0u8
            } else {
                255u8
            }
        })
    }

    fn test_params() -> OrbParams {
        OrbParams {
            edge_threshold: 5,
            n_features: 100,
            ..Default::default()
        }
    }

    #[test]
    fn detect_finds_corners_within_bounds() {
        let img = corner_image();
        let params = test_params();
        let keypoints = detect(&img, &params);

        assert!(
            !keypoints.is_empty(),
            "expected keypoints on a corner image"
        );
        for kp in &keypoints {
            assert!(kp.pt.x >= 0.0 && kp.pt.x < img.cols() as f32);
            assert!(kp.pt.y >= 0.0 && kp.pt.y < img.rows() as f32);
        }
    }

    #[test]
    fn compute_returns_32_byte_descriptors() {
        let img = corner_image();
        let params = test_params();
        let keypoints = detect(&img, &params);
        let descriptors = compute(&img, &keypoints, &params).unwrap();

        assert_eq!(descriptors.len(), keypoints.len());
        for desc in &descriptors {
            assert_eq!(desc.len(), DESCRIPTOR_BYTES);
        }
    }

    #[test]
    fn hamming_identical_descriptors_is_zero() {
        let desc = vec![1u8, 2, 3, 255, 0, 7, 9, 128];
        assert_eq!(hamming(&desc, &desc), 0);
    }

    #[test]
    fn match_self_returns_zero_distance_self_indices() {
        // Unique, distinct synthetic descriptors so every self-match resolves
        // to its own index with distance 0.
        let descriptors: Vec<Vec<u8>> = (0..5)
            .map(|i| {
                let mut v = vec![0u8; DESCRIPTOR_BYTES];
                v[0] = i as u8;
                v[1] = (i * 37) as u8;
                v[2] = (i * 13) as u8;
                v
            })
            .collect();

        let matches = match_features(&descriptors, &descriptors, 0.75);
        assert_eq!(matches.len(), descriptors.len());
        for m in &matches {
            assert_eq!(m.train_idx, m.query_idx);
            assert_eq!(m.distance, 0.0);
        }
    }

    #[test]
    fn descriptor_pattern_is_deterministic() {
        let img = corner_image();
        let params = test_params();
        let keypoints = detect(&img, &params);

        let first = compute(&img, &keypoints, &params).unwrap();
        let second = compute(&img, &keypoints, &params).unwrap();
        assert_eq!(first, second);
    }

    /// Build a single-channel descriptor Mat with one descriptor per row.
    fn desc_mat(descs: &[Vec<u8>]) -> Mat<u8> {
        let rows = descs.len();
        let cols = descs.first().map(|d| d.len()).unwrap_or(0);
        let mut data = Vec::with_capacity(rows * cols);
        for d in descs {
            data.extend_from_slice(d);
        }
        Mat::from_slice(rows, cols, 1, data).unwrap()
    }

    #[test]
    fn bf_matcher_self_match_zero_distance() {
        let descs: Vec<Vec<u8>> = (0..5)
            .map(|i| {
                let mut v = vec![0u8; 8];
                v[0] = i as u8;
                v[1] = (i * 37) as u8;
                v
            })
            .collect();
        let m = desc_mat(&descs);
        let matcher = BFMatcher::default();

        let matches = matcher.match_(&m, &m).unwrap();
        assert_eq!(matches.len(), descs.len());
        for mm in &matches {
            assert_eq!(mm.train_idx, mm.query_idx);
            assert_eq!(mm.distance, 0.0);
            assert_eq!(mm.img_idx, 0);
        }
    }

    #[test]
    fn knn_match_returns_k_sorted_by_distance() {
        let descs: Vec<Vec<u8>> = (0..4)
            .map(|i| {
                let mut v = vec![0u8; 8];
                v[0] = i as u8;
                v
            })
            .collect();
        let m = desc_mat(&descs);
        let matcher = BFMatcher::default();

        let knn = matcher.knn_match(&m, &m, 2).unwrap();
        assert_eq!(knn.len(), descs.len());
        for group in &knn {
            assert_eq!(group.len(), 2);
            assert!(group[0].distance <= group[1].distance);
        }
    }

    #[test]
    fn bf_matcher_cross_check_keeps_mutual_matches() {
        // Distinct descriptors: self-match is always mutual.
        let descs: Vec<Vec<u8>> = (0..3)
            .map(|i| {
                let mut v = vec![0u8; 8];
                v[0] = (i * 10) as u8;
                v
            })
            .collect();
        let m = desc_mat(&descs);
        let matcher = BFMatcher::new(NormType::L2, true);

        let matches = matcher.match_(&m, &m).unwrap();
        assert_eq!(matches.len(), descs.len());
        for mm in &matches {
            assert_eq!(mm.train_idx, mm.query_idx);
        }
    }

    #[test]
    fn draw_matches_concatenates_and_paints_line() {
        let img1 = Mat::<u8>::from_value(20, 20, 1, 255);
        let img2 = Mat::<u8>::from_value(20, 20, 1, 255);
        let kp1 = vec![KeyPoint {
            pt: Point2f::new(5.0, 5.0),
            size: 10.0,
            angle: -1.0,
            response: 1.0,
            octave: 0,
            class_id: -1,
        }];
        let kp2 = vec![KeyPoint {
            pt: Point2f::new(10.0, 10.0),
            ..kp1[0]
        }];
        let matches = vec![DMatch {
            query_idx: 0,
            train_idx: 0,
            img_idx: -1,
            distance: 0.0,
        }];
        let mut out = Mat::<u8>::zeros(20, 40, 1);

        draw_matches(&img1, &kp1, &img2, &kp2, &matches, &mut out).unwrap();
        assert_eq!(out.rows(), 20);
        assert_eq!(out.cols(), 40);

        // The line runs from (5, 5) to (30, 10); its midpoint must be painted.
        let painted = (15..=20).any(|x| (5..=10).any(|y| out.at(y, x, 0) == 0));
        assert!(painted, "expected a painted match line in the output");
    }

    #[test]
    fn draw_matches_rejects_wrong_output_size() {
        let img1 = Mat::<u8>::zeros(20, 20, 1);
        let img2 = Mat::<u8>::zeros(20, 20, 1);
        let mut out = Mat::<u8>::zeros(20, 20, 1);
        let result = draw_matches(&img1, &[], &img2, &[], &[], &mut out);
        assert!(result.is_err());
    }

    #[test]
    fn draw_keypoints_paints_requested_color() {
        let img = Mat::<u8>::from_value(15, 15, 1, 255);
        let kp = vec![KeyPoint {
            pt: Point2f::new(7.0, 7.0),
            size: 8.0,
            angle: -1.0,
            response: 1.0,
            octave: 0,
            class_id: -1,
        }];
        let mut out = Mat::<u8>::zeros(15, 15, 1);
        let color = ScalarVal::from_f64(128.0);

        draw_keypoints(&img, &kp, &mut out, color).unwrap();
        assert_eq!(out.at(7, 7, 0), 128);
    }
}
