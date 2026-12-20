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
//! * brute-force Hamming matching with Lowe's ratio test.
//!
//! **Single-scale note:** this implementation processes one image level.
//! [`OrbParams::scale_factor`] and [`OrbParams::n_levels`] are kept for API
//! compatibility with OpenCV's `ORB` but do not build an image pyramid.

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Point2f};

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

/// A one-to-one feature match between two descriptor sets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DMatch {
    /// Index into the query descriptor set.
    pub query_idx: usize,
    /// Index into the train descriptor set.
    pub train_idx: usize,
    /// Hamming distance between the two descriptors.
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
/// `±half` of the window center.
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
                query_idx,
                train_idx: best_idx,
                distance: best as f32,
            });
        }
    }

    matches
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
}
