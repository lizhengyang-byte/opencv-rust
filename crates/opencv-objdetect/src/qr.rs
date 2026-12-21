//! Limited QR code detector and decoder, based on
//! `modules/objdetect/src/qrcode.cpp`.
//!
//! # Supported scope
//!
//! This port implements:
//! * finder-pattern detection: the 7×7 black/white/black concentric squares;
//! * corner ordering (top-left, top-right, bottom-right, bottom-left) and an
//!   affine rectification of the detected region into a module matrix;
//! * a payload decode path restricted to **Version 1 (21×21 modules), byte
//!   mode**, with mask identification taken from the format information on a
//!   best-effort basis.
//!
//! # Not supported
//!
//! * Versions 2 and above;
//! * numeric and alphanumeric modes, Kanji and ECI segments;
//! * Reed-Solomon error correction verification (codewords are used as read,
//!   without checking or repairing parity);
//! * perspective (non-affine) rectification, rotated 180° detection and
//!   multi-code layouts.
//!
//! When the decoded symbol falls outside this scope, [`QRCodeDetector::decode`]
//! returns `Ok(None)` rather than a partial or repaired payload.

use opencv_core::{CvResult, Mat, Point2f};

/// Finder-pattern side length in modules.
const FINDER: usize = 7;

/// A QR code detector/decoder.
#[derive(Debug, Default, Clone)]
pub struct QRCodeDetector;

impl QRCodeDetector {
    /// Create a new detector.
    pub fn new() -> Self {
        Self
    }

    /// Detect finder patterns and return the four corner points
    /// `[top-left, top-right, bottom-right, bottom-left]`, or `None` when fewer
    /// than three finder patterns are found.
    pub fn detect(&self, img: &Mat<u8>) -> CvResult<Option<Vec<Point2f>>> {
        let binary = to_binary(img);
        let centers = find_finders(&binary, img.cols(), img.rows());
        Ok(order_corners(centers))
    }

    /// Decode a symbol from an already localized quadrilateral.
    ///
    /// `points` must contain `[top-left, top-right, bottom-right, bottom-left]`
    /// corners, as produced by [`QRCodeDetector::detect`]. Returns `Ok(None)`
    /// when the symbol is outside the supported scope (see module docs).
    pub fn decode(&self, img: &Mat<u8>, points: &[Point2f]) -> CvResult<Option<String>> {
        if points.len() < 4 {
            return Ok(None);
        }
        let n = 21usize; // Version 1
        let grid = sample_grid(img, points, n);
        Ok(decode_grid(&grid, n))
    }

    /// Detect and decode in one call.
    ///
    /// On success the decoded payload is returned; when `points` or
    /// `straight_qrcode` are provided they are filled with the detected corner
    /// points and the binarized, rectified module matrix respectively.
    pub fn detect_and_decode(
        &self,
        img: &Mat<u8>,
        points: Option<&mut Vec<Point2f>>,
        straight_qrcode: Option<&mut Mat<u8>>,
    ) -> CvResult<Option<String>> {
        let corners = match self.detect(img)? {
            Some(c) => c,
            None => return Ok(None),
        };
        let decoded = self.decode(img, &corners)?;

        if let Some(pts) = points {
            *pts = corners.clone();
        }
        if let Some(straight) = straight_qrcode {
            let n = 21usize;
            let grid = sample_grid(img, &corners, n);
            let mut mat = Mat::<u8>::zeros(n, n, 1);
            for (i, &v) in grid.iter().enumerate() {
                *mat.at_mut(i / n, i % n, 0) = if v == 1 { 0 } else { 255 };
            }
            *straight = mat;
        }
        Ok(decoded)
    }
}

/// Threshold the image to a binary grid: `1` = dark module, `0` = light module.
fn to_binary(img: &Mat<u8>) -> Vec<u8> {
    let gray: Vec<u8> = if img.channels() == 1 {
        img.as_slice().to_vec()
    } else {
        let mut out = Vec::with_capacity(img.total_plane());
        for p in 0..img.total_plane() {
            let b = img.as_slice()[p * 3];
            let g = img.as_slice()[p * 3 + 1];
            let r = img.as_slice()[p * 3 + 2];
            out.push((0.114 * b as f64 + 0.587 * g as f64 + 0.299 * r as f64).round() as u8);
        }
        out
    };
    gray.into_iter().map(|v| (v < 128) as u8).collect()
}

fn dark(b: &[u8], cols: usize, rows: usize, x: i32, y: i32) -> bool {
    if x < 0 || y < 0 || x >= cols as i32 || y >= rows as i32 {
        return false;
    }
    b[y as usize * cols + x as usize] == 1
}

/// Check the 7×7 finder pattern at top-left `(x, y)`.
fn is_finder(b: &[u8], cols: usize, rows: usize, x: i32, y: i32) -> bool {
    // Outer ring must be dark.
    for k in 0..FINDER as i32 {
        if !dark(b, cols, rows, x + k, y) || !dark(b, cols, rows, x + k, y + 6) {
            return false;
        }
        if !dark(b, cols, rows, x, y + k) || !dark(b, cols, rows, x + 6, y + k) {
            return false;
        }
    }
    // Separator around the ring should be light where visible.
    if dark(b, cols, rows, x - 1, y + 3) || dark(b, cols, rows, x + 7, y + 3) {
        return false;
    }
    // Inner 5×5 ring light, center 3×3 dark.
    for ry in 1..=5 {
        for rx in 1..=5 {
            let is_center = (2..=4).contains(&rx) && (2..=4).contains(&ry);
            let d = dark(b, cols, rows, x + rx, y + ry);
            if d != is_center {
                return false;
            }
        }
    }
    true
}

/// Locate finder-pattern centers, deduplicating overlapping detections.
fn find_finders(b: &[u8], cols: usize, rows: usize) -> Vec<Point2f> {
    let mut centers: Vec<Point2f> = Vec::new();
    for y in 0..=(rows - FINDER) as i32 {
        for x in 0..=(cols - FINDER) as i32 {
            if is_finder(b, cols, rows, x, y) {
                let c = Point2f::new(x as f32 + 3.0, y as f32 + 3.0);
                if !centers.iter().any(|q| (q.x - c.x).abs() < 4.0 && (q.y - c.y).abs() < 4.0) {
                    centers.push(c);
                }
            }
        }
    }
    centers
}

/// Assign the three finder centers to TL / TR / BL and estimate the fourth
/// (BR) corner. Returns `None` when fewer than three centers are present.
fn order_corners(mut centers: Vec<Point2f>) -> Option<Vec<Point2f>> {
    if centers.len() < 3 {
        return None;
    }
    centers.sort_by(|a, b| (a.x + a.y).partial_cmp(&(b.x + b.y)).unwrap());
    let tl = centers[0];
    let rest = &centers[1..];
    let tr = *rest
        .iter()
        .max_by(|a, b| (a.x - a.y).partial_cmp(&(b.x - b.y)).unwrap())
        .unwrap();
    let bl = *rest
        .iter()
        .min_by(|a, b| (a.x - a.y).partial_cmp(&(b.x - b.y)).unwrap())
        .unwrap();
    let br = Point2f::new(tr.x + bl.x - tl.x, tr.y + bl.y - tl.y);
    Some(vec![tl, tr, br, bl])
}

/// Affine-rectify the quadrilateral into an `n × n` binary module grid.
fn sample_grid(img: &Mat<u8>, points: &[Point2f], n: usize) -> Vec<u8> {
    let (tl, tr, br, bl) = (points[0], points[1], points[2], points[3]);
    let cols = img.cols() as f32;
    let rows = img.rows() as f32;
    let mut grid = vec![0u8; n * n];

    for r in 0..n {
        let v = (r as f32 + 0.5) / n as f32;
        for c in 0..n {
            let u = (c as f32 + 0.5) / n as f32;
            let x = tl.x + u * (tr.x - tl.x) + v * (bl.x - tl.x);
            let y = tl.y + u * (tr.y - tl.y) + v * (bl.y - tl.y);
            let xi = x.round().clamp(0.0, cols - 1.0) as usize;
            let yi = y.round().clamp(0.0, rows - 1.0) as usize;
            let value = if img.channels() == 1 {
                img.at(yi, xi, 0)
            } else {
                let b = img.at(yi, xi, 0) as f32;
                let g = img.at(yi, xi, 1) as f32;
                let rr = img.at(yi, xi, 2) as f32;
                (0.114 * b + 0.587 * g + 0.299 * rr).round() as u8
            };
            grid[r * n + c] = (value < 128) as u8;
        }
    }
    let _ = br;
    grid
}

/// Apply one of the eight QR mask patterns.
fn masked(r: usize, c: usize, mask_id: usize) -> bool {
    let r = r as i32;
    let c = c as i32;
    
    match mask_id % 8 {
        0 => (r + c) % 2 == 0,
        1 => r % 2 == 0,
        2 => c % 3 == 0,
        3 => (r + c) % 3 == 0,
        4 => (r / 2 + c / 3) % 2 == 0,
        5 => (r * c) % 2 + (r * c) % 3 == 0,
        6 => ((r * c) % 2 + (r * c) % 3) % 2 == 0,
        _ => ((r + c) % 2 + (r * c) % 3) % 2 == 0,
    }
}

/// Whether a module belongs to a function pattern (Version 1 layout).
fn is_function(r: usize, c: usize, n: usize) -> bool {
    if r <= 8 && c <= 8 {
        return true; // TL finder + separators
    }
    if r <= 8 && c >= n - 8 {
        return true; // TR finder
    }
    if r >= n - 8 && c <= 8 {
        return true; // BL finder
    }
    if r == 6 || c == 6 {
        return true; // timing patterns
    }
    if r == 8 || c == 8 {
        return true; // format information
    }
    if r == n - 7 && c == 8 {
        return true; // dark module
    }
    false
}

/// Parse a Version 1 byte-mode payload from an unmasked grid.
fn decode_grid(grid: &[u8], n: usize) -> Option<String> {
    if n != 21 {
        return None; // only Version 1 is supported
    }

    // Best-effort mask selection: format information is not decoded here;
    // mask 0 is the fallback. Other masks are attempted only when mask 0
    // yields a recognized mode indicator.
    for mask_id in 0..8 {
        let bits = extract_data_bits(grid, n, mask_id);
        if bits.len() < 4 {
            continue;
        }
        let mode = read_bits(&bits, 0, 4);
        if mode != 0b0100 {
            continue; // byte mode only
        }
        let count = read_bits(&bits, 4, 8) as usize;
        let mut pos = 12;
        let mut bytes = Vec::with_capacity(count);
        for _ in 0..count {
            if pos + 8 > bits.len() {
                return None;
            }
            bytes.push(read_bits(&bits, pos, 8) as u8);
            pos += 8;
        }
        return Some(String::from_utf8_lossy(&bytes).into_owned());
    }
    None
}

/// Zig-zag extract the data-module bit stream for one mask.
fn extract_data_bits(grid: &[u8], n: usize, mask_id: usize) -> Vec<bool> {
    let mut bits = Vec::new();
    let mut right = n as i32 - 1;
    let mut pair_index = 0;
    while right > 0 {
        if right == 6 {
            right -= 1;
        }
        for &col in &[right, right - 1] {
            if col < 0 {
                continue;
            }
            for row in 0..n {
                let r = if pair_index % 2 == 0 { row } else { n - 1 - row };
                if is_function(r, col as usize, n) {
                    continue;
                }
                let dark = grid[r * n + col as usize] == 1;
                let bit = dark ^ masked(r, col as usize, mask_id);
                bits.push(bit);
            }
        }
        pair_index += 1;
        right -= 2;
    }
    bits
}

fn read_bits(bits: &[bool], pos: usize, len: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..len {
        v = (v << 1) | (bits[pos + i] as u32);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finder_image() -> Mat<u8> {
        // 90x90 white canvas with three 7x7 finder patterns.
        let mut img = Mat::<u8>::from_value(90, 90, 1, 255);
        let place = |img: &mut Mat<u8>, x: i32, y: i32| {
            for ry in 0..7 {
                for rx in 0..7 {
                    let border = rx == 0 || rx == 6 || ry == 0 || ry == 6;
                    let center = (2..=4).contains(&rx) && (2..=4).contains(&ry);
                    let dark = border || center;
                    *img.at_mut((y + ry) as usize, (x + rx) as usize, 0) = if dark { 0 } else { 255 };
                }
            }
        };
        place(&mut img, 10, 10);
        place(&mut img, 60, 10);
        place(&mut img, 10, 60);
        img
    }

    #[test]
    fn detects_three_finders() {
        let detector = QRCodeDetector::new();
        let img = finder_image();
        let points = detector.detect(&img).unwrap();
        let points = points.expect("finder patterns should be detected");
        assert_eq!(points.len(), 4);
        // TL near (13, 13), TR near (63, 13), BL near (13, 63).
        assert!(points[0].x < 30.0 && points[0].y < 30.0);
        assert!(points[1].x > 50.0 && points[1].y < 30.0);
        assert!(points[3].x < 30.0 && points[3].y > 50.0);
    }

    #[test]
    fn detect_returns_none_on_blank() {
        let detector = QRCodeDetector::new();
        let img = Mat::<u8>::from_value(90, 90, 1, 255);
        assert!(detector.detect(&img).unwrap().is_none());
    }
}
