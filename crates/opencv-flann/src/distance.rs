//! Distance metrics matching OpenCV FLANN `flann/dist.h`.

/// Distance type codes, bit-for-bit identical to FLANN:
///
/// | Code | FLANN constant     | Value |
/// |------|--------------------|-------|
/// | 1    | `EUCLIDEAN` / `L2`| 1     |
/// | 2    | `MANHATTAN`       | 2     |
/// | 3    | `MINKOWSKI`       | 3     |
/// | 4    | `MAX`              | 4     |
/// | 5    | `HIK`              | 5     |
/// | 6    | `HELLINGER`        | 6     |
/// | 7    | `CS` (cosine)      | 7     |
/// | 8    | `KL` (KL divergence)| 8    |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum FlannDistance {
    /// Euclidean (`EUCLIDEAN` / `L2`), FLANN code 1.
    Euclidean = 1,
    /// Sum of absolute differences (`MANHATTAN`), FLANN code 2.
    Manhattan = 2,
    /// Minkowski distance with exponent 3 (`MINKOWSKI`), FLANN code 3.
    Minkowski = 3,
    /// Maximum absolute component difference (`MAX`), FLANN code 4.
    Max = 4,
    /// Histogram intersection kernel (`HIK`), FLANN code 5.
    Hik = 5,
    /// Hellinger distance (`HELLINGER`), FLANN code 6.
    Hellinger = 6,
    /// Cosine distance, `1 - cosine similarity` (`CS`), FLANN code 7.
    Cs = 7,
    /// Kullback-Leibler divergence (`KL`), FLANN code 8.
    Kl = 8,
}

impl FlannDistance {
    /// FLANN `EUCLIDEAN`, code 1 (alias of [`FlannDistance::Euclidean`]).
    pub const EUCLIDEAN: Self = Self::Euclidean;
    /// FLANN `L2`, code 1 (alias of [`FlannDistance::Euclidean`]).
    pub const L2: Self = Self::Euclidean;
    /// FLANN `MANHATTAN`, code 2.
    pub const MANHATTAN: Self = Self::Manhattan;
    /// FLANN `MINKOWSKI`, code 3.
    pub const MINKOWSKI: Self = Self::Minkowski;
    /// FLANN `MAX`, code 4.
    pub const MAX: Self = Self::Max;
    /// FLANN `HIK`, code 5.
    pub const HIK: Self = Self::Hik;
    /// FLANN `HELLINGER`, code 6.
    pub const HELLINGER: Self = Self::Hellinger;
    /// FLANN `CS`, code 7.
    pub const CS: Self = Self::Cs;
    /// FLANN `KL`, code 8.
    pub const KL: Self = Self::Kl;

    /// Return the FLANN integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Tiny positive floor used to keep logarithms and ratios finite.
const EPS: f32 = 1e-10;

/// Compute the distance between two equal-length vectors under `metric`.
///
/// Returns `0.0` when either slice is empty.
pub fn distance(a: &[f32], b: &[f32], metric: FlannDistance) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    debug_assert_eq!(a.len(), b.len());
    match metric {
        FlannDistance::Euclidean => {
            let s: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum();
            s.sqrt()
        }
        FlannDistance::Manhattan => a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum(),
        FlannDistance::Minkowski => {
            let s: f32 = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs().powi(3))
                .sum();
            s.cbrt()
        }
        FlannDistance::Max => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max),
        FlannDistance::Hik => a.iter().zip(b.iter()).map(|(x, y)| x.min(*y)).sum(),
        FlannDistance::Hellinger => {
            let s: f32 = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x.max(0.0).sqrt() - y.max(0.0).sqrt()).powi(2))
                .sum();
            s.sqrt()
        }
        FlannDistance::Cs => {
            let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            let denom = na * nb;
            if denom <= EPS {
                1.0
            } else {
                1.0 - dot / denom
            }
        }
        FlannDistance::Kl => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| {
                let pa = x.max(EPS);
                let pb = y.max(EPS);
                pa * (pa / pb).ln()
            })
            .sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_match_flann() {
        assert_eq!(FlannDistance::Euclidean.as_i32(), 1);
        assert_eq!(FlannDistance::L2.as_i32(), 1);
        assert_eq!(FlannDistance::Manhattan.as_i32(), 2);
        assert_eq!(FlannDistance::Minkowski.as_i32(), 3);
        assert_eq!(FlannDistance::Max.as_i32(), 4);
        assert_eq!(FlannDistance::Hik.as_i32(), 5);
        assert_eq!(FlannDistance::Hellinger.as_i32(), 6);
        assert_eq!(FlannDistance::Cs.as_i32(), 7);
        assert_eq!(FlannDistance::Kl.as_i32(), 8);
    }

    #[test]
    fn basic_metrics() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 6.0, 8.0];
        assert_eq!(distance(&a, &b, FlannDistance::Manhattan), 12.0);
        assert_eq!(distance(&a, &b, FlannDistance::Max), 5.0);
        assert_eq!(distance(&a, &a, FlannDistance::Euclidean), 0.0);
    }
}
