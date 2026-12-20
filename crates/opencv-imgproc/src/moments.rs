//! Image and contour moments, centroids and Hu rotation invariants.
//!
//! Raw moments are computed from polygon vertices using Green's theorem, then
//! converted to central moments and scale-invariant normalized central moments.

use opencv_core::Point2f;

use crate::contours::Contour;

/// Raw, central and normalized central moments of a contour.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Moments {
    /// Raw spatial moment `m00` (area).
    pub m00: f64,
    /// Raw spatial moment `m10`.
    pub m10: f64,
    /// Raw spatial moment `m01`.
    pub m01: f64,
    /// Raw spatial moment `m20`.
    pub m20: f64,
    /// Raw spatial moment `m11`.
    pub m11: f64,
    /// Raw spatial moment `m02`.
    pub m02: f64,
    /// Raw spatial moment `m30`.
    pub m30: f64,
    /// Raw spatial moment `m21`.
    pub m21: f64,
    /// Raw spatial moment `m12`.
    pub m12: f64,
    /// Raw spatial moment `m03`.
    pub m03: f64,
    /// Central moment `mu20`.
    pub mu20: f64,
    /// Central moment `mu11`.
    pub mu11: f64,
    /// Central moment `mu02`.
    pub mu02: f64,
    /// Central moment `mu30`.
    pub mu30: f64,
    /// Central moment `mu21`.
    pub mu21: f64,
    /// Central moment `mu12`.
    pub mu12: f64,
    /// Central moment `mu03`.
    pub mu03: f64,
    /// Normalized central moment `nu20`.
    pub nu20: f64,
    /// Normalized central moment `nu11`.
    pub nu11: f64,
    /// Normalized central moment `nu02`.
    pub nu02: f64,
    /// Normalized central moment `nu30`.
    pub nu30: f64,
    /// Normalized central moment `nu21`.
    pub nu21: f64,
    /// Normalized central moment `nu12`.
    pub nu12: f64,
    /// Normalized central moment `nu03`.
    pub nu03: f64,
}

/// Compute raw, central and normalized moments of a polygon contour.
///
/// Raw moments follow the Green's theorem edge formulation used by OpenCV.
pub fn moments(contour: &Contour) -> Moments {
    let n = contour.len();
    let mut m00 = 0.0f64;
    let mut m10 = 0.0f64;
    let mut m01 = 0.0f64;
    let mut m20 = 0.0f64;
    let mut m11 = 0.0f64;
    let mut m02 = 0.0f64;
    let mut m30 = 0.0f64;
    let mut m21 = 0.0f64;
    let mut m12 = 0.0f64;
    let mut m03 = 0.0f64;

    for i in 0..n {
        let p = contour[i];
        let q = contour[(i + 1) % n];
        let x1 = p.x as f64;
        let y1 = p.y as f64;
        let x2 = q.x as f64;
        let y2 = q.y as f64;

        let a = x1 * y2 - x2 * y1;
        m00 += a / 2.0;
        m10 += (x1 + x2) * a / 6.0;
        m01 += (y1 + y2) * a / 6.0;
        m20 += (x1 * x1 + x1 * x2 + x2 * x2) * a / 12.0;
        m11 += (x1 * y2 + 2.0 * x1 * y1 + 2.0 * x2 * y2 + x2 * y1) * a / 24.0;
        m02 += (y1 * y1 + y1 * y2 + y2 * y2) * a / 12.0;
        m30 += (x1 * x1 * x1 + x1 * x1 * x2 + x1 * x2 * x2 + x2 * x2 * x2) * a / 20.0;
        m21 += (3.0 * x1 * x1 * y1
            + 2.0 * x1 * x2 * y1
            + x2 * x2 * y1
            + x1 * x1 * y2
            + 2.0 * x1 * x2 * y2
            + 3.0 * x2 * x2 * y2)
            * a
            / 60.0;
        m12 += (3.0 * x1 * y1 * y1
            + 2.0 * x1 * y1 * y2
            + x1 * y2 * y2
            + x2 * y1 * y1
            + 2.0 * x2 * y1 * y2
            + 3.0 * x2 * y2 * y2)
            * a
            / 60.0;
        m03 += (y1 * y1 * y1 + y1 * y1 * y2 + y1 * y2 * y2 + y2 * y2 * y2) * a / 20.0;
    }

    let m00_abs = m00.abs();
    let (mu20, mu11, mu02, mu30, mu21, mu12, mu03) = if m00_abs > f64::EPSILON {
        let m10_2 = m10 * m10 / m00;
        let m01_2 = m01 * m01 / m00;
        let mu20 = m20 - m10_2;
        let mu11 = m11 - m10 * m01 / m00;
        let mu02 = m02 - m01_2;
        let mu30 = m30 - 3.0 * m20 * m10 / m00 + 2.0 * m10.powi(3) / m00.powi(2);
        let mu21 =
            m21 - 2.0 * m10 * m11 / m00 - m20 * m01 / m00 + 2.0 * m10 * m10 * m01 / m00.powi(2);
        let mu12 =
            m12 - 2.0 * m01 * m11 / m00 - m02 * m10 / m00 + 2.0 * m01 * m01 * m10 / m00.powi(2);
        let mu03 = m03 - 3.0 * m02 * m01 / m00 + 2.0 * m01.powi(3) / m00.powi(2);
        (mu20, mu11, mu02, mu30, mu21, mu12, mu03)
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    let norm = |mu: f64, order: i32| -> f64 {
        if m00_abs > f64::EPSILON {
            mu / m00_abs.powf(order as f64 / 2.0 + 1.0)
        } else {
            0.0
        }
    };

    Moments {
        m00,
        m10,
        m01,
        m20,
        m11,
        m02,
        m30,
        m21,
        m12,
        m03,
        mu20,
        mu11,
        mu02,
        mu30,
        mu21,
        mu12,
        mu03,
        nu20: norm(mu20, 2),
        nu11: norm(mu11, 2),
        nu02: norm(mu02, 2),
        nu30: norm(mu30, 3),
        nu21: norm(mu21, 3),
        nu12: norm(mu12, 3),
        nu03: norm(mu03, 3),
    }
}

/// Centroid of a contour: `(m10 / m00, m01 / m00)`.
///
/// Returns `(0, 0)` when the area `m00` is zero.
pub fn contour_centroid(contour: &Contour) -> Point2f {
    let m = moments(contour);
    if m.m00.abs() <= f64::EPSILON {
        Point2f::new(0.0, 0.0)
    } else {
        Point2f::new((m.m10 / m.m00) as f32, (m.m01 / m.m00) as f32)
    }
}

/// The seven Hu rotation invariants, OpenCV log-scaled.
///
/// Each invariant is returned as `-sign(h) * log10(|h|)`, matching OpenCV's
/// `HuMoments` output; a zero invariant yields `0.0`.
pub fn hu_moments(m: &Moments) -> [f64; 7] {
    let nu20 = m.nu20;
    let nu11 = m.nu11;
    let nu02 = m.nu02;
    let nu30 = m.nu30;
    let nu21 = m.nu21;
    let nu12 = m.nu12;
    let nu03 = m.nu03;

    let h0 = nu20 + nu02;
    let h1 = (nu20 - nu02).powi(2) + 4.0 * nu11.powi(2);
    let h2 = (nu30 - 3.0 * nu12).powi(2) + (3.0 * nu21 - nu03).powi(2);
    let h3 = (nu30 + nu12).powi(2) + (nu21 + nu03).powi(2);
    let h4 =
        (nu30 - 3.0 * nu12) * (nu30 + nu12) * ((nu30 + nu12).powi(2) - 3.0 * (nu21 + nu03).powi(2))
            + (3.0 * nu21 - nu03)
                * (nu21 + nu03)
                * (3.0 * (nu30 + nu12).powi(2) - (nu21 + nu03).powi(2));
    let h5 = (nu20 - nu02) * ((nu30 + nu12).powi(2) - (nu21 + nu03).powi(2))
        + 4.0 * nu11 * (nu30 + nu12) * (nu21 + nu03);
    let h6 =
        (3.0 * nu21 - nu03) * (nu30 + nu12) * ((nu30 + nu12).powi(2) - 3.0 * (nu21 + nu03).powi(2))
            - (nu30 - 3.0 * nu12)
                * (nu21 + nu03)
                * (3.0 * (nu30 + nu12).powi(2) - (nu21 + nu03).powi(2));

    let log_scale = |h: f64| -> f64 {
        if h == 0.0 {
            0.0
        } else {
            -h.signum() * h.abs().log10()
        }
    };

    [
        log_scale(h0),
        log_scale(h1),
        log_scale(h2),
        log_scale(h3),
        log_scale(h4),
        log_scale(h5),
        log_scale(h6),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv_core::Point;

    #[test]
    fn square_centered_at_origin_area_and_centroid() {
        let contour = vec![
            Point::new(-1, -1),
            Point::new(1, -1),
            Point::new(1, 1),
            Point::new(-1, 1),
        ];
        let m = moments(&contour);
        assert!((m.m00 - 4.0).abs() < 1e-9, "m00={}", m.m00);
        let c = contour_centroid(&contour);
        assert!(c.x.abs() < 1e-6, "cx={}", c.x);
        assert!(c.y.abs() < 1e-6, "cy={}", c.y);
    }

    #[test]
    fn rectangle_centroid_is_center() {
        let contour = vec![
            Point::new(2, 3),
            Point::new(8, 3),
            Point::new(8, 9),
            Point::new(2, 9),
        ];
        let c = contour_centroid(&contour);
        assert!((c.x - 5.0).abs() < 1e-6);
        assert!((c.y - 6.0).abs() < 1e-6);
    }

    #[test]
    fn hu_moments_invariant_to_90_degree_rotation() {
        let original = vec![
            Point::new(0, 0),
            Point::new(10, 0),
            Point::new(10, 6),
            Point::new(0, 6),
        ];
        // Rotate 90 degrees: (x, y) -> (-y, x).
        let rotated: Vec<Point<i32>> = original.iter().map(|p| Point::new(-p.y, p.x)).collect();

        let hu0 = hu_moments(&moments(&original));
        let hu1 = hu_moments(&moments(&rotated));
        for i in 0..7 {
            assert!(
                (hu0[i].abs() - hu1[i].abs()).abs() < 1e-3,
                "hu[{}]: {} vs {}",
                i,
                hu0[i],
                hu1[i]
            );
        }
    }

    #[test]
    fn empty_contour_centroid_zero() {
        let empty: Contour = Vec::new();
        let c = contour_centroid(&empty);
        assert_eq!(c, Point2f::new(0.0, 0.0));
    }
}
