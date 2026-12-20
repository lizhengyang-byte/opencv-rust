//! Estimate a planar homography from four point correspondences.
//!
//! Run with: `cargo run --release -p opencv-rust --example homography`

use opencv_rust::{find_homography, CvResult, HomographyMethod, Mat, Point2d};

/// Apply a 3x3 homography (row-major `Mat<f64>`) to an inhomogeneous point.
fn apply(h: &Mat<f64>, p: Point2d) -> Point2d {
    let (x, y) = (p.x, p.y);
    let w = h.at(2, 0, 0) * x + h.at(2, 1, 0) * y + h.at(2, 2, 0);
    Point2d::new(
        (h.at(0, 0, 0) * x + h.at(0, 1, 0) * y + h.at(0, 2, 0)) / w,
        (h.at(1, 0, 0) * x + h.at(1, 1, 0) * y + h.at(1, 2, 0)) / w,
    )
}

fn main() -> CvResult<()> {
    // A unit square mapped to a translated, rotated and scaled quadrilateral.
    let src = [
        Point2d::new(0.0, 0.0),
        Point2d::new(1.0, 0.0),
        Point2d::new(1.0, 1.0),
        Point2d::new(0.0, 1.0),
    ];
    let dst = [
        Point2d::new(120.0, 40.0),
        Point2d::new(220.0, 60.0),
        Point2d::new(210.0, 150.0),
        Point2d::new(110.0, 140.0),
    ];

    let h = find_homography(&src, &dst, HomographyMethod::AllPoints, 3.0, 2000)?;
    println!("homography:\n{:.4?}", h);

    let mut max_err = 0.0f64;
    for (s, d) in src.iter().zip(dst.iter()) {
        let p = apply(&h, *s);
        let err = ((p.x - d.x).powi(2) + (p.y - d.y).powi(2)).sqrt();
        println!(
            "  src ({:.1}, {:.1}) -> ({:.2}, {:.2}), reprojection error {:.2e}",
            s.x, s.y, p.x, p.y, err
        );
        max_err = max_err.max(err);
    }
    println!("max reprojection error: {:.2e}", max_err);
    Ok(())
}
