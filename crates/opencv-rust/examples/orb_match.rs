//! ORB keypoint matching between two synthetic checkerboard images.
//!
//! Run with: `cargo run --release -p opencv-rust --example orb_match`

use opencv_rust::{
    detect_and_compute, gaussian_blur, match_features, BorderType, CvResult, Mat, OrbParams, Size,
};

/// Render a grayscale checkerboard; `offset` shifts the pattern to simulate
/// a small viewpoint change.
fn checkerboard(rows: usize, cols: usize, sq: usize, offset: usize) -> Mat<u8> {
    Mat::from_fn(rows, cols, 1, |r, c, _| {
        let on = ((r + offset) / sq + (c + offset) / sq).is_multiple_of(2);
        if on {
            220
        } else {
            30
        }
    })
}

fn main() -> CvResult<()> {
    // Smooth the sharp synthetic corners so that FAST-9 has a gradient arc to
    // latch onto (a binary checkerboard yields almost no FAST corners).
    let a = gaussian_blur(
        &checkerboard(240, 320, 24, 0),
        Size::new(5, 5),
        1.2,
        1.2,
        BorderType::Reflect101,
    )?;
    let b = gaussian_blur(
        &checkerboard(240, 320, 24, 8),
        Size::new(5, 5),
        1.2,
        1.2,
        BorderType::Reflect101,
    )?;

    let params = OrbParams::default();
    let (kp_a, desc_a) = detect_and_compute(&a, &params)?;
    let (kp_b, desc_b) = detect_and_compute(&b, &params)?;

    let matches = match_features(&desc_a, &desc_b, 0.75);
    println!("keypoints A: {}, B: {}", kp_a.len(), kp_b.len());
    println!("matches after ratio test: {}", matches.len());
    for m in matches.iter().take(5) {
        let p = kp_a[m.query_idx as usize].pt;
        let q = kp_b[m.train_idx as usize].pt;
        println!(
            "  match: ({:.0}, {:.0}) -> ({:.0}, {:.0}), distance {:.0}",
            p.x, p.y, q.x, q.y, m.distance
        );
    }
    Ok(())
}
