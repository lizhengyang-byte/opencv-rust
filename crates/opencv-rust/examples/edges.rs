//! Canny edge detection on a synthetic image.
//!
//! Run with: `cargo run --release -p opencv-rust --example edges`

use opencv_rust::{
    canny, cvt_color, gaussian_blur, imwrite, BorderType, ColorConversion, CvResult, Mat, Size,
};

fn main() -> CvResult<()> {
    // Build a 480x640 BGR canvas: a white rectangle and a white disc on black.
    let mut img = Mat::<u8>::zeros(480, 640, 3);
    for r in 120..360 {
        for c in 160..480 {
            for ch in 0..3 {
                *img.at_mut(r, c, ch) = 255;
            }
        }
    }
    let (cx, cy, radius) = (500i32, 260i32, 90i32);
    for r in 0..480 {
        for c in 0..640 {
            let dx = c as i32 - cx;
            let dy = r as i32 - cy;
            if dx * dx + dy * dy <= radius * radius {
                for ch in 0..3 {
                    *img.at_mut(r, c, ch) = 255;
                }
            }
        }
    }

    let gray = cvt_color(&img, ColorConversion::BGR2GRAY)?;
    let smooth = gaussian_blur(&gray, Size::new(5, 5), 1.4, 1.4, BorderType::Reflect101)?;
    let edges = canny(&smooth, 50.0, 150.0, 3, false)?;

    imwrite("edges.png", &edges)?;
    println!("wrote edges.png ({}x{})", edges.cols(), edges.rows());
    Ok(())
}
