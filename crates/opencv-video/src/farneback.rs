//! Dense Farneback optical flow.
//!
//! Ports `modules/video/src/optflowgf.cpp`
//! (`cv::calcOpticalFlowFarneback`).

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

/// `OPTFLOW_USE_INITIAL_FLOW`: use the supplied `flow` as the initial
/// estimate. Shared flag value with the pyramidal LK algorithm.
pub const OPTFLOW_USE_INITIAL_FLOW: i32 = 4;

fn to_gray(img: &Mat<u8>) -> (Vec<f32>, usize, usize) {
    let rows = img.rows();
    let cols = img.cols();
    let cn = img.channels();
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let v = if cn == 1 {
                img.at(r, c, 0) as f32
            } else {
                let sum: f32 = (0..cn).map(|ch| img.at(r, c, ch) as f32).sum();
                sum / cn as f32
            };
            out[r * cols + c] = v;
        }
    }
    (out, cols, rows)
}

fn bilinear_resize(src: &[f32], cols: usize, rows: usize, nc: usize, nr: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; nr * nc];
    if nc == 0 || nr == 0 {
        return out;
    }
    let sx = cols as f32 / nc as f32;
    let sy = rows as f32 / nr as f32;
    for y in 0..nr {
        for x in 0..nc {
            let fx = x as f32 * sx;
            let fy = y as f32 * sy;
            let x0 = fx.floor() as i32;
            let y0 = fy.floor() as i32;
            let a = fx - x0 as f32;
            let b = fy - y0 as f32;
            let x1 = (x0 + 1).clamp(0, cols as i32 - 1);
            let y1 = (y0 + 1).clamp(0, rows as i32 - 1);
            let x0c = x0.clamp(0, cols as i32 - 1) as usize;
            let y0c = y0.clamp(0, rows as i32 - 1) as usize;
            let v00 = src[y0c * cols + x0c];
            let v10 = src[y0c * cols + x1 as usize];
            let v01 = src[y1 as usize * cols + x0c];
            let v11 = src[y1 as usize * cols + x1 as usize];
            out[y * nc + x] = (1.0 - a) * (1.0 - b) * v00
                + a * (1.0 - b) * v10
                + (1.0 - a) * b * v01
                + a * b * v11;
        }
    }
    out
}

/// Weighted quadratic polynomial expansion.
///
/// Returns a 5-channel buffer per pixel: `[c0, cx, cy, cxx, cyy]`, fitting
/// `f(u, v) ≈ c0 + cx*u + cy*v + cxx*u² + cyy*v²` over a `n x n` window
/// with Gaussian weights (`sigma`).
fn poly_expand(src: &[f32], cols: usize, rows: usize, n: usize, sigma: f64) -> Vec<f32> {
    let half = (n / 2) as i32;
    let two_sigma2 = 2.0 * sigma * sigma;
    let mut out = vec![0.0f32; rows * cols * 5];

    for y in 0..rows {
        for x in 0..cols {
            // 5x5 weighted normal equations.
            let mut m = [[0.0f64; 5]; 5];
            let mut rhs = [0.0f64; 5];
            for ky in -half..=half {
                for kx in -half..=half {
                    let xx = (x as i32 + kx).clamp(0, cols as i32 - 1) as usize;
                    let yy = (y as i32 + ky).clamp(0, rows as i32 - 1) as usize;
                    let u = kx as f64;
                    let v = ky as f64;
                    let w = (-(u * u + v * v) / two_sigma2).exp();
                    let phi = [1.0, u, v, u * u, v * v];
                    let f = src[yy * cols + xx] as f64;
                    for i in 0..5 {
                        rhs[i] += w * phi[i] * f;
                        for j in 0..5 {
                            m[i][j] += w * phi[i] * phi[j];
                        }
                    }
                }
            }
            // Solve the 5x5 symmetric system by Gaussian elimination.
            let mut mat = m;
            let mut b = rhs;
            for i in 0..5 {
                let mut pivot = i;
                let mut best = mat[i][i].abs();
                for k in i + 1..5 {
                    if mat[k][i].abs() > best {
                        best = mat[k][i].abs();
                        pivot = k;
                    }
                }
                if best < 1e-12 {
                    continue;
                }
                mat.swap(i, pivot);
                b.swap(i, pivot);
                for k in i + 1..5 {
                    let factor = mat[k][i] / mat[i][i];
                    for j in i..5 {
                        mat[k][j] -= factor * mat[i][j];
                    }
                    b[k] -= factor * b[i];
                }
            }
            let mut coeff = [0.0f64; 5];
            for i in (0..5).rev() {
                let mut acc = b[i];
                for j in i + 1..5 {
                    acc -= mat[i][j] * coeff[j];
                }
                coeff[i] = if mat[i][i].abs() > 1e-12 {
                    acc / mat[i][i]
                } else {
                    0.0
                };
            }
            for k in 0..5 {
                out[(y * cols + x) * 5 + k] = coeff[k] as f32;
            }
        }
    }
    out
}

/// Solve a 2x2 symmetric system `G d = h`. Returns `None` when singular.
fn solve_2x2(g11: f32, g12: f32, g22: f32, h1: f32, h2: f32) -> Option<(f32, f32)> {
    let det = g11 * g22 - g12 * g12;
    if det.abs() < 1e-10 {
        return None;
    }
    let inv = 1.0 / det;
    Some((
        (g22 * h1 - g12 * h2) * inv,
        (g11 * h2 - g12 * h1) * inv,
    ))
}

/// Computes a dense optical flow using the Gunnar Farneback method, matching
/// `cv::calcOpticalFlowFarneback`.
///
/// # Arguments
/// * `prev` — first 8-bit frame.
/// * `next` — second frame, same size and channels as `prev`.
/// * `flow` — output two-channel 32-bit flow `(dx, dy)`; sized to the input
///   frame on return. When [`OPTFLOW_USE_INITIAL_FLOW`] is set, its contents
///   are used as the initial estimate.
/// * `pyr_scale` — pyramid scale between levels.
/// * `levels` — number of pyramid levels.
/// * `winsize` — averaging window size for the motion accumulation.
/// * `iterations` — number of iterations per pyramid level.
/// * `poly_n` — size of the polynomial expansion window.
/// * `poly_sigma` — Gaussian standard deviation for the polynomial weights.
/// * `flags` — combination of `OPTFLOW_USE_INITIAL_FLOW` and related bits.
///
/// # Defaults (OpenCV reference)
/// `pyr_scale = 0.5`, `levels = 5`, `winsize = 13`, `iterations = 10`,
/// `poly_n = 5`, `poly_sigma = 1.1`, `flags = 0`.
///
/// # Errors
/// * [`ErrorCode::BadSize`] if the frames differ in size or channels.
pub fn calc_optical_flow_farneback(
    prev: &Mat<u8>,
    next: &Mat<u8>,
    flow: &mut Mat<f32>,
    pyr_scale: f64,
    levels: i32,
    winsize: i32,
    iterations: i32,
    poly_n: i32,
    poly_sigma: f64,
    flags: i32,
) -> CvResult<()> {
    if prev.rows() != next.rows() || prev.cols() != next.cols() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "prev and next must have equal size",
        ));
    }
    if prev.channels() != next.channels() {
        return Err(CvError::with_code(
            ErrorCode::BadNumChannels,
            "prev and next must have equal channels",
        ));
    }

    let (src0, cols, rows) = to_gray(prev);
    let (src1, ..) = to_gray(next);

    let levels = levels.max(1) as usize;
    let poly_n = (poly_n.max(3) | 1) as usize;
    let winsize = winsize.max(1) as usize;
    let iterations = iterations.max(1) as usize;

    // Build the pyramid from finest to coarsest.
    let mut pyr0: Vec<(Vec<f32>, usize, usize)> = vec![(src0, cols, rows)];
    let mut pyr1: Vec<(Vec<f32>, usize, usize)> = vec![(src1, cols, rows)];
    for _ in 1..levels {
        let (_, pc, pr) = pyr0.last().expect("pyramid non-empty");
        let nc = ((*pc as f64 * pyr_scale).round() as usize).max(2);
        let nr = ((*pr as f64 * pyr_scale).round() as usize).max(2);
        if nc >= *pc || nr >= *pr {
            break;
        }
        let n0 = bilinear_resize(&pyr0.last().unwrap().0, *pc, *pr, nc, nr);
        let n1 = bilinear_resize(&pyr1.last().unwrap().0, *pc, *pr, nc, nr);
        pyr0.push((n0, nc, nr));
        pyr1.push((n1, nc, nr));
    }

    // Flow at the coarsest level, two channels.
    let (_, cc, cr) = pyr0.last().expect("pyramid non-empty");
    let mut flow_coarse: Vec<f32> = if flags & OPTFLOW_USE_INITIAL_FLOW != 0 && flow.total() == cr * cc * 2
    {
        flow.as_slice().to_vec()
    } else {
        vec![0.0f32; cr * cc * 2]
    };

    let half_w = (winsize / 2) as i32;
    let two_ws2 = 2.0 * (winsize as f64 / 3.0).powi(2);

    for level in (0..pyr0.len()).rev() {
        let (ref img0, w, h) = pyr0[level];
        let (ref img1, _, _) = pyr1[level];

        // Upsample flow from the coarser level and rescale by two.
        let flow_cur = if level == pyr0.len() - 1 {
            flow_coarse.clone()
        } else {
            let prev = &flow_coarse;
            let pc = pyr0[level + 1].1;
            let pr = pyr0[level + 1].2;
            let mut up = vec![0.0f32; h * w * 2];
            for y in 0..h {
                for x in 0..w {
                    let fx = x as f32 * pc as f32 / w as f32;
                    let fy = y as f32 * pr as f32 / h as f32;
                    let x0 = fx.floor() as i32;
                    let y0 = fy.floor() as i32;
                    let a = fx - x0 as f32;
                    let b = fy - y0 as f32;
                    let x1 = (x0 + 1).clamp(0, pc as i32 - 1) as usize;
                    let y1 = (y0 + 1).clamp(0, pr as i32 - 1) as usize;
                    let x0c = x0.clamp(0, pc as i32 - 1) as usize;
                    let y0c = y0.clamp(0, pr as i32 - 1) as usize;
                    for ch in 0..2 {
                        let v00 = prev[(y0c * pc + x0c) * 2 + ch];
                        let v10 = prev[(y0c * pc + x1) * 2 + ch];
                        let v01 = prev[(y1 * pc + x0c) * 2 + ch];
                        let v11 = prev[(y1 * pc + x1) * 2 + ch];
                        let v = (1.0 - a) * (1.0 - b) * v00
                            + a * (1.0 - b) * v10
                            + (1.0 - a) * b * v01
                            + a * b * v11;
                        up[(y * w + x) * 2 + ch] = v * 2.0;
                    }
                }
            }
            up
        };

        let r0 = poly_expand(img0, w, h, poly_n, poly_sigma);
        let r1 = poly_expand(img1, w, h, poly_n, poly_sigma);
        let mut flow_next = flow_cur;

        for _ in 0..iterations {
            for y in 0..h {
                for x in 0..w {
                    let idx = (y * w + x) * 2;
                    let d0x = flow_next[idx];
                    let d0y = flow_next[idx + 1];

                    let mut g11 = 0.0f32;
                    let mut g12 = 0.0f32;
                    let mut g22 = 0.0f32;
                    let mut h1 = 0.0f32;
                    let mut h2 = 0.0f32;

                    for ky in -half_w..=half_w {
                        for kx in -half_w..=half_w {
                            let nx = (x as i32 + kx).clamp(0, w as i32 - 1) as usize;
                            let ny = (y as i32 + ky).clamp(0, h as i32 - 1) as usize;
                            let nidx = (ny * w + nx) * 5;
                            let wgt = (-(kx * kx + ky * ky) as f64 / two_ws2).exp() as f32;

                            let f0 = r0[nidx];
                            let f1 = r1[nidx];
                            let gx = r1[nidx + 1];
                            let gy = r1[nidx + 2];
                            let dnx = flow_next[(ny * w + nx) * 2];
                            let dny = flow_next[(ny * w + nx) * 2 + 1];

                            // Residual: prev model minus next model compensated
                            // by the current local displacement.
                            let delta = f0 - f1 - (gx * dnx + gy * dny);
                            g11 += wgt * gx * gx;
                            g12 += wgt * gx * gy;
                            g22 += wgt * gy * gy;
                            h1 += wgt * gx * delta;
                            h2 += wgt * gy * delta;
                        }
                    }

                    if let Some((dx, dy)) = solve_2x2(g11, g12, g22, h1, h2) {
                        flow_next[idx] = d0x + dx;
                        flow_next[idx + 1] = d0y + dy;
                    }
                }
            }
        }
        flow_coarse = flow_next;
    }

    // Write the full-resolution flow into the output matrix.
    let final_flow = if flow_coarse.len() == rows * cols * 2 {
        flow_coarse
    } else {
        let (w, h) = (pyr0[0].1, pyr0[0].2);
        bilinear_resize(&flow_coarse, w, h, cols, rows)
            .chunks(2)
            .flat_map(|p| [p[0] * 2.0, p[1] * 2.0])
            .collect()
    };

    *flow = Mat::from_slice(rows, cols, 2, final_flow)
        .map_err(|e| CvError::with_code(ErrorCode::BadSize, e.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flow_output_shape_and_small_translation() {
        let rows = 30usize;
        let cols = 40usize;
        let prev = Mat::<u8>::from_fn(rows, cols, 1, |r, c, _| {
            if (r / 4 + c / 4) % 2 == 0 {
                200
            } else {
                60
            }
        });
        let dx = 2f32;
        let dy = 1f32;
        let next = Mat::<u8>::from_fn(rows, cols, 1, |r, c, _| {
            let sr = (r as i32 - dy as i32).clamp(0, rows as i32 - 1) as usize;
            let sc = (c as i32 - dx as i32).clamp(0, cols as i32 - 1) as usize;
            prev.at(sr, sc, 0)
        });

        let mut flow = Mat::<f32>::zeros(rows, cols, 2);
        calc_optical_flow_farneback(
            &prev,
            &next,
            &mut flow,
            0.5,
            2,
            11,
            3,
            5,
            1.1,
            0,
        )
        .unwrap();

        assert_eq!(flow.rows(), rows);
        assert_eq!(flow.cols(), cols);
        assert_eq!(flow.channels(), 2);

        // Check a central interior pixel: displacement should be roughly (dx, dy).
        let x = 20usize;
        let y = 15usize;
        let fx = flow.at(y, x, 0);
        let fy = flow.at(y, x, 1);
        assert!(
            (fx - dx).abs() <= 2.5 && (fy - dy).abs() <= 2.5,
            "flow at ({x},{y}) = ({fx}, {fy}), expected ~ ({dx}, {dy})"
        );
    }

    #[test]
    fn rejects_mismatched_frames() {
        let prev = Mat::<u8>::zeros(5, 5, 1);
        let next = Mat::<u8>::zeros(5, 6, 1);
        let mut flow = Mat::<f32>::zeros(5, 5, 2);
        assert!(calc_optical_flow_farneback(
            &prev,
            &next,
            &mut flow,
            0.5,
            1,
            13,
            1,
            5,
            1.1,
            0,
        )
        .is_err());
    }
}
