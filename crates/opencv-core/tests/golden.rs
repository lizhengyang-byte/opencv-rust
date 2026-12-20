//! Golden-test harness (T-009): loads JSON specs, runs the corresponding `core` operation,
//! and compares the result against a committed golden file — bit-exact for integer depths,
//! tolerance-based for floating point (see P1).
//!
//! The spec is the single source of truth shared by the (future) C++ oracle generator and
//! the Rust side; golden files are committed so the test is self-contained.

use opencv_core::mat::{Depth, Mat, MatType};
use serde::Deserialize;
use std::fs;
use std::path::PathBuf;

const REL_TOL: f64 = 1e-5;
const ABS_TOL: f64 = 1e-6;

fn default_alpha() -> f64 {
    1.0
}

#[derive(Debug, Deserialize)]
struct Spec {
    module: String,
    function: String,
    dtype: String,
    rows: usize,
    cols: usize,
    src1: Vec<f64>,
    #[serde(default)]
    src2: Vec<f64>,
    #[serde(default = "default_alpha")]
    alpha: f64,
    #[serde(default)]
    beta: f64,
    /// Output dtype for `convert_to`; empty means "same as `dtype`".
    #[serde(default)]
    dst_dtype: String,
    /// Scalar exponent for `pow`.
    #[serde(default)]
    power: f64,
    /// Output angle unit for `phase` (true = degrees, false = radians).
    #[serde(default = "default_true")]
    angle_in_degrees: bool,
    /// Decomposition method for `invert` / `solve` (default `DECOMP_LU` = 0).
    #[serde(default)]
    method: i32,
    /// Axis code for `flip` (0 = horizontal, >0 = vertical, <0 = both).
    #[serde(default)]
    flip_code: i32,
    /// Rotation code for `rotate` (0/1/2 = 90° CW / 180° / 90° CCW).
    #[serde(default)]
    rotate_code: i32,
    /// Number of columns of `src2` for `solve` (default: `cols`).
    #[serde(default)]
    rhs_cols: usize,
    /// Number of columns of the *output* for indexing goldens (default: `cols`). Used by
    /// shape-changing ops such as `transpose`.
    #[serde(default)]
    dst_cols: usize,
    /// Reduction dimension for `reduce` (0 = collapse rows, 1 = collapse cols).
    #[serde(default)]
    dim: i32,
    /// Reduction operation for `reduce` (REDUCE_SUM/AVG/MAX/MIN/SUM2).
    #[serde(default)]
    reduce_type: i32,
    /// Destination depth code for `reduce` / `normalize` (`< 0` = same as source).
    #[serde(default = "default_neg1")]
    dtype_code: i32,
    /// Norm type for `normalize` (NORM_MINMAX=32, NORM_L1=2, NORM_L2=4, NORM_INF=1).
    #[serde(default = "default_l2")]
    norm_type: i32,
    /// GEMM flags for `gemm` (GEMM_1_T / GEMM_2_T / GEMM_3_T).
    #[serde(default)]
    gemm_flags: i32,
    /// `ata` flag for `mul_transposed` (true = `src^T * src`, false = `src * src^T`).
    #[serde(default = "default_true")]
    ata: bool,
    /// Optional third operand for `gemm` (`C` in `alpha*A*B + beta*C`).
    #[serde(default)]
    src3: Vec<f64>,
    /// Scalar lower bound for `in_range` (broadcast as `Scalar::all`).
    #[serde(default)]
    lowerb: f64,
    /// Scalar upper bound for `in_range` (broadcast as `Scalar::all`).
    #[serde(default)]
    upperb: f64,
    /// Output (LUT) depth for `lut`.
    #[serde(default)]
    lut_dtype: String,
    /// Sort flags for `sort` / `sort_idx` (SORT_EVERY_ROW=0, SORT_EVERY_COLUMN=1,
    /// SORT_DESCENDING=16).
    #[serde(default)]
    sort_flags: i32,
    golden: String,
}

fn default_neg1() -> i32 {
    -1
}

fn default_l2() -> i32 {
    4
}

fn default_true() -> bool {
    true
}

fn norm_type_of(v: i32) -> opencv_core::NormType {
    match v {
        1 => opencv_core::NormType::NormInf,
        2 => opencv_core::NormType::NormL1,
        4 => opencv_core::NormType::NormL2,
        5 => opencv_core::NormType::NormL2Sqr,
        32 => opencv_core::NormType::NormMinMax,
        other => panic!("unsupported norm type {other}"),
    }
}

fn depth_of(dtype: &str) -> Depth {
    match dtype {
        "CV_8U" => Depth::CV_8U,
        "CV_8S" => Depth::CV_8S,
        "CV_16U" => Depth::CV_16U,
        "CV_16S" => Depth::CV_16S,
        "CV_32S" => Depth::CV_32S,
        "CV_32F" => Depth::CV_32F,
        "CV_64F" => Depth::CV_64F,
        other => panic!("unsupported dtype `{other}`"),
    }
}

fn dtype_of_code(code: i32, fallback: &str) -> String {
    if code < 0 {
        fallback.to_string()
    } else {
        match code & 7 {
            0 => "CV_8U",
            1 => "CV_8S",
            2 => "CV_16U",
            3 => "CV_16S",
            4 => "CV_32S",
            5 => "CV_32F",
            6 => "CV_64F",
            _ => panic!("invalid depth code {code}"),
        }
        .to_string()
    }
}

fn mat_from_values(rows: usize, cols: usize, dtype: &str, values: &[f64]) -> Mat {
    match dtype {
        "CV_8U" => {
            let mut m = Mat::zeros(rows as i32, cols as i32, MatType::CV_8UC1);
            for (i, &v) in values.iter().enumerate() {
                *m.at_mut::<u8>((i / cols) as i32, (i % cols) as i32) = v as u8;
            }
            m
        }
        "CV_8S" => {
            let mut m = Mat::zeros(rows as i32, cols as i32, MatType::CV_8SC1);
            for (i, &v) in values.iter().enumerate() {
                *m.at_mut::<i8>((i / cols) as i32, (i % cols) as i32) = v as i8;
            }
            m
        }
        "CV_16U" => {
            let mut m = Mat::zeros(rows as i32, cols as i32, MatType::CV_16UC1);
            for (i, &v) in values.iter().enumerate() {
                *m.at_mut::<u16>((i / cols) as i32, (i % cols) as i32) = v as u16;
            }
            m
        }
        "CV_16S" => {
            let mut m = Mat::zeros(rows as i32, cols as i32, MatType::CV_16SC1);
            for (i, &v) in values.iter().enumerate() {
                *m.at_mut::<i16>((i / cols) as i32, (i % cols) as i32) = v as i16;
            }
            m
        }
        "CV_32S" => {
            let mut m = Mat::zeros(rows as i32, cols as i32, MatType::CV_32SC1);
            for (i, &v) in values.iter().enumerate() {
                *m.at_mut::<i32>((i / cols) as i32, (i % cols) as i32) = v as i32;
            }
            m
        }
        "CV_32F" => {
            let mut m = Mat::zeros(rows as i32, cols as i32, MatType::CV_32FC1);
            for (i, &v) in values.iter().enumerate() {
                *m.at_mut::<f32>((i / cols) as i32, (i % cols) as i32) = v as f32;
            }
            m
        }
        "CV_64F" => {
            let mut m = Mat::zeros(rows as i32, cols as i32, MatType::CV_64FC1);
            for (i, &v) in values.iter().enumerate() {
                *m.at_mut::<f64>((i / cols) as i32, (i % cols) as i32) = v;
            }
            m
        }
        other => panic!("unsupported dtype `{other}`"),
    }
}

fn run_binary(spec: &Spec, f: impl Fn(&Mat, &Mat) -> Mat) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    let b = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src2);
    f(&a, &b)
}

fn run_unary(spec: &Spec, f: impl Fn(&Mat) -> Mat) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    f(&a)
}

fn run_solve(spec: &Spec) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    let rhs_cols = if spec.rhs_cols == 0 {
        spec.cols
    } else {
        spec.rhs_cols
    };
    let b = mat_from_values(spec.rows, rhs_cols, &spec.dtype, &spec.src2);
    opencv_core::solve(&a, &b, spec.method)
        .expect("solve failed")
        .1
}

fn run_convert_to(spec: &Spec) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    let dst = if spec.dst_dtype.is_empty() {
        depth_of(&spec.dtype)
    } else {
        depth_of(&spec.dst_dtype)
    };
    a.convert_to(dst, spec.alpha, spec.beta)
        .expect("convert_to failed")
}

fn run_gemm(spec: &Spec) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    let rhs_cols = if spec.rhs_cols == 0 {
        spec.cols
    } else {
        spec.rhs_cols
    };
    let b = mat_from_values(spec.cols, rhs_cols, &spec.dtype, &spec.src2);
    let c = if spec.src3.is_empty() {
        None
    } else {
        Some(mat_from_values(
            spec.rows,
            rhs_cols,
            &spec.dtype,
            &spec.src3,
        ))
    };
    opencv_core::gemm(&a, &b, spec.alpha, c.as_ref(), spec.beta, spec.gemm_flags)
        .expect("gemm failed")
}

fn run_mul_transposed(spec: &Spec) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    let delta = if spec.src2.is_empty() {
        None
    } else {
        Some(mat_from_values(
            spec.rows,
            spec.cols,
            &spec.dtype,
            &spec.src2,
        ))
    };
    opencv_core::mul_transposed(&a, spec.ata, delta.as_ref(), spec.alpha, spec.dtype_code)
        .expect("mul_transposed failed")
}

fn run_dot(spec: &Spec) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    let b = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src2);
    let v = opencv_core::dot(&a, &b).expect("dot failed");
    let mut out = Mat::zeros(1, 1, MatType::CV_64FC1);
    *out.at_mut::<f64>(0, 0) = v;
    out
}

fn run_in_range(spec: &Spec) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    let lo = opencv_core::RangeBound::Scalar(opencv_core::types::Scalar::all(spec.lowerb));
    let hi = opencv_core::RangeBound::Scalar(opencv_core::types::Scalar::all(spec.upperb));
    opencv_core::in_range(&a, &lo, &hi).expect("in_range failed")
}

fn run_lut(spec: &Spec) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    let lut_dtype = if spec.lut_dtype.is_empty() {
        spec.dtype.clone()
    } else {
        spec.lut_dtype.clone()
    };
    let table = mat_from_values(1, 256, &lut_dtype, &spec.src2);
    opencv_core::lut(&a, &table).expect("lut failed")
}

fn run_sort(spec: &Spec) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    opencv_core::sort(&a, spec.sort_flags).expect("sort failed")
}

fn run_sort_idx(spec: &Spec) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    opencv_core::sort_idx(&a, spec.sort_flags).expect("sort_idx failed")
}

/// The dtype of the produced matrix (convert_to / reduce / normalize / mul_transposed may
/// change depth).
fn out_dtype(spec: &Spec) -> String {
    match spec.function.as_str() {
        "reduce" | "normalize" => dtype_of_code(spec.dtype_code, &spec.dtype),
        "in_range" => "CV_8U".to_string(),
        "sort_idx" => "CV_32S".to_string(),
        "dot" => "CV_64F".to_string(),
        "lut" => {
            if spec.lut_dtype.is_empty() {
                spec.dtype.clone()
            } else {
                spec.lut_dtype.clone()
            }
        }
        "mul_transposed" => {
            let base = if spec.dtype_code < 0 {
                spec.dtype.clone()
            } else {
                dtype_of_code(spec.dtype_code, &spec.dtype)
            };
            // `mulTransposed` clamps the output depth to at least CV_32F.
            if (depth_of(&base) as i32) < Depth::CV_32F as i32 {
                "CV_32F".to_string()
            } else {
                base
            }
        }
        _ => {
            if spec.dst_dtype.is_empty() {
                spec.dtype.clone()
            } else {
                spec.dst_dtype.clone()
            }
        }
    }
}

/// Number of output columns for indexing goldens.
fn out_cols(spec: &Spec) -> usize {
    if spec.dst_cols != 0 {
        return spec.dst_cols;
    }
    match spec.function.as_str() {
        "reduce" if spec.dim == 1 => 1,
        "dot" => 1,
        "gemm" => {
            if spec.rhs_cols == 0 {
                spec.cols
            } else {
                spec.rhs_cols
            }
        }
        "mul_transposed" => {
            if spec.ata {
                spec.cols
            } else {
                spec.rows
            }
        }
        _ => spec.cols,
    }
}

fn compare(spec: &Spec, out: &Mat, golden: &[f64]) {
    let dtype = out_dtype(spec);
    let ocols = out_cols(spec);
    match dtype.as_str() {
        "CV_8U" => {
            for (i, &g) in golden.iter().enumerate() {
                let got = out.at::<u8>((i / ocols) as i32, (i % ocols) as i32);
                assert_eq!(got as f64, g, "bit-exact mismatch at element {i}");
            }
        }
        "CV_8S" => {
            for (i, &g) in golden.iter().enumerate() {
                let got = out.at::<i8>((i / ocols) as i32, (i % ocols) as i32);
                assert_eq!(got as f64, g, "bit-exact mismatch at element {i}");
            }
        }
        "CV_16U" => {
            for (i, &g) in golden.iter().enumerate() {
                let got = out.at::<u16>((i / ocols) as i32, (i % ocols) as i32);
                assert_eq!(got as f64, g, "bit-exact mismatch at element {i}");
            }
        }
        "CV_16S" => {
            for (i, &g) in golden.iter().enumerate() {
                let got = out.at::<i16>((i / ocols) as i32, (i % ocols) as i32);
                assert_eq!(got as f64, g, "bit-exact mismatch at element {i}");
            }
        }
        "CV_32S" => {
            for (i, &g) in golden.iter().enumerate() {
                let got = out.at::<i32>((i / ocols) as i32, (i % ocols) as i32);
                assert_eq!(got as f64, g, "bit-exact mismatch at element {i}");
            }
        }
        "CV_32F" => {
            for (i, &g) in golden.iter().enumerate() {
                let got = out.at::<f32>((i / ocols) as i32, (i % ocols) as i32) as f64;
                assert!(
                    (got - g).abs() <= ABS_TOL + REL_TOL * g.abs(),
                    "tolerance mismatch at element {i}: got {got}, expected {g}"
                );
            }
        }
        "CV_64F" => {
            for (i, &g) in golden.iter().enumerate() {
                let got = out.at::<f64>((i / ocols) as i32, (i % ocols) as i32);
                assert!(
                    (got - g).abs() <= ABS_TOL + REL_TOL * g.abs(),
                    "tolerance mismatch at element {i}: got {got}, expected {g}"
                );
            }
        }
        other => panic!("unsupported output dtype `{other}`"),
    }
}

fn specs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("specs")
}

#[test]
fn golden_matches() {
    let dir = specs_dir();
    let mut count = 0;
    for entry in fs::read_dir(&dir).expect("read specs dir") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let text = fs::read_to_string(&path).expect("read spec");
        let spec: Spec = serde_json::from_str(&text).expect("parse spec");
        assert_eq!(spec.module, "core");

        let out = match spec.function.as_str() {
            "add" => run_binary(&spec, |a, b| opencv_core::add(a, b).expect("add failed")),
            "min" => run_binary(&spec, |a, b| opencv_core::min(a, b).expect("min failed")),
            "max" => run_binary(&spec, |a, b| opencv_core::max(a, b).expect("max failed")),
            "convert_to" => run_convert_to(&spec),
            "abs" => run_unary(&spec, |a| opencv_core::abs(a).expect("abs failed")),
            "exp" => run_unary(&spec, |a| opencv_core::exp(a).expect("exp failed")),
            "log" => run_unary(&spec, |a| opencv_core::log(a).expect("log failed")),
            "sqrt" => run_unary(&spec, |a| opencv_core::sqrt(a).expect("sqrt failed")),
            "pow" => run_unary(&spec, |a| {
                opencv_core::pow(a, spec.power).expect("pow failed")
            }),
            "magnitude" => run_binary(&spec, |a, b| {
                opencv_core::magnitude(a, b).expect("magnitude failed")
            }),
            "phase" => run_binary(&spec, |a, b| {
                opencv_core::phase(a, b, spec.angle_in_degrees).expect("phase failed")
            }),
            "transpose" => run_unary(&spec, |a| {
                opencv_core::transpose(a).expect("transpose failed")
            }),
            "flip" => run_unary(&spec, |a| {
                opencv_core::flip(a, spec.flip_code).expect("flip failed")
            }),
            "rotate" => run_unary(&spec, |a| {
                opencv_core::rotate(a, spec.rotate_code).expect("rotate failed")
            }),
            "invert" => run_unary(&spec, |a| {
                opencv_core::invert(a, spec.method)
                    .expect("invert failed")
                    .1
            }),
            "solve" => run_solve(&spec),
            "reduce" => run_unary(&spec, |a| {
                opencv_core::reduce(a, spec.dim, spec.reduce_type, spec.dtype_code)
                    .expect("reduce failed")
            }),
            "normalize" => run_unary(&spec, |a| {
                opencv_core::normalize(
                    a,
                    spec.alpha,
                    spec.beta,
                    norm_type_of(spec.norm_type),
                    spec.dtype_code,
                )
                .expect("normalize failed")
            }),
            "gemm" => run_gemm(&spec),
            "mul_transposed" => run_mul_transposed(&spec),
            "dot" => run_dot(&spec),
            "in_range" => run_in_range(&spec),
            "lut" => run_lut(&spec),
            "sort" => run_sort(&spec),
            "sort_idx" => run_sort_idx(&spec),
            other => panic!("unsupported function `{other}`"),
        };

        let golden_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join(&spec.golden);
        let golden_text = fs::read_to_string(&golden_path).expect("read golden");
        let golden: Vec<f64> = serde_json::from_str(&golden_text).expect("parse golden");
        // `solve` shrinks to `rows × rhs_cols`; `reduce` shrinks to a single row or column;
        // `gemm` produces `rows × rhs_cols`; `mul_transposed` produces `dsize × dsize`;
        // everything else keeps `src1`'s element count.
        let expected_len = match spec.function.as_str() {
            "solve" | "gemm" => {
                spec.rows
                    * (if spec.rhs_cols == 0 {
                        spec.cols
                    } else {
                        spec.rhs_cols
                    })
            }
            "dot" => 1,
            "reduce" => {
                if spec.dim == 0 {
                    spec.cols
                } else {
                    spec.rows
                }
            }
            "mul_transposed" => {
                let dsize = if spec.ata { spec.cols } else { spec.rows };
                dsize * dsize
            }
            _ => spec.src1.len(),
        };
        assert_eq!(golden.len(), expected_len, "golden length mismatch");

        compare(&spec, &out, &golden);
        count += 1;
    }
    assert!(
        count >= 2,
        "expected at least 2 golden specs, found {count}"
    );
}
