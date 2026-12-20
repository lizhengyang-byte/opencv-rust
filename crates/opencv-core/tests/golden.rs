//! Golden-test harness (T-009): loads JSON specs, runs the corresponding `core` operation,
//! and compares the result against a committed golden file — bit-exact for integer depths,
//! tolerance-based for floating point (see P1).
//!
//! The spec is the single source of truth shared by the (future) C++ oracle generator and
//! the Rust side; golden files are committed so the test is self-contained.

use opencv_core::mat::{Mat, MatType};
use serde::Deserialize;
use std::fs;
use std::path::PathBuf;

const REL_TOL: f64 = 1e-5;
const ABS_TOL: f64 = 1e-6;

#[derive(Debug, Deserialize)]
struct Spec {
    module: String,
    function: String,
    dtype: String,
    rows: usize,
    cols: usize,
    src1: Vec<f64>,
    src2: Vec<f64>,
    golden: String,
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
        "CV_32F" => {
            let mut m = Mat::zeros(rows as i32, cols as i32, MatType::CV_32FC1);
            for (i, &v) in values.iter().enumerate() {
                *m.at_mut::<f32>((i / cols) as i32, (i % cols) as i32) = v as f32;
            }
            m
        }
        other => panic!("unsupported dtype `{other}`"),
    }
}

fn run_add(spec: &Spec) -> Mat {
    let a = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src1);
    let b = mat_from_values(spec.rows, spec.cols, &spec.dtype, &spec.src2);
    opencv_core::add(&a, &b).expect("add failed")
}

fn compare(spec: &Spec, out: &Mat, golden: &[f64]) {
    match spec.dtype.as_str() {
        "CV_8U" => {
            for (i, &g) in golden.iter().enumerate() {
                let got = out.at::<u8>((i / spec.cols) as i32, (i % spec.cols) as i32);
                assert_eq!(got as f64, g, "bit-exact mismatch at element {i}");
            }
        }
        "CV_32F" => {
            for (i, &g) in golden.iter().enumerate() {
                let got = out.at::<f32>((i / spec.cols) as i32, (i % spec.cols) as i32) as f64;
                assert!(
                    (got - g).abs() <= ABS_TOL + REL_TOL * g.abs(),
                    "tolerance mismatch at element {i}: got {got}, expected {g}"
                );
            }
        }
        other => panic!("unsupported dtype `{other}`"),
    }
}

fn specs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("specs")
}

#[test]
fn golden_add_matches() {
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
            "add" => run_add(&spec),
            other => panic!("unsupported function `{other}`"),
        };

        let golden_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join(&spec.golden);
        let golden_text = fs::read_to_string(&golden_path).expect("read golden");
        let golden: Vec<f64> = serde_json::from_str(&golden_text).expect("parse golden");
        assert_eq!(golden.len(), spec.src1.len(), "golden length mismatch");

        compare(&spec, &out, &golden);
        count += 1;
    }
    assert!(
        count >= 2,
        "expected at least 2 golden specs, found {count}"
    );
}
