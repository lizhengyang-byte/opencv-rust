#![feature(portable_simd)]

//! `opencv-core` — a Rust 1:1 reimplementation of the OpenCV 4.10.0 `core` module.
//!
//! Mirrors the official `opencv/opencv` repository's `modules/core` directory file by
//! file, corresponding to the C++ headers `core/include/opencv2/core/*.hpp`.
//!
//! The module is implemented incrementally along the M0 milestone (see
//! `docs/P7-task-backlog.md`): `error` → `saturate` → `types` → `mat` → `intrin` →
//! `parallel`.

pub mod arithm;
pub mod channels;
pub mod convert;
pub mod copyops;
pub mod error;
pub mod intrin;
pub mod lapack;
pub mod mat;
pub mod mathfuncs;
pub mod matmul;
pub mod matrixops;
pub mod parallel;
pub mod saturate;
pub mod stat;
pub mod types;

// Re-export the top-level `cv::*`-style functions (mirroring OpenCV's `core` module).
pub use arithm::{
    abs, absdiff, add, add_weighted, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, compare,
    divide, in_range, max, min, multiply, CmpOp, RangeBound,
};
pub use channels::{merge, mix_channels, split};
pub use convert::lut;
pub use copyops::{
    flip, repeat, rotate, ROTATE_180, ROTATE_90_CLOCKWISE, ROTATE_90_COUNTERCLOCKWISE,
};
pub use lapack::{
    determinant, invert, solve, DECOMP_CHOLESKY, DECOMP_EIG, DECOMP_LU, DECOMP_NORMAL, DECOMP_QR,
    DECOMP_SVD,
};
pub use mathfuncs::{cart_to_polar, exp, log, magnitude, phase, polar_to_cart, pow, sqrt};
pub use matmul::{dot, gemm, mul_transposed, GEMM_1_T, GEMM_2_T, GEMM_3_T};
pub use matrixops::{
    complete_symm, reduce, set_identity, sort, sort_idx, trace, transpose, REDUCE_AVG, REDUCE_MAX,
    REDUCE_MIN, REDUCE_SUM, REDUCE_SUM2, SORT_ASCENDING, SORT_DESCENDING, SORT_EVERY_COLUMN,
    SORT_EVERY_ROW,
};
pub use stat::{
    count_non_zero, mean, mean_std_dev, min_max_idx, min_max_loc, norm, normalize, sum, MinMaxLoc,
    NormType,
};

/// The anchored OpenCV version (D-005).
pub const OPENCV_VERSION: &str = "4.10.0";
