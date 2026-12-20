//! # opencv-core
//!
//! Core matrix and scalar types for the [`opencv-rust`] computer vision library.
//!
//! This crate provides:
//! * [`Mat`] — a dense, multi-channel, row-major matrix generic over pixel type
//! * [`Scalar`] — the sealed trait implemented by supported pixel types
//! * fundamental value types ([`Point`], [`Size`], [`Rect`], [`ScalarVal`])
//! * element-wise arithmetic, logical, comparison and statistical operations
//!
//! [`opencv-rust`]: https://github.com/opencv-rust/opencv-rust

#![warn(missing_docs)]

mod error;
mod geometry;
mod mat;
mod ops;
mod scalar;
mod stats;
mod types;

pub use error::{CvError, CvResult, ErrorCode};
pub use geometry::{flip, repeat, rotate, RotateCode};
pub use mat::{Mat, MatIter};
pub use ops::{
    absdiff, add, add_scalar, add_weighted, bitwise_and, bitwise_not, bitwise_or, bitwise_xor,
    compare, divide, in_range, max, min, multiply, multiply_scalar, subtract, subtract_scalar,
    CmpOp,
};
pub use scalar::{saturate_cast, Scalar, ScalarTrait};
pub use stats::{
    count_non_zero, mean, mean_std_dev, min_max_loc, normalize, reduce, sum, NormType, ReduceOp,
};
pub use types::{
    BorderType, Interpolation, Point, Point2d, Point2f, Point2i, Rect, Rect2f, Rect2i, ScalarVal,
    Size, Size2f, Size2i,
};

/// Commonly used items, re-exported for convenience.
pub mod prelude {
    pub use crate::{CmpOp, CvError, CvResult, Mat, Point, Rect, Scalar, ScalarVal, Size};
}
