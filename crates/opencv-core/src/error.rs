//! `CvError` error system, corresponding to OpenCV `cv::Exception`.
//!
//! Mirrors the `cv::Error::Code` enum in `core/include/opencv2/core/cvdef.h`, and
//! `cv::Exception` in `core/include/opencv2/core/utility.hpp`.

use std::fmt;

/// OpenCV error codes, corresponding to `cv::Error::Code` (the historical `CV_Sts*`
/// macros), with values aligned one-to-one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum Status {
    StsOk = 0,
    StsBackTrace = -1,
    StsError = -2,
    StsInternal = -3,
    StsNoMem = -4,
    StsBadArg = -5,
    StsBadFunc = -6,
    StsNoConv = -7,
    StsAutoTrace = -8,
    HeaderIsNull = -9,
    BadImageSize = -10,
    BadOffset = -11,
    BadDataPtr = -12,
    BadStep = -13,
    BadModelOrChSeq = -14,
    BadNumChannels = -15,
    BadNumChannel1U = -16,
    BadDepth = -17,
    BadAlphaChannel = -18,
    BadOrder = -19,
    BadOrigin = -20,
    BadAlign = -21,
    BadCallBack = -22,
    BadTileSize = -23,
    BadCOI = -24,
    BadROISize = -25,
    MaskIsTiled = -26,
    StsNullPtr = -27,
    StsVecLengthErr = -28,
    StsFilterStructContentErr = -29,
    StsKernelStructContentErr = -30,
    StsFilterOffsetErr = -31,
    StsBadSize = -201,
    StsDivByZero = -202,
    StsInplaceNotSupported = -203,
    StsObjectNotFound = -204,
    StsUnmatchedFormats = -205,
    StsBadFlag = -206,
    StsBadPoint = -207,
    StsBadMask = -208,
    StsUnmatchedSizes = -209,
    StsUnsupportedFormat = -210,
    StsOutOfRange = -211,
    StsParseError = -212,
    StsNotImplemented = -213,
    StsBadMemBlock = -214,
    StsAssert = -215,
    StsGpuNotSupported = -216,
    StsGpuApiCallError = -217,
    StsOpenGlNotSupported = -218,
    StsOpenGlApiCallError = -219,
    StsOpenCLDoubleNotSupported = -220,
    StsOpenCLInitError = -221,
    StsOpenCLNoAMDBlasFft = -222,
}

impl Status {
    /// Human-readable name for the error code (OpenCV 4.x `what()` format).
    ///
    /// TODO(T-010): after pulling the official source, cross-check each string against the
    /// error-string table in `modules/core/src/system.cpp`.
    pub fn name(self) -> &'static str {
        match self {
            Status::StsOk => "OK",
            Status::StsError => "Unknown error",
            Status::StsInternal => "Internal error",
            Status::StsNoMem => "Insufficient memory",
            Status::StsBadArg => "Bad argument",
            Status::StsBadFunc => "Unsupported function",
            Status::StsNoConv => "Algorithm did not converge",
            Status::StsNullPtr => "Null pointer",
            Status::StsVecLengthErr => "Incorrect vector length",
            Status::StsBadSize => "Incorrect size of input/output array",
            Status::StsDivByZero => "Division by zero",
            Status::StsInplaceNotSupported => "In-place operation is not supported",
            Status::StsObjectNotFound => "Requested object was not found",
            Status::StsUnmatchedFormats => "Input/output array formats differ",
            Status::StsBadFlag => "Incorrect flag",
            Status::StsBadPoint => "Incorrect point",
            Status::StsBadMask => "Incorrect mask",
            Status::StsUnmatchedSizes => "Sizes of input/output arrays do not match",
            Status::StsUnsupportedFormat => "Unsupported data format",
            Status::StsOutOfRange => "Out of range",
            Status::StsParseError => "Parse error",
            Status::StsNotImplemented => "The function/feature is not implemented",
            Status::StsBadMemBlock => "Corrupted memory block",
            Status::StsAssert => "Assertion failed",
            Status::StsGpuNotSupported => "No CUDA support",
            Status::StsGpuApiCallError => "CUDA API call error",
            Status::StsOpenGlNotSupported => "No OpenGL support",
            Status::StsOpenGlApiCallError => "OpenGL API call error",
            _ => "Unknown error",
        }
    }
}

/// Rust version of `cv::Exception`.
///
/// Fields match OpenCV: `code` / `err` / `func` / `file` / `line`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CvError {
    pub code: Status,
    pub err: String,
    pub func: String,
    pub file: String,
    pub line: u32,
}

impl CvError {
    pub fn new(
        code: Status,
        err: impl Into<String>,
        func: impl Into<String>,
        file: impl Into<String>,
        line: u32,
    ) -> Self {
        Self {
            code,
            err: err.into(),
            func: func.into(),
            file: file.into(),
            line,
        }
    }

    /// Convenience constructor for `CV_Error(StsBadArg, ...)`.
    pub fn bad_arg(err: impl Into<String>) -> Self {
        Self::new(Status::StsBadArg, err, "", "", 0)
    }

    pub fn out_of_range(err: impl Into<String>) -> Self {
        Self::new(Status::StsOutOfRange, err, "", "", 0)
    }

    pub fn not_implemented(err: impl Into<String>) -> Self {
        Self::new(Status::StsNotImplemented, err, "", "", 0)
    }

    pub fn unmatched_sizes(err: impl Into<String>) -> Self {
        Self::new(Status::StsUnmatchedSizes, err, "", "", 0)
    }

    pub fn unsupported_format(err: impl Into<String>) -> Self {
        Self::new(Status::StsUnsupportedFormat, err, "", "", 0)
    }

    pub fn unmatched_formats(err: impl Into<String>) -> Self {
        Self::new(Status::StsUnmatchedFormats, err, "", "", 0)
    }

    pub fn bad_size(err: impl Into<String>) -> Self {
        Self::new(Status::StsBadSize, err, "", "", 0)
    }

    pub fn bad_depth(err: impl Into<String>) -> Self {
        Self::new(Status::BadDepth, err, "", "", 0)
    }

    pub fn no_mem(err: impl Into<String>) -> Self {
        Self::new(Status::StsNoMem, err, "", "", 0)
    }
}

impl fmt::Display for CvError {
    /// Matches OpenCV 4.x `what()` output format:
    /// `OpenCV(4.10.0) file:line: error: (code:name) err in function 'func'`
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let version = crate::OPENCV_VERSION;
        if self.func.is_empty() {
            write!(
                f,
                "OpenCV({}) {}:{}: error: ({}:{}) {}",
                version,
                self.file,
                self.line,
                self.code as i32,
                self.code.name(),
                self.err
            )
        } else {
            write!(
                f,
                "OpenCV({}) {}:{}: error: ({}:{}) {} in function '{}'",
                version,
                self.file,
                self.line,
                self.code as i32,
                self.code.name(),
                self.err,
                self.func
            )
        }
    }
}

impl std::error::Error for CvError {}

/// Alias for `Result<T, CvError>`, corresponding to OpenCV APIs that may throw
/// `cv::Exception`.
pub type CvResult<T> = Result<T, CvError>;

/// Corresponds to `CV_Assert`: returns `Err(CvError{code: StsAssert})` on failure.
///
/// Only for functions that return `CvResult`; plain helpers should use `debug_assert!` /
/// `assert!`.
#[macro_export]
macro_rules! cv_assert {
    ($cond:expr) => {{
        if !$cond {
            return Err($crate::error::CvError::new(
                $crate::error::Status::StsAssert,
                format!(
                    "{}:{}: Assertion failed: {}",
                    file!(),
                    line!(),
                    stringify!($cond)
                ),
                "",
                file!(),
                line!(),
            ));
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_values_match_opencv() {
        assert_eq!(Status::StsOk as i32, 0);
        assert_eq!(Status::StsBackTrace as i32, -1);
        assert_eq!(Status::StsNoMem as i32, -4);
        assert_eq!(Status::StsBadArg as i32, -5);
        assert_eq!(Status::StsNullPtr as i32, -27);
        assert_eq!(Status::StsVecLengthErr as i32, -28);
        assert_eq!(Status::StsBadSize as i32, -201);
        assert_eq!(Status::StsDivByZero as i32, -202);
        assert_eq!(Status::StsAssert as i32, -215);
        assert_eq!(Status::StsOutOfRange as i32, -211);
        assert_eq!(Status::StsNotImplemented as i32, -213);
    }

    #[test]
    fn display_with_function() {
        let e = CvError::new(Status::StsBadArg, "bad size", "myfunc", "mat.cpp", 42);
        let s = e.to_string();
        assert!(s.contains("OpenCV(4.10.0)"));
        assert!(s.contains("mat.cpp:42"));
        assert!(s.contains("(-5:Bad argument)"));
        assert!(s.contains("bad size"));
        assert!(s.contains("in function 'myfunc'"));
    }

    #[test]
    fn display_without_function() {
        let e = CvError::bad_arg("no function here");
        let s = e.to_string();
        assert!(s.contains("(-5:Bad argument)"));
        assert!(!s.contains("in function"));
    }
}
