//! Error types mirroring OpenCV's error model, mapped onto Rust's `Result`.

use std::fmt;

/// Numeric error codes compatible with the spirit of OpenCV's `cv::Error::Code`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ErrorCode {
    /// No error.
    Ok = 0,
    /// Generic, unspecified error.
    Generic = -1,
    /// A function argument is out of the valid range.
    OutOfRange = -211,
    /// A requested resource or element is not found.
    NotFound = -209,
    /// The image/matrix has an invalid size or layout.
    BadSize = -201,
    /// The requested operation is not implemented for the given input.
    NotImplemented = -213,
    /// A scalar value passed to an operation is invalid.
    BadScalar = -216,
    /// The operation failed to allocate memory.
    NoMemory = -217,
    /// The number of channels does not match the operation's requirement.
    BadNumChannels = -208,
}

impl ErrorCode {
    /// Human-readable message associated with this code.
    pub fn message(self) -> &'static str {
        match self {
            ErrorCode::Ok => "ok",
            ErrorCode::Generic => "unspecified error",
            ErrorCode::OutOfRange => "argument out of range",
            ErrorCode::NotFound => "not found",
            ErrorCode::BadSize => "bad size",
            ErrorCode::NotImplemented => "not implemented",
            ErrorCode::BadScalar => "bad scalar",
            ErrorCode::NoMemory => "out of memory",
            ErrorCode::BadNumChannels => "bad number of channels",
        }
    }
}

/// The error type returned by fallible operations in `opencv-core`.
#[derive(Debug, Clone)]
pub struct CvError {
    code: ErrorCode,
    message: String,
    function: &'static str,
    file: &'static str,
    line: u32,
}

impl CvError {
    /// Construct an error with full context.
    pub fn new(
        code: ErrorCode,
        message: impl Into<String>,
        function: &'static str,
        file: &'static str,
        line: u32,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            function,
            file,
            line,
        }
    }

    /// Construct an error with only a code; function/file/line are filled by the helper macro.
    pub fn with_code(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            function: "",
            file: "",
            line: 0,
        }
    }

    /// The numeric error code.
    pub fn code(&self) -> ErrorCode {
        self.code
    }

    /// The error message.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The function name where the error was raised, if available.
    pub fn function(&self) -> &'static str {
        self.function
    }
}

impl fmt::Display for CvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.function.is_empty() {
            write!(
                f,
                "opencv-rust error ({}): {}",
                self.code as i32, self.message
            )
        } else {
            write!(
                f,
                "opencv-rust error ({}): {} in {}, {}:{}",
                self.code as i32, self.message, self.function, self.file, self.line
            )
        }
    }
}

impl std::error::Error for CvError {}

/// Convenience result alias.
pub type CvResult<T> = Result<T, CvError>;

/// Raise a [`CvError`] with the current file and line captured.
#[macro_export]
macro_rules! cv_error {
    ($code:expr, $msg:expr) => {
        $crate::CvError::new($code, $msg, "", file!(), line!())
    };
}

/// Return early with an error, capturing source location.
#[macro_export]
macro_rules! cv_bail {
    ($code:expr, $msg:expr) => {
        return Err($crate::CvError::new($code, $msg, "", file!(), line!()))
    };
    ($code:expr, $fmt:expr, $($arg:tt)*) => {
        return Err($crate::CvError::new($code, format!($fmt, $($arg)*), "", file!(), line!()))
    };
}

/// Assert a condition, returning an error if it fails.
#[macro_export]
macro_rules! cv_assert {
    ($cond:expr, $code:expr, $msg:expr) => {
        if !($cond) {
            $crate::cv_bail!($code, $msg);
        }
    };
}
