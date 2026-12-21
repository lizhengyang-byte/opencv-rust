//! Backend and target device enumerations mirroring the OpenCV `dnn` constants.
//!
//! The numeric values are identical to the C++ constants declared in
//! `opencv2/dnn/dnn.hpp`. The crate itself only implements the OpenCV CPU
//! backend; the other backends are enumerated for API compatibility.

use opencv_core::{CvError, CvResult, ErrorCode};

/// `DNN_BACKEND_DEFAULT`: automatically chosen backend.
pub const DNN_BACKEND_DEFAULT: i32 = 0;
/// `DNN_BACKEND_HALIDE`: Halide backend.
pub const DNN_BACKEND_HALIDE: i32 = 1;
/// `DNN_BACKEND_INFERENCE_ENGINE`: Intel Inference Engine backend.
pub const DNN_BACKEND_INFERENCE_ENGINE: i32 = 2;
/// `DNN_BACKEND_OPENCV`: reference OpenCV backend.
pub const DNN_BACKEND_OPENCV: i32 = 3;

/// `DNN_TARGET_CPU`: CPU device.
pub const DNN_TARGET_CPU: i32 = 0;
/// `DNN_TARGET_OPENCL`: OpenCL device.
pub const DNN_TARGET_OPENCL: i32 = 1;
/// `DNN_TARGET_OPENCL_FP16`: OpenCL device with half-precision compute.
pub const DNN_TARGET_OPENCL_FP16: i32 = 2;
/// `DNN_TARGET_MYRIAD`: Intel Movidius Myriad device.
pub const DNN_TARGET_MYRIAD: i32 = 3;
/// `DNN_TARGET_VULKAN`: Vulkan device.
pub const DNN_TARGET_VULKAN: i32 = 4;
/// `DNN_TARGET_FPGA`: FPGA device.
pub const DNN_TARGET_FPGA: i32 = 5;
/// `DNN_TARGET_CUDA`: NVIDIA CUDA device.
pub const DNN_TARGET_CUDA: i32 = 6;
/// `DNN_TARGET_CUDA_FP16`: NVIDIA CUDA device with half-precision compute.
pub const DNN_TARGET_CUDA_FP16: i32 = 7;
/// `DNN_TARGET_HDDL`: Intel HDDL device.
pub const DNN_TARGET_HDDL: i32 = 8;

/// Computation backend used by a [`crate::Net`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Backend {
    /// `DNN_BACKEND_DEFAULT` (0).
    Default = DNN_BACKEND_DEFAULT,
    /// `DNN_BACKEND_HALIDE` (1).
    Halide = DNN_BACKEND_HALIDE,
    /// `DNN_BACKEND_INFERENCE_ENGINE` (2).
    InferenceEngine = DNN_BACKEND_INFERENCE_ENGINE,
    /// `DNN_BACKEND_OPENCV` (3).
    OpenCV = DNN_BACKEND_OPENCV,
}

impl Backend {
    /// Return the raw OpenCV constant value.
    #[inline]
    pub fn as_i32(self) -> i32 {
        self as i32
    }

    /// Convert a raw OpenCV constant back to a [`Backend`].
    ///
    /// Returns [`ErrorCode::NotFound`] when the value is not a known backend.
    pub fn from_i32(value: i32) -> CvResult<Self> {
        match value {
            DNN_BACKEND_DEFAULT => Ok(Backend::Default),
            DNN_BACKEND_HALIDE => Ok(Backend::Halide),
            DNN_BACKEND_INFERENCE_ENGINE => Ok(Backend::InferenceEngine),
            DNN_BACKEND_OPENCV => Ok(Backend::OpenCV),
            other => Err(CvError::with_code(
                ErrorCode::NotFound,
                format!("unknown DNN backend id: {other}"),
            )),
        }
    }
}

/// Device target on which a [`crate::Net`] executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Target {
    /// `DNN_TARGET_CPU` (0).
    Cpu = DNN_TARGET_CPU,
    /// `DNN_TARGET_OPENCL` (1).
    OpenCL = DNN_TARGET_OPENCL,
    /// `DNN_TARGET_OPENCL_FP16` (2).
    OpenCLFP16 = DNN_TARGET_OPENCL_FP16,
    /// `DNN_TARGET_MYRIAD` (3).
    Myriad = DNN_TARGET_MYRIAD,
    /// `DNN_TARGET_VULKAN` (4).
    Vulkan = DNN_TARGET_VULKAN,
    /// `DNN_TARGET_FPGA` (5).
    Fpga = DNN_TARGET_FPGA,
    /// `DNN_TARGET_CUDA` (6).
    Cuda = DNN_TARGET_CUDA,
    /// `DNN_TARGET_CUDA_FP16` (7).
    CudaFP16 = DNN_TARGET_CUDA_FP16,
    /// `DNN_TARGET_HDDL` (8).
    Hddl = DNN_TARGET_HDDL,
}

impl Target {
    /// Return the raw OpenCV constant value.
    #[inline]
    pub fn as_i32(self) -> i32 {
        self as i32
    }

    /// Convert a raw OpenCV constant back to a [`Target`].
    ///
    /// Returns [`ErrorCode::NotFound`] when the value is not a known target.
    pub fn from_i32(value: i32) -> CvResult<Self> {
        match value {
            DNN_TARGET_CPU => Ok(Target::Cpu),
            DNN_TARGET_OPENCL => Ok(Target::OpenCL),
            DNN_TARGET_OPENCL_FP16 => Ok(Target::OpenCLFP16),
            DNN_TARGET_MYRIAD => Ok(Target::Myriad),
            DNN_TARGET_VULKAN => Ok(Target::Vulkan),
            DNN_TARGET_FPGA => Ok(Target::Fpga),
            DNN_TARGET_CUDA => Ok(Target::Cuda),
            DNN_TARGET_CUDA_FP16 => Ok(Target::CudaFP16),
            DNN_TARGET_HDDL => Ok(Target::Hddl),
            other => Err(CvError::with_code(
                ErrorCode::NotFound,
                format!("unknown DNN target id: {other}"),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_values_match_opencv() {
        assert_eq!(Backend::Default.as_i32(), 0);
        assert_eq!(Backend::Halide.as_i32(), 1);
        assert_eq!(Backend::InferenceEngine.as_i32(), 2);
        assert_eq!(Backend::OpenCV.as_i32(), 3);
        assert_eq!(Backend::from_i32(3).unwrap(), Backend::OpenCV);
        assert!(Backend::from_i32(9).is_err());
    }

    #[test]
    fn target_values_match_opencv() {
        assert_eq!(Target::Cpu.as_i32(), 0);
        assert_eq!(Target::OpenCL.as_i32(), 1);
        assert_eq!(Target::OpenCLFP16.as_i32(), 2);
        assert_eq!(Target::Myriad.as_i32(), 3);
        assert_eq!(Target::Vulkan.as_i32(), 4);
        assert_eq!(Target::Fpga.as_i32(), 5);
        assert_eq!(Target::Cuda.as_i32(), 6);
        assert_eq!(Target::CudaFP16.as_i32(), 7);
        assert_eq!(Target::Hddl.as_i32(), 8);
        assert_eq!(Target::from_i32(8).unwrap(), Target::Hddl);
        assert!(Target::from_i32(11).is_err());
    }
}
