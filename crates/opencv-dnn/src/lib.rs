//! # opencv-dnn
//!
//! Pure-Rust port of OpenCV's `dnn` module: a small, self-contained
//! feed-forward inference engine with image-to-blob preprocessing, a layer
//! trait, the standard conv/classifier layer stack, and JSON model
//! serialization.
//!
//! This crate depends only on the Rust standard library together with
//! [`opencv-core`](https://docs.rs/opencv-core) and
//! [`opencv-imgproc`](https://docs.rs/opencv-imgproc). It does **not** link
//! any C++ framework and does not bundle ONNX, Caffe or TensorFlow importers.
//!
//! ## Overview
//!
//! * [`blob_from_image`] \u2014 convert an image into an NCHW `Mat<f32>` blob
//! * [`Layer`] \u2014 forward-contract trait implemented by every concrete layer
//! * [`Net`] \u2014 sequential network container with `forward` and JSON persistence
//! * [`Backend`], [`Target`] \u2014 OpenCV-compatible backend/device enumerations
//!
//! ## Supported layers
//!
//! | Kind identifier    | Layer type              | Trainable blobs |
//! |--------------------|-------------------------|------------------|
//! | `Convolution`      | [`ConvolutionLayer`]    | weight, optional bias |
//! | `ReLU`              | [`ReLULayer`]           | none |
//! | `Pooling`           | [`PoolingLayer`]        | none |
//! | `FullyConnected`    | [`FullyConnectedLayer`] | weight, optional bias |
//! | `Softmax`          | [`SoftmaxLayer`]        | none |
//! | `BatchNorm`        | [`BatchNormLayer`]      | gamma, beta, mean, var |
//! | `Flatten`          | [`FlattenLayer`]        | none |
//!
//! ## Model format
//!
//! Networks are persisted to a documented JSON format described in
//! [`model`]. External framework graphs (ONNX, Caffe, TensorFlow) are not
//! imported; [`Net::read_net_from_onnx`] is a stub returning
//! [`opencv_core::ErrorCode::NotImplemented`].

#![warn(missing_docs)]

pub mod blob;
pub mod enums;
pub mod json;
pub mod layers;
pub mod model;
pub mod net;
pub mod tensor;

pub use blob::blob_from_image;
pub use enums::{
    Backend, Target, DNN_BACKEND_DEFAULT, DNN_BACKEND_HALIDE, DNN_BACKEND_INFERENCE_ENGINE,
    DNN_BACKEND_OPENCV, DNN_TARGET_CPU, DNN_TARGET_CUDA, DNN_TARGET_CUDA_FP16, DNN_TARGET_FPGA,
    DNN_TARGET_HDDL, DNN_TARGET_MYRIAD, DNN_TARGET_OPENCL, DNN_TARGET_OPENCL_FP16,
    DNN_TARGET_VULKAN,
};
pub use json::JsonValue;
pub use layers::{
    BatchNormLayer, ConvolutionLayer, FlattenLayer, FullyConnectedLayer, Layer, LayerParams,
    ParamValue, PoolingLayer, PoolingType, ReLULayer, SoftmaxLayer,
};
pub use net::Net;
pub use tensor::{tensor_from_vec, tensor_get, tensor_set, tensor_zeros, TensorShape};

/// Commonly used items, re-exported for convenience.
pub mod prelude {
    pub use crate::{
        BatchNormLayer, ConvolutionLayer, FlattenLayer, FullyConnectedLayer, Layer, Net,
        PoolingLayer, PoolingType, ReLULayer, SoftmaxLayer, TensorShape,
    };
}
