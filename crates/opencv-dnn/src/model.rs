//! JSON model serialization format used by [`crate::Net`].
//!
//! # File format
//!
//! A model is a UTF-8 JSON document with the following top-level structure:
//!
//! ```json
//! {
//!   "format": "opencv-rust-dnn",
//!   "version": 1,
//!   "input": "input",
//!   "layers": [
//!     {
//!       "type": "Convolution",
//!       "name": "conv1",
//!       "params": {
//!         "kernel_h": 3, "kernel_w": 3,
//!         "stride_h": 1, "stride_w": 1,
//!         "pad_h": 0, "pad_w": 0,
//!         "dilation_h": 1, "dilation_w": 1,
//!         "bias": true
//!       },
//!       "blobs": [
//!         { "shape": [32, 3, 3, 3], "data": "<base64 little-endian f32>" },
//!         { "shape": [32, 1, 1, 1], "data": "<base64 little-endian f32>" }
//!       ]
//!     }
//!   ]
//! }
//! ```
//!
//! Each blob stores its NCHW `shape` and its elements as standard base64 of
//! the raw little-endian `f32` bytes. Supported layer `type` values are
//! `Convolution`, `ReLU`, `Pooling`, `FullyConnected`, `Softmax`,
//! `BatchNorm` and `Flatten`.
//!
//! This crate does **not** import ONNX, Caffe or TensorFlow models; use
//! [`crate::Net::read_net_from_onnx`] only as a documented stub.

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

use crate::json::{JsonValue, Parser};
use crate::layers::{
    BatchNormLayer, ConvolutionLayer, FlattenLayer, FullyConnectedLayer, Layer, LayerParams,
    ParamValue, PoolingLayer, PoolingType, ReLULayer, SoftmaxLayer,
};
use crate::net::Net;
use crate::tensor::{tensor_from_vec, TensorShape};

const FORMAT_NAME: &str = "opencv-rust-dnn";
const FORMAT_VERSION: f64 = 1.0;

// ---------------------------------------------------------------------------
// Base64 (standard alphabet, padding retained)
// ---------------------------------------------------------------------------

const BASE64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(BASE64_ALPHABET[((triple >> 18) & 63) as usize] as char);
        out.push(BASE64_ALPHABET[((triple >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(BASE64_ALPHABET[((triple >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(BASE64_ALPHABET[(triple & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn base64_decode(text: &str) -> CvResult<Vec<u8>> {
    let lookup = |c: u8| -> Option<u8> {
        BASE64_ALPHABET.iter().position(|&a| a == c).map(|p| p as u8)
    };
    let clean: Vec<u8> = text.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.chunks(4) {
        let pad = chunk.iter().filter(|&&c| c == b'=').count();
        let a = lookup(chunk[0]).ok_or_else(|| CvError::with_code(ErrorCode::Generic, "bad base64"))?;
        let b = lookup(chunk[1]).ok_or_else(|| CvError::with_code(ErrorCode::Generic, "bad base64"))?;
        let mut triple = ((a as u32) << 18) | ((b as u32) << 12);
        if chunk.len() > 2 && chunk[2] != b'=' {
            let c = lookup(chunk[2]).ok_or_else(|| CvError::with_code(ErrorCode::Generic, "bad base64"))?;
            triple |= (c as u32) << 6;
        }
        if chunk.len() > 3 && chunk[3] != b'=' {
            let d = lookup(chunk[3]).ok_or_else(|| CvError::with_code(ErrorCode::Generic, "bad base64"))?;
            triple |= d as u32;
        }
        out.push((triple >> 16) as u8);
        if pad < 2 {
            out.push((triple >> 8) as u8);
        }
        if pad < 1 {
            out.push(triple as u8);
        }
    }
    Ok(out)
}

fn encode_f32(data: &[f32]) -> String {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    base64_encode(&bytes)
}

fn decode_f32(text: &str) -> CvResult<Vec<f32>> {
    let bytes = base64_decode(text)?;
    if bytes.len() % 4 != 0 {
        return Err(CvError::with_code(
            ErrorCode::Generic,
            "decoded blob byte length is not a multiple of 4",
        ));
    }
    Ok(bytes
        .as_chunks::<4>().0.iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

// ---------------------------------------------------------------------------
// Parameter helpers
// ---------------------------------------------------------------------------

fn param_num(params: &JsonValue, key: &str, default: f64) -> f64 {
    params
        .get(key)
        .and_then(|v| v.as_f64().ok())
        .unwrap_or(default)
}

fn param_str<'a>(params: &'a JsonValue, key: &str, default: &'a str) -> &'a str {
    params
        .get(key)
        .and_then(|v| v.as_str().ok())
        .unwrap_or(default)
}

fn param_bool(params: &JsonValue, key: &str, default: bool) -> bool {
    params
        .get(key)
        .and_then(|v| v.as_bool().ok())
        .unwrap_or(default)
}

fn parse_blob(value: &JsonValue) -> CvResult<(TensorShape, Mat<f32>)> {
    let shape_arr = value
        .get("shape")
        .ok_or_else(|| CvError::with_code(ErrorCode::BadSize, "blob missing 'shape'"))?
        .as_arr()?;
    if shape_arr.len() != 4 {
        return Err(CvError::with_code(ErrorCode::BadSize, "blob shape must have 4 entries"));
    }
    let shape = TensorShape {
        n: shape_arr[0].as_f64()? as usize,
        c: shape_arr[1].as_f64()? as usize,
        h: shape_arr[2].as_f64()? as usize,
        w: shape_arr[3].as_f64()? as usize,
    };
    let data_text = value
        .get("data")
        .ok_or_else(|| CvError::with_code(ErrorCode::BadSize, "blob missing 'data'"))?
        .as_str()?;
    let data = decode_f32(data_text)?;
    let mat = tensor_from_vec(shape, data)?;
    Ok((shape, mat))
}

fn build_layer(kind: &str, params: &JsonValue, blobs: &[JsonValue]) -> CvResult<Box<dyn Layer>> {
    match kind {
        "Convolution" => {
            let (weight_shape, weight) = parse_blob(&blobs[0])?;
            let (bias, bias_shape) = if param_bool(params, "bias", false) {
                let (bs, b) = parse_blob(&blobs[1])?;
                (Some(b), bs)
            } else {
                (None, TensorShape::default())
            };
            let layer = ConvolutionLayer::new(
                weight,
                weight_shape,
                bias,
                bias_shape,
                param_num(params, "kernel_h", 1.0) as usize,
                param_num(params, "kernel_w", 1.0) as usize,
                param_num(params, "stride_h", 1.0) as usize,
                param_num(params, "stride_w", 1.0) as usize,
                param_num(params, "pad_h", 0.0) as usize,
                param_num(params, "pad_w", 0.0) as usize,
                param_num(params, "dilation_h", 1.0) as usize,
                param_num(params, "dilation_w", 1.0) as usize,
            )?;
            Ok(Box::new(layer))
        }
        "ReLU" => Ok(Box::new(ReLULayer::new(param_num(params, "negative_slope", 0.0) as f32))),
        "Pooling" => {
            let pool = PoolingType::from_label(param_str(params, "pool", "max"))?;
            let layer = PoolingLayer::new(
                pool,
                param_num(params, "kernel_h", 1.0) as usize,
                param_num(params, "kernel_w", 1.0) as usize,
                param_num(params, "stride_h", 1.0) as usize,
                param_num(params, "stride_w", 1.0) as usize,
                param_num(params, "pad_h", 0.0) as usize,
                param_num(params, "pad_w", 0.0) as usize,
            )?;
            Ok(Box::new(layer))
        }
        "FullyConnected" => {
            let (weight_shape, weight) = parse_blob(&blobs[0])?;
            let (bias, bias_shape) = if param_bool(params, "bias", false) {
                let (bs, b) = parse_blob(&blobs[1])?;
                (Some(b), bs)
            } else {
                (None, TensorShape::default())
            };
            Ok(Box::new(FullyConnectedLayer::new(weight, weight_shape, bias, bias_shape)?))
        }
        "Softmax" => Ok(Box::new(SoftmaxLayer::new())),
        "BatchNorm" => {
            let (gs, gamma) = parse_blob(&blobs[0])?;
            let (bs, beta) = parse_blob(&blobs[1])?;
            let (ms, mean) = parse_blob(&blobs[2])?;
            let (vs, var) = parse_blob(&blobs[3])?;
            let layer = BatchNormLayer::new(
                gamma, gs, beta, bs, mean, ms, var, vs,
                param_num(params, "epsilon", 1e-5) as f32,
            )?;
            Ok(Box::new(layer))
        }
        "Flatten" => Ok(Box::new(FlattenLayer::new())),
        other => Err(CvError::with_code(
            ErrorCode::NotFound,
            format!("unsupported layer type in model: {other}"),
        )),
    }
}

/// Rebuild a [`Net`] from a parsed JSON model document.
pub fn build_net(root: &JsonValue) -> CvResult<Net> {
    let format = root.get("format").ok_or_else(|| {
        CvError::with_code(ErrorCode::BadSize, "model document missing 'format'")
    })?;
    if format.as_str()? != FORMAT_NAME {
        return Err(CvError::with_code(
            ErrorCode::Generic,
            "model format is not the opencv-rust-dnn JSON format",
        ));
    }
    let version = root.get("version").map(|v| v.as_f64()).transpose()?;
    if version != Some(FORMAT_VERSION) {
        return Err(CvError::with_code(
            ErrorCode::Generic,
            format!("unsupported model version: {version:?}"),
        ));
    }
    let input_name = root
        .get("input")
        .and_then(|v| v.as_str().ok())
        .unwrap_or("input")
        .to_string();

    let layers_arr = root
        .get("layers")
        .ok_or_else(|| CvError::with_code(ErrorCode::BadSize, "model document missing 'layers'"))?
        .as_arr()?;

    let mut net = Net::with_input_name(input_name);
    for entry in layers_arr {
        let kind = entry
            .get("type")
            .ok_or_else(|| CvError::with_code(ErrorCode::BadSize, "layer missing 'type'"))?
            .as_str()?;
        let name = entry
            .get("name")
            .ok_or_else(|| CvError::with_code(ErrorCode::BadSize, "layer missing 'name'"))?
            .as_str()?
            .to_string();
        let params = entry.get("params").cloned().unwrap_or(JsonValue::Obj(Vec::new()));
        let blobs: Vec<JsonValue> = entry
            .get("blobs")
            .cloned()
            .unwrap_or(JsonValue::Arr(Vec::new()))
            .as_arr()?
            .to_vec();
        let layer = build_layer(kind, &params, &blobs)?;
        net.add_layer(&name, layer);
    }
    Ok(net)
}

fn params_to_json(params: &LayerParams) -> JsonValue {
    let fields = params
        .0
        .iter()
        .map(|(k, v)| {
            let value = match v {
                ParamValue::Num(n) => JsonValue::Num(*n),
                ParamValue::Str(s) => JsonValue::Str((*s).to_string()),
                ParamValue::Bool(b) => JsonValue::Bool(*b),
            };
            ((*k).to_string(), value)
        })
        .collect();
    JsonValue::Obj(fields)
}

fn blob_to_json(shape: &TensorShape, blob: &Mat<f32>) -> JsonValue {
    JsonValue::Obj(vec![
        (
            "shape".to_string(),
            JsonValue::Arr(vec![
                JsonValue::Num(shape.n as f64),
                JsonValue::Num(shape.c as f64),
                JsonValue::Num(shape.h as f64),
                JsonValue::Num(shape.w as f64),
            ]),
        ),
        ("data".to_string(), JsonValue::Str(encode_f32(blob.as_slice()))),
    ])
}

/// Serialize a [`Net`] into the JSON model document.
pub fn serialize_net(net: &Net) -> JsonValue {
    let layers: Vec<JsonValue> = net
        .layers()
        .iter()
        .map(|(name, layer)| {
            let blobs = layer
                .blobs()
                .iter()
                .map(|(shape, blob)| blob_to_json(shape, blob))
                .collect();
            JsonValue::Obj(vec![
                ("type".to_string(), JsonValue::Str(layer.kind().to_string())),
                ("name".to_string(), JsonValue::Str(name.clone())),
                ("params".to_string(), params_to_json(&layer.params())),
                ("blobs".to_string(), JsonValue::Arr(blobs)),
            ])
        })
        .collect();

    JsonValue::Obj(vec![
        ("format".to_string(), JsonValue::Str(FORMAT_NAME.to_string())),
        ("version".to_string(), JsonValue::Num(FORMAT_VERSION)),
        ("input".to_string(), JsonValue::Str(net.input_name().to_string())),
        ("layers".to_string(), JsonValue::Arr(layers)),
    ])
}

/// Read a model document from disk.
pub fn read_model_file(path: &str) -> CvResult<Net> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        CvError::with_code(ErrorCode::NotFound, format!("cannot read model file {path}: {e}"))
    })?;
    let root = Parser::parse(&text)?;
    build_net(&root)
}

/// Write a model document to disk.
pub fn write_model_file(net: &Net, path: &str) -> CvResult<()> {
    let root = serialize_net(net);
    let text = root.to_string_pretty();
    std::fs::write(path, text).map_err(|e| {
        CvError::with_code(ErrorCode::Generic, format!("cannot write model file {path}: {e}"))
    })?;
    Ok(())
}
