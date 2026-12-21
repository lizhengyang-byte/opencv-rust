//! Feed-forward network container, mirroring `cv::dnn::Net`.

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

use crate::layers::Layer;
use crate::model;

/// A sequential feed-forward network built from registered [`Layer`]s.
///
/// Layers are executed in insertion order: the network input blob feeds the
/// first layer, and every layer consumes the single output blob produced by
/// the previous layer. This covers the standard conv/classifier pipelines
/// supported by this crate; general multi-branch graphs are not modeled.
#[derive(Debug, Default)]
pub struct Net {
    input_name: String,
    input: Option<Mat<f32>>,
    layers: Vec<(String, Box<dyn Layer>)>,
}

impl Net {
    /// Create an empty network with the default input name `"input"`.
    pub fn new() -> Self {
        Self::with_input_name("input".to_string())
    }

    /// Create an empty network with an explicit input blob name.
    pub fn with_input_name(input_name: String) -> Self {
        Self {
            input_name,
            input: None,
            layers: Vec::new(),
        }
    }

    /// Register a layer under the given name.
    pub fn add_layer(&mut self, name: &str, layer: Box<dyn Layer>) {
        self.layers.push((name.to_string(), layer));
    }

    /// Set the input blob that feeds the first layer.
    pub fn set_input(&mut self, name: &str, blob: Mat<f32>) {
        self.input_name = name.to_string();
        self.input = Some(blob);
    }

    /// Name of the network input blob.
    pub fn input_name(&self) -> &str {
        &self.input_name
    }

    /// Registered layers as `(name, layer)` pairs.
    pub fn layers(&self) -> &[(String, Box<dyn Layer>)] {
        &self.layers
    }

    /// Run the full pipeline and return the output blob of the named layer.
    pub fn forward(&self, output_name: &str) -> CvResult<Mat<f32>> {
        let outputs = self.forward_layers()?;
        outputs
            .into_iter()
            .find(|(name, _)| name == output_name)
            .map(|(_, mat)| mat)
            .ok_or_else(|| {
                CvError::with_code(
                    ErrorCode::NotFound,
                    format!("no layer named '{output_name}' in the network"),
                )
            })
    }

    /// Run the full pipeline, returning every layer's output blob in order.
    pub fn forward_layers(&self) -> CvResult<Vec<(String, Mat<f32>)>> {
        let mut current = self.input.clone().ok_or_else(|| {
            CvError::with_code(ErrorCode::NotFound, "network input has not been set")
        })?;
        let mut outputs = Vec::with_capacity(self.layers.len());
        for (name, layer) in &self.layers {
            let mut outs = layer.forward(&[current])?;
            let out = outs.pop().ok_or_else(|| {
                CvError::with_code(ErrorCode::BadSize, format!("layer '{name}' returned no output"))
            })?;
            outputs.push((name.clone(), out.clone()));
            current = out;
        }
        Ok(outputs)
    }

    /// Load a network from the documented JSON model file.
    ///
    /// See [`crate::model`] for the file format description.
    pub fn read_from_disk(path: &str) -> CvResult<Net> {
        model::read_model_file(path)
    }

    /// Save the network to the documented JSON model file.
    pub fn write_to_disk(&self, path: &str) -> CvResult<()> {
        model::write_model_file(self, path)
    }

    /// Stub for ONNX model import.
    ///
    /// **Not implemented.** This pure-Rust crate does not parse ONNX, Caffe or
    /// TensorFlow graphs; full framework import requires an external runtime
    /// and is out of scope. Use [`Net::read_from_disk`] with the built-in JSON
    /// model format instead.
    pub fn read_net_from_onnx(_path: &str) -> CvResult<Net> {
        Err(CvError::with_code(
            ErrorCode::NotImplemented,
            "ONNX/Caffe/TensorFlow import is not implemented in this pure-Rust build; \
             use Net::read_from_disk with the opencv-rust-dnn JSON format",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{
        BatchNormLayer, ConvolutionLayer, FlattenLayer, FullyConnectedLayer, PoolingLayer,
        PoolingType, ReLULayer, SoftmaxLayer,
    };
    use crate::tensor::{tensor_from_vec, TensorShape};

    fn tiny_net() -> Net {
        // 1x1 channel 3x3 input; 2x2 conv -> ReLU -> 2x2 max pool -> flatten
        // -> 2-unit FC -> softmax.
        let input = tensor_from_vec(
            TensorShape { n: 1, c: 1, h: 3, w: 3 },
            vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0],
        )
        .unwrap();
        let ws = TensorShape { n: 1, c: 1, h: 2, w: 2 };
        let weight = tensor_from_vec(ws, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let conv = ConvolutionLayer::new(
            weight, ws, None, TensorShape::default(),
            2, 2, 1, 1, 0, 0, 1, 1,
        )
        .unwrap();
        let pool = PoolingLayer::new(PoolingType::Max, 2, 2, 2, 2, 0, 0).unwrap();
        let fc_ws = TensorShape { n: 2, c: 1, h: 1, w: 1 };
        let fc_weight = tensor_from_vec(fc_ws, vec![1.0, -1.0]).unwrap();
        let fc_bias = tensor_from_vec(fc_ws, vec![0.0, 0.0]).unwrap();
        let fc = FullyConnectedLayer::new(fc_weight, fc_ws, Some(fc_bias), fc_ws).unwrap();

        let mut net = Net::new();
        net.set_input("input", input);
        net.add_layer("conv1", Box::new(conv));
        net.add_layer("relu1", Box::new(ReLULayer::new(0.0)));
        net.add_layer("pool1", Box::new(pool));
        net.add_layer("flatten", Box::new(FlattenLayer::new()));
        net.add_layer("fc1", Box::new(fc));
        net.add_layer("softmax", Box::new(SoftmaxLayer::new()));
        net
    }

    #[test]
    fn forward_pipeline_runs() {
        let net = tiny_net();
        let outputs = net.forward_layers().unwrap();
        assert_eq!(outputs.len(), 6);
        let out = net.forward("softmax").unwrap();
        let row: f32 = out.as_slice().iter().sum();
        assert!((row - 1.0).abs() < 1e-6);
        assert!(net.forward("missing").is_err());
    }

    #[test]
    fn json_roundtrip_preserves_output() {
        let net = tiny_net();
        let before = net.forward("softmax").unwrap();

        let dir = std::env::temp_dir();
        let path = dir.join("opencv-dnn-roundtrip.json");
        let path = path.to_string_lossy().to_string();
        net.write_to_disk(&path).unwrap();

        let restored = Net::read_from_disk(&path).unwrap();
        // Input blobs are runtime data, not part of the model file: re-set it.
        let input = tensor_from_vec(
            TensorShape { n: 1, c: 1, h: 3, w: 3 },
            vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0],
        )
        .unwrap();
        let mut restored = restored;
        restored.set_input("input", input);
        let after = restored.forward("softmax").unwrap();
        assert_eq!(
            (before.rows(), before.cols(), before.channels(), before.total()),
            (after.rows(), after.cols(), after.channels(), after.total())
        );
        for (a, b) in before.as_slice().iter().zip(after.as_slice()) {
            assert!((a - b).abs() < 1e-5, "mismatch: {a} vs {b}");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn json_roundtrip_covers_batchnorm_avgpool_relu() {
        let input = tensor_from_vec(
            TensorShape { n: 1, c: 2, h: 1, w: 1 },
            vec![2.0, 4.0],
        )
        .unwrap();
        let bn_shape = TensorShape { n: 2, c: 1, h: 1, w: 1 };
        let gamma = tensor_from_vec(bn_shape, vec![2.0, 2.0]).unwrap();
        let beta = tensor_from_vec(bn_shape, vec![1.0, 1.0]).unwrap();
        let mean = tensor_from_vec(bn_shape, vec![0.0, 0.0]).unwrap();
        let var = tensor_from_vec(bn_shape, vec![1.0, 1.0]).unwrap();
        let bn = BatchNormLayer::new(gamma, bn_shape, beta, bn_shape, mean, bn_shape, var, bn_shape, 0.0).unwrap();
        let pool = PoolingLayer::new(PoolingType::Avg, 1, 1, 1, 1, 0, 0).unwrap();
        let relu = ReLULayer::new(0.1);

        let mut net = Net::new();
        net.set_input("input", input);
        net.add_layer("bn1", Box::new(bn));
        net.add_layer("pool1", Box::new(pool));
        net.add_layer("relu1", Box::new(relu));
        let before = net.forward("relu1").unwrap();
        assert_eq!(before.as_slice(), &[5.0, 9.0]);

        let dir = std::env::temp_dir();
        let path = dir.join("opencv-dnn-bn-roundtrip.json");
        let path = path.to_string_lossy().to_string();
        net.write_to_disk(&path).unwrap();

        let mut restored = Net::read_from_disk(&path).unwrap();
        let input2 = tensor_from_vec(
            TensorShape { n: 1, c: 2, h: 1, w: 1 },
            vec![2.0, 4.0],
        )
        .unwrap();
        restored.set_input("input", input2);
        let after = restored.forward("relu1").unwrap();
        assert_eq!(after.as_slice(), before.as_slice());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn onnx_import_is_not_implemented() {
        let err = Net::read_net_from_onnx("dummy.onx").unwrap_err();
        assert_eq!(err.code(), ErrorCode::NotImplemented);
    }
}
