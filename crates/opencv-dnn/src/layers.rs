//! Concrete feed-forward layers and the [`Layer`] trait.
//!
//! Every layer holds its trainable blobs as [`Mat<f32>`] and implements the
//! same forward contract as OpenCV's internal layer interface. The supported
//! layers are:
//!
//! * [`ConvolutionLayer`] \u2014 2-D convolution via im2col + GEMM, optional bias
//! * [`ReLULayer`] \u2014 ReLU (optionally leaky via a negative slope)
//! * [`PoolingLayer`] \u2014 max / average pooling
//! * [`FullyConnectedLayer`] \u2014 dense linear layer
//! * [`SoftmaxLayer`] \u2014 per-sample softmax
//! * [`BatchNormLayer`] \u2014 spatial batch normalization
//! * [`FlattenLayer`] \u2014 flatten NCHW to `(N, C*H*W, 1, 1)`

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

use crate::tensor::{flatten, tensor_get, tensor_set, tensor_zeros, TensorShape};

/// A scalar or flag stored in a layer's parameter list (used by serialization).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParamValue {
    /// Numeric parameter.
    Num(f64),
    /// String parameter (e.g. pooling type).
    Str(&'static str),
    /// Boolean flag.
    Bool(bool),
}

/// Named parameters of a layer, ordered as `(name, value)` pairs.
#[derive(Debug, Clone, Default)]
pub struct LayerParams(pub Vec<(&'static str, ParamValue)>);

/// A trainable blob paired with its NCHW shape.
pub type Blob = (TensorShape, Mat<f32>);

/// Common interface implemented by every neural network layer.
pub trait Layer: Send + Sync + std::fmt::Debug + 'static {
    /// Run the layer over the given input blobs, producing output blobs.
    fn forward(&self, inputs: &[Mat<f32>]) -> CvResult<Vec<Mat<f32>>>;

    /// Stable kind identifier used by the JSON model format.
    fn kind(&self) -> &'static str;

    /// Trainable blobs (weights, biases, ...) held by this layer, paired with
    /// their shapes for the model serializer.
    fn blobs(&self) -> Vec<Blob>;

    /// Serialization parameters of this layer.
    fn params(&self) -> LayerParams;
}

/// GEMM: `C = A * B`, with `A` shaped `(M, K)` and `B` shaped `(K, N)` in
/// row-major order.
fn gemm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..k {
                sum += a[i * k + p] * b[p * n + j];
            }
            out[i * n + j] = sum;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Convolution
// ---------------------------------------------------------------------------

/// 2-D convolution layer (im2col + GEMM, optional bias).
#[derive(Debug, Clone)]
pub struct ConvolutionLayer {
    /// Weight tensor, shape `(C_out, C_in, kernel_h, kernel_w)`.
    pub weight: Mat<f32>,
    /// Shape of the weight tensor.
    pub weight_shape: TensorShape,
    /// Optional bias vector, shape `(C_out, 1, 1, 1)`.
    pub bias: Option<Mat<f32>>,
    /// Shape of the bias vector.
    pub bias_shape: TensorShape,
    /// Kernel height.
    pub kernel_h: usize,
    /// Kernel width.
    pub kernel_w: usize,
    /// Vertical stride.
    pub stride_h: usize,
    /// Horizontal stride.
    pub stride_w: usize,
    /// Vertical zero-padding.
    pub pad_h: usize,
    /// Horizontal zero-padding.
    pub pad_w: usize,
    /// Vertical dilation.
    pub dilation_h: usize,
    /// Horizontal dilation.
    pub dilation_w: usize,
}

impl ConvolutionLayer {
    /// Construct a convolution layer, validating the weight and bias shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        weight: Mat<f32>,
        weight_shape: TensorShape,
        bias: Option<Mat<f32>>,
        bias_shape: TensorShape,
        kernel_h: usize,
        kernel_w: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
        dilation_h: usize,
        dilation_w: usize,
    ) -> CvResult<Self> {
        if weight_shape.h != kernel_h || weight_shape.w != kernel_w {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "convolution weight kernel shape does not match kernel params",
            ));
        }
        if weight_shape.volume() != weight.total() {
            return Err(CvError::with_code(ErrorCode::BadSize, "convolution weight size mismatch"));
        }
        if stride_h == 0 || stride_w == 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "convolution stride must be non-zero"));
        }
        if let Some(b) = &bias {
            if bias_shape.n != weight_shape.n || bias_shape.c != 1 || bias_shape.h != 1 || bias_shape.w != 1 {
                return Err(CvError::with_code(
                    ErrorCode::BadSize,
                    "convolution bias must have shape (C_out, 1, 1, 1)",
                ));
            }
            if bias_shape.volume() != b.total() {
                return Err(CvError::with_code(ErrorCode::BadSize, "convolution bias size mismatch"));
            }
        }
        Ok(Self {
            weight,
            weight_shape,
            bias,
            bias_shape,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dilation_h,
            dilation_w,
        })
    }
}

impl Layer for ConvolutionLayer {
    fn kind(&self) -> &'static str {
        "Convolution"
    }

    fn blobs(&self) -> Vec<Blob> {
        let mut blobs = vec![(self.weight_shape, self.weight.clone())];
        if let Some(b) = &self.bias {
            blobs.push((self.bias_shape, b.clone()));
        }
        blobs
    }

    fn params(&self) -> LayerParams {
        LayerParams(vec![
            ("kernel_h", ParamValue::Num(self.kernel_h as f64)),
            ("kernel_w", ParamValue::Num(self.kernel_w as f64)),
            ("stride_h", ParamValue::Num(self.stride_h as f64)),
            ("stride_w", ParamValue::Num(self.stride_w as f64)),
            ("pad_h", ParamValue::Num(self.pad_h as f64)),
            ("pad_w", ParamValue::Num(self.pad_w as f64)),
            ("dilation_h", ParamValue::Num(self.dilation_h as f64)),
            ("dilation_w", ParamValue::Num(self.dilation_w as f64)),
            ("bias", ParamValue::Bool(self.bias.is_some())),
        ])
    }

    fn forward(&self, inputs: &[Mat<f32>]) -> CvResult<Vec<Mat<f32>>> {
        let input = inputs.first().ok_or_else(|| {
            CvError::with_code(ErrorCode::BadSize, "convolution expects one input blob")
        })?;
        let s = TensorShape {
            n: 1,
            h: input.rows(),
            w: input.cols(),
            c: input.channels(),
        };
        let (cout, cin, kh, kw) = (
            self.weight_shape.n,
            self.weight_shape.c,
            self.weight_shape.h,
            self.weight_shape.w,
        );
        if s.c != cin {
            return Err(CvError::with_code(
                ErrorCode::BadNumChannels,
                format!("convolution expects {} input channels, got {}", cin, s.c),
            ));
        }

        let ho = (s.h + 2 * self.pad_h - self.dilation_h * (kh - 1) - 1) / self.stride_h + 1;
        let wo = (s.w + 2 * self.pad_w - self.dilation_w * (kw - 1) - 1) / self.stride_w + 1;
        if ho == 0 || wo == 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "convolution output feature map is empty"));
        }
        let out_shape = TensorShape { n: s.n, c: cout, h: ho, w: wo };

        let k_cols = cin * kh * kw;
        let positions = ho * wo;
        let mut out = tensor_zeros(out_shape);

        for n in 0..s.n {
            // im2col: columns are output spatial positions, rows are receptive
            // field entries `(channel, kernel_y, kernel_x)`.
            let mut col = vec![0.0f32; k_cols * positions];
            for ho_i in 0..ho {
                for wo_i in 0..wo {
                    let p = ho_i * wo + wo_i;
                    for ci in 0..cin {
                        for kh_i in 0..kh {
                            let ih = ho_i * self.stride_h + kh_i * self.dilation_h - self.pad_h;
                            for kw_i in 0..kw {
                                let iw = wo_i * self.stride_w + kw_i * self.dilation_w - self.pad_w;
                                let k = (ci * kh + kh_i) * kw + kw_i;
                                if ih < s.h && iw < s.w {
                                    col[k * positions + p] = tensor_get(input, &s, n, ci, ih, iw);
                                }
                            }
                        }
                    }
                }
            }
            // GEMM: reshape weight to (C_out, K) and multiply with the column
            // matrix (K, P).
            let w_flat = self.weight.as_slice().to_vec();
            let res = gemm(&w_flat, &col, cout, k_cols, positions);
            for co in 0..cout {
                let bias = self
                    .bias
                    .as_ref()
                    .map(|b| tensor_get(b, &self.bias_shape, 0, co, 0, 0))
                    .unwrap_or(0.0);
                for ho_i in 0..ho {
                    for wo_i in 0..wo {
                        let p = ho_i * wo + wo_i;
                        tensor_set(&mut out, &out_shape, n, co, ho_i, wo_i, res[co * positions + p] + bias);
                    }
                }
            }
        }

        Ok(vec![out])
    }
}

// ---------------------------------------------------------------------------
// ReLU
// ---------------------------------------------------------------------------

/// Rectified linear unit. With `alpha = 0.0` this is a plain ReLU; a positive
/// `alpha` produces a leaky ReLU.
#[derive(Debug, Clone, Default)]
pub struct ReLULayer {
    /// Negative slope applied to negative inputs.
    pub negative_slope: f32,
}

impl ReLULayer {
    /// Construct a ReLU layer with the given negative slope.
    pub fn new(negative_slope: f32) -> Self {
        Self { negative_slope }
    }
}

impl Layer for ReLULayer {
    fn kind(&self) -> &'static str {
        "ReLU"
    }

    fn blobs(&self) -> Vec<Blob> {
        Vec::new()
    }

    fn params(&self) -> LayerParams {
        LayerParams(vec![("negative_slope", ParamValue::Num(self.negative_slope as f64))])
    }

    fn forward(&self, inputs: &[Mat<f32>]) -> CvResult<Vec<Mat<f32>>> {
        let input = inputs.first().ok_or_else(|| {
            CvError::with_code(ErrorCode::BadSize, "ReLU expects one input blob")
        })?;
        let mut out = input.copy_to();
        for v in out.as_slice_mut() {
            *v = if *v > 0.0 { *v } else { self.negative_slope * *v };
        }
        Ok(vec![out])
    }
}

// ---------------------------------------------------------------------------
// Pooling
// ---------------------------------------------------------------------------

/// Pooling method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingType {
    /// Max pooling.
    Max,
    /// Average pooling (padding positions are excluded from the average).
    Avg,
}

impl PoolingType {
    /// Stable string identifier used by the JSON model format.
    pub fn as_str(self) -> &'static str {
        match self {
            PoolingType::Max => "max",
            PoolingType::Avg => "avg",
        }
    }

    /// Parse the stable string identifier.
    pub fn from_label(value: &str) -> CvResult<Self> {
        match value {
            "max" => Ok(PoolingType::Max),
            "avg" => Ok(PoolingType::Avg),
            other => Err(CvError::with_code(
                ErrorCode::NotFound,
                format!("unknown pooling type: {other}"),
            )),
        }
    }
}

/// Spatial pooling layer.
#[derive(Debug, Clone)]
pub struct PoolingLayer {
    /// Pooling method.
    pub pool: PoolingType,
    /// Kernel height.
    pub kernel_h: usize,
    /// Kernel width.
    pub kernel_w: usize,
    /// Vertical stride.
    pub stride_h: usize,
    /// Horizontal stride.
    pub stride_w: usize,
    /// Vertical zero-padding.
    pub pad_h: usize,
    /// Horizontal zero-padding.
    pub pad_w: usize,
}

impl PoolingLayer {
    /// Construct a pooling layer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pool: PoolingType,
        kernel_h: usize,
        kernel_w: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
    ) -> CvResult<Self> {
        if kernel_h == 0 || kernel_w == 0 || stride_h == 0 || stride_w == 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "pooling kernel/stride must be non-zero"));
        }
        Ok(Self { pool, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w })
    }
}

impl Layer for PoolingLayer {
    fn kind(&self) -> &'static str {
        "Pooling"
    }

    fn blobs(&self) -> Vec<Blob> {
        Vec::new()
    }

    fn params(&self) -> LayerParams {
        LayerParams(vec![
            ("pool", ParamValue::Str(self.pool.as_str())),
            ("kernel_h", ParamValue::Num(self.kernel_h as f64)),
            ("kernel_w", ParamValue::Num(self.kernel_w as f64)),
            ("stride_h", ParamValue::Num(self.stride_h as f64)),
            ("stride_w", ParamValue::Num(self.stride_w as f64)),
            ("pad_h", ParamValue::Num(self.pad_h as f64)),
            ("pad_w", ParamValue::Num(self.pad_w as f64)),
        ])
    }

    fn forward(&self, inputs: &[Mat<f32>]) -> CvResult<Vec<Mat<f32>>> {
        let input = inputs.first().ok_or_else(|| {
            CvError::with_code(ErrorCode::BadSize, "pooling expects one input blob")
        })?;
        let s = TensorShape {
            n: 1,
            h: input.rows(),
            w: input.cols(),
            c: input.channels(),
        };
        let ho = (s.h + 2 * self.pad_h - self.kernel_h) / self.stride_h + 1;
        let wo = (s.w + 2 * self.pad_w - self.kernel_w) / self.stride_w + 1;
        if ho == 0 || wo == 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "pooling output feature map is empty"));
        }
        let out_shape = TensorShape { n: s.n, c: s.c, h: ho, w: wo };

        let mut out = tensor_zeros(out_shape);
        for n in 0..s.n {
            for c in 0..s.c {
                for ho_i in 0..ho {
                    for wo_i in 0..wo {
                        let mut acc = 0.0f32;
                        let mut count = 0usize;
                        let mut max = f32::NEG_INFINITY;
                        for kh in 0..self.kernel_h {
                            let ih = ho_i * self.stride_h + kh - self.pad_h;
                            for kw in 0..self.kernel_w {
                                let iw = wo_i * self.stride_w + kw - self.pad_w;
                                if ih < s.h && iw < s.w {
                                    let v = tensor_get(input, &s, n, c, ih, iw);
                                    max = max.max(v);
                                    acc += v;
                                    count += 1;
                                }
                            }
                        }
                        let value = match self.pool {
                            PoolingType::Max => max,
                            PoolingType::Avg => acc / count.max(1) as f32,
                        };
                        tensor_set(&mut out, &out_shape, n, c, ho_i, wo_i, value);
                    }
                }
            }
        }
        Ok(vec![out])
    }
}

// ---------------------------------------------------------------------------
// Fully connected
// ---------------------------------------------------------------------------

/// Dense linear layer: `y = W x + b`.
#[derive(Debug, Clone)]
pub struct FullyConnectedLayer {
    /// Weight matrix, shape `(out_features, in_features, 1, 1)`.
    pub weight: Mat<f32>,
    /// Shape of the weight matrix.
    pub weight_shape: TensorShape,
    /// Optional bias vector, shape `(out_features, 1, 1, 1)`.
    pub bias: Option<Mat<f32>>,
    /// Shape of the bias vector.
    pub bias_shape: TensorShape,
}

impl FullyConnectedLayer {
    /// Construct a dense layer, validating the weight and bias shapes.
    pub fn new(
        weight: Mat<f32>,
        weight_shape: TensorShape,
        bias: Option<Mat<f32>>,
        bias_shape: TensorShape,
    ) -> CvResult<Self> {
        if weight_shape.h != 1 || weight_shape.w != 1 {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "fully connected weight must be shaped (out, in, 1, 1)",
            ));
        }
        if let Some(b) = &bias {
            if bias_shape.n != weight_shape.n || bias_shape.c != 1 || bias_shape.h != 1 || bias_shape.w != 1 {
                return Err(CvError::with_code(
                    ErrorCode::BadSize,
                    "fully connected bias must have shape (out, 1, 1, 1)",
                ));
            }
            if bias_shape.volume() != b.total() {
                return Err(CvError::with_code(ErrorCode::BadSize, "fully connected bias size mismatch"));
            }
        }
        Ok(Self { weight, weight_shape, bias, bias_shape })
    }
}

impl Layer for FullyConnectedLayer {
    fn kind(&self) -> &'static str {
        "FullyConnected"
    }

    fn blobs(&self) -> Vec<Blob> {
        let mut blobs = vec![(self.weight_shape, self.weight.clone())];
        if let Some(b) = &self.bias {
            blobs.push((self.bias_shape, b.clone()));
        }
        blobs
    }

    fn params(&self) -> LayerParams {
        LayerParams(vec![("bias", ParamValue::Bool(self.bias.is_some()))])
    }

    fn forward(&self, inputs: &[Mat<f32>]) -> CvResult<Vec<Mat<f32>>> {
        let input = inputs.first().ok_or_else(|| {
            CvError::with_code(ErrorCode::BadSize, "fully connected layer expects one input blob")
        })?;
        // Input arrives flattened: (N, in_features, 1, 1), packed as
        // rows=N, cols=1, channels=in_features.
        let in_f = input.channels();
        let n = input.rows();
        let (out_f, in_w) = (self.weight_shape.n, self.weight_shape.c);
        if in_w != in_f {
            return Err(CvError::with_code(
                ErrorCode::BadNumChannels,
                format!("fully connected layer expects {} input features, got {}", in_w, in_f),
            ));
        }

        let mut out = Mat::<f32>::zeros(n, 1, out_f);
        let res = gemm(self.weight.as_slice(), input.as_slice(), out_f, in_f, n);
        for sample in 0..n {
            for o in 0..out_f {
                let bias = self
                    .bias
                    .as_ref()
                    .map(|b| tensor_get(b, &self.bias_shape, 0, o, 0, 0))
                    .unwrap_or(0.0);
                *out.at_mut(sample, 0, o) = res[o * n + sample] + bias;
            }
        }
        Ok(vec![out])
    }
}

// ---------------------------------------------------------------------------
// Softmax
// ---------------------------------------------------------------------------

/// Per-sample softmax over the feature dimension.
#[derive(Debug, Clone, Default)]
pub struct SoftmaxLayer;

impl SoftmaxLayer {
    /// Construct a softmax layer.
    pub fn new() -> Self {
        Self
    }
}

impl Layer for SoftmaxLayer {
    fn kind(&self) -> &'static str {
        "Softmax"
    }

    fn blobs(&self) -> Vec<Blob> {
        Vec::new()
    }

    fn params(&self) -> LayerParams {
        LayerParams::default()
    }

    fn forward(&self, inputs: &[Mat<f32>]) -> CvResult<Vec<Mat<f32>>> {
        let input = inputs.first().ok_or_else(|| {
            CvError::with_code(ErrorCode::BadSize, "softmax expects one input blob")
        })?;
        let n = input.rows();
        let features = input.channels() * input.cols();
        let mut out = input.copy_to();
        for sample in 0..n {
            let base = sample * features;
            let max = input.as_slice()[base..base + features]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for k in 0..features {
                let e = (input.as_slice()[base + k] - max).exp();
                out.as_slice_mut()[base + k] = e;
                sum += e;
            }
            for k in 0..features {
                out.as_slice_mut()[base + k] /= sum;
            }
        }
        Ok(vec![out])
    }
}

// ---------------------------------------------------------------------------
// Batch normalization
// ---------------------------------------------------------------------------

/// Spatial batch normalization: `y = gamma * (x - mean) / sqrt(var + eps) + beta`.
#[derive(Debug, Clone)]
pub struct BatchNormLayer {
    /// Scale, shape `(C, 1, 1, 1)`.
    pub gamma: Mat<f32>,
    /// Shape of gamma.
    pub gamma_shape: TensorShape,
    /// Offset, shape `(C, 1, 1, 1)`.
    pub beta: Mat<f32>,
    /// Shape of beta.
    pub beta_shape: TensorShape,
    /// Running mean, shape `(C, 1, 1, 1)`.
    pub mean: Mat<f32>,
    /// Shape of mean.
    pub mean_shape: TensorShape,
    /// Running variance, shape `(C, 1, 1, 1)`.
    pub var: Mat<f32>,
    /// Shape of var.
    pub var_shape: TensorShape,
    /// Epsilon added to the variance before squaring.
    pub epsilon: f32,
}

impl BatchNormLayer {
    /// Construct a batch normalization layer, validating blob shapes.
    pub fn new(
        gamma: Mat<f32>,
        gamma_shape: TensorShape,
        beta: Mat<f32>,
        beta_shape: TensorShape,
        mean: Mat<f32>,
        mean_shape: TensorShape,
        var: Mat<f32>,
        var_shape: TensorShape,
        epsilon: f32,
    ) -> CvResult<Self> {
        for (name, m, shape) in [
            ("gamma", &gamma, &gamma_shape),
            ("beta", &beta, &beta_shape),
            ("mean", &mean, &mean_shape),
            ("var", &var, &var_shape),
        ] {
            if shape.c != 1 || shape.h != 1 || shape.w != 1 {
                return Err(CvError::with_code(
                    ErrorCode::BadSize,
                    format!("batch norm {name} must have shape (C, 1, 1, 1)"),
                ));
            }
            if shape.volume() != m.total() {
                return Err(CvError::with_code(ErrorCode::BadSize, format!("batch norm {name} size mismatch")));
            }
        }
        if gamma_shape.n != beta_shape.n
            || gamma_shape.n != mean_shape.n
            || gamma_shape.n != var_shape.n
        {
            return Err(CvError::with_code(
                ErrorCode::BadSize,
                "batch norm gamma/beta/mean/var must share the channel count",
            ));
        }
        Ok(Self {
            gamma, gamma_shape, beta, beta_shape, mean, mean_shape, var, var_shape, epsilon,
        })
    }
}

impl Layer for BatchNormLayer {
    fn kind(&self) -> &'static str {
        "BatchNorm"
    }

    fn blobs(&self) -> Vec<Blob> {
        vec![
            (self.gamma_shape, self.gamma.clone()),
            (self.beta_shape, self.beta.clone()),
            (self.mean_shape, self.mean.clone()),
            (self.var_shape, self.var.clone()),
        ]
    }

    fn params(&self) -> LayerParams {
        LayerParams(vec![("epsilon", ParamValue::Num(self.epsilon as f64))])
    }

    fn forward(&self, inputs: &[Mat<f32>]) -> CvResult<Vec<Mat<f32>>> {
        let input = inputs.first().ok_or_else(|| {
            CvError::with_code(ErrorCode::BadSize, "batch norm expects one input blob")
        })?;
        let channels = self.gamma_shape.n;
        let s = TensorShape {
            n: 1,
            h: input.rows(),
            w: input.cols(),
            c: channels,
        };
        if s.c != channels {
            return Err(CvError::with_code(
                ErrorCode::BadNumChannels,
                format!("batch norm expects {} channels, got {}", channels, s.c),
            ));
        }
        let mut out = input.copy_to();
        for n in 0..s.n {
            for c in 0..s.c {
                let g = tensor_get(&self.gamma, &self.gamma_shape, 0, c, 0, 0);
                let b = tensor_get(&self.beta, &self.beta_shape, 0, c, 0, 0);
                let m = tensor_get(&self.mean, &self.mean_shape, 0, c, 0, 0);
                let v = tensor_get(&self.var, &self.var_shape, 0, c, 0, 0);
                let scale = g / (v + self.epsilon).sqrt();
                for h in 0..s.h {
                    for w in 0..s.w {
                        let x = tensor_get(input, &s, n, c, h, w);
                        tensor_set(&mut out, &s, n, c, h, w, scale * (x - m) + b);
                    }
                }
            }
        }
        Ok(vec![out])
    }
}

// ---------------------------------------------------------------------------
// Flatten
// ---------------------------------------------------------------------------

/// Flattens each sample of an NCHW blob into a feature vector.
#[derive(Debug, Clone, Default)]
pub struct FlattenLayer;

impl FlattenLayer {
    /// Construct a flatten layer.
    pub fn new() -> Self {
        Self
    }
}

impl Layer for FlattenLayer {
    fn kind(&self) -> &'static str {
        "Flatten"
    }

    fn blobs(&self) -> Vec<Blob> {
        Vec::new()
    }

    fn params(&self) -> LayerParams {
        LayerParams::default()
    }

    fn forward(&self, inputs: &[Mat<f32>]) -> CvResult<Vec<Mat<f32>>> {
        let input = inputs.first().ok_or_else(|| {
            CvError::with_code(ErrorCode::BadSize, "flatten expects one input blob")
        })?;
        let shape = if input.cols() == 1 {
            TensorShape { n: input.rows(), c: input.channels(), h: 1, w: 1 }
        } else {
            TensorShape { n: 1, h: input.rows(), w: input.cols(), c: input.channels() }
        };
        let (out, _) = flatten(input, &shape);
        Ok(vec![out])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_from_vec;

    fn sample(n: usize, c: usize, h: usize, w: usize, values: &[f32]) -> (Mat<f32>, TensorShape) {
        let shape = TensorShape { n, c, h, w };
        (tensor_from_vec(shape, values.to_vec()).unwrap(), shape)
    }

    #[test]
    fn convolution_uses_im2col_gemm() {
        let (input, s) = sample(1, 1, 3, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let (weight, ws) = sample(1, 1, 2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let conv = ConvolutionLayer::new(weight, ws, None, TensorShape::default(), 2, 2, 1, 1, 0, 0, 1, 1).unwrap();
        let out = conv.forward(&[input]).unwrap();
        let os = TensorShape { n: 1, c: 1, h: 2, w: 2 };
        assert_eq!(out[0].total(), os.volume());
        assert_eq!(out[0].as_slice(), &[6.0, 8.0, 12.0, 14.0]);
        let _ = s;
    }

    #[test]
    fn convolution_adds_bias() {
        let (input, _) = sample(1, 1, 2, 2, &[1.0, 1.0, 1.0, 1.0]);
        let (weight, ws) = sample(1, 1, 2, 2, &[1.0; 4]);
        let (bias, bs) = sample(1, 1, 1, 1, &[3.0]);
        let conv = ConvolutionLayer::new(weight, ws, Some(bias), bs, 2, 2, 1, 1, 0, 0, 1, 1).unwrap();
        let out = conv.forward(&[input]).unwrap();
        assert_eq!(out[0].as_slice(), &[7.0]);
    }

    #[test]
    fn relu_and_leaky_relu() {
        let (input, _) = sample(1, 1, 1, 4, &[-2.0, -0.5, 0.0, 3.0]);
        let relu = ReLULayer::new(0.0);
        assert_eq!(relu.forward(std::slice::from_ref(&input)).unwrap()[0].as_slice(), &[0.0, 0.0, 0.0, 3.0]);
        let leaky = ReLULayer::new(0.1);
        assert_eq!(leaky.forward(&[input]).unwrap()[0].as_slice(), &[-0.2, -0.05, 0.0, 3.0]);
    }

    #[test]
    fn max_and_avg_pooling() {
        let (input, _) = sample(1, 1, 2, 2, &[1.0, 3.0, 2.0, 4.0]);
        let max = PoolingLayer::new(PoolingType::Max, 2, 2, 2, 2, 0, 0).unwrap();
        assert_eq!(max.forward(std::slice::from_ref(&input)).unwrap()[0].as_slice(), &[4.0]);
        let avg = PoolingLayer::new(PoolingType::Avg, 2, 2, 2, 2, 0, 0).unwrap();
        assert_eq!(avg.forward(&[input]).unwrap()[0].as_slice(), &[2.5]);
    }

    #[test]
    fn fully_connected_matmul() {
        // 2 samples, 2 features; weight [[1,2],[3,4]]; bias [0, 1].
        let (input, _) = sample(2, 2, 1, 1, &[1.0, 2.0, 2.0, 1.0]);
        let (weight, ws) = sample(2, 2, 1, 1, &[1.0, 2.0, 3.0, 4.0]);
        let (bias, bs) = sample(2, 1, 1, 1, &[0.0, 1.0]);
        let fc = FullyConnectedLayer::new(weight, ws, Some(bias), bs).unwrap();
        let out = fc.forward(&[input]).unwrap();
        // sample 0: [1*1+2*2=5, 1*3+2*4+1=12]
        // sample 1: [2*1+1*2=4, 2*3+1*4+1=11]
        // Output is sample-major: [s0o0, s0o1, s1o0, s1o1].
        assert_eq!(out[0].as_slice(), &[5.0, 12.0, 4.0, 11.0]);
    }

    #[test]
    fn softmax_normalizes_per_sample() {
        let (input, _) = sample(2, 3, 1, 1, &[1.0, 1.0, 1.0, 0.0, 1.0, 2.0]);
        let sm = SoftmaxLayer::new();
        let out = sm.forward(&[input]).unwrap();
        let row0: f32 = out[0].as_slice()[0..3].iter().sum();
        let row1: f32 = out[0].as_slice()[3..6].iter().sum();
        assert!((row0 - 1.0).abs() < 1e-6);
        assert!((row1 - 1.0).abs() < 1e-6);
        assert!((out[0].as_slice()[0] - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn batch_norm_apply_per_channel() {
        let (input, _) = sample(1, 2, 1, 1, &[2.0, 4.0]);
        let (gamma, gs) = sample(2, 1, 1, 1, &[2.0, 2.0]);
        let (beta, bs) = sample(2, 1, 1, 1, &[1.0, 1.0]);
        let (mean, ms) = sample(2, 1, 1, 1, &[0.0, 0.0]);
        let (var, vs) = sample(2, 1, 1, 1, &[1.0, 1.0]);
        let bn = BatchNormLayer::new(gamma, gs, beta, bs, mean, ms, var, vs, 0.0).unwrap();
        let out = bn.forward(&[input]).unwrap();
        assert_eq!(out[0].as_slice(), &[5.0, 9.0]);
    }

    #[test]
    fn flatten_output_shape() {
        let (input, shape) = sample(1, 3, 2, 2, &[1.0; 12]);
        let f = FlattenLayer::new();
        let out = f.forward(&[input]).unwrap();
        let (_, out_shape) = flatten(&out[0], &TensorShape { n: 1, c: 12, h: 1, w: 1 });
        assert_eq!(out_shape.c, 12);
        assert_eq!(out[0].total(), 12);
        let _ = shape;
    }
}
