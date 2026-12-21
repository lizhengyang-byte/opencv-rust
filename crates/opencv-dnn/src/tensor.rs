//! NCHW tensor helpers built on top of [`opencv_core::Mat`].
//!
//! `opencv-core` stores matrices as `rows x cols x channels` (three slots),
//! so the four NCHW dimensions are packed as follows:
//!
//! * Flattened vectors (`H = W = 1`):
//!   * Mat `rows` = batch size `N`
//!   * Mat `cols` = `1`
//!   * Mat `channels` = features `C`
//! * Spatial tensors (feature maps and convolutional kernels):
//!   * Mat `rows` = `N * H`
//!   * Mat `cols` = width `W`
//!   * Mat `channels` = channels `C`
//!
//! The raw buffer is ordered `NCHW` (width fastest), matching OpenCV's
//! `blobFromImage` output. The full [`TensorShape`] is carried explicitly
//! through the layer pipeline and by the model serializer; indexing helpers
//! take the shape explicitly instead of reconstructing it from the matrix
//! slots.

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

/// Tensor shape `(N, C, H, W)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TensorShape {
    /// Batch size.
    pub n: usize,
    /// Channels.
    pub c: usize,
    /// Height.
    pub h: usize,
    /// Width.
    pub w: usize,
}

impl TensorShape {
    /// Total number of elements.
    pub fn volume(&self) -> usize {
        self.n * self.c * self.h * self.w
    }

    /// Matrix slots `(rows, cols, channels)` used to pack this shape into a
    /// [`Mat`].
    pub fn mat_slots(&self) -> (usize, usize, usize) {
        if self.h == 1 && self.w == 1 {
            (self.n, 1, self.c)
        } else {
            (self.n * self.h, self.w, self.c)
        }
    }

    /// Linear NCHW index of element `(n, c, h, w)`.
    #[inline]
    pub fn index(&self, n: usize, c: usize, h: usize, w: usize) -> usize {
        ((n * self.c + c) * self.h + h) * self.w + w
    }
}

/// Create a zero-filled NCHW tensor.
pub fn tensor_zeros(shape: TensorShape) -> Mat<f32> {
    let (rows, cols, channels) = shape.mat_slots();
    Mat::from_value(rows, cols, channels, 0.0)
}

/// Create an NCHW tensor from a flat element buffer in NCHW order.
pub fn tensor_from_vec(shape: TensorShape, data: Vec<f32>) -> CvResult<Mat<f32>> {
    let expected = shape.volume();
    if data.len() != expected {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            format!(
                "tensor buffer has {} elements, shape volume is {}",
                data.len(),
                expected
            ),
        ));
    }
    let (rows, cols, channels) = shape.mat_slots();
    Mat::from_slice(rows, cols, channels, data)
}

/// Read element `(n, c, h, w)` of an NCHW tensor.
///
/// # Panics
/// Panics if any coordinate is out of bounds.
#[inline]
pub fn tensor_get(m: &Mat<f32>, shape: &TensorShape, n: usize, c: usize, h: usize, w: usize) -> f32 {
    m.as_slice()[shape.index(n, c, h, w)]
}

/// Write element `(n, c, h, w)` of an NCHW tensor.
///
/// # Panics
/// Panics if any coordinate is out of bounds.
#[inline]
pub fn tensor_set(
    m: &mut Mat<f32>,
    shape: &TensorShape,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    value: f32,
) {
    m.as_slice_mut()[shape.index(n, c, h, w)] = value;
}

/// Flatten a NCHW tensor to `(N, C*H*W, 1, 1)`.
///
/// Returns the flattened matrix together with its output shape.
pub fn flatten(m: &Mat<f32>, shape: &TensorShape) -> (Mat<f32>, TensorShape) {
    let features = shape.c * shape.h * shape.w;
    let out_shape = TensorShape {
        n: shape.n,
        c: features,
        h: 1,
        w: 1,
    };
    let mut out = Mat::<f32>::zeros(shape.n, 1, features);
    for n in 0..shape.n {
        for k in 0..features {
            let c = k / (shape.h * shape.w);
            let rest = k % (shape.h * shape.w);
            let h = rest / shape.w;
            let w = rest % shape.w;
            *out.at_mut(n, 0, k) = tensor_get(m, shape, n, c, h, w);
        }
    }
    (out, out_shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_shape_roundtrip() {
        let shape = TensorShape { n: 1, c: 3, h: 4, w: 5 };
        let t = tensor_zeros(shape);
        assert_eq!(t.total(), 60);
        assert_eq!((t.rows(), t.cols(), t.channels()), (4, 5, 3));
    }

    #[test]
    fn vector_shape_roundtrip() {
        let shape = TensorShape { n: 2, c: 12, h: 1, w: 1 };
        let t = tensor_zeros(shape);
        assert_eq!(t.total(), 24);
        assert_eq!((t.rows(), t.cols(), t.channels()), (2, 1, 12));
    }

    #[test]
    fn get_set_roundtrip() {
        let shape = TensorShape { n: 1, c: 2, h: 2, w: 2 };
        let mut t = tensor_zeros(shape);
        tensor_set(&mut t, &shape, 0, 1, 1, 0, 3.5);
        assert_eq!(tensor_get(&t, &shape, 0, 1, 1, 0), 3.5);
        assert_eq!(tensor_get(&t, &shape, 0, 0, 0, 0), 0.0);
    }

    #[test]
    fn flatten_preserves_values() {
        let shape = TensorShape { n: 1, c: 2, h: 2, w: 2 };
        let mut t = tensor_zeros(shape);
        tensor_set(&mut t, &shape, 0, 1, 0, 1, 7.0);
        let (f, out_shape) = flatten(&t, &shape);
        assert_eq!(out_shape, TensorShape { n: 1, c: 8, h: 1, w: 1 });
        // Feature index for (c=1, h=0, w=1): 1*4 + 0*2 + 1 = 5.
        assert_eq!(tensor_get(&f, &out_shape, 0, 5, 0, 0), 7.0);
    }
}
