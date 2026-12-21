//! Morphological operations on [`Mat<u8>`]: structuring elements, erosion,
//! dilation and the compound morphology operators.

use opencv_core::{BorderType, CvError, CvResult, ErrorCode, Mat, Point, Size};

/// Shape of a morphological structuring element, matching `cv::MorphShapes`.
/// Structuring element shape, matching `cv::MorphShapes`.
///
/// Discriminants are bit-for-bit identical: `MORPH_RECT = 0`, `MORPH_CROSS = 1`,
/// `MORPH_ELLIPSE = 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum MorphShape {
    /// Rectangular kernel (`MORPH_RECT`).
    #[default]
    Rect = 0,
    /// Cross-shaped (plus) kernel (`MORPH_CROSS`).
    Cross = 1,
    /// Filled-ellipse kernel (`MORPH_ELLIPSE`).
    Ellipse = 2,
}

impl MorphShape {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<MorphShape> for i32 {
    #[inline]
    fn from(v: MorphShape) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for MorphShape {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(MorphShape::Rect),
            1 => Ok(MorphShape::Cross),
            2 => Ok(MorphShape::Ellipse),
            other => Err(other),
        }
    }
}

/// Build a binary structuring element (`1` = foreground, `0` = background).
///
/// `ksize` must be positive and odd in both dimensions.
pub fn get_structuring_element(shape: MorphShape, ksize: Size<i32>) -> CvResult<Mat<u8>> {
    if ksize.width <= 0 || ksize.height <= 0 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "kernel size must be positive",
        ));
    }
    if ksize.width % 2 == 0 || ksize.height % 2 == 0 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "kernel size must be odd",
        ));
    }
    let kw = ksize.width as usize;
    let kh = ksize.height as usize;
    let cx = (kw - 1) / 2;
    let cy = (kh - 1) / 2;
    let rx = cx as i32;
    let ry = cy as i32;
    let kernel = Mat::from_fn(kh, kw, 1, |r, c, _| {
        let dx = c as i32 - rx;
        let dy = r as i32 - ry;
        let fg = match shape {
            MorphShape::Rect => true,
            MorphShape::Cross => dx == 0 || dy == 0,
            MorphShape::Ellipse => {
                rx == 0 || ry == 0 || {
                    let lhs = dx * dx * ry * ry + dy * dy * rx * rx;
                    lhs <= rx * rx * ry * ry
                }
            }
        };
        if fg {
            1u8
        } else {
            0u8
        }
    });
    Ok(kernel)
}

/// Resolve the anchor point: `(-1, -1)` selects the kernel center.
fn resolve_anchor(anchor: Point<i32>, kw: usize, kh: usize) -> CvResult<(usize, usize)> {
    let ax = if anchor.x < 0 {
        (kw - 1) / 2
    } else {
        anchor.x as usize
    };
    let ay = if anchor.y < 0 {
        (kh - 1) / 2
    } else {
        anchor.y as usize
    };
    if ax >= kw || ay >= kh {
        return Err(CvError::with_code(
            ErrorCode::OutOfRange,
            "anchor point lies outside the kernel",
        ));
    }
    Ok((ax, ay))
}

/// Erode an image by a structuring element.
///
/// Each output pixel is the minimum value over the kernel neighbourhood where
/// the kernel is foreground. Out-of-bounds neighbours are treated as the
/// maximum value (foreground) for erosion. `anchor = (-1, -1)` means the kernel
/// center.
pub fn erode(
    src: &Mat<u8>,
    kernel: &Mat<u8>,
    anchor: Point<i32>,
    iterations: usize,
    border: BorderType,
) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source image is empty",
        ));
    }
    if kernel.is_empty() {
        return Err(CvError::with_code(ErrorCode::BadSize, "kernel is empty"));
    }
    let kw = kernel.cols();
    let kh = kernel.rows();
    let (ax, ay) = resolve_anchor(anchor, kw, kh)?;

    let mut cur = src.clone();
    for _ in 0..iterations {
        let mut out = Mat::<u8>::zeros(cur.rows(), cur.cols(), cur.channels());
        for r in 0..cur.rows() {
            for c in 0..cur.cols() {
                for ch in 0..cur.channels() {
                    let mut acc = u8::MAX;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            if kernel.at(ky, kx, 0) == 0 {
                                continue;
                            }
                            let yy = r as i32 + ky as i32 - ay as i32;
                            let xx = c as i32 + kx as i32 - ax as i32;
                            let val = match border.map(xx, yy, cur.cols() as i32, cur.rows() as i32)
                            {
                                Some((-1, -1)) => u8::MAX,
                                Some((rx, ry)) => cur.at(ry as usize, rx as usize, ch),
                                None => u8::MAX,
                            };
                            acc = acc.min(val);
                        }
                    }
                    *out.at_mut(r, c, ch) = acc;
                }
            }
        }
        cur = out;
    }
    Ok(cur)
}

/// Dilate an image by a structuring element.
///
/// Each output pixel is the maximum value over the kernel neighbourhood where
/// the kernel is foreground. Out-of-bounds neighbours are treated as the
/// minimum value (background) for dilation. `anchor = (-1, -1)` means the
/// kernel center.
pub fn dilate(
    src: &Mat<u8>,
    kernel: &Mat<u8>,
    anchor: Point<i32>,
    iterations: usize,
    border: BorderType,
) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source image is empty",
        ));
    }
    if kernel.is_empty() {
        return Err(CvError::with_code(ErrorCode::BadSize, "kernel is empty"));
    }
    let kw = kernel.cols();
    let kh = kernel.rows();
    let (ax, ay) = resolve_anchor(anchor, kw, kh)?;

    let mut cur = src.clone();
    for _ in 0..iterations {
        let mut out = Mat::<u8>::zeros(cur.rows(), cur.cols(), cur.channels());
        for r in 0..cur.rows() {
            for c in 0..cur.cols() {
                for ch in 0..cur.channels() {
                    let mut acc = u8::MIN;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            if kernel.at(ky, kx, 0) == 0 {
                                continue;
                            }
                            let yy = r as i32 + ky as i32 - ay as i32;
                            let xx = c as i32 + kx as i32 - ax as i32;
                            let val = match border.map(xx, yy, cur.cols() as i32, cur.rows() as i32)
                            {
                                Some((-1, -1)) => u8::MIN,
                                Some((rx, ry)) => cur.at(ry as usize, rx as usize, ch),
                                None => u8::MIN,
                            };
                            acc = acc.max(val);
                        }
                    }
                    *out.at_mut(r, c, ch) = acc;
                }
            }
        }
        cur = out;
    }
    Ok(cur)
}

/// Compound morphological operation, matching `cv::MorphTypes`.
/// Morphological operation, matching `cv::MorphTypes`.
///
/// Discriminants are bit-for-bit identical: `MORPH_ERODE = 0`, `MORPH_DILATE = 1`,
/// `MORPH_OPEN = 2`, `MORPH_CLOSE = 3`, `MORPH_GRADIENT = 4`, `MORPH_TOPHAT = 5`,
/// `MORPH_BLACKHAT = 6`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum MorphOp {
    /// Erosion (`MORPH_ERODE`).
    Erode = 0,
    /// Dilation (`MORPH_DILATE`).
    Dilate = 1,
    /// Opening (`MORPH_OPEN`).
    #[default]
    Open = 2,
    /// Closing (`MORPH_CLOSE`).
    Close = 3,
    /// Morphological gradient (`MORPH_GRADIENT`).
    Gradient = 4,
    /// Top-hat (`MORPH_TOPHAT`).
    Tophat = 5,
    /// Black-hat (`MORPH_BLACKHAT`).
    Blackhat = 6,
}

impl MorphOp {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<MorphOp> for i32 {
    #[inline]
    fn from(v: MorphOp) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for MorphOp {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(MorphOp::Erode),
            1 => Ok(MorphOp::Dilate),
            2 => Ok(MorphOp::Open),
            3 => Ok(MorphOp::Close),
            4 => Ok(MorphOp::Gradient),
            5 => Ok(MorphOp::Tophat),
            6 => Ok(MorphOp::Blackhat),
            other => Err(other),
        }
    }
}

/// Apply a compound morphological operation to an image.
///
/// * `Open` = erode then dilate
/// * `Close` = dilate then erode
/// * `Gradient` = dilate - erode (saturating subtraction)
/// * `Tophat` = source - opening (saturating subtraction)
/// * `Blackhat` = closing - source (saturating subtraction)
pub fn morphology_ex(
    src: &Mat<u8>,
    op: MorphOp,
    kernel: &Mat<u8>,
    anchor: Point<i32>,
    iterations: usize,
    border: BorderType,
) -> CvResult<Mat<u8>> {
    match op {
        MorphOp::Erode => erode(src, kernel, anchor, iterations, border),
        MorphOp::Dilate => dilate(src, kernel, anchor, iterations, border),
        MorphOp::Open => {
            let opened = erode(src, kernel, anchor, iterations, border)?;
            dilate(&opened, kernel, anchor, iterations, border)
        }
        MorphOp::Close => {
            let closed = dilate(src, kernel, anchor, iterations, border)?;
            erode(&closed, kernel, anchor, iterations, border)
        }
        MorphOp::Gradient => {
            let eroded = erode(src, kernel, anchor, iterations, border)?;
            let dilated = dilate(src, kernel, anchor, iterations, border)?;
            let out = Mat::from_fn(
                dilated.rows(),
                dilated.cols(),
                dilated.channels(),
                |r, c, ch| dilated.at(r, c, ch).saturating_sub(eroded.at(r, c, ch)),
            );
            Ok(out)
        }
        MorphOp::Tophat => {
            let opened = erode(src, kernel, anchor, iterations, border)?;
            let opened = dilate(&opened, kernel, anchor, iterations, border)?;
            let out = Mat::from_fn(src.rows(), src.cols(), src.channels(), |r, c, ch| {
                src.at(r, c, ch).saturating_sub(opened.at(r, c, ch))
            });
            Ok(out)
        }
        MorphOp::Blackhat => {
            let closed = dilate(src, kernel, anchor, iterations, border)?;
            let closed = erode(&closed, kernel, anchor, iterations, border)?;
            let out = Mat::from_fn(src.rows(), src.cols(), src.channels(), |r, c, ch| {
                closed.at(r, c, ch).saturating_sub(src.at(r, c, ch))
            });
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build an `n x n` image with a foreground block of `255` at
    /// rows `[top, bottom)` and cols `[left, right)`.
    fn block_image(n: usize, top: usize, bottom: usize, left: usize, right: usize) -> Mat<u8> {
        Mat::from_fn(n, n, 1, |r, c, _| {
            if r >= top && r < bottom && c >= left && c < right {
                255
            } else {
                0
            }
        })
    }

    #[test]
    fn structuring_element_rect_count() {
        let k = get_structuring_element(MorphShape::Rect, Size::new(3, 3)).unwrap();
        assert_eq!(k.rows(), 3);
        assert_eq!(k.cols(), 3);
        assert_eq!(k.iter().filter(|&&v| v == 1).count(), 9);
    }

    #[test]
    fn structuring_element_cross_count() {
        let k = get_structuring_element(MorphShape::Cross, Size::new(3, 3)).unwrap();
        assert_eq!(k.iter().filter(|&&v| v == 1).count(), 5);
        assert_eq!(k.at(0, 0, 0), 0);
        assert_eq!(k.at(1, 0, 0), 1);
        assert_eq!(k.at(0, 1, 0), 1);
        assert_eq!(k.at(1, 1, 0), 1);
    }

    #[test]
    fn structuring_element_ellipse_count() {
        let k = get_structuring_element(MorphShape::Ellipse, Size::new(5, 5)).unwrap();
        // A 5x5 ellipse has 13 foreground pixels.
        assert_eq!(k.iter().filter(|&&v| v == 1).count(), 13);
        assert_eq!(k.at(0, 0, 0), 0);
        assert_eq!(k.at(2, 2, 0), 1);
    }

    #[test]
    fn structuring_element_rejects_even_size() {
        assert!(get_structuring_element(MorphShape::Rect, Size::new(4, 3)).is_err());
        assert!(get_structuring_element(MorphShape::Rect, Size::new(0, 3)).is_err());
    }

    #[test]
    fn erode_shrinks_square_by_one() {
        let src = block_image(7, 1, 6, 1, 6);
        let k = get_structuring_element(MorphShape::Rect, Size::new(3, 3)).unwrap();
        let dst = erode(&src, &k, Point::new(-1, -1), 1, BorderType::Constant).unwrap();
        assert_eq!(dst.at(3, 3, 0), 255);
        assert_eq!(dst.at(1, 1, 0), 0);
        assert_eq!(dst.at(5, 5, 0), 0);
        assert_eq!(dst.at(2, 2, 0), 255);
    }

    #[test]
    fn dilate_grows_square_by_one() {
        let src = block_image(9, 2, 7, 2, 7);
        let k = get_structuring_element(MorphShape::Rect, Size::new(3, 3)).unwrap();
        let dst = dilate(&src, &k, Point::new(-1, -1), 1, BorderType::Constant).unwrap();
        assert_eq!(dst.at(1, 1, 0), 255);
        assert_eq!(dst.at(7, 7, 0), 255);
        assert_eq!(dst.at(8, 8, 0), 0);
        assert_eq!(dst.at(0, 4, 0), 0);
    }

    #[test]
    fn open_removes_one_pixel_spike() {
        let mut src = block_image(7, 2, 5, 2, 5);
        *src.at_mut(1, 3, 0) = 255; // spike above the block
        let k = get_structuring_element(MorphShape::Rect, Size::new(3, 3)).unwrap();
        let dst = morphology_ex(
            &src,
            MorphOp::Open,
            &k,
            Point::new(-1, -1),
            1,
            BorderType::Constant,
        )
        .unwrap();
        assert_eq!(dst.at(1, 3, 0), 0);
        assert_eq!(dst.at(3, 3, 0), 255);
    }

    #[test]
    fn close_fills_one_pixel_gap() {
        let mut src = block_image(9, 2, 7, 2, 7);
        *src.at_mut(4, 4, 0) = 0; // hole inside the block
        let k = get_structuring_element(MorphShape::Rect, Size::new(3, 3)).unwrap();
        let dst = morphology_ex(
            &src,
            MorphOp::Close,
            &k,
            Point::new(-1, -1),
            1,
            BorderType::Constant,
        )
        .unwrap();
        assert_eq!(dst.at(4, 4, 0), 255);
    }

    #[test]
    fn gradient_is_square_border() {
        let src = block_image(7, 1, 6, 1, 6);
        let k = get_structuring_element(MorphShape::Rect, Size::new(3, 3)).unwrap();
        let dst = morphology_ex(
            &src,
            MorphOp::Gradient,
            &k,
            Point::new(-1, -1),
            1,
            BorderType::Constant,
        )
        .unwrap();
        assert_eq!(dst.at(3, 3, 0), 0); // interior: dilate and erode agree
        assert_eq!(dst.at(1, 1, 0), 255); // border: dilation reaches out, erosion keeps edge
        assert_eq!(dst.at(0, 0, 0), 255); // corner: reached by the 3x3 dilation
    }

    #[test]
    fn tophat_and_blackhat_roundtrip_shapes() {
        let src = block_image(7, 2, 5, 2, 5);
        let k = get_structuring_element(MorphShape::Rect, Size::new(3, 3)).unwrap();
        let top = morphology_ex(
            &src,
            MorphOp::Tophat,
            &k,
            Point::new(-1, -1),
            1,
            BorderType::Constant,
        )
        .unwrap();
        let black = morphology_ex(
            &src,
            MorphOp::Blackhat,
            &k,
            Point::new(-1, -1),
            1,
            BorderType::Constant,
        )
        .unwrap();
        // A solid square is restored exactly by opening and closing, so both
        // top-hat and black-hat are zero at the block center.
        assert_eq!(top.at(3, 3, 0), 0);
        assert_eq!(black.at(3, 3, 0), 0);
    }

    #[test]
    fn erode_dilate_iterations_are_idempotent_shape() {
        let src = block_image(9, 3, 6, 3, 6);
        let k = get_structuring_element(MorphShape::Rect, Size::new(3, 3)).unwrap();
        let once = erode(&src, &k, Point::new(-1, -1), 1, BorderType::Constant).unwrap();
        let twice = erode(&src, &k, Point::new(-1, -1), 2, BorderType::Constant).unwrap();
        assert_eq!(once.at(4, 4, 0), 255);
        assert_eq!(twice.at(4, 4, 0), 0);
    }
}
