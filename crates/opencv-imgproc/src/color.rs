//! Color-space conversions for 8-bit images.
//!
//! Images are assumed to be in BGR channel order, matching OpenCV's default
//! layout. Every conversion saturates its output into the `[0, 255]` range.

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Scalar};

/// Color conversion codes, matching OpenCV's `ColorConversionCodes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorConversion {
    /// Convert a BGR image to a single-channel grayscale image.
    BGR2GRAY,
    /// Convert a grayscale image to a three-channel BGR image.
    GRAY2BGR,
    /// Swap channels 0 and 2: BGR to RGB.
    BGR2RGB,
    /// Swap channels 0 and 2: RGB to BGR.
    RGB2BGR,
    /// Convert an RGB image to a single-channel grayscale image.
    RGB2GRAY,
    /// Convert a grayscale image to a three-channel RGB image.
    GRAY2RGB,
    /// Convert BGR to HSV. Hue is in `[0, 180]`, saturation and value in `[0, 255]`.
    BGR2HSV,
    /// Convert HSV back to BGR.
    HSV2BGR,
    /// Convert BGR to YCrCb.
    BGR2YCrCb,
    /// Convert YCrCb back to BGR.
    YCrCb2BGR,
}

/// Luminance value `Y = 0.299 R + 0.587 G + 0.114 B`, rounded to `u8`.
fn gray_value(r: u8, g: u8, b: u8) -> u8 {
    let y = 0.299 * r.to_f64() + 0.587 * g.to_f64() + 0.114 * b.to_f64();
    u8::from_f64(y)
}

/// Convert one BGR pixel to HSV using the OpenCV 8-bit formulas.
///
/// Returns `(H, S, V)`. Hue is in `[0, 180)`, saturation and value in `[0, 255]`.
fn bgr_to_hsv(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let rv = r.to_f64();
    let gv = g.to_f64();
    let bv = b.to_f64();

    let max = rv.max(gv).max(bv);
    let min = rv.min(gv).min(bv);
    let v = max;
    let s = if max > 0.0 {
        255.0 * (max - min) / max
    } else {
        0.0
    };

    let delta = max - min;
    let h = if delta <= 0.0 {
        0.0
    } else {
        let hh = if max == rv {
            (gv - bv) / delta
        } else if max == gv {
            2.0 + (bv - rv) / delta
        } else {
            4.0 + (rv - gv) / delta
        };
        let mut h = hh * 30.0;
        if h < 0.0 {
            h += 180.0;
        }
        h
    };

    (u8::from_f64(h), u8::from_f64(s), u8::from_f64(v))
}

/// Convert one HSV pixel back to BGR (the inverse of [`bgr_to_hsv`]).
fn hsv_to_bgr(h: u8, s: u8, v: u8) -> (u8, u8, u8) {
    let hh = h.to_f64() / 30.0;
    let i = hh.floor() as i32;
    let f = hh - i as f64;
    let sf = s.to_f64() / 255.0;
    let vf = v.to_f64();

    let p = vf * (1.0 - sf);
    let q = vf * (1.0 - f * sf);
    let t = vf * (1.0 - (1.0 - f) * sf);

    let (r, g, b) = match i.rem_euclid(6) {
        0 => (vf, t, p),
        1 => (q, vf, p),
        2 => (p, vf, t),
        3 => (p, q, vf),
        4 => (t, p, vf),
        _ => (vf, p, q),
    };
    (u8::from_f64(r), u8::from_f64(g), u8::from_f64(b))
}

/// Convert one BGR pixel to YCrCb.
fn bgr_to_ycrcb(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let rv = r.to_f64();
    let gv = g.to_f64();
    let bv = b.to_f64();
    let y = 0.299 * rv + 0.587 * gv + 0.114 * bv;
    let cr = (rv - y) * 0.713 + 128.0;
    let cb = (bv - y) * 0.564 + 128.0;
    (u8::from_f64(y), u8::from_f64(cr), u8::from_f64(cb))
}

/// Convert one YCrCb pixel back to BGR (the inverse of [`bgr_to_ycrcb`]).
fn ycrcb_to_bgr(y: u8, cr: u8, cb: u8) -> (u8, u8, u8) {
    let yv = y.to_f64();
    let crv = cr.to_f64() - 128.0;
    let cbv = cb.to_f64() - 128.0;
    let r = yv + 1.402 * crv;
    let g = yv - 0.34414 * cbv - 0.71414 * crv;
    let b = yv + 1.772 * cbv;
    (u8::from_f64(r), u8::from_f64(g), u8::from_f64(b))
}

/// Convert an 8-bit image between color spaces.
///
/// # Errors
///
/// Returns [`ErrorCode::BadSize`] when the source is empty, and
/// [`ErrorCode::BadNumChannels`] when the source channel count does not match
/// the requested conversion.
pub fn cvt_color(src: &Mat<u8>, code: ColorConversion) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "source image is empty",
        ));
    }

    let rows = src.rows();
    let cols = src.cols();

    match code {
        ColorConversion::BGR2GRAY | ColorConversion::RGB2GRAY => {
            if src.channels() != 3 {
                return Err(CvError::with_code(
                    ErrorCode::BadNumChannels,
                    "grayscale conversion expects a 3-channel source",
                ));
            }
            let out = Mat::from_fn(rows, cols, 1, |r, c, _| {
                let ch0 = src.at(r, c, 0);
                let ch1 = src.at(r, c, 1);
                let ch2 = src.at(r, c, 2);
                // BGR2GRAY: R = ch2, G = ch1, B = ch0.
                // RGB2GRAY: R = ch0, G = ch1, B = ch2.
                if code == ColorConversion::BGR2GRAY {
                    gray_value(ch2, ch1, ch0)
                } else {
                    gray_value(ch0, ch1, ch2)
                }
            });
            Ok(out)
        }
        ColorConversion::GRAY2BGR | ColorConversion::GRAY2RGB => {
            if src.channels() != 1 {
                return Err(CvError::with_code(
                    ErrorCode::BadNumChannels,
                    "gray-to-color conversion expects a 1-channel source",
                ));
            }
            let out = Mat::from_fn(rows, cols, 3, |r, c, _| src.at(r, c, 0));
            Ok(out)
        }
        ColorConversion::BGR2RGB | ColorConversion::RGB2BGR => {
            if src.channels() != 3 {
                return Err(CvError::with_code(
                    ErrorCode::BadNumChannels,
                    "channel swap expects a 3-channel source",
                ));
            }
            let out = Mat::from_fn(rows, cols, 3, |r, c, ch| match ch {
                0 => src.at(r, c, 2),
                2 => src.at(r, c, 0),
                _ => src.at(r, c, 1),
            });
            Ok(out)
        }
        ColorConversion::BGR2HSV => {
            if src.channels() != 3 {
                return Err(CvError::with_code(
                    ErrorCode::BadNumChannels,
                    "HSV conversion expects a 3-channel source",
                ));
            }
            let out = Mat::from_fn(rows, cols, 3, |r, c, ch| {
                let b = src.at(r, c, 0);
                let g = src.at(r, c, 1);
                let r = src.at(r, c, 2);
                let (h, s, v) = bgr_to_hsv(r, g, b);
                match ch {
                    0 => h,
                    1 => s,
                    _ => v,
                }
            });
            Ok(out)
        }
        ColorConversion::HSV2BGR => {
            if src.channels() != 3 {
                return Err(CvError::with_code(
                    ErrorCode::BadNumChannels,
                    "HSV conversion expects a 3-channel source",
                ));
            }
            let out = Mat::from_fn(rows, cols, 3, |r, c, ch| {
                let h = src.at(r, c, 0);
                let s = src.at(r, c, 1);
                let v = src.at(r, c, 2);
                let (r, g, b) = hsv_to_bgr(h, s, v);
                match ch {
                    0 => b,
                    1 => g,
                    _ => r,
                }
            });
            Ok(out)
        }
        ColorConversion::BGR2YCrCb => {
            if src.channels() != 3 {
                return Err(CvError::with_code(
                    ErrorCode::BadNumChannels,
                    "YCrCb conversion expects a 3-channel source",
                ));
            }
            let out = Mat::from_fn(rows, cols, 3, |r, c, ch| {
                let b = src.at(r, c, 0);
                let g = src.at(r, c, 1);
                let r = src.at(r, c, 2);
                let (y, cr, cb) = bgr_to_ycrcb(r, g, b);
                match ch {
                    0 => y,
                    1 => cr,
                    _ => cb,
                }
            });
            Ok(out)
        }
        ColorConversion::YCrCb2BGR => {
            if src.channels() != 3 {
                return Err(CvError::with_code(
                    ErrorCode::BadNumChannels,
                    "YCrCb conversion expects a 3-channel source",
                ));
            }
            let out = Mat::from_fn(rows, cols, 3, |r, c, ch| {
                let y = src.at(r, c, 0);
                let cr = src.at(r, c, 1);
                let cb = src.at(r, c, 2);
                let (red, g, b) = ycrcb_to_bgr(y, cr, cb);
                match ch {
                    0 => b,
                    1 => g,
                    _ => red,
                }
            });
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a vertical strip of 3-channel pixels from `(B, G, R)` triples.
    fn three_channel(px: &[(u8, u8, u8)]) -> Mat<u8> {
        let data: Vec<u8> = px.iter().flat_map(|&(b, g, r)| [b, g, r]).collect();
        Mat::from_slice(px.len(), 1, 3, data).expect("test data layout")
    }

    #[test]
    fn bgr2gray_known_values() {
        let src = three_channel(&[
            (255, 255, 255), // white
            (255, 0, 0),     // blue
            (0, 255, 0),     // green
            (0, 0, 255),     // red
            (0, 0, 0),       // black
        ]);
        let gray = cvt_color(&src, ColorConversion::BGR2GRAY).unwrap();
        assert_eq!(gray.channels(), 1);
        assert_eq!(gray.at(0, 0, 0), 255);
        assert_eq!(gray.at(1, 0, 0), 29); // round(0.114 * 255)
        assert_eq!(gray.at(2, 0, 0), 150); // round(0.587 * 255)
        assert_eq!(gray.at(3, 0, 0), 76); // round(0.299 * 255)
        assert_eq!(gray.at(4, 0, 0), 0);
    }

    #[test]
    fn bgr2hsv_primary_colors_match_opencv() {
        let src = three_channel(&[
            (0, 0, 255),     // red
            (0, 255, 0),     // green
            (255, 0, 0),     // blue
            (255, 255, 255), // white
            (0, 0, 0),       // black
        ]);
        let hsv = cvt_color(&src, ColorConversion::BGR2HSV).unwrap();
        assert_eq!(
            (hsv.at(0, 0, 0), hsv.at(0, 0, 1), hsv.at(0, 0, 2)),
            (0, 255, 255)
        );
        assert_eq!(
            (hsv.at(1, 0, 0), hsv.at(1, 0, 1), hsv.at(1, 0, 2)),
            (60, 255, 255)
        );
        assert_eq!(
            (hsv.at(2, 0, 0), hsv.at(2, 0, 1), hsv.at(2, 0, 2)),
            (120, 255, 255)
        );
        assert_eq!(
            (hsv.at(3, 0, 0), hsv.at(3, 0, 1), hsv.at(3, 0, 2)),
            (0, 0, 255)
        );
        assert_eq!(
            (hsv.at(4, 0, 0), hsv.at(4, 0, 1), hsv.at(4, 0, 2)),
            (0, 0, 0)
        );
    }

    #[test]
    fn hsv2bgr_primary_colors() {
        let src = three_channel(&[
            (0, 255, 255),   // H = 0  -> red
            (60, 255, 255),  // H = 60 -> green
            (120, 255, 255), // H = 120 -> blue
        ]);
        let bgr = cvt_color(&src, ColorConversion::HSV2BGR).unwrap();
        assert_eq!(
            (bgr.at(0, 0, 0), bgr.at(0, 0, 1), bgr.at(0, 0, 2)),
            (0, 0, 255)
        );
        assert_eq!(
            (bgr.at(1, 0, 0), bgr.at(1, 0, 1), bgr.at(1, 0, 2)),
            (0, 255, 0)
        );
        assert_eq!(
            (bgr.at(2, 0, 0), bgr.at(2, 0, 1), bgr.at(2, 0, 2)),
            (255, 0, 0)
        );
    }

    #[test]
    fn bgr_hsv_roundtrip_primaries() {
        let src = three_channel(&[(0, 0, 255), (0, 255, 0), (255, 0, 0)]);
        let hsv = cvt_color(&src, ColorConversion::BGR2HSV).unwrap();
        let back = cvt_color(&hsv, ColorConversion::HSV2BGR).unwrap();
        for i in 0..3 {
            assert_eq!(back.at(i, 0, 0), src.at(i, 0, 0));
            assert_eq!(back.at(i, 0, 1), src.at(i, 0, 1));
            assert_eq!(back.at(i, 0, 2), src.at(i, 0, 2));
        }
    }

    #[test]
    fn bgr2rgb_swaps_channels() {
        let src = three_channel(&[(1, 2, 3)]);
        let rgb = cvt_color(&src, ColorConversion::BGR2RGB).unwrap();
        assert_eq!(rgb.at(0, 0, 0), 3);
        assert_eq!(rgb.at(0, 0, 1), 2);
        assert_eq!(rgb.at(0, 0, 2), 1);
        let back = cvt_color(&rgb, ColorConversion::RGB2BGR).unwrap();
        assert_eq!(back, src);
    }

    #[test]
    fn gray_roundtrip() {
        let gray = Mat::<u8>::from_value(2, 2, 1, 128);
        let bgr = cvt_color(&gray, ColorConversion::GRAY2BGR).unwrap();
        assert_eq!(bgr.channels(), 3);
        for r in 0..2 {
            for c in 0..2 {
                assert_eq!(bgr.at(r, c, 0), 128);
                assert_eq!(bgr.at(r, c, 1), 128);
                assert_eq!(bgr.at(r, c, 2), 128);
            }
        }
        let back = cvt_color(&bgr, ColorConversion::BGR2GRAY).unwrap();
        assert_eq!(back, gray);
    }

    #[test]
    fn ycrcb_roundtrip() {
        let src = three_channel(&[(10, 120, 200), (200, 60, 40), (80, 80, 80)]);
        let ycc = cvt_color(&src, ColorConversion::BGR2YCrCb).unwrap();
        let back = cvt_color(&ycc, ColorConversion::YCrCb2BGR).unwrap();
        for i in 0..3 {
            for ch in 0..3 {
                assert!((back.at(i, 0, ch) as i16 - src.at(i, 0, ch) as i16).abs() <= 2);
            }
        }
    }

    #[test]
    fn wrong_channel_count_errors() {
        let one = Mat::<u8>::from_value(2, 2, 1, 100);
        assert!(cvt_color(&one, ColorConversion::BGR2GRAY).is_err());
        let three = Mat::<u8>::from_value(2, 2, 3, 100);
        assert!(cvt_color(&three, ColorConversion::GRAY2BGR).is_err());
    }
}
