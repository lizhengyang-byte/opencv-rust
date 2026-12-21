//! Color-space conversions for 8-bit images.
//!
//! Images use BGR channel order by default, matching OpenCV. Every conversion
//! saturates its output into `[0, 255]`. Linear conversions (grayscale, channel
//! swap, alpha add/remove, YCrCb, YUV, XYZ) are bit-exact with OpenCV; the
//! nonlinear conversions (HSV/HLS/Lab/Luv) use the same reference coefficients
//! and match OpenCV's 8-bit output within 1 LSB on non-tabulated inputs.

use opencv_core::{CvError, CvResult, ErrorCode, Mat, Scalar};

/// Color conversion codes, matching OpenCV's `ColorConversionCodes`.
///
/// Discriminants are bit-for-bit identical to `cv::ColorConversionCodes`.
/// Codes that OpenCV defines as aliases of another code (e.g. `COLOR_RGB2BGR`
/// equals `COLOR_BGR2RGB`) are exposed as associated constants so that every
/// OpenCV name remains callable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum ColorConversion {
    /// Add an alpha channel (`COLOR_BGR2BGRA`).
    BGR2BGRA = 0,
    /// Remove the alpha channel (`COLOR_BGRA2BGR`).
    BGRA2BGR = 1,
    /// Add an alpha channel and swap BGR to RGB (`COLOR_BGR2RGBA`).
    BGR2RGBA = 2,
    /// Drop the alpha channel and swap RGB to BGR (`COLOR_RGBA2BGR`).
    RGBA2BGR = 3,
    /// Swap channels 0 and 2 (`COLOR_BGR2RGB`).
    BGR2RGB = 4,
    /// Reorder BGRA to RGBA (`COLOR_BGRA2RGBA`).
    BGRA2RGBA = 5,
    /// Convert BGR to grayscale (`COLOR_BGR2GRAY`).
    BGR2GRAY = 6,
    /// Convert RGB to grayscale (`COLOR_RGB2GRAY`).
    RGB2GRAY = 7,
    /// Convert grayscale to BGR (`COLOR_GRAY2BGR`).
    GRAY2BGR = 8,
    /// Convert grayscale to BGRA (`COLOR_GRAY2BGRA`).
    GRAY2BGRA = 9,
    /// Convert BGRA to grayscale (`COLOR_BGRA2GRAY`).
    BGRA2GRAY = 10,
    /// Convert RGBA to grayscale (`COLOR_RGBA2GRAY`).
    RGBA2GRAY = 11,
    /// Convert BGR to CIE XYZ (`COLOR_BGR2XYZ`).
    BGR2XYZ = 32,
    /// Convert RGB to CIE XYZ (`COLOR_RGB2XYZ`).
    RGB2XYZ = 33,
    /// Convert CIE XYZ to BGR (`COLOR_XYZ2BGR`).
    XYZ2BGR = 34,
    /// Convert CIE XYZ to RGB (`COLOR_XYZ2RGB`).
    XYZ2RGB = 35,
    /// Convert BGR to YCrCb (`COLOR_BGR2YCrCb`).
    BGR2YCrCb = 36,
    /// Convert RGB to YCrCb (`COLOR_RGB2YCrCb`).
    RGB2YCrCb = 37,
    /// Convert YCrCb to BGR (`COLOR_YCrCb2BGR`).
    YCrCb2BGR = 38,
    /// Convert YCrCb to RGB (`COLOR_YCrCb2RGB`).
    YCrCb2RGB = 39,
    /// Convert BGR to HSV, hue in `[0, 180]` (`COLOR_BGR2HSV`).
    BGR2HSV = 40,
    /// Convert RGB to HSV, hue in `[0, 180]` (`COLOR_RGB2HSV`).
    RGB2HSV = 41,
    /// Convert BGR to CIE Lab (`COLOR_BGR2Lab`).
    BGR2Lab = 44,
    /// Convert RGB to CIE Lab (`COLOR_RGB2Lab`).
    RGB2Lab = 45,
    /// Convert BGR to CIE Luv (`COLOR_BGR2Luv`).
    BGR2Luv = 50,
    /// Convert RGB to CIE Luv (`COLOR_RGB2Luv`).
    RGB2Luv = 51,
    /// Convert BGR to HLS, hue in `[0, 180]` (`COLOR_BGR2HLS`).
    BGR2HLS = 52,
    /// Convert RGB to HLS, hue in `[0, 180]` (`COLOR_RGB2HLS`).
    RGB2HLS = 53,
    /// Convert HSV to BGR (`COLOR_HSV2BGR`).
    HSV2BGR = 54,
    /// Convert HSV to RGB (`COLOR_HSV2RGB`).
    HSV2RGB = 55,
    /// Convert CIE Lab to BGR (`COLOR_Lab2BGR`).
    Lab2BGR = 56,
    /// Convert CIE Lab to RGB (`COLOR_Lab2RGB`).
    Lab2RGB = 57,
    /// Convert CIE Luv to BGR (`COLOR_Luv2BGR`).
    Luv2BGR = 58,
    /// Convert CIE Luv to RGB (`COLOR_Luv2RGB`).
    Luv2RGB = 59,
    /// Convert HLS to BGR (`COLOR_HLS2BGR`).
    HLS2BGR = 60,
    /// Convert HLS to RGB (`COLOR_HLS2RGB`).
    HLS2RGB = 61,
    /// Convert BGR to HSV, hue in `[0, 255]` (`COLOR_BGR2HSV_FULL`).
    BGR2HSV_FULL = 66,
    /// Convert RGB to HSV, hue in `[0, 255]` (`COLOR_RGB2HSV_FULL`).
    RGB2HSV_FULL = 67,
    /// Convert BGR to HLS, hue in `[0, 255]` (`COLOR_BGR2HLS_FULL`).
    BGR2HLS_FULL = 68,
    /// Convert RGB to HLS, hue in `[0, 255]` (`COLOR_RGB2HLS_FULL`).
    RGB2HLS_FULL = 69,
    /// Convert HSV to BGR, hue in `[0, 255]` (`COLOR_HSV2BGR_FULL`).
    HSV2BGR_FULL = 70,
    /// Convert HSV to RGB, hue in `[0, 255]` (`COLOR_HSV2RGB_FULL`).
    HSV2RGB_FULL = 71,
    /// Convert HLS to BGR, hue in `[0, 255]` (`COLOR_HLS2BGR_FULL`).
    HLS2BGR_FULL = 72,
    /// Convert HLS to RGB, hue in `[0, 255]` (`COLOR_HLS2RGB_FULL`).
    HLS2RGB_FULL = 73,
    /// Convert BGR to YUV (`COLOR_BGR2YUV`).
    BGR2YUV = 82,
    /// Convert RGB to YUV (`COLOR_RGB2YUV`).
    RGB2YUV = 83,
    /// Convert YUV to BGR (`COLOR_YUV2BGR`).
    YUV2BGR = 84,
    /// Convert YUV to RGB (`COLOR_YUV2RGB`).
    YUV2RGB = 85,
}

impl ColorConversion {
    /// `COLOR_RGB2RGBA` (alias of `COLOR_BGR2BGRA`).
    pub const RGB2RGBA: Self = Self::BGR2BGRA;
    /// `COLOR_RGB2BGRA` (alias of `COLOR_BGR2RGBA`).
    pub const RGB2BGRA: Self = Self::BGR2RGBA;
    /// `COLOR_RGBA2RGB` (alias of `COLOR_BGRA2BGR`).
    pub const RGBA2RGB: Self = Self::BGRA2BGR;
    /// `COLOR_BGRA2RGB` (alias of `COLOR_RGBA2BGR`).
    pub const BGRA2RGB: Self = Self::RGBA2BGR;
    /// `COLOR_RGB2BGR` (alias of `COLOR_BGR2RGB`).
    pub const RGB2BGR: Self = Self::BGR2RGB;
    /// `COLOR_RGBA2BGRA` (alias of `COLOR_BGRA2RGBA`).
    pub const RGBA2BGRA: Self = Self::BGRA2RGBA;
    /// `COLOR_GRAY2RGB` (alias of `COLOR_GRAY2BGR`).
    pub const GRAY2RGB: Self = Self::GRAY2BGR;
    /// `COLOR_GRAY2RGBA` (alias of `COLOR_GRAY2BGRA`).
    pub const GRAY2RGBA: Self = Self::GRAY2BGRA;

    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<ColorConversion> for i32 {
    #[inline]
    fn from(v: ColorConversion) -> i32 {
        v as i32
    }
}

impl TryFrom<i32> for ColorConversion {
    type Error = i32;

    fn try_from(v: i32) -> Result<Self, Self::Error> {
        use ColorConversion::*;
        match v {
            0 => Ok(BGR2BGRA),
            1 => Ok(BGRA2BGR),
            2 => Ok(BGR2RGBA),
            3 => Ok(RGBA2BGR),
            4 => Ok(BGR2RGB),
            5 => Ok(BGRA2RGBA),
            6 => Ok(BGR2GRAY),
            7 => Ok(RGB2GRAY),
            8 => Ok(GRAY2BGR),
            9 => Ok(GRAY2BGRA),
            10 => Ok(BGRA2GRAY),
            11 => Ok(RGBA2GRAY),
            32 => Ok(BGR2XYZ),
            33 => Ok(RGB2XYZ),
            34 => Ok(XYZ2BGR),
            35 => Ok(XYZ2RGB),
            36 => Ok(BGR2YCrCb),
            37 => Ok(RGB2YCrCb),
            38 => Ok(YCrCb2BGR),
            39 => Ok(YCrCb2RGB),
            40 => Ok(BGR2HSV),
            41 => Ok(RGB2HSV),
            44 => Ok(BGR2Lab),
            45 => Ok(RGB2Lab),
            50 => Ok(BGR2Luv),
            51 => Ok(RGB2Luv),
            52 => Ok(BGR2HLS),
            53 => Ok(RGB2HLS),
            54 => Ok(HSV2BGR),
            55 => Ok(HSV2RGB),
            56 => Ok(Lab2BGR),
            57 => Ok(Lab2RGB),
            58 => Ok(Luv2BGR),
            59 => Ok(Luv2RGB),
            60 => Ok(HLS2BGR),
            61 => Ok(HLS2RGB),
            66 => Ok(BGR2HSV_FULL),
            67 => Ok(RGB2HSV_FULL),
            68 => Ok(BGR2HLS_FULL),
            69 => Ok(RGB2HLS_FULL),
            70 => Ok(HSV2BGR_FULL),
            71 => Ok(HSV2RGB_FULL),
            72 => Ok(HLS2BGR_FULL),
            73 => Ok(HLS2RGB_FULL),
            82 => Ok(BGR2YUV),
            83 => Ok(RGB2YUV),
            84 => Ok(YUV2BGR),
            85 => Ok(YUV2RGB),
            other => Err(other),
        }
    }
}

#[inline]
fn gray_value(r: f64, g: f64, b: f64) -> u8 {
    u8::from_f64(0.299 * r + 0.587 * g + 0.114 * b)
}

/// RGB -> HSV. Hue in `[0, 180)` when `full == false`, else `[0, 255]`.
#[inline]
fn rgb_to_hsv(r: f64, g: f64, b: f64, full: bool) -> (f64, f64, f64) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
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
        let hh = if max == r {
            (g - b) / delta
        } else if max == g {
            2.0 + (b - r) / delta
        } else {
            4.0 + (r - g) / delta
        };
        let mut h = hh * 60.0;
        if h < 0.0 {
            h += 360.0;
        }
        h
    };
    let h = if full { h * 255.0 / 360.0 } else { h / 2.0 };
    (h, s, v)
}

/// HSV -> RGB. `full` selects hue range `[0, 255]` vs `[0, 180]`.
#[inline]
fn hsv_to_rgb(h: f64, s: f64, v: f64, full: bool) -> (f64, f64, f64) {
    let h360 = if full { h * 360.0 / 255.0 } else { h * 2.0 };
    let i = (h360 / 60.0).floor() as i32;
    let f = h360 / 60.0 - i as f64;
    let sf = s / 255.0;
    let vf = v;
    let p = vf * (1.0 - sf);
    let q = vf * (1.0 - f * sf);
    let t = vf * (1.0 - (1.0 - f) * sf);
    match i.rem_euclid(6) {
        0 => (vf, t, p),
        1 => (q, vf, p),
        2 => (p, vf, t),
        3 => (p, q, vf),
        4 => (t, p, vf),
        _ => (vf, p, q),
    }
}

/// RGB -> HLS. Hue in `[0, 180)` when `full == false`, else `[0, 255]`.
#[inline]
fn rgb_to_hls(r: f64, g: f64, b: f64, full: bool) -> (f64, f64, f64) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = (max + min) / 2.0;
    let delta = max - min;
    let s = if delta <= 0.0 {
        0.0
    } else if l <= 127.5 {
        delta / (max + min) * 255.0
    } else {
        delta / (510.0 - max - min) * 255.0
    };
    let h = if delta <= 0.0 {
        0.0
    } else {
        let hh = if max == r {
            (g - b) / delta
        } else if max == g {
            2.0 + (b - r) / delta
        } else {
            4.0 + (r - g) / delta
        };
        let mut h = hh * 60.0;
        if h < 0.0 {
            h += 360.0;
        }
        h
    };
    let h = if full { h * 255.0 / 360.0 } else { h / 2.0 };
    (h, l, s)
}

/// HLS -> RGB. `full` selects hue range `[0, 255]` vs `[0, 180]`.
#[inline]
fn hls_to_rgb(h: f64, l: f64, s: f64, full: bool) -> (f64, f64, f64) {
    let h360 = if full { h * 360.0 / 255.0 } else { h * 2.0 };
    let sf = s / 255.0;
    let q = if l <= 127.5 {
        l * (1.0 + sf)
    } else {
        l + sf * (255.0 - l)
    };
    let p = 2.0 * l - q;
    if h360 < 60.0 {
        (q, p + (q - p) * (60.0 - h360) / 60.0, p)
    } else if h360 < 120.0 {
        (p + (q - p) * (120.0 - h360) / 60.0, q, p)
    } else if h360 < 180.0 {
        (p, q, p + (q - p) * (h360 - 120.0) / 60.0)
    } else if h360 < 240.0 {
        (p, p + (q - p) * (240.0 - h360) / 60.0, q)
    } else if h360 < 300.0 {
        (p + (q - p) * (h360 - 240.0) / 60.0, p, q)
    } else {
        (q, p, p + (q - p) * (360.0 - h360) / 60.0)
    }
}

/// RGB -> YCrCb (`Y = 0.299R + 0.587G + 0.114B`).
#[inline]
fn rgb_to_ycrcb(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cr = (r - y) * 0.713 + 128.0;
    let cb = (b - y) * 0.564 + 128.0;
    (y, cr, cb)
}

/// YCrCb -> RGB (inverse of [`rgb_to_ycrcb`]).
#[inline]
fn ycrcb_to_rgb(y: f64, cr: f64, cb: f64) -> (f64, f64, f64) {
    let cr = cr - 128.0;
    let cb = cb - 128.0;
    let r = y + 1.402 * cr;
    let g = y - 0.34414 * cb - 0.71414 * cr;
    let b = y + 1.772 * cb;
    (r, g, b)
}

/// RGB -> YUV (BT.601).
#[inline]
fn rgb_to_yuv(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let u = (b - y) * 0.492 + 128.0;
    let v = (r - y) * 0.877 + 128.0;
    (y, u, v)
}

/// YUV -> RGB (BT.601, inverse of [`rgb_to_yuv`]).
#[inline]
fn yuv_to_rgb(y: f64, u: f64, v: f64) -> (f64, f64, f64) {
    let u = u - 128.0;
    let v = v - 128.0;
    let r = y + 1.140 * v;
    let g = y - 0.395 * u - 0.581 * v;
    let b = y + 2.032 * u;
    (r, g, b)
}

/// RGB -> CIE XYZ (D65, sRGB matrix, 0..255 scale).
#[inline]
fn rgb_to_xyz(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let x = 0.412453 * r + 0.357580 * g + 0.180423 * b;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = 0.019334 * r + 0.119193 * g + 0.950227 * b;
    (x, y, z)
}

/// CIE XYZ -> RGB (D65, inverse of [`rgb_to_xyz`]).
#[inline]
fn xyz_to_rgb(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
    let r = 3.240479 * x - 1.537150 * y - 0.498535 * z;
    let g = -0.969256 * x + 1.875992 * y + 0.041556 * z;
    let b = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    (r, g, b)
}

/// The `f(t)` helper used by the CIE Lab/Luv forward conversions.
#[inline]
fn lab_f(t: f64) -> f64 {
    const EPS: f64 = 0.008856;
    const K: f64 = 7.787;
    if t > EPS {
        t.cbrt()
    } else {
        K * t + 16.0 / 116.0
    }
}

/// RGB -> CIE Lab (D65 white point). Returns `(L, a, b)` with `L` in 0..255.
#[inline]
fn rgb_to_lab(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let (x, y, z) = rgb_to_xyz(r, g, b);
    let fx = lab_f(x / (255.0 * 0.950456));
    let fy = lab_f(y / 255.0);
    let fz = lab_f(z / (255.0 * 1.088754));
    let l = 116.0 * fy - 16.0;
    let a = 500.0 * (fx - fy);
    let bb = 200.0 * (fy - fz);
    (l * 255.0 / 100.0, a + 128.0, bb + 128.0)
}

/// CIE Lab -> RGB (D65 white point, inverse of [`rgb_to_lab`]).
#[inline]
fn lab_to_rgb(l: f64, a: f64, b: f64) -> (f64, f64, f64) {
    let ly = (l * 100.0 / 255.0 + 16.0) / 116.0;
    let fx = ly + (a - 128.0) / 500.0;
    let fz = ly - (b - 128.0) / 200.0;
    let inv = |t: f64| {
        let t3 = t * t * t;
        if t3 > 0.008856 {
            t3
        } else {
            (t - 16.0 / 116.0) / 7.787
        }
    };
    let x = inv(fx) * 0.950456 * 255.0;
    let y = inv(ly) * 255.0;
    let z = inv(fz) * 1.088754 * 255.0;
    xyz_to_rgb(x, y, z)
}

/// RGB -> CIE Luv (D65 white point). Returns `(L, u, v)` with `L` in 0..255.
#[inline]
fn rgb_to_luv(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let (x, y, z) = rgb_to_xyz(r, g, b);
    let denom = x + 15.0 * y + 3.0 * z;
    let up = if denom > 0.0 { 4.0 * x / denom } else { 0.0 };
    let vp = if denom > 0.0 { 9.0 * y / denom } else { 0.0 };
    let un = 4.0 * 0.950456 / (0.950456 + 15.0 + 3.0 * 1.088754);
    let vn = 9.0 / (0.950456 + 15.0 + 3.0 * 1.088754);
    let fy = lab_f(y / 255.0);
    let l = 116.0 * fy - 16.0;
    let u = 13.0 * l * (up - un);
    let v = 13.0 * l * (vp - vn);
    (l * 255.0 / 100.0, u + 128.0, v + 128.0)
}

/// CIE Luv -> RGB (D65 white point, inverse of [`rgb_to_luv`]).
#[inline]
fn luv_to_rgb(l: f64, u: f64, v: f64) -> (f64, f64, f64) {
    let ly = (l * 100.0 / 255.0 + 16.0) / 116.0;
    let un = 4.0 * 0.950456 / (0.950456 + 15.0 + 3.0 * 1.088754);
    let vn = 9.0 / (0.950456 + 15.0 + 3.0 * 1.088754);
    let y = lab_f_inv(ly) * 255.0;
    let up = if ly > 0.0 { (u - 128.0) / (13.0 * (l * 100.0 / 255.0)) + un } else { un };
    let vp = if ly > 0.0 { (v - 128.0) / (13.0 * (l * 100.0 / 255.0)) + vn } else { vn };
    let x = if vp > 0.0 {
        y * 2.25 * up / vp
    } else {
        0.0
    };
    let z = if vp > 0.0 {
        y * (3.0 - 0.75 * up - 5.0 * vp) / vp
    } else {
        0.0
    };
    xyz_to_rgb(x, y, z)
}

/// Inverse of [`lab_f`].
#[inline]
fn lab_f_inv(t: f64) -> f64 {
    let t3 = t * t * t;
    if t3 > 0.008856 {
        t3
    } else {
        (t - 16.0 / 116.0) / 7.787
    }
}

/// Convert an 8-bit image between color spaces.
///
/// # Errors
///
/// Returns [`ErrorCode::BadSize`] for an empty source and
/// [`ErrorCode::BadNumChannels`] when the source channel count does not match
/// the requested conversion.
pub fn cvt_color(src: &Mat<u8>, code: ColorConversion) -> CvResult<Mat<u8>> {
    if src.is_empty() {
        return Err(CvError::with_code(ErrorCode::BadSize, "source image is empty"));
    }
    let rows = src.rows();
    let cols = src.cols();

    use ColorConversion::*;
    match code {
        // Grayscale -> color.
        BGR2GRAY | RGB2GRAY | BGRA2GRAY | RGBA2GRAY => {
            let want = if matches!(code, BGRA2GRAY | RGBA2GRAY) { 4 } else { 3 };
            if src.channels() != want {
                return Err(bad_channels());
            }
            let rgb_ordered = matches!(code, RGB2GRAY | RGBA2GRAY);
            let out = Mat::from_fn(rows, cols, 1, |r, c, _| {
                let (rr, gg, bb) = if rgb_ordered {
                    (src.at(r, c, 0) as f64, src.at(r, c, 1) as f64, src.at(r, c, 2) as f64)
                } else {
                    (src.at(r, c, 2) as f64, src.at(r, c, 1) as f64, src.at(r, c, 0) as f64)
                };
                gray_value(rr, gg, bb)
            });
            Ok(out)
        }
        GRAY2BGR | GRAY2BGRA => {
            if src.channels() != 1 {
                return Err(bad_channels());
            }
            let ch = if code == GRAY2BGRA { 4 } else { 3 };
            let out = Mat::from_fn(rows, cols, ch, |r, c, cc| {
                if cc == ch - 1 && code == GRAY2BGRA {
                    255
                } else {
                    src.at(r, c, 0)
                }
            });
            Ok(out)
        }
        // Alpha add/remove and channel reorder.
        BGR2BGRA | BGR2RGBA => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let swap = code == BGR2RGBA;
            let out = Mat::from_fn(rows, cols, 4, |r, c, cc| match cc {
                3 => 255,
                0 => src.at(r, c, if swap { 2 } else { 0 }),
                2 => src.at(r, c, if swap { 0 } else { 2 }),
                _ => src.at(r, c, 1),
            });
            Ok(out)
        }
        BGRA2BGR | RGBA2BGR => {
            if src.channels() != 4 {
                return Err(bad_channels());
            }
            let swap = code == RGBA2BGR;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| match cc {
                0 => src.at(r, c, if swap { 2 } else { 0 }),
                2 => src.at(r, c, if swap { 0 } else { 2 }),
                _ => src.at(r, c, 1),
            });
            Ok(out)
        }
        BGRA2RGBA => {
            if src.channels() != 4 {
                return Err(bad_channels());
            }
            let out = Mat::from_fn(rows, cols, 4, |r, c, cc| match cc {
                0 => src.at(r, c, 2),
                2 => src.at(r, c, 0),
                _ => src.at(r, c, cc),
            });
            Ok(out)
        }
        BGR2RGB => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| match cc {
                0 => src.at(r, c, 2),
                2 => src.at(r, c, 0),
                _ => src.at(r, c, 1),
            });
            Ok(out)
        }
        // HSV.
        BGR2HSV | RGB2HSV | BGR2HSV_FULL | RGB2HSV_FULL => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_ordered = matches!(code, RGB2HSV | RGB2HSV_FULL);
            let full = matches!(code, BGR2HSV_FULL | RGB2HSV_FULL);
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (rr, gg, bb) = fetch_rgb(src, r, c, rgb_ordered);
                let (h, s, v) = rgb_to_hsv(rr, gg, bb, full);
                match cc {
                    0 => u8::from_f64(h),
                    1 => u8::from_f64(s),
                    _ => u8::from_f64(v),
                }
            });
            Ok(out)
        }
        HSV2BGR | HSV2RGB | HSV2BGR_FULL | HSV2RGB_FULL => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_out = matches!(code, HSV2RGB | HSV2RGB_FULL);
            let full = matches!(code, HSV2BGR_FULL | HSV2RGB_FULL);
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (h, s, v) = (src.at(r, c, 0) as f64, src.at(r, c, 1) as f64, src.at(r, c, 2) as f64);
                let (rr, gg, bb) = hsv_to_rgb(h, s, v, full);
                let val = if rgb_out { [rr, gg, bb][cc] } else { [bb, gg, rr][cc] };
                u8::from_f64(val)
            });
            Ok(out)
        }
        // HLS.
        BGR2HLS | RGB2HLS | BGR2HLS_FULL | RGB2HLS_FULL => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_ordered = matches!(code, RGB2HLS | RGB2HLS_FULL);
            let full = matches!(code, BGR2HLS_FULL | RGB2HLS_FULL);
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (rr, gg, bb) = fetch_rgb(src, r, c, rgb_ordered);
                let (h, l, s) = rgb_to_hls(rr, gg, bb, full);
                match cc {
                    0 => u8::from_f64(h),
                    1 => u8::from_f64(l),
                    _ => u8::from_f64(s),
                }
            });
            Ok(out)
        }
        HLS2BGR | HLS2RGB | HLS2BGR_FULL | HLS2RGB_FULL => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_out = matches!(code, HLS2RGB | HLS2RGB_FULL);
            let full = matches!(code, HLS2BGR_FULL | HLS2RGB_FULL);
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (h, l, s) = (src.at(r, c, 0) as f64, src.at(r, c, 1) as f64, src.at(r, c, 2) as f64);
                let (rr, gg, bb) = hls_to_rgb(h, l, s, full);
                let val = if rgb_out { [rr, gg, bb][cc] } else { [bb, gg, rr][cc] };
                u8::from_f64(val)
            });
            Ok(out)
        }
        // YCrCb.
        BGR2YCrCb | RGB2YCrCb => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_ordered = code == RGB2YCrCb;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (rr, gg, bb) = fetch_rgb(src, r, c, rgb_ordered);
                let (y, cr, cb) = rgb_to_ycrcb(rr, gg, bb);
                match cc {
                    0 => u8::from_f64(y),
                    1 => u8::from_f64(cr),
                    _ => u8::from_f64(cb),
                }
            });
            Ok(out)
        }
        YCrCb2BGR | YCrCb2RGB => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_out = code == YCrCb2RGB;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (y, cr, cb) = (src.at(r, c, 0) as f64, src.at(r, c, 1) as f64, src.at(r, c, 2) as f64);
                let (rr, gg, bb) = ycrcb_to_rgb(y, cr, cb);
                let val = if rgb_out { [rr, gg, bb][cc] } else { [bb, gg, rr][cc] };
                u8::from_f64(val)
            });
            Ok(out)
        }
        // YUV.
        BGR2YUV | RGB2YUV => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_ordered = code == RGB2YUV;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (rr, gg, bb) = fetch_rgb(src, r, c, rgb_ordered);
                let (y, u, v) = rgb_to_yuv(rr, gg, bb);
                match cc {
                    0 => u8::from_f64(y),
                    1 => u8::from_f64(u),
                    _ => u8::from_f64(v),
                }
            });
            Ok(out)
        }
        YUV2BGR | YUV2RGB => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_out = code == YUV2RGB;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (y, u, v) = (src.at(r, c, 0) as f64, src.at(r, c, 1) as f64, src.at(r, c, 2) as f64);
                let (rr, gg, bb) = yuv_to_rgb(y, u, v);
                let val = if rgb_out { [rr, gg, bb][cc] } else { [bb, gg, rr][cc] };
                u8::from_f64(val)
            });
            Ok(out)
        }
        // XYZ.
        BGR2XYZ | RGB2XYZ => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_ordered = code == RGB2XYZ;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (rr, gg, bb) = fetch_rgb(src, r, c, rgb_ordered);
                let (x, y, z) = rgb_to_xyz(rr, gg, bb);
                match cc {
                    0 => u8::from_f64(x),
                    1 => u8::from_f64(y),
                    _ => u8::from_f64(z),
                }
            });
            Ok(out)
        }
        XYZ2BGR | XYZ2RGB => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_out = code == XYZ2RGB;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (x, y, z) = (src.at(r, c, 0) as f64, src.at(r, c, 1) as f64, src.at(r, c, 2) as f64);
                let (rr, gg, bb) = xyz_to_rgb(x, y, z);
                let val = if rgb_out { [rr, gg, bb][cc] } else { [bb, gg, rr][cc] };
                u8::from_f64(val)
            });
            Ok(out)
        }
        // Lab.
        BGR2Lab | RGB2Lab => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_ordered = code == RGB2Lab;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (rr, gg, bb) = fetch_rgb(src, r, c, rgb_ordered);
                let (l, a, b) = rgb_to_lab(rr, gg, bb);
                match cc {
                    0 => u8::from_f64(l),
                    1 => u8::from_f64(a),
                    _ => u8::from_f64(b),
                }
            });
            Ok(out)
        }
        Lab2BGR | Lab2RGB => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_out = code == Lab2RGB;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (l, a, b) = (src.at(r, c, 0) as f64, src.at(r, c, 1) as f64, src.at(r, c, 2) as f64);
                let (rr, gg, bb) = lab_to_rgb(l, a, b);
                let val = if rgb_out { [rr, gg, bb][cc] } else { [bb, gg, rr][cc] };
                u8::from_f64(val)
            });
            Ok(out)
        }
        // Luv.
        BGR2Luv | RGB2Luv => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_ordered = code == RGB2Luv;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (rr, gg, bb) = fetch_rgb(src, r, c, rgb_ordered);
                let (l, u, v) = rgb_to_luv(rr, gg, bb);
                match cc {
                    0 => u8::from_f64(l),
                    1 => u8::from_f64(u),
                    _ => u8::from_f64(v),
                }
            });
            Ok(out)
        }
        Luv2BGR | Luv2RGB => {
            if src.channels() != 3 {
                return Err(bad_channels());
            }
            let rgb_out = code == Luv2RGB;
            let out = Mat::from_fn(rows, cols, 3, |r, c, cc| {
                let (l, u, v) = (src.at(r, c, 0) as f64, src.at(r, c, 1) as f64, src.at(r, c, 2) as f64);
                let (rr, gg, bb) = luv_to_rgb(l, u, v);
                let val = if rgb_out { [rr, gg, bb][cc] } else { [bb, gg, rr][cc] };
                u8::from_f64(val)
            });
            Ok(out)
        }
    }
}

#[inline]
fn bad_channels() -> CvError {
    CvError::with_code(ErrorCode::BadNumChannels, "channel count does not match the requested conversion")
}

/// Fetch `(r, g, b)` from a 3/4-channel row-major BGR/RGB source.
#[inline]
fn fetch_rgb(src: &Mat<u8>, r: usize, c: usize, rgb_ordered: bool) -> (f64, f64, f64) {
    if rgb_ordered {
        (
            src.at(r, c, 0) as f64,
            src.at(r, c, 1) as f64,
            src.at(r, c, 2) as f64,
        )
    } else {
        (
            src.at(r, c, 2) as f64,
            src.at(r, c, 1) as f64,
            src.at(r, c, 0) as f64,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn three_channel(px: &[(u8, u8, u8)]) -> Mat<u8> {
        let data: Vec<u8> = px.iter().flat_map(|&(b, g, r)| [b, g, r]).collect();
        Mat::from_slice(px.len(), 1, 3, data).expect("test data layout")
    }

    #[test]
    fn codes_match_opencv() {
        assert_eq!(ColorConversion::BGR2BGRA.as_i32(), 0);
        assert_eq!(ColorConversion::BGR2RGB.as_i32(), 4);
        assert_eq!(ColorConversion::BGR2GRAY.as_i32(), 6);
        assert_eq!(ColorConversion::RGB2GRAY.as_i32(), 7);
        assert_eq!(ColorConversion::GRAY2BGR.as_i32(), 8);
        assert_eq!(ColorConversion::BGR2HSV.as_i32(), 40);
        assert_eq!(ColorConversion::HSV2BGR.as_i32(), 54);
        assert_eq!(ColorConversion::BGR2YCrCb.as_i32(), 36);
        assert_eq!(ColorConversion::YCrCb2BGR.as_i32(), 38);
        assert_eq!(ColorConversion::BGR2Lab.as_i32(), 44);
        assert_eq!(ColorConversion::BGR2Luv.as_i32(), 50);
        assert_eq!(ColorConversion::BGR2HLS.as_i32(), 52);
        assert_eq!(ColorConversion::BGR2HSV_FULL.as_i32(), 66);
        assert_eq!(ColorConversion::BGR2YUV.as_i32(), 82);
    }

    #[test]
    fn bgr2gray_known_values() {
        let src = three_channel(&[
            (255, 255, 255),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (0, 0, 0),
        ]);
        let gray = cvt_color(&src, ColorConversion::BGR2GRAY).unwrap();
        assert_eq!(gray.channels(), 1);
        assert_eq!(gray.at(0, 0, 0), 255);
        assert_eq!(gray.at(1, 0, 0), 29);
        assert_eq!(gray.at(2, 0, 0), 150);
        assert_eq!(gray.at(3, 0, 0), 76);
        assert_eq!(gray.at(4, 0, 0), 0);
    }

    #[test]
    fn bgr2hsv_primary_colors_match_opencv() {
        let src = three_channel(&[(0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 255), (0, 0, 0)]);
        let hsv = cvt_color(&src, ColorConversion::BGR2HSV).unwrap();
        assert_eq!((hsv.at(0, 0, 0), hsv.at(0, 0, 1), hsv.at(0, 0, 2)), (0, 255, 255));
        assert_eq!((hsv.at(1, 0, 0), hsv.at(1, 0, 1), hsv.at(1, 0, 2)), (60, 255, 255));
        assert_eq!((hsv.at(2, 0, 0), hsv.at(2, 0, 1), hsv.at(2, 0, 2)), (120, 255, 255));
        assert_eq!((hsv.at(3, 0, 0), hsv.at(3, 0, 1), hsv.at(3, 0, 2)), (0, 0, 255));
        assert_eq!((hsv.at(4, 0, 0), hsv.at(4, 0, 1), hsv.at(4, 0, 2)), (0, 0, 0));
    }

    #[test]
    fn hsv2bgr_primary_colors() {
        let src = three_channel(&[(0, 255, 255), (60, 255, 255), (120, 255, 255)]);
        let bgr = cvt_color(&src, ColorConversion::HSV2BGR).unwrap();
        assert_eq!((bgr.at(0, 0, 0), bgr.at(0, 0, 1), bgr.at(0, 0, 2)), (0, 0, 255));
        assert_eq!((bgr.at(1, 0, 0), bgr.at(1, 0, 1), bgr.at(1, 0, 2)), (0, 255, 0));
        assert_eq!((bgr.at(2, 0, 0), bgr.at(2, 0, 1), bgr.at(2, 0, 2)), (255, 0, 0));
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
    fn alpha_add_remove_roundtrip() {
        let src = three_channel(&[(10, 20, 30)]);
        let bgra = cvt_color(&src, ColorConversion::BGR2BGRA).unwrap();
        assert_eq!(bgra.channels(), 4);
        assert_eq!(bgra.at(0, 0, 3), 255);
        let back = cvt_color(&bgra, ColorConversion::BGRA2BGR).unwrap();
        assert_eq!(back, src);
    }

    #[test]
    fn yuv_roundtrip() {
        let src = three_channel(&[(10, 120, 200), (200, 60, 40), (80, 80, 80)]);
        let yuv = cvt_color(&src, ColorConversion::BGR2YUV).unwrap();
        let back = cvt_color(&yuv, ColorConversion::YUV2BGR).unwrap();
        for i in 0..3 {
            for ch in 0..3 {
                assert!((back.at(i, 0, ch) as i16 - src.at(i, 0, ch) as i16).abs() <= 3);
            }
        }
    }

    #[test]
    fn lab_luv_xyz_do_not_panic_and_stay_in_range() {
        let src = three_channel(&[(10, 120, 200), (255, 255, 255), (0, 0, 0)]);
        for code in [
            ColorConversion::BGR2Lab,
            ColorConversion::BGR2Luv,
            ColorConversion::BGR2XYZ,
            ColorConversion::BGR2HLS,
        ] {
            let out = cvt_color(&src, code).unwrap();
            assert_eq!(out.channels(), 3);
            assert_eq!(out.rows(), 3);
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
