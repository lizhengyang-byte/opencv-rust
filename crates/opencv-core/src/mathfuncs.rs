//! Transcendental and polar-coordinate element-wise math on `Mat`, corresponding to OpenCV
//! `core/mathfuncs.hpp` (`modules/core/src/mathfuncs.cpp`).
//!
//! `exp` / `log` / `sqrt` / `pow` require a floating-point source (`CV_32F` or `CV_64F`)
//! except for integer `pow` (integer power of an integer or float array). `magnitude` /
//! `phase` / `cart_to_polar` / `polar_to_cart` operate on `CV_32F`/`CV_64F` two-channel
//! vector fields.
//!
//! The fast-atan2 polynomial (`atan2_f32`) and the `SinCos_32f` table+interpolation are
//! replicated exactly from `mathfuncs_core.simd.hpp` / `mathfuncs.cpp` so `phase`,
//! `cart_to_polar` and `polar_to_cart` match OpenCV bit-for-bit; `exp`/`log` use the Rust
//! standard library's correctly-rounded `exp`/`ln`, which agree with OpenCV's table-based
//! kernels to within the golden-test float tolerance.

use crate::error::{CvError, CvResult};
use crate::mat::{Depth, Mat};
use crate::saturate::{cv_round, SaturateCast};
use crate::types::Scalar;

/// OpenCV `CV_PI` (a `double`).
const CV_PI: f64 = std::f64::consts::PI;

// ---------------------------------------------------------------------------
// fast atan2 (hal::fastAtan32f baseline scalar path, mathfuncs_core.simd.hpp)
// ---------------------------------------------------------------------------

/// `(float)(180/CV_PI)`.
const DEG_PER_RAD: f32 = (180.0f64 / CV_PI) as f32;
// The four polynomial coefficients are copied verbatim from OpenCV's source; the extra
// digits round to the nearest `f32` exactly as the C++ `float` literals do.
#[allow(clippy::excessive_precision)]
const ATAN2_P1: f32 = 0.9997878412794807f32 * DEG_PER_RAD;
#[allow(clippy::excessive_precision)]
const ATAN2_P3: f32 = -0.3258083974640975f32 * DEG_PER_RAD;
#[allow(clippy::excessive_precision)]
const ATAN2_P5: f32 = 0.1555786518463281f32 * DEG_PER_RAD;
#[allow(clippy::excessive_precision)]
const ATAN2_P7: f32 = -0.04432655554792128f32 * DEG_PER_RAD;

/// Fast `atan2(y, x)` in degrees, range `[0, 360)`, matching the baseline scalar path of
/// `hal::fastAtan32f` / `cv::fastAtan2`.
#[inline]
fn atan2_f32(y: f32, x: f32) -> f32 {
    let ax = x.abs();
    let ay = y.abs();
    let mut a = if ax >= ay {
        let c = ay / (ax + f64::EPSILON as f32);
        let c2 = c * c;
        (((ATAN2_P7 * c2 + ATAN2_P5) * c2 + ATAN2_P3) * c2 + ATAN2_P1) * c
    } else {
        let c = ax / (ay + f64::EPSILON as f32);
        let c2 = c * c;
        90.0 - (((ATAN2_P7 * c2 + ATAN2_P5) * c2 + ATAN2_P3) * c2 + ATAN2_P1) * c
    };
    if x < 0.0 {
        a = 180.0 - a;
    }
    if y < 0.0 {
        a = 360.0 - a;
    }
    a
}

// ---------------------------------------------------------------------------
// SinCos_32f (polarToCart), replicated exactly from mathfuncs.cpp
// ---------------------------------------------------------------------------

const SIN_N: i32 = 64;
/// `(2*CV_PI)/N`.
const SIN_K2: f64 = (2.0 * CV_PI) / SIN_N as f64;
const SIN_A0: f64 = -0.166630293345647 * SIN_K2 * SIN_K2 * SIN_K2;
const SIN_A2: f64 = SIN_K2;
const COS_A0: f64 = -0.499818138450326 * SIN_K2 * SIN_K2;

/// The 64-entry `sin_table` from `mathfuncs.cpp` (`SinCos_32f`), copied verbatim; the
/// values are exact ports (extra digits round to the nearest `f64` like the C++ `double`
/// literals, and `0.70710678118654746…` is a table entry, not the named constant).
#[rustfmt::skip]
#[allow(clippy::excessive_precision, clippy::approx_constant)]
const SIN_TABLE: [f64; 64] = [
    0.00000000000000000000,     0.09801714032956060400,
    0.19509032201612825000,     0.29028467725446233000,
    0.38268343236508978000,     0.47139673682599764000,
    0.55557023301960218000,     0.63439328416364549000,
    0.70710678118654746000,     0.77301045336273699000,
    0.83146961230254524000,     0.88192126434835494000,
    0.92387953251128674000,     0.95694033573220894000,
    0.98078528040323043000,     0.99518472667219682000,
    1.00000000000000000000,     0.99518472667219693000,
    0.98078528040323043000,     0.95694033573220894000,
    0.92387953251128674000,     0.88192126434835505000,
    0.83146961230254546000,     0.77301045336273710000,
    0.70710678118654757000,     0.63439328416364549000,
    0.55557023301960218000,     0.47139673682599786000,
    0.38268343236508989000,     0.29028467725446239000,
    0.19509032201612861000,     0.09801714032956082600,
    0.00000000000000012246,    -0.09801714032956059000,
    -0.19509032201612836000,    -0.29028467725446211000,
    -0.38268343236508967000,    -0.47139673682599764000,
    -0.55557023301960196000,    -0.63439328416364527000,
    -0.70710678118654746000,    -0.77301045336273666000,
    -0.83146961230254524000,    -0.88192126434835494000,
    -0.92387953251128652000,    -0.95694033573220882000,
    -0.98078528040323032000,    -0.99518472667219693000,
    -1.00000000000000000000,    -0.99518472667219693000,
    -0.98078528040323043000,    -0.95694033573220894000,
    -0.92387953251128663000,    -0.88192126434835505000,
    -0.83146961230254546000,    -0.77301045336273688000,
    -0.70710678118654768000,    -0.63439328416364593000,
    -0.55557023301960218000,    -0.47139673682599792000,
    -0.38268343236509039000,    -0.29028467725446250000,
    -0.19509032201612872000,    -0.09801714032956050600,
];

/// `(sin, cos)` of an angle in degrees or radians, matching `SinCos_32f` (the angle is
/// consumed in `f32`; the interpolation itself runs in `f64`).
#[inline]
fn sincos_32f(angle: f32, k1: f64) -> (f32, f32) {
    let t = angle as f64 * k1;
    let it = cv_round(t);
    let t = t - it as f64;
    let sin_idx = it & (SIN_N - 1);
    let cos_idx = (SIN_N / 4 - sin_idx) & (SIN_N - 1);

    let sin_b = (SIN_A0 * t * t + SIN_A2) * t;
    let cos_b = COS_A0 * t * t + 1.0;

    let sin_a = SIN_TABLE[sin_idx as usize];
    let cos_a = SIN_TABLE[cos_idx as usize];

    let sin_val = sin_a * cos_b + cos_a * sin_b;
    let cos_val = cos_a * cos_b - sin_a * sin_b;
    (sin_val as f32, cos_val as f32)
}

// ================= public API =================

/// Element-wise natural exponent, corresponding to `cv::exp`.
///
/// Requires a `CV_32F` or `CV_64F` source; the result has the same type and size.
pub fn exp(src: &Mat) -> CvResult<Mat> {
    crate::cv_assert!(src.depth() == Depth::CV_32F || src.depth() == Depth::CV_64F);
    let (rows, cols, cn) = (src.rows(), src.cols(), src.channels());
    let mut out = Mat::zeros(rows, cols, src.mat_type());
    match src.depth() {
        Depth::CV_32F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let x = src.at2::<f32>(r, c, ch);
                        *out.at2_mut::<f32>(r, c, ch) = x.exp();
                    }
                }
            }
        }
        Depth::CV_64F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let x = src.at2::<f64>(r, c, ch);
                        *out.at2_mut::<f64>(r, c, ch) = x.exp();
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Element-wise natural logarithm, corresponding to `cv::log`.
///
/// Requires a `CV_32F` or `CV_64F` source; the result has the same type and size.
pub fn log(src: &Mat) -> CvResult<Mat> {
    crate::cv_assert!(src.depth() == Depth::CV_32F || src.depth() == Depth::CV_64F);
    let (rows, cols, cn) = (src.rows(), src.cols(), src.channels());
    let mut out = Mat::zeros(rows, cols, src.mat_type());
    match src.depth() {
        Depth::CV_32F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let x = src.at2::<f32>(r, c, ch);
                        *out.at2_mut::<f32>(r, c, ch) = x.ln();
                    }
                }
            }
        }
        Depth::CV_64F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let x = src.at2::<f64>(r, c, ch);
                        *out.at2_mut::<f64>(r, c, ch) = x.ln();
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Element-wise square root, corresponding to `cv::sqrt` (= `cv::pow(a, 0.5)`).
pub fn sqrt(src: &Mat) -> CvResult<Mat> {
    pow(src, 0.5)
}

/// Integer-power kernel for an integer source (`iPow_i` in `mathfuncs.cpp`). `W` is the
/// accumulation/work type (`unsigned` for unsigned sources, `int` for signed).
macro_rules! ipow_int_loop {
    ($src:ident, $out:ident, $rows:ident, $cols:ident, $cn:ident, $power:ident, $t:ty, $wt:ty) => {{
        for r in 0..$rows {
            for c in 0..$cols {
                for ch in 0..$cn {
                    let x = $src.at2::<$t>(r, c, ch);
                    let v = if $power < 0 {
                        // Negative integer power: only |x| <= 2 produces a non-zero result,
                        // via a per-power table (mirrors `iPow_i`'s negative branch).
                        let t0: $t = (if $power == -1 { -1 } else { 0 }).saturate_cast();
                        let t1: $t = (if $power & 1 != 0 { -1 } else { 1 }).saturate_cast();
                        let t4: $t = (if $power == -1 { 1 } else { 0 }).saturate_cast();
                        let tab: [$t; 5] = [t0, t1, <$t>::MAX, 1, t4];
                        let vi = x as i32;
                        if (-2..=2).contains(&vi) {
                            tab[(vi + 2) as usize]
                        } else {
                            0
                        }
                    } else {
                        let mut a: $wt = 1;
                        let mut b: $wt = x as $wt;
                        let mut p = $power;
                        while p > 1 {
                            if p & 1 != 0 {
                                a = a.wrapping_mul(b);
                            }
                            b = b.wrapping_mul(b);
                            p >>= 1;
                        }
                        a = a.wrapping_mul(b);
                        a.saturate_cast::<$t>()
                    };
                    *$out.at2_mut::<$t>(r, c, ch) = v;
                }
            }
        }
    }};
}

/// Integer-power kernel for a floating-point source (`iPow_f` in `mathfuncs.cpp`), via
/// exponentiation-by-squaring in the element type.
macro_rules! ipow_float_loop {
    ($src:ident, $out:ident, $rows:ident, $cols:ident, $cn:ident, $power:ident, $t:ty, $one:expr) => {{
        let p_abs = $power.unsigned_abs();
        for r in 0..$rows {
            for c in 0..$cols {
                for ch in 0..$cn {
                    let x = $src.at2::<$t>(r, c, ch);
                    let mut a: $t = $one;
                    let mut b: $t = x;
                    if $power < 0 {
                        b = $one / b;
                    }
                    let mut p = p_abs;
                    while p > 1 {
                        if p & 1 != 0 {
                            a *= b;
                        }
                        b *= b;
                        p >>= 1;
                    }
                    a *= b;
                    *$out.at2_mut::<$t>(r, c, ch) = a;
                }
            }
        }
    }};
}

/// Element-wise power, corresponding to `cv::pow(src, power)`.
///
/// Integer powers are computed exactly (exponentiation by squaring); non-integer powers
/// require a floating-point source and compute `exp(log(x) * power)`.
pub fn pow(src: &Mat, power: f64) -> CvResult<Mat> {
    let depth = src.depth();
    let mat_type = src.mat_type();
    let (rows, cols, cn) = (src.rows(), src.cols(), src.channels());

    let ipower = cv_round(power);
    let is_ipower = (ipower as f64 - power).abs() < f64::EPSILON;

    if is_ipower {
        match ipower {
            0 => {
                let mut out = Mat::zeros(rows, cols, mat_type);
                out.set_to(Scalar::all(1.0))?;
                return Ok(out);
            }
            1 => return Ok(src.clone()),
            2 => return crate::arithm::multiply(src, src, 1.0),
            _ => {}
        }
    } else {
        crate::cv_assert!(depth == Depth::CV_32F || depth == Depth::CV_64F);
    }

    let mut out = Mat::zeros(rows, cols, mat_type);

    if is_ipower {
        match depth {
            Depth::CV_8U => ipow_int_loop!(src, out, rows, cols, cn, ipower, u8, u32),
            Depth::CV_8S => ipow_int_loop!(src, out, rows, cols, cn, ipower, i8, i32),
            Depth::CV_16U => ipow_int_loop!(src, out, rows, cols, cn, ipower, u16, u32),
            Depth::CV_16S => ipow_int_loop!(src, out, rows, cols, cn, ipower, i16, i32),
            Depth::CV_32S => ipow_int_loop!(src, out, rows, cols, cn, ipower, i32, i32),
            Depth::CV_32F => ipow_float_loop!(src, out, rows, cols, cn, ipower, f32, 1.0f32),
            Depth::CV_64F => ipow_float_loop!(src, out, rows, cols, cn, ipower, f64, 1.0f64),
            Depth::CV_16F => {
                return Err(CvError::not_implemented(
                    "pow(CV_16F, integer) is not supported",
                ))
            }
        }
    } else if (power.abs() - 0.5).abs() < f64::EPSILON {
        // sqrt / inverse sqrt.
        let inv = power < 0.0;
        match depth {
            Depth::CV_32F => {
                for r in 0..rows {
                    for c in 0..cols {
                        for ch in 0..cn {
                            let x = src.at2::<f32>(r, c, ch);
                            let v = if inv { 1.0 / x.sqrt() } else { x.sqrt() };
                            *out.at2_mut::<f32>(r, c, ch) = v;
                        }
                    }
                }
            }
            Depth::CV_64F => {
                for r in 0..rows {
                    for c in 0..cols {
                        for ch in 0..cn {
                            let x = src.at2::<f64>(r, c, ch);
                            let v = if inv { 1.0 / x.sqrt() } else { x.sqrt() };
                            *out.at2_mut::<f64>(r, c, ch) = v;
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    } else {
        // General non-integer power: exp(log(x) * power), with the same NaN/Inf repair as
        // `mathfuncs.cpp`.
        match depth {
            Depth::CV_32F => {
                for r in 0..rows {
                    for c in 0..cols {
                        for ch in 0..cn {
                            let x = src.at2::<f32>(r, c, ch);
                            let v = if x > 0.0 {
                                let l = x.ln();
                                let m = (l as f64 * power) as f32;
                                m.exp()
                            } else if x == 0.0 {
                                if power < 0.0 {
                                    f32::INFINITY
                                } else {
                                    0.0
                                }
                            } else {
                                f32::NAN
                            };
                            *out.at2_mut::<f32>(r, c, ch) = v;
                        }
                    }
                }
            }
            Depth::CV_64F => {
                for r in 0..rows {
                    for c in 0..cols {
                        for ch in 0..cn {
                            let x = src.at2::<f64>(r, c, ch);
                            let v = if x > 0.0 {
                                let l = x.ln();
                                let m = l * power;
                                m.exp()
                            } else if x == 0.0 {
                                if power < 0.0 {
                                    f64::INFINITY
                                } else {
                                    0.0
                                }
                            } else {
                                f64::NAN
                            };
                            *out.at2_mut::<f64>(r, c, ch) = v;
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(out)
}

fn require_same_size_and_type(a: &Mat, b: &Mat) -> CvResult<()> {
    crate::cv_assert!(a.rows() == b.rows() && a.cols() == b.cols() && a.mat_type() == b.mat_type());
    Ok(())
}

/// Magnitude of each 2D vector `(x[i], y[i])`, corresponding to `cv::magnitude`.
///
/// `mag = sqrt(x*x + y*y)`; both inputs must be the same size and a float type.
pub fn magnitude(x: &Mat, y: &Mat) -> CvResult<Mat> {
    require_same_size_and_type(x, y)?;
    crate::cv_assert!(x.depth() == Depth::CV_32F || x.depth() == Depth::CV_64F);
    let (rows, cols, cn) = (x.rows(), x.cols(), x.channels());
    let mut out = Mat::zeros(rows, cols, x.mat_type());
    match x.depth() {
        Depth::CV_32F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let a = x.at2::<f32>(r, c, ch);
                        let b = y.at2::<f32>(r, c, ch);
                        *out.at2_mut::<f32>(r, c, ch) = (a * a + b * b).sqrt();
                    }
                }
            }
        }
        Depth::CV_64F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let a = x.at2::<f64>(r, c, ch);
                        let b = y.at2::<f64>(r, c, ch);
                        *out.at2_mut::<f64>(r, c, ch) = (a * a + b * b).sqrt();
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Rotation angle of each 2D vector `(x[i], y[i])`, corresponding to `cv::phase`.
///
/// `angle = fastAtan2(y, x)` (bit-exact with OpenCV's fast-atan2), in degrees when
/// `angle_in_degrees` is true, else in radians.
pub fn phase(x: &Mat, y: &Mat, angle_in_degrees: bool) -> CvResult<Mat> {
    require_same_size_and_type(x, y)?;
    crate::cv_assert!(x.depth() == Depth::CV_32F || x.depth() == Depth::CV_64F);
    let (rows, cols, cn) = (x.rows(), x.cols(), x.channels());
    let scale = if angle_in_degrees {
        1.0f32
    } else {
        (CV_PI / 180.0) as f32
    };
    let mut out = Mat::zeros(rows, cols, x.mat_type());
    match x.depth() {
        Depth::CV_32F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let a = x.at2::<f32>(r, c, ch);
                        let b = y.at2::<f32>(r, c, ch);
                        *out.at2_mut::<f32>(r, c, ch) = atan2_f32(b, a) * scale;
                    }
                }
            }
        }
        Depth::CV_64F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let a = x.at2::<f64>(r, c, ch) as f32;
                        let b = y.at2::<f64>(r, c, ch) as f32;
                        *out.at2_mut::<f64>(r, c, ch) = (atan2_f32(b, a) * scale) as f64;
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

/// Cartesian-to-polar conversion, corresponding to `cv::cartToPolar`.
///
/// Returns `(magnitude, angle)`; the angle is in degrees or radians per `angle_in_degrees`.
/// `CV_64F` inputs are computed in `f32` precision (matching OpenCV).
pub fn cart_to_polar(x: &Mat, y: &Mat, angle_in_degrees: bool) -> CvResult<(Mat, Mat)> {
    require_same_size_and_type(x, y)?;
    crate::cv_assert!(x.depth() == Depth::CV_32F || x.depth() == Depth::CV_64F);
    let (rows, cols, cn) = (x.rows(), x.cols(), x.channels());
    let scale = if angle_in_degrees {
        1.0f32
    } else {
        (CV_PI / 180.0) as f32
    };
    let mut mag = Mat::zeros(rows, cols, x.mat_type());
    let mut angle = Mat::zeros(rows, cols, x.mat_type());
    match x.depth() {
        Depth::CV_32F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let a = x.at2::<f32>(r, c, ch);
                        let b = y.at2::<f32>(r, c, ch);
                        *mag.at2_mut::<f32>(r, c, ch) = (a * a + b * b).sqrt();
                        *angle.at2_mut::<f32>(r, c, ch) = atan2_f32(b, a) * scale;
                    }
                }
            }
        }
        Depth::CV_64F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let a = x.at2::<f64>(r, c, ch) as f32;
                        let b = y.at2::<f64>(r, c, ch) as f32;
                        *mag.at2_mut::<f64>(r, c, ch) = (a * a + b * b).sqrt() as f64;
                        *angle.at2_mut::<f64>(r, c, ch) = (atan2_f32(b, a) * scale) as f64;
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok((mag, angle))
}

/// Polar-to-cartesian conversion, corresponding to `cv::polarToCart`.
///
/// Returns `(x, y)` where `x = mag*cos(angle)`, `y = mag*sin(angle)`. When `mag` is `None`
/// (OpenCV `noArray()`), the magnitude is assumed to be 1.
pub fn polar_to_cart(
    mag: Option<&Mat>,
    angle: &Mat,
    angle_in_degrees: bool,
) -> CvResult<(Mat, Mat)> {
    let depth = angle.depth();
    crate::cv_assert!(depth == Depth::CV_32F || depth == Depth::CV_64F);
    if let Some(m) = mag {
        crate::cv_assert!(m.mat_type() == angle.mat_type());
        crate::cv_assert!(m.rows() == angle.rows() && m.cols() == angle.cols());
    }
    let (rows, cols, cn) = (angle.rows(), angle.cols(), angle.channels());
    let k1 = if angle_in_degrees {
        64.0 / 360.0
    } else {
        64.0 / (2.0 * CV_PI)
    };
    let mut x = Mat::zeros(rows, cols, angle.mat_type());
    let mut y = Mat::zeros(rows, cols, angle.mat_type());
    match depth {
        Depth::CV_32F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let a = angle.at2::<f32>(r, c, ch);
                        let (sin, cos) = sincos_32f(a, k1);
                        match mag {
                            Some(m) => {
                                let mm = m.at2::<f32>(r, c, ch);
                                *x.at2_mut::<f32>(r, c, ch) = cos * mm;
                                *y.at2_mut::<f32>(r, c, ch) = sin * mm;
                            }
                            None => {
                                *x.at2_mut::<f32>(r, c, ch) = cos;
                                *y.at2_mut::<f32>(r, c, ch) = sin;
                            }
                        }
                    }
                }
            }
        }
        Depth::CV_64F => {
            for r in 0..rows {
                for c in 0..cols {
                    for ch in 0..cn {
                        let a = angle.at2::<f64>(r, c, ch) as f32;
                        let (sin, cos) = sincos_32f(a, k1);
                        match mag {
                            Some(m) => {
                                let mm = m.at2::<f64>(r, c, ch);
                                *x.at2_mut::<f64>(r, c, ch) = cos as f64 * mm;
                                *y.at2_mut::<f64>(r, c, ch) = sin as f64 * mm;
                            }
                            None => {
                                *x.at2_mut::<f64>(r, c, ch) = cos as f64;
                                *y.at2_mut::<f64>(r, c, ch) = sin as f64;
                            }
                        }
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok((x, y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mat::MatType;

    fn mat_f32(vals: &[f32]) -> Mat {
        let mut m = Mat::zeros(1, vals.len() as i32, MatType::CV_32FC1);
        for (i, v) in vals.iter().enumerate() {
            *m.at_mut::<f32>(0, i as i32) = *v;
        }
        m
    }

    fn mat_f64(vals: &[f64]) -> Mat {
        let mut m = Mat::zeros(1, vals.len() as i32, MatType::CV_64FC1);
        for (i, v) in vals.iter().enumerate() {
            *m.at_mut::<f64>(0, i as i32) = *v;
        }
        m
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 1e-6 * expected.abs() + 1e-6,
            "actual {actual} != expected {expected}"
        );
    }

    #[test]
    fn exp_log_roundtrip() {
        let m = mat_f32(&[1.0, 2.0, 0.5]);
        let e = exp(&m).unwrap();
        assert_close(e.at::<f32>(0, 0), std::f32::consts::E);
        assert_close(e.at::<f32>(0, 1), 7.389056);
        let back = log(&e).unwrap();
        assert_close(back.at::<f32>(0, 0), 1.0);
        assert_close(back.at::<f32>(0, 1), 2.0);
    }

    #[test]
    fn exp_rejects_integer_input() {
        let m = Mat::zeros(1, 1, MatType::CV_8UC1);
        assert!(exp(&m).is_err());
        assert!(log(&m).is_err());
    }

    #[test]
    fn sqrt_matches_std() {
        let m = mat_f32(&[4.0, 2.0, 0.0]);
        let s = sqrt(&m).unwrap();
        assert_close(s.at::<f32>(0, 0), 2.0);
        assert_close(s.at::<f32>(0, 1), std::f32::consts::SQRT_2);
        assert_close(s.at::<f32>(0, 2), 0.0);
    }

    #[test]
    fn pow_integer_powers() {
        let m = mat_f32(&[2.0, 3.0, 4.0]);
        let p0 = pow(&m, 0.0).unwrap();
        assert_eq!(p0.at::<f32>(0, 0), 1.0);
        let p2 = pow(&m, 2.0).unwrap();
        assert_close(p2.at::<f32>(0, 0), 4.0);
        assert_close(p2.at::<f32>(0, 1), 9.0);
        let p3 = pow(&m, 3.0).unwrap();
        assert_close(p3.at::<f32>(0, 0), 8.0);
        assert_close(p3.at::<f32>(0, 1), 27.0);
        let pm1 = pow(&m, -1.0).unwrap();
        assert_close(pm1.at::<f32>(0, 0), 0.5);
    }

    #[test]
    fn pow_integer_u8_bit_exact() {
        let mut m = Mat::zeros(1, 3, MatType::CV_8UC1);
        *m.at_mut::<u8>(0, 0) = 2;
        *m.at_mut::<u8>(0, 1) = 5;
        *m.at_mut::<u8>(0, 2) = 250;
        let p2 = pow(&m, 2.0).unwrap();
        assert_eq!(p2.at::<u8>(0, 0), 4);
        assert_eq!(p2.at::<u8>(0, 1), 25);
        assert_eq!(p2.at::<u8>(0, 2), 255); // 250^2 saturates
        let p0 = pow(&m, 0.0).unwrap();
        assert_eq!(p0.at::<u8>(0, 0), 1);
    }

    #[test]
    fn pow_fractional_matches_powf() {
        let m = mat_f32(&[2.0, 4.0, 9.0]);
        let p = pow(&m, 0.5).unwrap();
        assert_close(p.at::<f32>(0, 0), 2.0f32.sqrt());
        assert_close(p.at::<f32>(0, 1), 2.0);
        assert_close(p.at::<f32>(0, 2), 3.0);
    }

    #[test]
    fn pow_negative_base_is_nan() {
        let m = mat_f32(&[-4.0, 0.0, 4.0]);
        let p = pow(&m, 0.5).unwrap();
        assert!(p.at::<f32>(0, 0).is_nan());
        assert_eq!(p.at::<f32>(0, 1), 0.0);
        assert_close(p.at::<f32>(0, 2), 2.0);
    }

    #[test]
    fn magnitude_and_phase() {
        let x = mat_f32(&[3.0, 1.0]);
        let y = mat_f32(&[4.0, 0.0]);
        let mag = magnitude(&x, &y).unwrap();
        assert_close(mag.at::<f32>(0, 0), 5.0);
        assert_close(mag.at::<f32>(0, 1), 1.0);

        let ang = phase(&x, &y, true).unwrap();
        // OpenCV fastAtan2(4, 3) in degrees (an approximation, not the true 53.1301...).
        assert_close(ang.at::<f32>(0, 0), 53.136284);
        assert_close(ang.at::<f32>(0, 1), 0.0);
    }

    #[test]
    fn phase_full_circle_quadrants() {
        // angle of (1,0) = 0°, (0,1) = 90°, (-1,0) = 180°, (0,-1) = 270°.
        let x = mat_f32(&[1.0, 0.0, -1.0, 0.0]);
        let y = mat_f32(&[0.0, 1.0, 0.0, -1.0]);
        let ang = phase(&x, &y, true).unwrap();
        assert_close(ang.at::<f32>(0, 0), 0.0);
        assert_close(ang.at::<f32>(0, 1), 90.0);
        assert_close(ang.at::<f32>(0, 2), 180.0);
        assert_close(ang.at::<f32>(0, 3), 270.0);
    }

    #[test]
    fn cart_to_polar_roundtrip() {
        let x = mat_f32(&[1.0, 3.0]);
        let y = mat_f32(&[0.0, 4.0]);
        let (mag, ang) = cart_to_polar(&x, &y, true).unwrap();
        assert_close(mag.at::<f32>(0, 0), 1.0);
        assert_close(mag.at::<f32>(0, 1), 5.0);
        assert_close(ang.at::<f32>(0, 0), 0.0);
        assert_close(ang.at::<f32>(0, 1), 53.136284);
    }

    #[test]
    fn polar_to_cart_roundtrip() {
        let mag = mat_f32(&[5.0, 2.0]);
        let ang = mat_f32(&[53.1301, 90.0]);
        let (x, y) = polar_to_cart(Some(&mag), &ang, true).unwrap();
        assert_close(x.at::<f32>(0, 0), 3.0);
        assert_close(y.at::<f32>(0, 0), 4.0);
        assert_close(x.at::<f32>(0, 1), 0.0);
        assert_close(y.at::<f32>(0, 1), 2.0);
    }

    #[test]
    fn polar_to_cart_unit_magnitude() {
        let ang = mat_f32(&[90.0]);
        let (x, y) = polar_to_cart(None, &ang, true).unwrap();
        assert_close(x.at::<f32>(0, 0), 0.0);
        assert_close(y.at::<f32>(0, 0), 1.0);
    }

    #[test]
    fn magnitude_64f() {
        let x = mat_f64(&[3.0, 1.0]);
        let y = mat_f64(&[4.0, 0.0]);
        let mag = magnitude(&x, &y).unwrap();
        assert!((mag.at::<f64>(0, 0) - 5.0).abs() < 1e-12);
        assert!((mag.at::<f64>(0, 1) - 1.0).abs() < 1e-12);
    }
}
