//! OpenCV-compatible numeric constants for matrix types.
//!
//! The values in this module are bit-for-bit identical to the `CV_*` macros
//! from OpenCV's `modules/core/include/opencv2/core/hal/interface.h`, so that
//! `Mat` type codes, depths and channel counts interoperate with code that
//! assumes OpenCV's numbering scheme.

/// `CV_8U`: unsigned 8-bit integer depth.
pub const CV_8U: i32 = 0;
/// `CV_8S`: signed 8-bit integer depth.
pub const CV_8S: i32 = 1;
/// `CV_16U`: unsigned 16-bit integer depth.
pub const CV_16U: i32 = 2;
/// `CV_16S`: signed 16-bit integer depth.
pub const CV_16S: i32 = 3;
/// `CV_32S`: signed 32-bit integer depth.
pub const CV_32S: i32 = 4;
/// `CV_32F`: 32-bit float depth.
pub const CV_32F: i32 = 5;
/// `CV_64F`: 64-bit float depth.
pub const CV_64F: i32 = 6;
/// `CV_16F`: 16-bit float depth.
pub const CV_16F: i32 = 7;

/// `CV_CN_SHIFT`: the bit shift used to encode the channel count.
pub const CV_CN_SHIFT: i32 = 3;
/// `CV_DEPTH_MAX`: one past the largest depth code (`1 << CV_CN_SHIFT`).
pub const CV_DEPTH_MAX: i32 = 1 << CV_CN_SHIFT;
/// `CV_MAT_DEPTH_MASK`: mask isolating the depth field (`CV_DEPTH_MAX - 1`).
pub const CV_MAT_DEPTH_MASK: i32 = CV_DEPTH_MAX - 1;

/// `CV_MAT_DEPTH(flags)`: extract the depth from a type code.
#[inline]
pub const fn cv_mat_depth(flags: i32) -> i32 {
    flags & CV_MAT_DEPTH_MASK
}

/// `CV_MAKETYPE(depth, cn)`: build a type code from a depth and channel count.
#[inline]
pub const fn cv_make_type(depth: i32, cn: i32) -> i32 {
    cv_mat_depth(depth) + ((cn - 1) << CV_CN_SHIFT)
}

/// `CV_MAT_CN(flags)`: extract the channel count from a type code.
#[inline]
pub const fn cv_mat_channels(flags: i32) -> i32 {
    ((flags >> CV_CN_SHIFT) & 63) + 1
}

/// `CV_8UC1`: single-channel unsigned 8-bit.
pub const CV_8UC1: i32 = cv_make_type(CV_8U, 1);
/// `CV_8UC2`: two-channel unsigned 8-bit.
pub const CV_8UC2: i32 = cv_make_type(CV_8U, 2);
/// `CV_8UC3`: three-channel unsigned 8-bit.
pub const CV_8UC3: i32 = cv_make_type(CV_8U, 3);
/// `CV_8UC4`: four-channel unsigned 8-bit.
pub const CV_8UC4: i32 = cv_make_type(CV_8U, 4);

/// `CV_8SC1`: single-channel signed 8-bit.
pub const CV_8SC1: i32 = cv_make_type(CV_8S, 1);
/// `CV_8SC2`: two-channel signed 8-bit.
pub const CV_8SC2: i32 = cv_make_type(CV_8S, 2);
/// `CV_8SC3`: three-channel signed 8-bit.
pub const CV_8SC3: i32 = cv_make_type(CV_8S, 3);
/// `CV_8SC4`: four-channel signed 8-bit.
pub const CV_8SC4: i32 = cv_make_type(CV_8S, 4);

/// `CV_16UC1`: single-channel unsigned 16-bit.
pub const CV_16UC1: i32 = cv_make_type(CV_16U, 1);
/// `CV_16UC2`: two-channel unsigned 16-bit.
pub const CV_16UC2: i32 = cv_make_type(CV_16U, 2);
/// `CV_16UC3`: three-channel unsigned 16-bit.
pub const CV_16UC3: i32 = cv_make_type(CV_16U, 3);
/// `CV_16UC4`: four-channel unsigned 16-bit.
pub const CV_16UC4: i32 = cv_make_type(CV_16U, 4);

/// `CV_16SC1`: single-channel signed 16-bit.
pub const CV_16SC1: i32 = cv_make_type(CV_16S, 1);
/// `CV_16SC2`: two-channel signed 16-bit.
pub const CV_16SC2: i32 = cv_make_type(CV_16S, 2);
/// `CV_16SC3`: three-channel signed 16-bit.
pub const CV_16SC3: i32 = cv_make_type(CV_16S, 3);
/// `CV_16SC4`: four-channel signed 16-bit.
pub const CV_16SC4: i32 = cv_make_type(CV_16S, 4);

/// `CV_32SC1`: single-channel signed 32-bit.
pub const CV_32SC1: i32 = cv_make_type(CV_32S, 1);
/// `CV_32SC2`: two-channel signed 32-bit.
pub const CV_32SC2: i32 = cv_make_type(CV_32S, 2);
/// `CV_32SC3`: three-channel signed 32-bit.
pub const CV_32SC3: i32 = cv_make_type(CV_32S, 3);
/// `CV_32SC4`: four-channel signed 32-bit.
pub const CV_32SC4: i32 = cv_make_type(CV_32S, 4);

/// `CV_32FC1`: single-channel 32-bit float.
pub const CV_32FC1: i32 = cv_make_type(CV_32F, 1);
/// `CV_32FC2`: two-channel 32-bit float.
pub const CV_32FC2: i32 = cv_make_type(CV_32F, 2);
/// `CV_32FC3`: three-channel 32-bit float.
pub const CV_32FC3: i32 = cv_make_type(CV_32F, 3);
/// `CV_32FC4`: four-channel 32-bit float.
pub const CV_32FC4: i32 = cv_make_type(CV_32F, 4);

/// `CV_64FC1`: single-channel 64-bit float.
pub const CV_64FC1: i32 = cv_make_type(CV_64F, 1);
/// `CV_64FC2`: two-channel 64-bit float.
pub const CV_64FC2: i32 = cv_make_type(CV_64F, 2);
/// `CV_64FC3`: three-channel 64-bit float.
pub const CV_64FC3: i32 = cv_make_type(CV_64F, 3);
/// `CV_64FC4`: four-channel 64-bit float.
pub const CV_64FC4: i32 = cv_make_type(CV_64F, 4);

/// `CV_16FC1`: single-channel 16-bit float.
pub const CV_16FC1: i32 = cv_make_type(CV_16F, 1);
/// `CV_16FC2`: two-channel 16-bit float.
pub const CV_16FC2: i32 = cv_make_type(CV_16F, 2);
/// `CV_16FC3`: three-channel 16-bit float.
pub const CV_16FC3: i32 = cv_make_type(CV_16F, 3);
/// `CV_16FC4`: four-channel 16-bit float.
pub const CV_16FC4: i32 = cv_make_type(CV_16F, 4);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_values_match_opencv() {
        assert_eq!(CV_8U, 0);
        assert_eq!(CV_8S, 1);
        assert_eq!(CV_16U, 2);
        assert_eq!(CV_16S, 3);
        assert_eq!(CV_32S, 4);
        assert_eq!(CV_32F, 5);
        assert_eq!(CV_64F, 6);
        assert_eq!(CV_16F, 7);
    }

    #[test]
    fn type_values_match_opencv() {
        assert_eq!(CV_8UC1, 0);
        assert_eq!(CV_8UC2, 8);
        assert_eq!(CV_8UC3, 16);
        assert_eq!(CV_8UC4, 24);
        assert_eq!(CV_32FC1, 5);
        assert_eq!(CV_32FC2, 13);
        assert_eq!(CV_32FC3, 21);
        assert_eq!(CV_32FC4, 29);
        assert_eq!(CV_64FC1, 6);
        assert_eq!(CV_64FC3, 22);
    }

    #[test]
    fn round_trip_depth_and_channels() {
        for &t in &[CV_8UC1, CV_8UC3, CV_32FC3, CV_64FC4, CV_16SC2] {
            assert_eq!(cv_make_type(cv_mat_depth(t), cv_mat_channels(t)), t);
        }
    }
}
