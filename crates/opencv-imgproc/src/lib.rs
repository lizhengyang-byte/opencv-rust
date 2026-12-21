//! # opencv-imgproc
//!
//! Image processing: color-space conversion, linear and non-linear filtering,
//! geometric transforms, morphology, thresholding, contours, moments, histograms
//! and Hough transforms.

#![warn(missing_docs)]

mod color;
mod contours;
mod drawing;
mod filter;
mod geometric;
mod hough;
mod misc;
mod moments;
mod morphology;
mod threshold;

pub use color::{cvt_color, ColorConversion};
pub use contours::{
    approx_poly_dp, arc_length, bounding_rect, connected_components, contour_area, convex_hull,
    draw_contours, find_contours, fit_ellipse, min_area_rect, Contour, ContourApproximation,
    RetrievalMode, RotatedRect,
};
pub use drawing::{circle, ellipse, fill_poly, line, polylines, rectangle, LineType};
pub use filter::{
    blur, box_filter, canny, filter_2d, gaussian_blur, get_gaussian_kernel, laplacian, median_blur,
    pyr_down, pyr_up, scharr, sobel,
};
pub use geometric::{
    get_affine_transform, get_perspective_transform, get_rotation_matrix_2d,
    invert_affine_transform, remap, resize, warp_affine, warp_perspective,
};
pub use hough::{hough_circles, hough_lines, hough_lines_p};
pub use misc::{distance_transform, flood_fill, integral, match_template, TemplateMatchMethod};
pub use moments::{contour_centroid, hu_moments, moments, Moments};
pub use morphology::{dilate, erode, get_structuring_element, morphology_ex, MorphOp, MorphShape};
pub use threshold::{
    adaptive_threshold, calc_hist, equalize_hist, threshold, AdaptiveMethod, AdaptiveThresholdType,
    ThresholdType,
};
