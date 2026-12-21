//! Common interface implemented by every FLANN index algorithm.

use opencv_core::{CvResult, Mat};

use crate::distance::FlannDistance;
use crate::params::{IndexParams, SearchParams};

/// Trait implemented by concrete FLANN index algorithms.
///
/// The dataset is a `Mat<f32>` whose rows are feature vectors; the vector
/// dimensionality is `cols * channels`.
pub trait IndexAlgorithm: Sized {
    /// Build the index over `dataset`.
    ///
    /// `params` carries the algorithm-specific construction settings, and
    /// `distance` selects the metric used at query time.
    fn build(
        dataset: &Mat<f32>,
        params: &IndexParams,
        distance: FlannDistance,
    ) -> CvResult<Self>;

    /// Number of indexed feature vectors.
    fn size(&self) -> usize;

    /// Dimensionality of each indexed feature vector.
    fn veclen(&self) -> usize;

    /// Approximate k-nearest-neighbor search.
    ///
    /// `queries` has the same dimensionality as the dataset. `indices` and
    /// `dists` are `N x knn` single-channel matrices; unused slots are filled
    /// with index `-1` and infinite distance.
    fn knn_search(
        &self,
        queries: &Mat<f32>,
        indices: &mut Mat<i32>,
        dists: &mut Mat<f32>,
        knn: usize,
        params: &SearchParams,
    );

    /// Radius search: all neighbors within `radius`, capped at `max_results`
    /// per query. Output matrices follow the same layout as [`knn_search`].
    ///
    /// [`knn_search`]: IndexAlgorithm::knn_search
    fn radius_search(
        &self,
        queries: &Mat<f32>,
        indices: &mut Mat<i32>,
        dists: &mut Mat<f32>,
        radius: f32,
        max_results: usize,
        params: &SearchParams,
    );
}
