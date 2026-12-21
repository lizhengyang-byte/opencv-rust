//! Dispatch wrapper around the concrete FLANN index algorithms.

use opencv_core::{CvResult, Mat};

use crate::distance::FlannDistance;
use crate::kdtree::KDTreeIndex;
use crate::kmeans::KMeansIndex;
use crate::linear::LinearIndex;
use crate::params::{IndexParams, SearchParams};
use crate::algorithm::IndexAlgorithm;

/// FLANN index dispatching to the algorithm selected by [`IndexParams`].
///
/// This mirrors `cv::flann::Index`: construct once over a dataset matrix,
/// then run kNN or radius searches through the shared entry points.
pub enum Index {
    /// Exact brute-force index.
    Linear(LinearIndex),
    /// Randomized KD-tree forest.
    KDTree(KDTreeIndex),
    /// Hierarchical k-means tree.
    KMeans(KMeansIndex),
}

impl Index {
    /// Build an index over `dataset`, choosing the algorithm from
    /// [`IndexParams::algorithm`].
    pub fn new(
        dataset: &Mat<f32>,
        params: &IndexParams,
        distance: FlannDistance,
    ) -> CvResult<Self> {
        let index = match params.algorithm {
            crate::params::FlannIndexType::Linear => {
                Index::Linear(LinearIndex::build(dataset, params, distance)?)
            }
            crate::params::FlannIndexType::KDTree => {
                Index::KDTree(KDTreeIndex::build(dataset, params, distance)?)
            }
            crate::params::FlannIndexType::KMeans => {
                Index::KMeans(KMeansIndex::build(dataset, params, distance)?)
            }
        };
        Ok(index)
    }

    /// Number of indexed feature vectors.
    pub fn size(&self) -> usize {
        match self {
            Index::Linear(i) => i.size(),
            Index::KDTree(i) => i.size(),
            Index::KMeans(i) => i.size(),
        }
    }

    /// Dimensionality of each indexed feature vector.
    pub fn veclen(&self) -> usize {
        match self {
            Index::Linear(i) => i.veclen(),
            Index::KDTree(i) => i.veclen(),
            Index::KMeans(i) => i.veclen(),
        }
    }

    /// k-nearest-neighbor search over `queries`.
    ///
    /// `indices` and `dists` are `N x knn` single-channel matrices; unused
    /// slots are filled with index `-1` and infinite distance.
    pub fn knn_search(
        &self,
        queries: &Mat<f32>,
        indices: &mut Mat<i32>,
        dists: &mut Mat<f32>,
        knn: usize,
        params: &SearchParams,
    ) {
        match self {
            Index::Linear(i) => i.knn_search(queries, indices, dists, knn, params),
            Index::KDTree(i) => i.knn_search(queries, indices, dists, knn, params),
            Index::KMeans(i) => i.knn_search(queries, indices, dists, knn, params),
        }
    }

    /// Radius search over `queries`, capped at `max_results` per query.
    pub fn radius_search(
        &self,
        queries: &Mat<f32>,
        indices: &mut Mat<i32>,
        dists: &mut Mat<f32>,
        radius: f32,
        max_results: usize,
        params: &SearchParams,
    ) {
        match self {
            Index::Linear(i) => i.radius_search(queries, indices, dists, radius, max_results, params),
            Index::KDTree(i) => i.radius_search(queries, indices, dists, radius, max_results, params),
            Index::KMeans(i) => i.radius_search(queries, indices, dists, radius, max_results, params),
        }
    }
}
