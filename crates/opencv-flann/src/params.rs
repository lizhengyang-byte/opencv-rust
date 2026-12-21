//! Index construction and search parameters, mirroring OpenCV FLANN.

/// Algorithm selected by [`IndexParams`], matching the FLANN `flann_algorithm_t`
/// codes used by `cv::flann::Index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum FlannIndexType {
    /// Brute-force linear scan.
    Linear = 0,
    /// Randomized KD-tree forest (multiple trees).
    KDTree = 1,
    /// Hierarchical k-means tree.
    KMeans = 2,
}

/// Index construction parameters.
///
/// Defaults match FLANN: `trees = 4`, `branching = 32`, `iterations = 11`,
/// `checks = 32`, `eps = 0.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexParams {
    /// Algorithm the resulting index dispatches to.
    pub algorithm: FlannIndexType,
    /// Number of randomized KD-trees in the forest (KD-tree index only).
    pub trees: usize,
    /// Branching factor of the hierarchical k-means tree (k-means index only).
    pub branching: u32,
    /// Maximum k-means iterations per split (k-means index only).
    pub iterations: u32,
    /// Default leaf-visit budget inherited by search, FLANN `checks`.
    pub checks: i32,
    /// Search precision epsilon, FLANN `eps`.
    pub eps: f32,
}

impl Default for IndexParams {
    fn default() -> Self {
        Self {
            algorithm: FlannIndexType::KDTree,
            trees: 4,
            branching: 32,
            iterations: 11,
            checks: 32,
            eps: 0.0,
        }
    }
}

/// Search parameters passed to a query, matching FLANN `SearchParams`.
///
/// Defaults: `checks = 32`, `eps = 0.0`, `sorted = true`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchParams {
    /// Maximum number of leaf nodes visited during the search. A non-positive
    /// value removes the budget (exhaustive traversal).
    pub checks: i32,
    /// Search precision epsilon; reserved for compatibility with FLANN.
    pub eps: f32,
    /// Whether the returned neighbors are sorted ascending by distance.
    pub sorted: bool,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            checks: 32,
            eps: 0.0,
            sorted: true,
        }
    }
}
