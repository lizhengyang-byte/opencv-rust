//! # opencv-flann
//!
//! Pure-Rust port of the OpenCV `flann` module: fast approximate nearest
//! neighbor search over row-major `Mat<f32>` feature vectors.
//!
//! ## Algorithms
//!
//! * [`LinearIndex`] \u2014 exact brute-force kNN and radius scan over every row;
//! * [`KDTreeIndex`] \u2014 a randomized KD-tree forest (median splits, multiple
//!   trees), best-bin-first kNN and radius search;
//! * [`KMeansIndex`] \u2014 a hierarchical k-means tree (configurable branching
//!   and iteration count), best-bin-first kNN and radius search.
//!
//! The [`Index`] wrapper selects an algorithm from [`IndexParams`] and exposes
//! the shared `knn_search` / `radius_search` entry points used by
//! `cv::flann::Index`.
//!
//! ## Example
//!
//! ```no_run
//! use opencv_core::Mat;
//! use opencv_flann::{FlannDistance, Index, IndexParams, SearchParams};
//!
//! # fn main() -> opencv_core::CvResult<()> {
//! let dataset = Mat::<f32>::from_slice(6, 2, 1, vec![
//!     0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
//!     9.0, 9.0, 10.0, 9.0, 9.0, 10.0,
//! ])?;
//! let queries = Mat::<f32>::from_slice(2, 2, 1, vec![0.1, 0.1, 9.5, 9.5])?;
//!
//! let params = IndexParams::default();
//! let index = Index::new(&dataset, &params, FlannDistance::Euclidean)?;
//!
//! let mut indices = Mat::<i32>::zeros(2, 2, 1);
//! let mut dists = Mat::<f32>::zeros(2, 2, 1);
//! index.knn_search(&queries, &mut indices, &mut dists, 2, &SearchParams::default());
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]

mod common;
mod distance;
mod index;
mod kdtree;
mod kmeans;
mod linear;
mod params;
mod algorithm;

pub use distance::{distance, FlannDistance};
pub use index::Index;
pub use kdtree::KDTreeIndex;
pub use kmeans::KMeansIndex;
pub use linear::LinearIndex;
pub use params::{FlannIndexType, IndexParams, SearchParams};
pub use algorithm::IndexAlgorithm;

/// Commonly used items, re-exported for convenience.
pub mod prelude {
    pub use crate::{
        FlannDistance, FlannIndexType, Index, IndexAlgorithm, IndexParams, KDTreeIndex,
        KMeansIndex, LinearIndex, SearchParams,
    };
}

#[cfg(test)]
mod fuzz {
    use super::*;
    use opencv_core::Mat;

    fn rng(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32) / (1u64 << 31) as f32
    }

    #[test]
    fn top1_matches_linear_on_clusters() {
        let mut seed = 42u64;
        let mut data = Vec::new();
        let centers = [(0.0f32, 0.0f32), (20.0, 20.0), (-20.0, 20.0)];
        for &(cx, cy) in &centers {
            for _ in 0..30 {
                data.push(cx + rng(&mut seed) * 4.0 - 2.0);
                data.push(cy + rng(&mut seed) * 4.0 - 2.0);
            }
        }
        let dataset = Mat::<f32>::from_slice(90, 2, 1, data).unwrap();

        let mut queries = Vec::new();
        for &(cx, cy) in &centers {
            queries.push(cx + 0.5);
            queries.push(cy + 0.5);
        }
        let queries = Mat::<f32>::from_slice(3, 2, 1, queries).unwrap();

        let lin = LinearIndex::build(&dataset, &IndexParams::default(), FlannDistance::Euclidean).unwrap();
        let (mut li, mut ld) = (Mat::<i32>::zeros(3, 1, 1), Mat::<f32>::zeros(3, 1, 1));
        lin.knn_search(&queries, &mut li, &mut ld, 1, &SearchParams::default());
        let expected: Vec<i32> = (0..3).map(|q| li.at(q, 0, 0)).collect();

        for algo in [FlannIndexType::KDTree, FlannIndexType::KMeans] {
            let p = IndexParams {
                algorithm: algo,
                ..IndexParams::default()
            };
            let idx = Index::new(&dataset, &p, FlannDistance::Euclidean).unwrap();
            let (mut ii, mut id) = (Mat::<i32>::zeros(3, 1, 1), Mat::<f32>::zeros(3, 1, 1));
            idx.knn_search(&queries, &mut ii, &mut id, 1, &SearchParams::default());
            let got: Vec<i32> = (0..3).map(|q| ii.at(q, 0, 0)).collect();
            assert_eq!(got, expected, "{algo:?} top1 mismatch");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv_core::Mat;

    /// Two tight clusters: vectors 0..2 near origin, 3..5 near (10, 10).
    fn dataset() -> Mat<f32> {
        Mat::<f32>::from_slice(
            6,
            2,
            1,
            vec![
                0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 9.0, 9.0, 10.0, 9.0, 9.0, 10.0,
            ],
        )
        .expect("dataset")
    }

    fn make_output(n: usize, slots: usize) -> (Mat<i32>, Mat<f32>) {
        (
            Mat::<i32>::zeros(n, slots, 1),
            Mat::<f32>::zeros(n, slots, 1),
        )
    }

    #[test]
    fn default_params_match_flann() {
        let p = IndexParams::default();
        assert_eq!(p.trees, 4);
        assert_eq!(p.branching, 32);
        assert_eq!(p.iterations, 11);
        assert_eq!(p.checks, 32);
        assert_eq!(p.eps, 0.0);

        let s = SearchParams::default();
        assert_eq!(s.checks, 32);
        assert_eq!(s.eps, 0.0);
        assert!(s.sorted);
    }

    #[test]
    fn distance_codes_match_flann() {
        assert_eq!(FlannDistance::Euclidean.as_i32(), 1);
        assert_eq!(FlannDistance::L2.as_i32(), 1);
        assert_eq!(FlannDistance::Manhattan.as_i32(), 2);
        assert_eq!(FlannDistance::Minkowski.as_i32(), 3);
        assert_eq!(FlannDistance::Max.as_i32(), 4);
        assert_eq!(FlannDistance::Hik.as_i32(), 5);
        assert_eq!(FlannDistance::Hellinger.as_i32(), 6);
        assert_eq!(FlannDistance::Cs.as_i32(), 7);
        assert_eq!(FlannDistance::Kl.as_i32(), 8);
    }

    #[test]
    fn linear_knn_exact() {
        let data = dataset();
        let queries = Mat::<f32>::from_slice(1, 2, 1, vec![0.1, 0.1]).expect("queries");
        let index = Index::new(&data, &IndexParams::default(), FlannDistance::Euclidean)
            .expect("index");
        let (mut idx, mut dist) = make_output(1, 3);
        index.knn_search(&queries, &mut idx, &mut dist, 3, &SearchParams::default());

        // Nearest three are the origin cluster: 0, 1, 2.
        let mut got: Vec<i32> = (0..3).map(|s| idx.at(0, s, 0)).collect();
        got.sort_unstable();
        assert_eq!(got, vec![0, 1, 2]);
        assert!(dist.at(0, 0, 0) < dist.at(0, 1, 0));
    }

    #[test]
    fn all_indexes_agree_on_top1() {
        let data = dataset();
        let queries = Mat::<f32>::from_slice(
            2,
            2,
            1,
            vec![0.05, 0.05, 9.9, 9.9],
        )
        .expect("queries");

        let algorithms = [
            FlannIndexType::Linear,
            FlannIndexType::KDTree,
            FlannIndexType::KMeans,
        ];
        let mut expected: Option<[i32; 2]> = None;

        for algorithm in algorithms {
            let params = IndexParams {
                algorithm,
                ..IndexParams::default()
            };
            let index = Index::new(&data, &params, FlannDistance::Euclidean).expect("index");
            let (mut idx, mut dist) = make_output(2, 1);
            index.knn_search(&queries, &mut idx, &mut dist, 1, &SearchParams::default());
            let top = [idx.at(0, 0, 0), idx.at(1, 0, 0)];
            match expected {
                None => expected = Some(top),
                Some(prev) => assert_eq!(top, prev, "mismatch for {algorithm:?}"),
            }
        }
        // First query belongs to the origin cluster, second to the far cluster.
        assert_eq!(expected, Some([0, 4]));
    }

    #[test]
    fn radius_search_filters_by_distance() {
        let data = dataset();
        let queries = Mat::<f32>::from_slice(1, 2, 1, vec![0.0, 0.0]).expect("queries");
        let index = Index::new(&data, &IndexParams::default(), FlannDistance::Euclidean)
            .expect("index");
        let (mut idx, mut dist) = make_output(1, 6);
        index.radius_search(&queries, &mut idx, &mut dist, 1.5, 6, &SearchParams::default());

        let mut matched: Vec<i32> = Vec::new();
        for s in 0..6 {
            let i = idx.at(0, s, 0);
            if i >= 0 {
                matched.push(i);
            }
        }
        matched.sort_unstable();
        // Within radius 1.5 of the origin: vectors 0, 1, 2.
        assert_eq!(matched, vec![0, 1, 2]);
    }

    #[test]
    fn index_size_and_veclen() {
        let data = dataset();
        let index = Index::new(&data, &IndexParams::default(), FlannDistance::Euclidean)
            .expect("index");
        assert_eq!(index.size(), 6);
        assert_eq!(index.veclen(), 2);
    }

    #[test]
    fn rejects_dimension_mismatch() {
        let data = dataset();
        let queries = Mat::<f32>::zeros(1, 3, 1);
        let index = Index::new(&data, &IndexParams::default(), FlannDistance::Euclidean)
            .expect("index");
        let (mut idx, mut dist) = make_output(1, 1);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            index.knn_search(&queries, &mut idx, &mut dist, 1, &SearchParams::default());
        }));
        assert!(result.is_err());
    }
}
