//! Exact brute-force linear index.

use opencv_core::Mat;

use crate::common::{validate_queries, NeighborSet, OwnedDataset, RadiusSet, prepare_output};
use crate::distance::distance;
use crate::params::{IndexParams, SearchParams};
use crate::algorithm::IndexAlgorithm;
use crate::FlannDistance;

/// Exact nearest-neighbor index that scans every dataset row for each query.
///
/// This corresponds to FLANN's `LinearIndex`; it is the reference algorithm
/// against which the approximate trees are compared.
pub struct LinearIndex {
    dataset: OwnedDataset,
    distance: FlannDistance,
}

impl IndexAlgorithm for LinearIndex {
    fn build(
        dataset: &Mat<f32>,
        _params: &IndexParams,
        distance: FlannDistance,
    ) -> opencv_core::CvResult<Self> {
        Ok(Self {
            dataset: OwnedDataset::from_mat(dataset)?,
            distance,
        })
    }

    #[inline]
    fn size(&self) -> usize {
        self.dataset.n
    }

    #[inline]
    fn veclen(&self) -> usize {
        self.dataset.dim
    }

    fn knn_search(
        &self,
        queries: &Mat<f32>,
        indices: &mut Mat<i32>,
        dists: &mut Mat<f32>,
        knn: usize,
        params: &SearchParams,
    ) {
        let n = match validate_queries(self.dataset.dim, queries) {
            Ok(n) => n,
            Err(e) => panic!("linear knn_search: {e}"),
        };
        if prepare_output(queries, knn, indices, dists).is_err() {
            panic!("linear knn_search: invalid output matrices");
        }
        if knn == 0 {
            return;
        }
        for q in 0..n {
            let query = &queries.as_slice()[q * queries.step()..q * queries.step() + queries.step()];
            let mut neighbors = NeighborSet::new(knn.min(self.dataset.n));
            for i in 0..self.dataset.n {
                let d = distance(query, self.dataset.row(i), self.distance);
                neighbors.push(d, i as i32);
            }
            for (slot, (d, idx)) in neighbors.into_vec(params.sorted).into_iter().enumerate() {
                *indices.at_mut(q, slot, 0) = idx;
                *dists.at_mut(q, slot, 0) = d;
            }
        }
    }

    fn radius_search(
        &self,
        queries: &Mat<f32>,
        indices: &mut Mat<i32>,
        dists: &mut Mat<f32>,
        radius: f32,
        max_results: usize,
        params: &SearchParams,
    ) {
        let n = match validate_queries(self.dataset.dim, queries) {
            Ok(n) => n,
            Err(e) => panic!("linear radius_search: {e}"),
        };
        let slots = max_results.max(1);
        if prepare_output(queries, slots, indices, dists).is_err() {
            panic!("linear radius_search: invalid output matrices");
        }
        let _ = params;
        for q in 0..n {
            let query = &queries.as_slice()[q * queries.step()..q * queries.step() + queries.step()];
            let mut matched = RadiusSet::new(max_results);
            for i in 0..self.dataset.n {
                let d = distance(query, self.dataset.row(i), self.distance);
                if d <= radius {
                    matched.push(d, i as i32);
                }
            }
            for (slot, (d, idx)) in matched.into_vec().into_iter().enumerate() {
                *indices.at_mut(q, slot, 0) = idx;
                *dists.at_mut(q, slot, 0) = d;
            }
        }
    }
}
