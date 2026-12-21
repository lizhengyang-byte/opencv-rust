//! Hierarchical k-means tree, ported from FLANN `kmeans_index.h`.
//!
//! Every internal cluster is split into `branching` children by k-means;
//! clusters at or below the leaf size become leaves holding their vector
//! indices. Search traverses the tree best-bin-first under a `checks`
//! leaf-visit budget.

use std::collections::BinaryHeap;
use std::cmp::Reverse;

use opencv_core::Mat;

use crate::common::{prepare_output, validate_queries, NeighborSet, OwnedDataset, RadiusSet, Rng};
use crate::distance::distance;
use crate::params::{IndexParams, SearchParams};
use crate::algorithm::IndexAlgorithm;
use crate::FlannDistance;

/// Cluster size at or below which a node becomes a leaf.
const LEAF_SIZE: usize = 10;

#[derive(Debug, Clone)]
struct KMeansNode {
    centroid: Vec<f32>,
    children: Vec<i32>,
    indices: Vec<u32>,
}

impl KMeansNode {
    fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
}

/// Heap entry: `(bound distance, node id)`.
#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    dist: f32,
    node: i32,
}

impl Eq for HeapEntry {}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.node == other.node
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist.total_cmp(&other.dist).then(self.node.cmp(&other.node))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Hierarchical k-means approximate nearest-neighbor index.
pub struct KMeansIndex {
    nodes: Vec<KMeansNode>,
    root: i32,
    dataset: OwnedDataset,
    distance: FlannDistance,
}

/// Squared Euclidean distance used for clustering (independent of query metric).
fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum()
}

/// Mean of the selected vectors, returned as a fresh vector.
fn centroid_of(dataset: &OwnedDataset, idx: &[u32]) -> Vec<f32> {
    let mut c = vec![0.0; dataset.dim];
    if idx.is_empty() {
        return c;
    }
    for &i in idx {
        let row = dataset.row(i as usize);
        for d in 0..dataset.dim {
            c[d] += row[d];
        }
    }
    let inv = 1.0 / idx.len() as f32;
    for v in c.iter_mut() {
        *v *= inv;
    }
    c
}

impl KMeansIndex {
    /// Run k-means on one cluster, returning one group per non-empty child.
    fn run_kmeans(
        dataset: &OwnedDataset,
        idx: &[u32],
        k: usize,
        iterations: u32,
        rng: &mut Rng,
    ) -> Vec<Vec<u32>> {
        // Initialize centroids from k distinct dataset points.
        let mut chosen: Vec<usize> = Vec::with_capacity(k);
        while chosen.len() < k && chosen.len() < idx.len() {
            let cand = rng.below(idx.len());
            if !chosen.contains(&cand) {
                chosen.push(cand);
            }
        }
        let mut centroids: Vec<Vec<f32>> = chosen
            .iter()
            .map(|&c| dataset.row(idx[c] as usize).to_vec())
            .collect();
        let k = centroids.len();
        if k == 0 {
            return vec![idx.to_vec()];
        }

        let mut assignment: Vec<usize> = vec![0; idx.len()];
        let mut groups: Vec<Vec<u32>> = (0..k).map(|_| Vec::new()).collect();
        for _ in 0..iterations.max(1) {
            for g in groups.iter_mut() {
                g.clear();
            }
            let mut changed = false;
            for (pos, &i) in idx.iter().enumerate() {
                let row = dataset.row(i as usize);
                let mut best = 0;
                let mut best_d = f32::INFINITY;
                for (c, centroid) in centroids.iter().enumerate() {
                    let d = sq_l2(row, centroid);
                    if d < best_d {
                        best_d = d;
                        best = c;
                    }
                }
                if assignment[pos] != best {
                    changed = true;
                }
                assignment[pos] = best;
                groups[best].push(i);
            }
            // Re-seed empty groups from a random dataset point.
            for (c, group) in groups.iter_mut().enumerate() {
                if group.is_empty() {
                    let probe = idx[rng.below(idx.len())] as usize;
                    centroids[c] = dataset.row(probe).to_vec();
                } else {
                    centroids[c] = centroid_of(dataset, group);
                }
            }
            if !changed {
                break;
            }
        }

        groups.into_iter().filter(|g| !g.is_empty()).collect()
    }

    /// Recursively build one level of the tree.
    fn build_level(
        &mut self,
        idx: Vec<u32>,
        branching: usize,
        iterations: u32,
        rng: &mut Rng,
    ) -> i32 {
        let centroid = centroid_of(&self.dataset, &idx);
        let is_leaf = idx.len() <= LEAF_SIZE || branching <= 1 || idx.len() <= branching;
        if is_leaf {
            let id = self.nodes.len() as i32;
            self.nodes.push(KMeansNode {
                centroid,
                children: Vec::new(),
                indices: idx,
            });
            return id;
        }

        let k = branching.min(idx.len());
        let groups = Self::run_kmeans(&self.dataset, &idx, k, iterations, rng);
        let mut children = Vec::with_capacity(groups.len());
        for group in groups {
            let child = self.build_level(group, branching, iterations, rng);
            children.push(child);
        }

        let id = self.nodes.len() as i32;
        self.nodes.push(KMeansNode {
            centroid,
            children,
            indices: Vec::new(),
        });
        id
    }

    /// Shared best-bin-first traversal used by both kNN and radius search.
    fn traverse<F>(&self, query: &[f32], params: &SearchParams, mut on_candidate: F)
    where
        F: FnMut(f32, i32),
    {
        let unlimited = params.checks <= 0;
        let budget = params.checks.max(0) as usize;
        let mut visited = 0usize;
        let mut heap: BinaryHeap<Reverse<HeapEntry>> = BinaryHeap::new();
        heap.push(Reverse(HeapEntry {
            dist: 0.0,
            node: self.root,
        }));

        while let Some(Reverse(HeapEntry { node: node_id, .. })) = heap.pop() {
            if !unlimited && visited >= budget {
                break;
            }
            let node = &self.nodes[node_id as usize];
            if node.is_leaf() {
                visited += 1;
                for &i in &node.indices {
                    let d = distance(query, self.dataset.row(i as usize), self.distance);
                    on_candidate(d, i as i32);
                }
            } else {
                for &child in &node.children {
                    let centroid = &self.nodes[child as usize].centroid;
                    let d = distance(query, centroid, self.distance);
                    heap.push(Reverse(HeapEntry { dist: d, node: child }));
                }
            }
        }
    }
}

impl IndexAlgorithm for KMeansIndex {
    fn build(
        dataset: &Mat<f32>,
        params: &IndexParams,
        distance: FlannDistance,
    ) -> opencv_core::CvResult<Self> {
        let owned = OwnedDataset::from_mat(dataset)?;
        let branching = params.branching.max(1) as usize;
        let mut index = Self {
            nodes: Vec::new(),
            root: -1,
            dataset: owned,
            distance,
        };
        let mut rng = Rng(0x517C_C1B7_2722_0A95u64.wrapping_add(index.dataset.n as u64));
        let idx: Vec<u32> = (0..index.dataset.n as u32).collect();
        index.root = index.build_level(idx, branching, params.iterations, &mut rng);
        Ok(index)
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
            Err(e) => panic!("kmeans knn_search: {e}"),
        };
        if prepare_output(queries, knn, indices, dists).is_err() {
            panic!("kmeans knn_search: invalid output matrices");
        }
        if knn == 0 {
            return;
        }
        for q in 0..n {
            let query = &queries.as_slice()[q * queries.step()..q * queries.step() + queries.step()];
            let mut neighbors = NeighborSet::new(knn.min(self.dataset.n));
            self.traverse(query, params, |d, idx| neighbors.push(d, idx));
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
            Err(e) => panic!("kmeans radius_search: {e}"),
        };
        let slots = max_results.max(1);
        if prepare_output(queries, slots, indices, dists).is_err() {
            panic!("kmeans radius_search: invalid output matrices");
        }
        for q in 0..n {
            let query = &queries.as_slice()[q * queries.step()..q * queries.step() + queries.step()];
            let mut matched = RadiusSet::new(max_results);
            self.traverse(query, params, |d, idx| {
                if d <= radius {
                    matched.push(d, idx);
                }
            });
            for (slot, (d, idx)) in matched.into_vec().into_iter().enumerate() {
                *indices.at_mut(q, slot, 0) = idx;
                *dists.at_mut(q, slot, 0) = d;
            }
        }
    }
}
