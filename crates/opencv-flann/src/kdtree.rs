//! Randomized KD-tree forest, ported from FLANN `kdtree_single_index.h`.
//!
//! Each tree is built by recursively splitting the point set at the median of
//! the dimension with the largest spread. A forest of `trees` independently
//! built trees is searched best-bin-first under a `checks` leaf-visit budget.

use std::collections::BinaryHeap;
use std::cmp::Reverse;

use opencv_core::Mat;

use crate::common::{prepare_output, validate_queries, NeighborSet, OwnedDataset, RadiusSet, Rng};
use crate::distance::distance;
use crate::params::{IndexParams, SearchParams};
use crate::algorithm::IndexAlgorithm;
use crate::FlannDistance;

/// Maximum number of vectors stored in a leaf before a split is forced.
const LEAF_SIZE: usize = 1;

#[derive(Debug, Clone)]
struct Node {
    left: i32,
    right: i32,
    #[allow(dead_code)]
    split_dim: i32,
    #[allow(dead_code)]
    split_val: f32,
    bbox_min: Vec<f32>,
    bbox_max: Vec<f32>,
    indices: Vec<u32>,
}

impl Node {
    fn is_leaf(&self) -> bool {
        self.left < 0
    }
}

struct Tree {
    nodes: Vec<Node>,
    root: i32,
}

/// Randomized KD-tree approximate nearest-neighbor index.
pub struct KDTreeIndex {
    trees: Vec<Tree>,
    dataset: OwnedDataset,
    distance: FlannDistance,
}

impl Tree {
    /// Recursively partition `idx` into a tree node, appending to `nodes`.
    fn build(
        nodes: &mut Vec<Node>,
        dataset: &OwnedDataset,
        mut idx: Vec<u32>,
        rng: &mut Rng,
    ) -> i32 {
        let dim = dataset.dim;
        let mut bbox_min = vec![f32::INFINITY; dim];
        let mut bbox_max = vec![f32::NEG_INFINITY; dim];
        for &i in &idx {
            let row = dataset.row(i as usize);
            for d in 0..dim {
                bbox_min[d] = bbox_min[d].min(row[d]);
                bbox_max[d] = bbox_max[d].max(row[d]);
            }
        }

        // Leaf: too few points to split further.
        if idx.len() <= LEAF_SIZE {
            let id = nodes.len() as i32;
            nodes.push(Node {
                left: -1,
                right: -1,
                split_dim: -1,
                split_val: 0.0,
                bbox_min,
                bbox_max,
                indices: idx,
            });
            return id;
        }

        // Choose the split dimension: largest spread, with a randomized tie
        // break so trees in the forest differ from one another.
        let mut ranges: Vec<(f32, usize)> = (0..dim)
            .map(|d| (bbox_max[d] - bbox_min[d], d))
            .collect();
        ranges.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let split_dim = if ranges.len() > 1 && rng.below(4) == 0 {
            ranges[rng.below(ranges.len())].1
        } else {
            ranges[0].1
        };

        idx.sort_by(|a, b| {
            dataset.row(*a as usize)[split_dim]
                .partial_cmp(&dataset.row(*b as usize)[split_dim])
                .unwrap()
        });
        let mid = idx.len() / 2;
        let split_val = dataset.row(idx[mid] as usize)[split_dim];

        let left_idx: Vec<u32> = idx[..mid].to_vec();
        let right_idx: Vec<u32> = idx[mid..].to_vec();

        // Degenerate split (all values equal on the chosen dimension): leaf.
        if left_idx.is_empty() || right_idx.is_empty() {
            let id = nodes.len() as i32;
            nodes.push(Node {
                left: -1,
                right: -1,
                split_dim: split_dim as i32,
                split_val,
                bbox_min,
                bbox_max,
                indices: idx,
            });
            return id;
        }

        let left = Self::build(nodes, dataset, left_idx, rng);
        let right = Self::build(nodes, dataset, right_idx, rng);
        let id = nodes.len() as i32;
        nodes.push(Node {
            left,
            right,
            split_dim: split_dim as i32,
            split_val,
            bbox_min,
            bbox_max,
            indices: Vec::new(),
        });
        id
    }
}

/// L2 penetration distance from `q` to a bounding box, used as a best-bin
/// bound independent of the query metric.
fn box_distance(q: &[f32], min: &[f32], max: &[f32]) -> f32 {
    let mut s = 0.0;
    for d in 0..q.len() {
        let dq = if q[d] < min[d] {
            min[d] - q[d]
        } else if q[d] > max[d] {
            q[d] - max[d]
        } else {
            0.0
        };
        s += dq * dq;
    }
    s.sqrt()
}

/// Heap entry: `(bound distance, tree index, local node id)`.
#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    dist: f32,
    tree: usize,
    node: i32,
}

impl Eq for HeapEntry {}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.tree == other.tree && self.node == other.node
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then(self.tree.cmp(&other.tree))
            .then(self.node.cmp(&other.node))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl KDTreeIndex {
    /// Shared best-bin-first traversal; each candidate is handed to `on_candidate`.
    fn traverse<F>(&self, query: &[f32], params: &SearchParams, mut on_candidate: F)
    where
        F: FnMut(f32, i32),
    {
        let unlimited = params.checks <= 0;
        let budget = params.checks.max(0) as usize;
        let mut visited = 0usize;
        let mut heap: BinaryHeap<Reverse<HeapEntry>> = BinaryHeap::new();

        for (t, tree) in self.trees.iter().enumerate() {
            heap.push(Reverse(HeapEntry {
                dist: 0.0,
                tree: t,
                node: tree.root,
            }));
        }

        while let Some(Reverse(HeapEntry {
            tree: t,
            node: node_id,
            ..
        })) = heap.pop()
        {
            if !unlimited && visited >= budget {
                break;
            }
            let node = &self.trees[t].nodes[node_id as usize];
            if node.is_leaf() {
                visited += 1;
                for &i in &node.indices {
                    let d = distance(query, self.dataset.row(i as usize), self.distance);
                    on_candidate(d, i as i32);
                }
            } else {
                let left = &self.trees[t].nodes[node.left as usize];
                let right = &self.trees[t].nodes[node.right as usize];
                let ld = box_distance(query, &left.bbox_min, &left.bbox_max);
                let rd = box_distance(query, &right.bbox_min, &right.bbox_max);
                heap.push(Reverse(HeapEntry {
                    dist: ld,
                    tree: t,
                    node: node.left,
                }));
                heap.push(Reverse(HeapEntry {
                    dist: rd,
                    tree: t,
                    node: node.right,
                }));
            }
        }
    }
}

impl IndexAlgorithm for KDTreeIndex {
    fn build(
        dataset: &Mat<f32>,
        params: &IndexParams,
        distance: FlannDistance,
    ) -> opencv_core::CvResult<Self> {
        let owned = OwnedDataset::from_mat(dataset)?;
        let tree_count = params.trees.max(1);
        let mut trees = Vec::with_capacity(tree_count);
        for t in 0..tree_count {
            let mut rng = Rng(0x9E37_79B7_7F4A_7C15u64.wrapping_add((t as u64) << 32).wrapping_add(owned.n as u64));
            let mut nodes = Vec::new();
            let idx: Vec<u32> = (0..owned.n as u32).collect();
            let root = Tree::build(&mut nodes, &owned, idx, &mut rng);
            trees.push(Tree { nodes, root });
        }
        Ok(Self {
            trees,
            dataset: owned,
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
            Err(e) => panic!("kdtree knn_search: {e}"),
        };
        if prepare_output(queries, knn, indices, dists).is_err() {
            panic!("kdtree knn_search: invalid output matrices");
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
            Err(e) => panic!("kdtree radius_search: {e}"),
        };
        let slots = max_results.max(1);
        if prepare_output(queries, slots, indices, dists).is_err() {
            panic!("kdtree radius_search: invalid output matrices");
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
