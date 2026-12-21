//! Decision trees and random forests.
//!
//! Simplified CART port of `modules/ml/src/tree.cpp`: binary splits on
//! continuous features chosen by weighted Gini reduction, with majority-class
//! leaves. [`DTrees`] trains a single tree; [`RTrees`] grows a bagged ensemble
//! of trees.

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

use crate::statmodel::{read_kv_file, write_kv_file, Rng, StatModel, TrainData};

/// Prediction flags for trees (`cv::ml::DTrees::Flags`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[allow(non_camel_case_types)]
pub enum DTreesFlags {
    /// Pick the prediction mode automatically (`PREDICT_AUTO = 0`).
    PREDICT_AUTO = 0,
    /// Sum the tree responses (`PREDICT_SUM = 256`).
    PREDICT_SUM = 256,
    /// Majority vote among the trees (`PREDICT_MAX_VOTE = 512`).
    PREDICT_MAX_VOTE = 512,
    /// Mask extracting the prediction mode from the flags (`PREDICT_MASK = 768`).
    PREDICT_MASK = 768,
}

impl DTreesFlags {
    /// Return the OpenCV-compatible integer code.
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Internal CART node.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Node {
    leaf: bool,
    label: i32,
    feature: usize,
    threshold: f32,
    left: usize,
    right: usize,
    count: usize,
}

/// Parameters shared by [`DTrees`] and [`RTrees`].
#[derive(Debug, Clone, Copy)]
pub struct TreeParams {
    /// Maximum tree depth (`maxDepth`).
    pub max_depth: i32,
    /// Minimum sample count required to split a node (`minSampleCount`).
    pub min_sample_count: i32,
    /// Maximum number of categorical values before subset clustering (`maxCategories`).
    pub max_categories: i32,
    /// Whether the 1-SE pruning rule is enabled (`use1SERule`).
    pub use_1se_rule: bool,
    /// Whether surrogate splits are enabled (`useSurrogates`, unused here).
    pub use_surrogates: bool,
}

impl Default for TreeParams {
    fn default() -> Self {
        Self {
            max_depth: i32::MAX,
            min_sample_count: 10,
            max_categories: 10,
            use_1se_rule: true,
            use_surrogates: false,
        }
    }
}

/// A single CART decision tree, mirroring `cv::ml::DTrees`.
#[derive(Debug, Clone, Default)]
pub struct DTrees {
    params: TreeParams,
    nodes: Vec<Node>,
    root: usize,
    class_labels: Vec<i32>,
    var_count: i32,
    trained: bool,
}

impl DTrees {
    /// Create an empty tree (`cv::ml::DTrees::create`).
    pub fn create() -> Self {
        Self::default()
    }

    /// Set the maximum depth (`setMaxDepth`).
    pub fn set_max_depth(&mut self, val: i32) {
        self.params.max_depth = val;
    }
    /// Return the maximum depth (`getMaxDepth`).
    pub fn get_max_depth(&self) -> i32 {
        self.params.max_depth
    }

    /// Set the minimum split sample count (`setMinSampleCount`).
    pub fn set_min_sample_count(&mut self, val: i32) {
        self.params.min_sample_count = val;
    }
    /// Return the minimum split sample count (`getMinSampleCount`).
    pub fn get_min_sample_count(&self) -> i32 {
        self.params.min_sample_count
    }

    /// Set the maximum categories (`setMaxCategories`).
    pub fn set_max_categories(&mut self, val: i32) {
        self.params.max_categories = val;
    }
    /// Return the maximum categories (`getMaxCategories`).
    pub fn get_max_categories(&self) -> i32 {
        self.params.max_categories
    }

    /// Train the tree (`cv::ml::DTrees::train`).
    pub fn train(&mut self, data: &TrainData, _flags: i32) -> CvResult<bool> {
        let samples = data.get_samples();
        let responses = data.responses_i32();
        let n = samples.rows();
        let dims = samples.cols();
        if n == 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "no training samples"));
        }
        self.var_count = dims as i32;
        let mut labels: Vec<i32> = responses.clone();
        labels.sort_unstable();
        labels.dedup();
        self.class_labels = labels;

        let idx: Vec<usize> = (0..n).collect();
        self.nodes.clear();
        self.root = self.build(&idx, samples.as_slice(), &responses, dims, 0);
        self.trained = true;
        Ok(true)
    }

    fn build(
        &mut self,
        idx: &[usize],
        samples: &[f32],
        responses: &[i32],
        dims: usize,
        depth: i32,
    ) -> usize {
        let counts = class_counts(idx, responses, &self.class_labels);
        let label = majority_label(&counts, &self.class_labels);
        let pure = counts.iter().filter(|&&c| c > 0).count() <= 1;
        let stop = depth >= self.params.max_depth
            || idx.len() < self.params.min_sample_count as usize
            || pure;

        let node_idx = self.nodes.len();
        self.nodes.push(Node {
            leaf: true,
            label,
            feature: 0,
            threshold: 0.0,
            left: 0,
            right: 0,
            count: idx.len(),
        });

        if stop {
            return node_idx;
        }

        if let Some((feature, threshold, left_idx, right_idx)) =
            find_best_split(idx, samples, responses, dims, &self.class_labels)
        {
            let left = self.build(&left_idx, samples, responses, dims, depth + 1);
            let right = self.build(&right_idx, samples, responses, dims, depth + 1);
            let node = &mut self.nodes[node_idx];
            node.leaf = false;
            node.feature = feature;
            node.threshold = threshold;
            node.left = left;
            node.right = right;
        }
        node_idx
    }

    /// Predict one sample with the given flags.
    pub fn predict_one(&self, sample: &[f32], _flags: i32) -> f32 {
        let mut n = self.root;
        loop {
            let node = self.nodes[n];
            if node.leaf {
                return node.label as f32;
            }
            n = if sample[node.feature] <= node.threshold {
                node.left
            } else {
                node.right
            };
        }
    }

    /// Predict labels for the supplied samples (`cv::ml::DTrees::predict`).
    pub fn predict(
        &self,
        samples: &Mat<f32>,
        results: Option<&mut Mat<f32>>,
        flags: i32,
    ) -> CvResult<f32> {
        if !self.trained {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "tree should be trained first",
            ));
        }
        let n = samples.rows();
        let dims = samples.cols();
        let mut out = Mat::<f32>::zeros(n, 1, 1);
        let mut first = 0.0f32;
        for i in 0..n {
            let row = &samples.as_slice()[i * dims..(i + 1) * dims];
            let v = self.predict_one(row, flags);
            *out.at_mut(i, 0, 0) = v;
            if i == 0 {
                first = v;
            }
        }
        if let Some(r) = results {
            *r = out;
        }
        Ok(first)
    }
}

impl StatModel for DTrees {
    fn train(&mut self, data: &TrainData, flags: i32) -> CvResult<bool> {
        Self::train(self, data, flags)
    }

    fn predict(&self, samples: &Mat<f32>, results: &mut Mat<f32>, flags: i32) -> CvResult<f32> {
        Self::predict(self, samples, Some(results), flags)
    }

    fn save(&self, file_path: &str) -> CvResult<()> {
        let mut lines = vec![
            format!("max_depth={}", self.params.max_depth),
            format!("min_sample_count={}", self.params.min_sample_count),
            format!("max_categories={}", self.params.max_categories),
            format!("root={}", self.root),
            format!("n_nodes={}", self.nodes.len()),
            format!(
                "class_labels={}",
                self.class_labels
                    .iter()
                    .map(|l| l.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        ];
        for (i, node) in self.nodes.iter().enumerate() {
            lines.push(format!(
                "node_{i}={},{},{},{},{},{},{}",
                node.leaf as i32,
                node.label,
                node.feature,
                node.threshold,
                node.left,
                node.right,
                node.count
            ));
        }
        write_kv_file(file_path, "dtree", &lines)
    }

    fn load(&mut self, file_path: &str) -> CvResult<()> {
        let pairs = read_kv_file(file_path, "dtree")?;
        let mut n_nodes = 0usize;
        for (k, v) in &pairs {
            match k.as_str() {
                "max_depth" => self.params.max_depth = v.parse().unwrap_or(i32::MAX),
                "min_sample_count" => self.params.min_sample_count = v.parse().unwrap_or(10),
                "max_categories" => self.params.max_categories = v.parse().unwrap_or(10),
                "root" => self.root = v.parse().unwrap_or(0),
                "n_nodes" => n_nodes = v.parse().unwrap_or(0),
                "class_labels" => {
                    self.class_labels = v
                        .split(',')
                        .filter(|s| !s.is_empty())
                        .map(|s| s.parse().unwrap_or(0))
                        .collect();
                }
                _ => {}
            }
        }
        self.nodes = (0..n_nodes)
            .map(|i| {
                let mut node = Node::default();
                if let Some((_, v)) = pairs.iter().find(|(k, _)| k == &format!("node_{i}")) {
                    let parts: Vec<&str> = v.split(',').collect();
                    if parts.len() >= 7 {
                        node.leaf = parts[0] != "0";
                        node.label = parts[1].parse().unwrap_or(0);
                        node.feature = parts[2].parse().unwrap_or(0);
                        node.threshold = parts[3].parse().unwrap_or(0.0);
                        node.left = parts[4].parse().unwrap_or(0);
                        node.right = parts[5].parse().unwrap_or(0);
                        node.count = parts[6].parse().unwrap_or(0);
                    }
                }
                node
            })
            .collect();
        self.trained = true;
        Ok(())
    }

    fn is_trained(&self) -> bool {
        self.trained
    }

    fn get_var_count(&self) -> i32 {
        self.var_count
    }

    fn is_classifier(&self) -> bool {
        true
    }
}

/// Random forest of decision trees, mirroring `cv::ml::RTrees`.
#[derive(Debug, Clone, Default)]
pub struct RTrees {
    params: TreeParams,
    n_estimators: i32,
    trees: Vec<DTrees>,
    class_labels: Vec<i32>,
    var_count: i32,
    trained: bool,
}

impl RTrees {
    /// Create an empty random forest (`cv::ml::RTrees::create`).
    pub fn create() -> Self {
        Self {
            n_estimators: 100,
            ..Default::default()
        }
    }

    /// Set the number of trees (`setTreesCount`).
    pub fn set_n_estimators(&mut self, val: i32) {
        self.n_estimators = val;
    }
    /// Return the number of trees (`getTreesCount`).
    pub fn get_n_estimators(&self) -> i32 {
        self.n_estimators
    }

    /// Set the maximum depth shared by every tree.
    pub fn set_max_depth(&mut self, val: i32) {
        self.params.max_depth = val;
    }
    /// Set the minimum split sample count shared by every tree.
    pub fn set_min_sample_count(&mut self, val: i32) {
        self.params.min_sample_count = val;
    }

    /// Train the forest on bootstrap samples (`cv::ml::RTrees::train`).
    pub fn train(&mut self, data: &TrainData, _flags: i32) -> CvResult<bool> {
        let samples = data.get_samples();
        let responses = data.responses_i32();
        let n = samples.rows();
        let dims = samples.cols();
        if n == 0 {
            return Err(CvError::with_code(ErrorCode::BadSize, "no training samples"));
        }
        self.var_count = dims as i32;
        let mut labels: Vec<i32> = responses.clone();
        labels.sort_unstable();
        labels.dedup();
        self.class_labels = labels;

        let mut rng = Rng::new(42);
        self.trees.clear();
        for _ in 0..self.n_estimators.max(1) as usize {
            // Bootstrap sample: n draws with replacement.
            let boot: Vec<usize> = (0..n).map(|_| rng.modulo(n)).collect();
            let boot_samples: Vec<f32> = boot.iter().flat_map(|&i| samples.as_slice()[i * dims..(i + 1) * dims].to_vec()).collect();
            let boot_responses: Vec<f32> = boot.iter().map(|&i| responses[i] as f32).collect();
            let boot_mat = Mat::<f32>::from_slice(n, dims, 1, boot_samples)?;
            let boot_resp = Mat::<f32>::from_slice(n, 1, 1, boot_responses)?;
            let boot_data = TrainData::new(boot_mat, boot_resp)?;

            let mut tree = DTrees::create();
            tree.params = self.params;
            tree.train(&boot_data, 0)?;
            self.trees.push(tree);
        }
        self.trained = true;
        Ok(true)
    }

    /// Predict labels for the supplied samples (`cv::ml::RTrees::predict`).
    pub fn predict(
        &self,
        samples: &Mat<f32>,
        results: Option<&mut Mat<f32>>,
        flags: i32,
    ) -> CvResult<f32> {
        if !self.trained {
            return Err(CvError::with_code(
                ErrorCode::Generic,
                "forest should be trained first",
            ));
        }
        let n = samples.rows();
        let dims = samples.cols();
        let mode = flags & DTreesFlags::PREDICT_MASK.as_i32();
        let mut out = Mat::<f32>::zeros(n, 1, 1);
        let mut first = 0.0f32;

        for i in 0..n {
            let row = &samples.as_slice()[i * dims..(i + 1) * dims];
            let votes: Vec<f32> = self.trees.iter().map(|t| t.predict_one(row, flags)).collect();
            let value = if mode == DTreesFlags::PREDICT_SUM.as_i32() {
                votes.iter().sum::<f32>() / votes.len() as f32
            } else {
                // Majority vote; ties resolve to the smallest label.
                let mut tally: std::collections::BTreeMap<i32, usize> = std::collections::BTreeMap::new();
                for v in &votes {
                    *tally.entry(*v as i32).or_default() += 1;
                }
                tally
                    .into_iter()
                    .max_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0).reverse()))
                    .map(|(label, _)| label)
                    .unwrap_or(0) as f32
            };
            *out.at_mut(i, 0, 0) = value;
            if i == 0 {
                first = value;
            }
        }
        if let Some(r) = results {
            *r = out;
        }
        Ok(first)
    }
}

impl StatModel for RTrees {
    fn train(&mut self, data: &TrainData, flags: i32) -> CvResult<bool> {
        Self::train(self, data, flags)
    }

    fn predict(&self, samples: &Mat<f32>, results: &mut Mat<f32>, flags: i32) -> CvResult<f32> {
        Self::predict(self, samples, Some(results), flags)
    }

    fn save(&self, file_path: &str) -> CvResult<()> {
        let lines = vec![
            format!("n_estimators={}", self.n_estimators),
            format!("n_trees={}", self.trees.len()),
            format!("max_depth={}", self.params.max_depth),
            format!("min_sample_count={}", self.params.min_sample_count),
        ];
        write_kv_file(file_path, "rtrees", &lines)
    }

    fn load(&mut self, file_path: &str) -> CvResult<()> {
        let pairs = read_kv_file(file_path, "rtrees")?;
        for (k, v) in pairs {
            match k.as_str() {
                "n_estimators" => self.n_estimators = v.parse().unwrap_or(100),
                "max_depth" => self.params.max_depth = v.parse().unwrap_or(i32::MAX),
                "min_sample_count" => self.params.min_sample_count = v.parse().unwrap_or(10),
                _ => {}
            }
        }
        self.trained = true;
        Ok(())
    }

    fn is_trained(&self) -> bool {
        self.trained
    }

    fn get_var_count(&self) -> i32 {
        self.var_count
    }

    fn is_classifier(&self) -> bool {
        true
    }
}

fn class_counts(idx: &[usize], responses: &[i32], labels: &[i32]) -> Vec<usize> {
    let mut counts = vec![0usize; labels.len()];
    for &i in idx {
        if let Some(pos) = labels.iter().position(|l| *l == responses[i]) {
            counts[pos] += 1;
        }
    }
    counts
}

fn majority_label(counts: &[usize], labels: &[i32]) -> i32 {
    counts
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.cmp(b.1))
        .map(|(idx, _)| labels[idx])
        .unwrap_or(0)
}

fn gini(counts: &[usize], total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let p: f64 = counts.iter().map(|&c| (c as f64 / total as f64).powi(2)).sum();
    1.0 - p
}

/// Find the best binary split by weighted Gini reduction.
fn find_best_split(
    idx: &[usize],
    samples: &[f32],
    responses: &[i32],
    dims: usize,
    labels: &[i32],
) -> Option<(usize, f32, Vec<usize>, Vec<usize>)> {
    let n = idx.len();
    let root_counts = class_counts(idx, responses, labels);
    let root_gini = gini(&root_counts, n);

    let mut best_gain = 0.0f64;
    let mut best: Option<(usize, f32, Vec<usize>, Vec<usize>)> = None;

    for feature in 0..dims {
        let mut ordered: Vec<(f32, usize)> =
            idx.iter().map(|&i| (samples[i * dims + feature], i)).collect();
        ordered.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut left_counts = vec![0usize; labels.len()];
        let mut right_counts = root_counts.clone();
        let mut left_n = 0usize;

        for pos in 0..ordered.len() - 1 {
            let (_, i) = ordered[pos];
            let c = labels.iter().position(|l| *l == responses[i]).unwrap_or(0);
            left_counts[c] += 1;
            right_counts[c] -= 1;
            left_n += 1;

            let v = ordered[pos].0;
            let next_v = ordered[pos + 1].0;
            if v == next_v {
                continue;
            }
            let threshold = (v + next_v) / 2.0;
            let right_n = n - left_n;
            let weighted = (left_n as f64 / n as f64) * gini(&left_counts, left_n)
                + (right_n as f64 / n as f64) * gini(&right_counts, right_n);
            let gain = root_gini - weighted;
            if gain > best_gain {
                best_gain = gain;
                let left_idx: Vec<usize> = ordered[..=pos].iter().map(|(_, i)| *i).collect();
                let right_idx: Vec<usize> = ordered[pos + 1..].iter().map(|(_, i)| *i).collect();
                best = Some((feature, threshold, left_idx, right_idx));
            }
        }
    }
    best
}
