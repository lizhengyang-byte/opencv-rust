//! Shared validation, output-layout and neighbor-collection helpers.

use opencv_core::{CvError, CvResult, ErrorCode, Mat};

/// Number of components per feature vector stored in a row of `mat`.
#[inline]
pub fn veclen(mat: &Mat<f32>) -> usize {
    mat.cols() * mat.channels()
}

/// Validate a dataset matrix: non-empty rows, non-zero dimensionality.
pub fn validate_dataset(dataset: &Mat<f32>) -> CvResult<usize> {
    let dim = veclen(dataset);
    if dataset.rows() == 0 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "dataset must contain at least one row",
        ));
    }
    if dim == 0 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            "dataset rows must have a non-zero dimensionality",
        ));
    }
    Ok(dim)
}

/// Validate a query matrix against the dataset dimensionality.
pub fn validate_queries(dim: usize, queries: &Mat<f32>) -> CvResult<usize> {
    if veclen(queries) != dim {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            format!(
                "query dimensionality {} does not match dataset dimensionality {}",
                veclen(queries),
                dim
            ),
        ));
    }
    Ok(queries.rows())
}

/// Validate the rectangular output matrices for `queries.rows()` queries and
/// `slots` result slots per query, then clear them to the FLANN convention:
/// index `-1` and infinite distance for unused slots.
pub fn prepare_output(
    queries: &Mat<f32>,
    slots: usize,
    indices: &mut Mat<i32>,
    dists: &mut Mat<f32>,
) -> CvResult<()> {
    let n = queries.rows();
    if indices.rows() != n || indices.cols() != slots || indices.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            format!("indices must be {} x {} single-channel", n, slots),
        ));
    }
    if dists.rows() != n || dists.cols() != slots || dists.channels() != 1 {
        return Err(CvError::with_code(
            ErrorCode::BadSize,
            format!("dists must be {} x {} single-channel", n, slots),
        ));
    }
    for v in indices.as_slice_mut().iter_mut() {
        *v = -1;
    }
    for v in dists.as_slice_mut().iter_mut() {
        *v = f32::INFINITY;
    }
    Ok(())
}

/// Flattened, owned copy of the dataset rows shared by all indexes.
pub struct OwnedDataset {
    /// Row-major feature vectors, `n * dim` elements.
    pub data: Vec<f32>,
    /// Number of feature vectors.
    pub n: usize,
    /// Dimensionality of each vector.
    pub dim: usize,
}

impl OwnedDataset {
    /// Copy the dataset into owned row-major storage.
    pub fn from_mat(mat: &Mat<f32>) -> CvResult<Self> {
        let dim = validate_dataset(mat)?;
        Ok(Self {
            data: mat.as_slice().to_vec(),
            n: mat.rows(),
            dim,
        })
    }

    /// Borrow vector `i`.
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }
}

/// Deterministic xorshift64 generator, so tree construction stays reproducible.
pub struct Rng(pub u64);

impl Rng {
    /// Next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform value in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
}

/// Fixed-capacity ascending list of nearest `(distance, index)` pairs.
///
/// Keeps at most `cap` entries; the furthest candidate is evicted once the
/// set is full. Distances are stored ascending so the worst candidate is the
/// last entry.
pub struct NeighborSet {
    cap: usize,
    items: Vec<(f32, i32)>,
}

impl NeighborSet {
    /// Create an empty set holding at most `cap` neighbors.
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            items: Vec::with_capacity(cap),
        }
    }

    /// Number of neighbors currently stored.
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether the set holds no neighbors.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Insert a candidate, evicting the worst one when over capacity.
    ///
    /// Repeated submissions of the same index are merged: only the smallest
    /// distance is kept, so vectors shared by several trees do not occupy
    /// multiple result slots.
    pub fn push(&mut self, dist: f32, idx: i32) {
        if dist.is_nan() {
            return;
        }
        if let Some(pos) = self.items.iter().position(|(_, i)| *i == idx) {
            if dist < self.items[pos].0 {
                self.items[pos].0 = dist;
                self.items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            }
            return;
        }
        if let Some(worst) = self.items.last() {
            if self.items.len() == self.cap && dist >= worst.0 {
                return;
            }
        }
        let pos = self.items.partition_point(|(d, _)| *d <= dist);
        self.items.insert(pos, (dist, idx));
        if self.items.len() > self.cap {
            self.items.pop();
        }
    }

    /// Drain the neighbors, optionally sorting them ascending by distance.
    pub fn into_vec(mut self, sorted: bool) -> Vec<(f32, i32)> {
        if !sorted {
            self.items.reverse();
        }
        self.items
    }
}

/// Unbounded (capped) neighbor list used for radius search.
pub struct RadiusSet {
    cap: usize,
    items: Vec<(f32, i32)>,
}

impl RadiusSet {
    /// Create an empty set holding at most `max_results` neighbors.
    pub fn new(max_results: usize) -> Self {
        Self {
            cap: max_results,
            items: Vec::new(),
        }
    }

    /// Insert a candidate within the radius; drops the worst one beyond the cap.
    ///
    /// Repeated submissions of the same index are merged by smallest distance.
    pub fn push(&mut self, dist: f32, idx: i32) {
        if dist.is_nan() {
            return;
        }
        if let Some(pos) = self.items.iter().position(|(_, i)| *i == idx) {
            if dist < self.items[pos].0 {
                self.items[pos].0 = dist;
                self.items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            }
            return;
        }
        if self.items.len() == self.cap {
            let worst = match self.items.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()) {
                Some(w) => w.0,
                None => return,
            };
            if dist >= worst {
                return;
            }
            if let Some(pos) = self.items.iter().position(|(d, _)| *d == worst) {
                self.items.remove(pos);
            }
        }
        let pos = self.items.partition_point(|(d, _)| *d <= dist);
        self.items.insert(pos, (dist, idx));
    }

    /// Drain the neighbors, sorted ascending by distance.
    pub fn into_vec(self) -> Vec<(f32, i32)> {
        self.items
    }
}
