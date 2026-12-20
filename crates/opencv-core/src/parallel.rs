//! Parallelism abstraction, corresponding to OpenCV `parallel_for_` / `cv::setNumThreads`.
//!
//! First version backed by `rayon`, with a reserved interface for a self-built
//! work-stealing pool (see P3 §8).

use rayon::prelude::*;
use std::ops::Range;
use std::sync::atomic::{AtomicI32, Ordering};

static NUM_THREADS: AtomicI32 = AtomicI32::new(0); // 0 = default (CPU core count)

/// Set the number of parallel threads, corresponding to `cv::setNumThreads`. `0` means default.
pub fn set_num_threads(n: i32) {
    NUM_THREADS.store(n.max(0), Ordering::SeqCst);
}

/// Get the current number of parallel threads, corresponding to `cv::getNumThreads`.
pub fn get_num_threads() -> i32 {
    let n = NUM_THREADS.load(Ordering::SeqCst);
    if n > 0 {
        n
    } else {
        rayon::current_num_threads() as i32
    }
}

/// Parallel for, corresponding to OpenCV `parallel_for_(range, functor)`.
///
/// `f` is invoked (in parallel where possible) over a number of sub-ranges.
pub fn parallel_for_<F>(range: Range<usize>, f: F)
where
    F: Fn(Range<usize>) + Sync + Send,
{
    if range.is_empty() {
        return;
    }
    let n = range.len();
    let threads = get_num_threads().max(1) as usize;
    // Ceiling division into chunks, guaranteeing at least one chunk.
    let chunk = n.div_ceil(threads).max(1);

    (range.start..range.end)
        .into_par_iter()
        .chunks(chunk)
        .for_each(|sub| {
            let s = sub[0];
            let e = sub[sub.len() - 1] + 1;
            f(s..e);
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn covers_entire_range() {
        let seen = Mutex::new(vec![false; 100]);
        parallel_for_(0..100, |r| {
            let mut g = seen.lock().unwrap();
            for i in r {
                g[i] = true;
            }
        });
        assert!(seen.lock().unwrap().iter().all(|&b| b));
    }

    #[test]
    fn empty_range_is_noop() {
        parallel_for_(5..5, |_r| panic!("should not be called"));
    }
}
