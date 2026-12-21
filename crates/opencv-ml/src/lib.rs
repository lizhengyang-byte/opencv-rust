//! # opencv-ml
//!
//! Pure-Rust port of OpenCV's `ml` module.
//!
//! This crate reproduces the class/function names, argument order, defaults and
//! numeric constants of the corresponding OpenCV 4.x algorithms:
//!
//! * [`kmeans`] — Lloyd's algorithm with random and k-means++ initialization
//! * [`KNearest`] — brute-force k-nearest neighbours
//! * [`NormalBayesClassifier`] — Gaussian normal Bayes classifier
//! * [`SVM`] — SMO-trained support vector machine (linear / RBF and other kernels)
//! * [`LogisticRegression`] — batch and mini-batch gradient descent
//! * [`DTrees`] / [`RTrees`] — CART decision trees and random forests
//!
//! Common interfaces live in [`statmodel`]: the [`StatModel`] trait and the
//! [`TrainData`] container.

#![warn(missing_docs)]

pub mod kmeans;
pub mod knn;
pub mod lr;
pub mod nbayes;
pub mod statmodel;
pub mod svm;
pub mod tree;

pub use kmeans::{kmeans, KmeansFlags};
pub use knn::{knn_types, KNearest};
pub use lr::{LogisticRegression, LogisticRegressionMethods, LogisticRegressionRegKinds};
pub use nbayes::NormalBayesClassifier;
pub use statmodel::{StatModel, TrainData, COL_SAMPLE, COMPRESSED_INPUT, PREPROCESSED_INPUT, RAW_OUTPUT, ROW_SAMPLE, UPDATE_MODEL};
pub use svm::{SVM, SvmKernelTypes, SvmParamTypes, SvmTypes};
pub use tree::{DTrees, DTreesFlags, RTrees, TreeParams};

#[cfg(test)]
mod tests {
    use super::*;
    use opencv_core::{Mat, TermCriteria};

    fn blob(center: (f32, f32), n: usize, label: f32, samples: &mut Vec<f32>, labels: &mut Vec<f32>) {
        // Deterministic pseudo-random offsets around the center.
        let mut rng = 12345u64;
        for _ in 0..n {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let o1 = ((rng >> 33) as f32 / u32::MAX as f32 - 0.5) * 1.0;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let o2 = ((rng >> 33) as f32 / u32::MAX as f32 - 0.5) * 1.0;
            samples.push(center.0 + o1);
            samples.push(center.1 + o2);
            labels.push(label);
        }
    }

    fn make_data(a: (f32, f32), b: (f32, f32), n: usize) -> TrainData {
        let mut samples = Vec::new();
        let mut labels = Vec::new();
        blob(a, n, 0.0, &mut samples, &mut labels);
        blob(b, n, 1.0, &mut samples, &mut labels);
        TrainData::from_slices(&samples, n * 2, 2, &labels).unwrap()
    }

    #[test]
    fn kmeans_flags_match_opencv() {
        assert_eq!(KmeansFlags::KMEANS_RANDOM_CENTERS.as_i32(), 0);
        assert_eq!(KmeansFlags::KMEANS_USE_INITIAL_LABELS.as_i32(), 1);
        assert_eq!(KmeansFlags::KMEANS_PP_CENTERS.as_i32(), 2);
    }

    #[test]
    fn kmeans_separates_two_blobs() {
        let data = make_data((0.0, 0.0), (10.0, 10.0), 20);
        let samples = data.get_samples();
        let mut labels = Mat::<i32>::zeros(40, 1, 1);
        let mut centers = Mat::<f32>::zeros(2, 2, 1);
        let compactness = kmeans(
            samples,
            2,
            &mut labels,
            TermCriteria::eps(50, 0.01),
            5,
            KmeansFlags::KMEANS_PP_CENTERS.as_i32(),
            Some(&mut centers),
        )
        .unwrap();
        assert!(compactness >= 0.0);
        assert_eq!(centers.rows(), 2);
        // The two halves must receive different labels.
        let l0 = labels.at(0, 0, 0);
        let l1 = labels.at(20, 0, 0);
        assert_ne!(l0, l1);
        for i in 0..20 {
            assert_eq!(labels.at(i, 0, 0), l0);
        }
        for i in 20..40 {
            assert_eq!(labels.at(i, 0, 0), l1);
        }
    }

    #[test]
    fn kmeans_random_centers_separates_blobs() {
        let data = make_data((0.0, 0.0), (10.0, 10.0), 20);
        let samples = data.get_samples();
        let mut labels = Mat::<i32>::zeros(40, 1, 1);
        let compactness = kmeans(
            samples,
            2,
            &mut labels,
            TermCriteria::eps(50, 0.01),
            5,
            KmeansFlags::KMEANS_RANDOM_CENTERS.as_i32(),
            None,
        )
        .unwrap();
        assert!(compactness >= 0.0);
        let l0 = labels.at(0, 0, 0);
        let l1 = labels.at(20, 0, 0);
        assert_ne!(l0, l1);
        for i in 0..20 {
            assert_eq!(labels.at(i, 0, 0), l0);
        }
    }

    #[test]
    fn knn_classifies_blobs() {
        let data = make_data((0.0, 0.0), (10.0, 10.0), 25);
        let mut knn = KNearest::create();
        knn.train(&data, 0).unwrap();
        let mut results = Mat::<f32>::zeros(50, 1, 1);
        knn.predict(data.get_samples(), &mut results, 0).unwrap();
        let mut correct = 0;
        for i in 0..50 {
            if results.at(i, 0, 0) == data.responses_i32()[i] as f32 {
                correct += 1;
            }
        }
        assert!(correct >= 48, "only {correct}/50 correct");

        let mut nr = Mat::<f32>::zeros(1, 3, 1);
        let mut dist = Mat::<f32>::zeros(1, 3, 1);
        let first = data.get_samples().row(0).unwrap();
        knn.find_nearest(&first, 3, None, Some(&mut nr), Some(&mut dist))
            .unwrap();
        assert_eq!(nr.cols(), 3);
        assert!(dist.at(0, 0, 0) <= dist.at(0, 2, 0));
    }

    #[test]
    fn nbayes_classifies_blobs() {
        let data = make_data((0.0, 0.0), (10.0, 10.0), 25);
        let mut nb = NormalBayesClassifier::create();
        nb.train(&data, 0).unwrap();
        let mut results = Mat::<f32>::zeros(50, 1, 1);
        nb.predict(data.get_samples(), Some(&mut results), 0).unwrap();
        let mut correct = 0;
        for i in 0..50 {
            if results.at(i, 0, 0) == data.responses_i32()[i] as f32 {
                correct += 1;
            }
        }
        assert!(correct >= 45, "only {correct}/50 correct");
    }

    #[test]
    fn svm_enums_match_opencv() {
        assert_eq!(SvmTypes::C_SVC.as_i32(), 100);
        assert_eq!(SvmTypes::NU_SVC.as_i32(), 101);
        assert_eq!(SvmTypes::ONE_CLASS.as_i32(), 102);
        assert_eq!(SvmTypes::EPS_SVR.as_i32(), 103);
        assert_eq!(SvmTypes::NU_SVR.as_i32(), 104);
        assert_eq!(SvmKernelTypes::CUSTOM.as_i32(), -1);
        assert_eq!(SvmKernelTypes::LINEAR.as_i32(), 0);
        assert_eq!(SvmKernelTypes::POLY.as_i32(), 1);
        assert_eq!(SvmKernelTypes::RBF.as_i32(), 2);
        assert_eq!(SvmKernelTypes::SIGMOID.as_i32(), 3);
        assert_eq!(SvmKernelTypes::CHI2.as_i32(), 4);
        assert_eq!(SvmKernelTypes::INTER.as_i32(), 5);
        assert_eq!(SvmParamTypes::C.as_i32(), 0);
        assert_eq!(SvmParamTypes::GAMMA.as_i32(), 1);
        assert_eq!(SvmParamTypes::P.as_i32(), 2);
        assert_eq!(SvmParamTypes::NU.as_i32(), 3);
        assert_eq!(SvmParamTypes::COEF.as_i32(), 4);
        assert_eq!(SvmParamTypes::DEGREE.as_i32(), 5);
    }

    #[test]
    fn svm_linear_separates_blobs() {
        let data = make_data((-3.0, 0.0), (3.0, 0.0), 20);
        let mut svm = SVM::create();
        svm.set_kernel(SvmKernelTypes::LINEAR);
        svm.set_c(10.0);
        svm.train(&data, 0).unwrap();
        let sv = svm.get_support_vectors().unwrap();
        assert!(sv.rows() > 0);

        let mut results = Mat::<f32>::zeros(40, 1, 1);
        svm.predict(data.get_samples(), Some(&mut results), 0).unwrap();
        let mut correct = 0;
        for i in 0..40 {
            if results.at(i, 0, 0) == data.responses_i32()[i] as f32 {
                correct += 1;
            }
        }
        assert!(correct >= 38, "only {correct}/40 correct");

        let first = data.get_samples().row(0).unwrap();
        let scores = svm.decision_function(first.as_slice()).unwrap();
        assert_eq!(scores.len(), 2);
    }

    #[test]
    fn svm_rbf_separates_blobs() {
        let data = make_data((-3.0, 0.0), (3.0, 0.0), 20);
        let mut svm = SVM::create();
        svm.set_kernel(SvmKernelTypes::RBF);
        svm.set_gamma(0.5);
        svm.set_c(10.0);
        svm.train(&data, 0).unwrap();
        let mut results = Mat::<f32>::zeros(40, 1, 1);
        svm.predict(data.get_samples(), Some(&mut results), 0).unwrap();
        let mut correct = 0;
        for i in 0..40 {
            if results.at(i, 0, 0) == data.responses_i32()[i] as f32 {
                correct += 1;
            }
        }
        assert!(correct >= 38, "only {correct}/40 correct");
    }

    #[test]
    fn lr_enums_match_opencv() {
        assert_eq!(LogisticRegressionMethods::BATCH.as_i32(), 0);
        assert_eq!(LogisticRegressionMethods::MINI_BATCH.as_i32(), 1);
        assert_eq!(LogisticRegressionRegKinds::REG_DISABLE.as_i32(), -1);
        assert_eq!(LogisticRegressionRegKinds::REG_L1.as_i32(), 0);
        assert_eq!(LogisticRegressionRegKinds::REG_L2.as_i32(), 1);
    }

    #[test]
    fn lr_classifies_blobs() {
        let data = make_data((-3.0, 0.0), (3.0, 0.0), 25);
        let mut lr = LogisticRegression::create();
        lr.set_learning_rate(0.1);
        lr.set_iterations(300);
        lr.train(&data, 0).unwrap();
        assert_eq!(lr.get_learnt_thetas().cols(), 3);
        let mut results = Mat::<f32>::zeros(50, 1, 1);
        lr.predict(data.get_samples(), Some(&mut results), 0).unwrap();
        let mut correct = 0;
        for i in 0..50 {
            if results.at(i, 0, 0) == data.responses_i32()[i] as f32 {
                correct += 1;
            }
        }
        assert!(correct >= 45, "only {correct}/50 correct");
    }

    #[test]
    fn tree_flags_match_opencv() {
        assert_eq!(DTreesFlags::PREDICT_AUTO.as_i32(), 0);
        assert_eq!(DTreesFlags::PREDICT_SUM.as_i32(), 256);
        assert_eq!(DTreesFlags::PREDICT_MAX_VOTE.as_i32(), 512);
        assert_eq!(DTreesFlags::PREDICT_MASK.as_i32(), 768);
    }

    #[test]
    fn dtree_classifies_blobs() {
        let data = make_data((0.0, 0.0), (10.0, 10.0), 25);
        let mut tree = DTrees::create();
        tree.set_min_sample_count(2);
        tree.train(&data, 0).unwrap();
        let mut results = Mat::<f32>::zeros(50, 1, 1);
        tree.predict(data.get_samples(), Some(&mut results), DTreesFlags::PREDICT_MAX_VOTE.as_i32())
            .unwrap();
        let mut correct = 0;
        for i in 0..50 {
            if results.at(i, 0, 0) == data.responses_i32()[i] as f32 {
                correct += 1;
            }
        }
        assert!(correct >= 45, "only {correct}/50 correct");
    }

    #[test]
    fn rtrees_classify_blobs() {
        let data = make_data((0.0, 0.0), (10.0, 10.0), 25);
        let mut forest = RTrees::create();
        forest.set_n_estimators(10);
        forest.set_min_sample_count(2);
        forest.train(&data, 0).unwrap();
        let mut results = Mat::<f32>::zeros(50, 1, 1);
        forest.predict(data.get_samples(), Some(&mut results), 0).unwrap();
        let mut correct = 0;
        for i in 0..50 {
            if results.at(i, 0, 0) == data.responses_i32()[i] as f32 {
                correct += 1;
            }
        }
        assert!(correct >= 45, "only {correct}/50 correct");
    }

    #[test]
    fn save_load_roundtrip_knn() {
        let data = make_data((0.0, 0.0), (10.0, 10.0), 10);
        let mut knn = KNearest::create();
        knn.train(&data, 0).unwrap();
        let path = "/tmp/opencv-ml-knn-test.yml";
        knn.save(path).unwrap();
        let mut restored = KNearest::create();
        restored.load(path).unwrap();
        assert_eq!(restored.get_sample_count(), 20);
        let first = data.get_samples().row(0).unwrap();
        let a = knn.find_nearest(&first, 3, None, None, None).unwrap();
        let b = restored.find_nearest(&first, 3, None, None, None).unwrap();
        assert_eq!(a, b);
    }
}
