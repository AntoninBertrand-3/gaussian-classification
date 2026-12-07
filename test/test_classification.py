import unittest

import numpy as np

from gaussian_classification.classification import (classification_metrics, fit_gamma_dispersion,
                                                     predict_gamma_dispersion, predict_nearest_center,
                                                     stratified_folds)


class TestClassification(unittest.TestCase):
    def test_stratified_folds(self):
        labels = np.repeat([0, 1, 2], [10, 7, 13])
        folds = stratified_folds(labels, 5, seed=0)
        for c in range(3):
            counts = np.bincount(folds[labels == c], minlength=5)
            self.assertLessEqual(counts.max() - counts.min(), 1)
        np.testing.assert_array_equal(folds, stratified_folds(labels, 5, seed=0))

    def test_predict_nearest_center_is_center_first(self):
        # A directed "divergence" that only looks at the first argument's mean.
        dist2 = lambda m0, S0, m1, S1: float(np.sum((m0 - 1.0)**2))
        centers = [(np.zeros(2), np.eye(2)), (np.ones(2), np.eye(2))]
        pred, d2 = predict_nearest_center(np.zeros((3, 2)), np.repeat(np.eye(2)[None], 3, axis=0),
                                          centers, dist2)
        np.testing.assert_array_equal(pred, [1, 1, 1])
        self.assertEqual(d2.shape, (3, 2))

    def test_metrics(self):
        labels = np.array([0, 0, 1, 1, 2])
        pred = np.array([0, 1, 1, 1, 0])
        m = classification_metrics(labels, pred, 3)
        self.assertAlmostEqual(m["accuracy"], 0.6)
        np.testing.assert_allclose(m["recall"], [0.5, 1.0, 0.0])
        # F1: class 0: 2/(2+2) = 0.5, class 1: 4/(2+3) = 0.8, class 2: 0.
        self.assertAlmostEqual(m["macro_f1"], (0.5 + 0.8 + 0.0) / 3)
        self.assertEqual(m["confusion"], [[1, 1, 0], [0, 2, 0], [1, 0, 0]])


    def test_gamma_dispersion_recovers_parameters_and_prefers_spread_class(self):
        rng = np.random.default_rng(0)
        labels = np.repeat([0, 1], [4000, 4000])
        d2 = np.where(labels == 0, rng.gamma(50, 2.0, 8000), rng.gamma(50, 4.0, 8000))
        params = fit_gamma_dispersion(d2, labels, 2)
        np.testing.assert_allclose(params[:, :2], [[50, 2.0], [50, 4.0]], rtol=0.05)
        np.testing.assert_allclose(params[:, 2], np.log([0.5, 0.5]))
        # A sample at squared divergence 150 from both centers belongs to the spread class 1
        # (its typical d2 is 200, class 0's is 100); nearest center would tie.
        self.assertEqual(predict_gamma_dispersion(np.array([[150.0, 150.0]]), params)[0], 1)

    def test_gamma_dispersion_rejects_nonpositive(self):
        with self.assertRaises(ValueError):
            fit_gamma_dispersion(np.array([1.0, 0.0, 2.0, 3.0]), np.array([0, 0, 1, 1]), 2)


if __name__ == "__main__":
    unittest.main()
