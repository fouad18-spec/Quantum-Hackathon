import unittest

import numpy as np

from quantum_pilot import kernel_shots as shots
from quantum_pilot import kernel_study as study


class KernelMeasurementTests(unittest.TestCase):
    def test_product_kernel_matches_full_statevector(self):
        rng = np.random.default_rng(41)
        a = rng.normal(size=(11, 8)).astype(np.float32)
        b = rng.normal(size=(13, 8)).astype(np.float32)
        for scale in study.SCALES:
            left = study.encode(a, scale, "no_cz")
            right = study.encode(b, scale, "no_cz")
            expected = study.kernel(left, right, "no_cz")
            actual = shots.product_kernel(shots.product_bloch(a, scale),
                                          shots.product_bloch(b, scale))
            np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_shot_gram_is_symmetric_and_has_known_diagonal(self):
        probability = np.array([[1, .22, 0], [.22, 1, 1], [0, 1, 1]])
        matrix = shots.measured_gram(probability, 64, np.random.default_rng(7))
        np.testing.assert_array_equal(matrix, matrix.T)
        np.testing.assert_array_equal(np.diag(matrix), np.ones(3))
        self.assertEqual(matrix[0, 2], 0)
        self.assertEqual(matrix[1, 2], 1)
        np.testing.assert_array_equal(matrix * 64, (matrix * 64).astype(int))

    def test_psd_fit_discards_negative_modes(self):
        matrix = np.array([[1.0, .9, .9], [.9, 1.0, .1], [.9, .1, 1.0]])
        eigenvalues, vectors = np.linalg.eigh(matrix)
        self.assertLess(eigenvalues[0], 0)
        fitted, truncated, mass = shots.psd_duals(matrix, np.eye(3), (.1,), rank=1)
        self.assertGreater(mass, 0)
        self.assertAlmostEqual(np.linalg.norm(vectors[:, 0] @ fitted[.1]), 0)
        self.assertAlmostEqual(np.linalg.norm(vectors[:, :2].T @ truncated[.1]), 0)

    def test_full_landmark_basis_matches_dense_ridge(self):
        features = np.random.default_rng(22).normal(size=(8, 4))
        matrix = features @ features.T
        targets = np.eye(4)[np.arange(len(matrix)) % 4]
        dense, _, _ = shots.psd_duals(matrix, targets, (.1,), rank=8)
        landmark = shots.landmark_duals(matrix, matrix, targets, (.1,), rank=8)
        np.testing.assert_allclose(matrix @ dense[.1], matrix @ landmark[.1], atol=1e-12)

    def test_pair_counts_include_validation_only_for_tuning(self):
        counts = shots.pair_counts(train_size=4, test_size=7, landmarks=2, validation_size=3)
        self.assertEqual(counts, {"exact_train": 28, "shot_train_psd": 34,
                                  "shot_train_landmark": 19, "tuned_exact_train": 40,
                                  "tuned_psd": 46, "tuned_dense_rank32": 46,
                                  "tuned_landmark": 25})
