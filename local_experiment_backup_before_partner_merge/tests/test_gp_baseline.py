import unittest

import numpy as np
import torch

from src.acquisition import gp_features, gp_features_with_test
from src.datasets import DatasetSplit
from src.experiment_config import AcquisitionConfig
from src.run_gp_baseline import evaluate


class GPBaselineTests(unittest.TestCase):
    def test_test_transform_uses_pool_only(self):
        pool = np.array([[0., 0.], [2., 4.], [1., 2.]], dtype=np.float32)
        test = np.array([[3., 8.]], dtype=np.float32)
        split = DatasetSplit('two_moons', 'classification', pool, np.array([0, 1, 0]), test, np.array([1]), 2)
        cfg = AcquisitionConfig(pca_dim=None)
        x_pool, x_test = gp_features_with_test(split, cfg, 0)
        torch.testing.assert_close(x_pool, gp_features(split, cfg, 0))
        torch.testing.assert_close(x_test, torch.tensor([[1.5, 2.0]], dtype=torch.float64))

    def test_accuracy_and_nll_use_mean_predictive_probabilities(self):
        class GP:
            def class_probs(self, x, n_latent, generator):
                return torch.tensor([[[0.9, 0.1], [0.2, 0.8]], [[0.7, 0.3], [0.4, 0.6]]])
        metrics = evaluate(GP(), torch.zeros(2, 1), np.array([0, 1]), 2, 0, 2)
        self.assertEqual(metrics['accuracy'], 1.0)
        self.assertAlmostEqual(metrics['nll'], -(np.log(.8) + np.log(.7)) / 2, places=6)


if __name__ == '__main__':
    unittest.main()
