import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from linear_operator.utils.warnings import NumericalWarning

from src.acquisition import acquire
from src.acquired_store import load_acquired, save_acquired
from src.datasets import DatasetSplit
from src.experiment_config import AcquisitionConfig, DataConfig, ExperimentConfig, LabelConfig


class FakeGP:
    def __init__(self, **kwargs):
        pass

    def fit(self, x, y, run_nuts=True):
        pass


def fake_score(method, gp, x, cfg, generator):
    return x[:, 0] + torch.rand(len(x), generator=generator, dtype=x.dtype)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cfg = ExperimentConfig(
            data=DataConfig(name='two_moons', labels=LabelConfig(strategy='acquired', n_labeled=8)),
            model='ssvae', acquired_root=self.temp.name,
            acquisition=AcquisitionConfig(method='entropy', warm_start=2, max_budget=8, k=2, pca_dim=None),
        )
        x = np.arange(24, dtype=np.float32).reshape(12, 2)
        self.split = DatasetSplit('two_moons', 'classification', x, np.arange(12) % 2, x, np.arange(12) % 2, 2)

    @patch('src.acquisition.finalize', side_effect=lambda method, raw, cfg: raw)
    @patch('src.acquisition.score', side_effect=fake_score)
    @patch('src.acquisition.AcquisitionGP', FakeGP)
    def test_interrupted_resume_matches_uninterrupted(self, *_):
        full = acquire(self.split, self.cfg.acquisition, 3, verbose=False)
        def checkpoint(order):
            save_acquired(self.cfg, order, self.split)
            if len(order) == 4:
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            acquire(self.split, self.cfg.acquisition, 3, verbose=False, checkpoint=checkpoint)
        saved = load_acquired(self.cfg)
        self.assertEqual(len(saved), 4)
        resumed = acquire(self.split, self.cfg.acquisition, 3, existing=saved, verbose=False)
        np.testing.assert_array_equal(resumed.pool_index, full.pool_index)
        np.testing.assert_array_equal(resumed.step, full.step)

    @patch('src.acquisition.AcquisitionGP', FakeGP)
    def test_cg_warning_stops_before_selection(self):
        def bad_score(*args):
            warnings.warn('CG terminated in 1000 iterations', NumericalWarning)
        with patch('src.acquisition.score', side_effect=bad_score):
            with self.assertRaisesRegex(RuntimeError, 'unreliable'):
                acquire(self.split, self.cfg.acquisition, 3, verbose=False,
                        checkpoint=lambda order: save_acquired(self.cfg, order, self.split))
        self.assertEqual(len(load_acquired(self.cfg)), 2)


if __name__ == '__main__':
    unittest.main()
