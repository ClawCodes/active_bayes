"""On-disk storage of acquired (priority-ordered) datasets.

Layout: ``<acquired_root>/<dataset>/<method>/<acquisition_id>/seed_<k>/``
    config.json   data + acquisition settings and the seed
    order.npz     the order, in the export format of ``Hessian_Active_Learning_new.py``
                  (``save_active_learning_dataset``): x, y, selection_order,
                  selection_step, selection_rank, repeat_id, acquisition_score,
                  raw_index, is_initial

``raw_index`` is the index into the pool (``DatasetSplit.x_pool``).
``max_budget`` is not part of the id, so a later run with a larger budget
extends the stored order instead of starting over.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .acquisition import AcquiredDataset
from .datasets import DatasetSplit
from .experiment_config import ExperimentConfig


def acquired_dir(cfg: ExperimentConfig) -> Path:
    return (
        Path(cfg.acquired_root)
        / cfg.data.name
        / cfg.acquisition.method
        / cfg.acquisition_id()
        / f"seed_{cfg.seed}"
    )


def save_acquired(cfg: ExperimentConfig, acquired: AcquiredDataset, split: DatasetSplit) -> Path:
    directory = acquired_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    info = {
        "data": cfg.data_identity(),
        "acquisition": asdict(cfg.acquisition),
        "acquisition_identity": cfg.acquisition.identity(),
        "seed": cfg.seed,
        "n_acquired": len(acquired),
    }
    idx = acquired.pool_index
    # Write alongside the destination and replace it only after a complete write.
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix='order-', suffix='.tmp', delete=False) as f:
            temp_path = Path(f.name)
            np.savez(
                f, x=split.x_pool[idx], y=split.y_pool[idx],
                selection_order=np.arange(len(idx)), selection_step=acquired.step,
                selection_rank=acquired.rank, repeat_id=np.zeros(len(idx), dtype=np.int64),
                acquisition_score=acquired.score, raw_index=idx, is_initial=acquired.is_initial,
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, directory / 'order.npz')
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    (directory / "config.json").write_text(json.dumps(info, indent=2))
    return directory


def load_acquired(cfg: ExperimentConfig) -> AcquiredDataset | None:
    path = acquired_dir(cfg) / "order.npz"
    if not path.exists():
        return None
    with np.load(path) as f:
        return AcquiredDataset(
            pool_index=f["raw_index"].astype(np.int64),
            step=f["selection_step"].astype(np.int64),
            rank=f["selection_rank"].astype(np.int64),
            score=f["acquisition_score"].astype(np.float64),
            is_initial=f["is_initial"].astype(bool),
        )
