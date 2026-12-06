"""Compare saved two-moons classifiers and the labels they received."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from .datasets import load_dataset
from .experiment_config import ExperimentConfig
from .run_store import load_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dirs', nargs='+', type=Path, help='Saved run directories to compare')
    parser.add_argument('--output', type=Path, default=Path('figures/ssvae/two_moons_boundary.png'))
    args = parser.parse_args()
    fig, axes = plt.subplots(1, len(args.run_dirs), figsize=(5 * len(args.run_dirs), 4.5), squeeze=False)
    for ax, directory in zip(axes[0], args.run_dirs):
        cfg = ExperimentConfig.from_dict(json.loads((directory / 'config.json').read_text()))
        if cfg.data.name != 'two_moons' or cfg.model != 'ssvae':
            raise ValueError(f'{directory} is not a two-moons SSVAE run')
        cfg.output_root = str(directory.parents[2])
        model, _, indices = load_run(cfg, torch.device('cpu'))
        split = load_dataset(cfg.data, cfg.seed)
        x = split.x_pool
        gx, gy = np.meshgrid(np.linspace(x[:, 0].min() - .3, x[:, 0].max() + .3, 200),
                             np.linspace(x[:, 1].min() - .3, x[:, 1].max() + .3, 200))
        model.eval()
        with torch.no_grad():
            grid = torch.tensor(np.column_stack([gx.ravel(), gy.ravel()]), dtype=torch.float32)
            prob = model.predict_proba(grid)[:, 1].numpy().reshape(gx.shape)
        ax.contourf(gx, gy, prob, levels=np.linspace(0, 1, 11), cmap='coolwarm', alpha=.5)
        ax.contour(gx, gy, prob, levels=[.5], colors='black', linewidths=1)
        ax.scatter(x[:, 0], x[:, 1], color='gray', s=3, alpha=.25)
        ax.scatter(x[indices, 0], x[indices, 1], c=split.y_pool[indices], cmap='coolwarm',
                   vmin=0, vmax=1, s=45, edgecolors='black', linewidths=.7)
        method = cfg.acquisition.method if cfg.data.labels.strategy == 'acquired' else cfg.data.labels.strategy
        ax.set(title=f'{method}: {len(indices)} labels, seed {cfg.seed}', xlabel='Standardized x1', ylabel='Standardized x2', aspect='equal')
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
