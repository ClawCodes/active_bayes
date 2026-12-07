"""Aggregate the standard SSVAE grid and plot test metrics across seeds."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

from .experiment_config import ExperimentConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['two_moons', 'fashion_mnist'])
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--output', type=Path, default=Path('figures/ssvae'))
    args = parser.parse_args()
    base = yaml.safe_load(Path(f'configs/ssvae_{args.dataset}_al.yaml').read_text())
    expected = ExperimentConfig.from_dict(base)
    budgets = [5, 10, 25, 50, 100] if args.dataset == 'two_moons' else [100, 250, 500, 1000]
    rows = []
    for directory in (args.runs / args.dataset / 'ssvae').glob('*'):
        if not (directory / 'metrics.json').exists():
            continue
        cfg = ExperimentConfig.from_dict(json.loads((directory / 'config.json').read_text()))
        if cfg.data_identity() != expected.data_identity() or cfg.ssvae != expected.ssvae:
            continue
        labels = cfg.data.labels
        if labels.strategy == 'all':
            method, budget = 'all', 0
        elif labels.strategy == 'acquired' and labels.n_labeled in budgets:
            method, budget = cfg.acquisition.method, labels.n_labeled
            comparison = ExperimentConfig.from_dict(base)
            comparison.acquisition.method = method
            if cfg.acquisition.identity() != comparison.acquisition.identity():
                continue
        else:
            continue
        metrics = json.loads((directory / 'metrics.json').read_text())
        rows.append({'seed': cfg.seed, 'method': method, 'budget': budget,
                     'accuracy': metrics['accuracy'], 'nll': metrics['nll'], 'run_id': directory.name})
    if not rows:
        raise SystemExit('No matching completed runs found.')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f'{args.dataset}_runs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['method'], row['budget']].append(row)
    for metric in ['accuracy', 'nll']:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for method in ['random', 'entropy', 'BALD', 'vote-entropy']:
            points = []
            for budget in budgets:
                values = [r[metric] for r in grouped[method, budget]]
                if values:
                    points.append((budget, np.mean(values), np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0))
            if points:
                x, y, error = np.array(points).T
                ax.errorbar(x, y, yerr=error, marker='o', capsize=3, label=method)
        values = [r[metric] for r in grouped['all', 0]]
        if values:
            ax.axhline(np.mean(values), color='black', linestyle='--', label='All labels (mean)')
        ax.set(xlabel='Number of labeled pool points', ylabel='Test ' + metric, title=args.dataset.replace('_', ' ').title())
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output / f'{args.dataset}_{metric}.png', dpi=200)
        plt.close(fig)
    print(f'Saved {len(rows)} runs and plots to {args.output}. Error bars show standard error; a single seed has no error bar.')


if __name__ == '__main__':
    main()
