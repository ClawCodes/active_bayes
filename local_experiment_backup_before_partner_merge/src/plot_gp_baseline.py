"""Summarize saved GP baseline runs; optionally select one evaluation identity."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['two_moons', 'fashion_mnist'])
    parser.add_argument('--runs', type=Path, default=Path('runs/gp_baseline'))
    parser.add_argument('--output', type=Path, default=Path('figures/gp_baseline'))
    parser.add_argument('--evaluation-id')
    args = parser.parse_args()
    root = args.runs / args.dataset
    identities = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []
    if args.evaluation_id is None and len(identities) != 1:
        parser.error(f'Select --evaluation-id; available identities: {identities}')
    identity = args.evaluation_id or identities[0]
    rows = []
    for path in (root / identity).rglob('metrics.json'):
        result = json.loads(path.read_text())
        rows.append({k: result[k] for k in ('seed', 'method', 'budget', 'acquisition_id', 'evaluation_id')} | result['metrics'])
    if not rows:
        raise SystemExit('No GP results found for the selected evaluation identity.')
    rows.sort(key=lambda r: (r['method'], r['budget'], r['seed']))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f'{args.dataset}_runs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row['method'], row['budget']].append(row)
    for metric in ('accuracy', 'nll'):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for method in sorted({r['method'] for r in rows}):
            points = []
            for budget in sorted({r['budget'] for r in rows if r['method'] == method}):
                values = [r[metric] for r in groups[method, budget]]
                sem = np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0
                points.append((budget, np.mean(values), sem))
            x, y, error = np.asarray(points).T
            ax.errorbar(x, y, yerr=error, marker='o', capsize=3, label=method)
        ax.set(xlabel='Number of labeled pool points', ylabel=f'Test {metric}', title=f'{args.dataset.replace("_", " ").title()}: MAP GP')
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output / f'{args.dataset}_{metric}.png', dpi=200)
        plt.close(fig)
    print(f'Saved {len(rows)} GP runs to {args.output}; error bars are standard errors across available seeds.')


if __name__ == '__main__':
    main()
