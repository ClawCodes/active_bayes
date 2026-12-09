"""Plot paired SSVAE changes from random acquisition across seeds."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = {
    'gp-bald': ('GP BALD', '#f47230', 's'),
    'gp-entropy': ('GP entropy', '#d49a00', 'D'),
    'ssvae-bald': ('SSVAE ensemble BALD', '#00a17d', '^'),
}
DATASETS = [('two_moons', 'Two moons'), ('fashion_mnist', 'Fashion-MNIST')]


def paired_differences(frame: pd.DataFrame) -> pd.DataFrame:
    required = ['dataset', 'seed', 'acquirer', 'successor', 'n', 'accuracy', 'nll']
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    data = frame[(frame.successor == 'ssvae') & frame.n.notna() & frame.acquirer.isin(['random', *METHODS])].copy()
    data['n'] = pd.to_numeric(data['n'], errors='raise').astype(int)
    keys = ['dataset', 'seed', 'n']
    if data.duplicated(keys + ['acquirer']).any():
        raise ValueError('Duplicate SSVAE results for a dataset, seed, budget, and acquisition method')
    baseline = data[data.acquirer == 'random'][keys + ['accuracy', 'nll']].rename(
        columns={'accuracy': 'random_accuracy', 'nll': 'random_nll'})
    active = data[data.acquirer.isin(METHODS)]
    paired = active.merge(baseline, on=keys, how='left', validate='many_to_one', indicator=True)
    if (paired['_merge'] != 'both').any():
        raise ValueError('Some active-learning runs have no matching random run for the same dataset, seed, and budget')
    paired['accuracy_difference_pp'] = 100 * (paired.accuracy - paired.random_accuracy)
    # NLL is a loss, so random minus active makes positive values improvements.
    paired['nll_improvement'] = paired.random_nll - paired.nll
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results/cls_transfer.csv'))
    parser.add_argument('--output', type=Path, default=Path('figures/cls/ssvae_paired_vs_random.png'))
    parser.add_argument('--table', type=Path, default=Path('results/ssvae_paired_vs_random.csv'))
    args = parser.parse_args()
    paired = paired_differences(pd.read_csv(args.input))
    summary = (paired.groupby(['dataset', 'acquirer', 'n'], as_index=False)
               .agg(seeds=('seed', 'count'), accuracy_mean_pp=('accuracy_difference_pp', 'mean'),
                    accuracy_se_pp=('accuracy_difference_pp', 'sem'), nll_mean_improvement=('nll_improvement', 'mean'),
                    nll_se=('nll_improvement', 'sem')))
    if (summary.seeds < 2).any():
        raise ValueError('At least two paired seeds are required to report standard errors')
    args.table.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.table, index=False)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for col, (dataset, title) in enumerate(DATASETS):
        subset = summary[summary.dataset == dataset]
        if subset.empty:
            raise ValueError(f'No paired results for {dataset}')
        budgets = sorted(subset.n.unique())
        for row, (value, error, ylabel) in enumerate([
            ('accuracy_mean_pp', 'accuracy_se_pp', 'Accuracy change (percentage points)'),
            ('nll_mean_improvement', 'nll_se', 'NLL improvement (random − active)'),
        ]):
            ax = axes[row, col]
            ax.axhline(0, color='#555555', linewidth=1, linestyle='--')
            for method, (label, color, marker) in METHODS.items():
                points = subset[subset.acquirer == method].sort_values('n')
                if not points.empty:
                    ax.errorbar(points.n, points[value], yerr=points[error], color=color, marker=marker,
                                capsize=3, linewidth=1.8, markersize=5, label=label)
            ax.set_xscale('log')
            ax.set_xticks(budgets, labels=[str(n) for n in budgets])
            ax.minorticks_off()
            ax.grid(axis='y', alpha=.2)
            ax.set_xlabel('Number of labeled points')
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle('SSVAE performance relative to random sampling\n'
                 'Mean paired difference ± standard error; positive favors active learning', fontsize=13)
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220)
    plt.close(fig)
    print(f'Saved {args.output} and {args.table}')


if __name__ == '__main__':
    main()
