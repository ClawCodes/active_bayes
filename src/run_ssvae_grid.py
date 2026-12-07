"""Run the planned SSVAE comparisons, reusing stored acquisition orders."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml
import torch

from .experiment_config import ExperimentConfig
from .pipeline import run
from .run_store import run_dir


def run_pending(config):
    if (run_dir(config) / 'metrics.json').exists():
        print(f'[grid] Skipping completed run {run_dir(config)}', flush=True)
        return
    run(config, steps=['train', 'test'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['two_moons', 'fashion_mnist'])
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--device', default='auto', help='Training device, e.g. cuda or cpu')
    parser.add_argument('--max-budget', type=int, help='Largest label budget to acquire and train')
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else list(range(3 if args.dataset == 'fashion_mnist' else 5))
    methods = args.methods if args.methods is not None else (['random', 'entropy', 'BALD'] if args.dataset == 'fashion_mnist' else ['random', 'entropy', 'BALD', 'vote-entropy'])
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable. Install a CUDA-enabled PyTorch build and check the NVIDIA driver.')
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'auto':
        device = 'cpu'
    print(f'[grid] Training device: {device}' + (f' ({torch.cuda.get_device_name(torch.device(device))})' if device.startswith('cuda') else ''), flush=True)
    budgets = [5, 10, 25, 50, 100] if args.dataset == 'two_moons' else [100, 250, 500, 1000]
    base = yaml.safe_load(Path(f'configs/ssvae_{args.dataset}_al.yaml').read_text())
    max_budget = args.max_budget if args.max_budget is not None else (500 if args.dataset == 'fashion_mnist' else 100)
    if max_budget is not None:
        budgets = [budget for budget in budgets if budget <= max_budget]
        if not budgets or max_budget not in budgets:
            parser.error('--max-budget must be one of the standard budgets for the dataset')
        base['acquisition']['max_budget'] = max_budget
    for seed in seeds:
        for method in methods:
            for budget in budgets:
                d = copy.deepcopy(base)
                d['seed'] = seed
                d['device'] = device
                d['acquisition']['method'] = method
                d['data']['labels']['n_labeled'] = budget
                run_pending(ExperimentConfig.from_dict(d))
        d = copy.deepcopy(base)
        d['seed'] = seed
        d['device'] = device
        d['data']['labels'] = {'strategy': 'all'}
        run_pending(ExperimentConfig.from_dict(d))


if __name__ == '__main__':
    main()
