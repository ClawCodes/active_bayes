"""Evaluate a fixed MAP GP on saved classification acquisition prefixes."""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml
from linear_operator.utils.warnings import NumericalWarning

from .acquired_store import load_acquired
from .acquisition import gp_features_with_test
from .datasets import load_dataset
from .experiment_config import ExperimentConfig
from .gp_models import AcquisitionGP


def evaluate(gp, x_test, y_test, n_latent_samples, seed, chunk_size):
    generator = torch.Generator().manual_seed(seed)
    probabilities = []
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='CG terminated.*', category=NumericalWarning)
        for chunk in x_test.split(chunk_size):
            p = gp.class_probs(chunk, n_latent_samples, generator).mean(dim=0)
            if not torch.isfinite(p).all():
                raise FloatingPointError('Non-finite GP predictive probabilities')
            probabilities.append(p)
    p = torch.cat(probabilities)
    targets = torch.as_tensor(y_test, dtype=torch.long)
    return {'accuracy': (p.argmax(dim=-1) == targets).double().mean().item(),
            'nll': -p[torch.arange(len(targets)), targets].clamp_min(1e-12).log().mean().item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['two_moons', 'fashion_mnist'])
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--methods', nargs='+', choices=['random', 'entropy', 'BALD', 'vote-entropy'])
    parser.add_argument('--budgets', nargs='+', type=int)
    parser.add_argument('--output', type=Path, default=Path('runs/gp_baseline'))
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else list(range(5 if args.dataset == 'two_moons' else 3))
    methods = args.methods if args.methods is not None else (['random', 'entropy', 'BALD', 'vote-entropy'] if args.dataset == 'two_moons' else ['random', 'entropy', 'BALD'])
    budgets = args.budgets if args.budgets is not None else ([5, 10, 25, 50, 100] if args.dataset == 'two_moons' else [100, 250, 500])
    if any(n <= 0 for n in budgets):
        parser.error('budgets must be positive')
    base = yaml.safe_load(Path(f'configs/ssvae_{args.dataset}_al.yaml').read_text())
    for seed in seeds:
        base['seed'] = seed
        cfg = ExperimentConfig.from_dict(base)
        eval_settings = {'data': cfg.data_identity(), 'gp_inference': 'map',
                         'gp_ard': cfg.acquisition.ard, 'gp_epochs': cfg.acquisition.gp_epochs,
                         'gp_lr': cfg.acquisition.gp_lr, 'pca_dim': cfg.acquisition.pca_dim,
                         'n_latent_samples': cfg.acquisition.n_latent_samples,
                         'chunk_size': cfg.acquisition.chunk_size}
        evaluation_id = hashlib.sha256(json.dumps(eval_settings, sort_keys=True).encode()).hexdigest()[:12]
        split = load_dataset(cfg.data, seed)
        pool, test = gp_features_with_test(split, cfg.acquisition, seed)
        labels = torch.as_tensor(split.y_pool, dtype=torch.long)
        for method in methods:
            cfg.acquisition.method = method
            order = load_acquired(cfg)
            for budget in budgets:
                if order is None or len(order) < budget:
                    print(f'[gp] skip seed={seed} method={method} budget={budget}: saved order has {0 if order is None else len(order)} points', flush=True)
                    continue
                directory = args.output / args.dataset / evaluation_id / method / cfg.acquisition_id() / f'seed_{seed}' / f'budget_{budget}'
                path = directory / 'metrics.json'
                if path.exists():
                    print(f'[gp] reuse {path}', flush=True)
                    continue
                print(f'[gp] fit seed={seed} method={method} budget={budget} inference=map', flush=True)
                torch.manual_seed(seed)
                indices = torch.as_tensor(np.sort(order.pool_index[:budget]), dtype=torch.long)
                gp = AcquisitionGP(task='classification', num_classes=split.num_classes, inference='map',
                                   ard=cfg.acquisition.ard, lr=cfg.acquisition.gp_lr, epochs=cfg.acquisition.gp_epochs)
                with warnings.catch_warnings():
                    warnings.filterwarnings('error', message='CG terminated.*', category=NumericalWarning)
                    gp.fit(pool[indices], labels[indices])
                metrics = evaluate(gp, test, split.y_test, cfg.acquisition.n_latent_samples, seed, cfg.acquisition.chunk_size)
                result = {'dataset': args.dataset, 'seed': seed, 'method': method, 'budget': budget,
                          'acquisition_id': cfg.acquisition_id(), 'evaluation_id': evaluation_id,
                          'evaluation_settings': eval_settings,
                          'metrics': metrics}
                directory.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result, indent=2))
                print(f"[gp] accuracy={metrics['accuracy']:.4f} nll={metrics['nll']:.4f} saved={path}", flush=True)


if __name__ == '__main__':
    main()
