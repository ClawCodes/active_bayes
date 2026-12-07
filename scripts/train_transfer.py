"""Train and test every successor on every acquired prefix of the transfer study.

Grid: dataset x seed x acquirer {random, variance, mdn-bald} x successor {gp, mdn}
x budget (2.5, 5, 10, 15, 20, 25% of the pool), plus a full-pool upper bound for
each (dataset, seed, successor).  The acquire step must have been run first
(scripts/acquire_transfer.sh); prefixes that are missing are reported and skipped.

Finished runs are reused from runs/, so re-running only trains what is new.
Writes results/transfer.csv.

Usage (from the repository root):
    uv run python scripts/train_transfer.py [--workers 4] [--datasets ...] [--seeds 0 1 2 3 4]
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DATASETS = ["homoscedastic", "heteroscedastic", "multimodal", "concrete", "energy"]
ACQUIRERS = ["random", "variance", "mdn-bald"]
SUCCESSORS = ["gp", "mdn"]
FRACTIONS = [0.025, 0.05, 0.10, 0.15, 0.20, 0.25]
FIELDS = ["dataset", "seed", "acquirer", "successor", "frac", "n", "nll", "rmse"]


def make_cfg(dataset, seed, acquirer, successor, n):
    from src.experiment_config import ExperimentConfig
    from src.pipeline import build_parser

    argv = ["--config", f"configs/mdn_{dataset}_transfer.yaml", "--seed", str(seed), "--model", successor]
    if acquirer == "all":
        argv += ["--data.labels.strategy", "all", "--data.labels.n_labeled", "null"]
    else:
        argv += ["--acquisition.method", acquirer, "--data.labels.n_labeled", str(n)]
    args = build_parser().parse_args(argv).as_dict()
    for key in ("steps", "overwrite", "config", "__path__"):
        args.pop(key, None)
    return ExperimentConfig.from_dict(args)


def _init_worker(threads):
    import torch

    torch.set_num_threads(threads)


def _run(task):
    dataset, seed, acquirer, successor, frac, n = task
    from src import acquired_store
    from src.pipeline import run

    cfg = make_cfg(dataset, seed, acquirer, successor, n)
    if acquirer != "all":
        stored = acquired_store.load_acquired(cfg)
        if stored is None or len(stored) < n:
            have = 0 if stored is None else len(stored)
            return task, None, f"missing acquisition ({have} of {n} points)"
    with contextlib.redirect_stdout(io.StringIO()):
        ctx = run(cfg, steps=["train", "test"])
    return task, ctx.metrics, None


def main():
    from src.datasets import load_dataset
    from src.experiment_config import DataConfig

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", default="results/transfer.csv")
    args = parser.parse_args()

    tasks = []
    for dataset in args.datasets:
        probe = make_cfg(dataset, 0, "variance", "mdn", 1)
        n_pool = len(load_dataset(DataConfig(name=dataset), 0).x_pool)
        warm, budget = probe.acquisition.warm_start, probe.acquisition.max_budget
        for seed in args.seeds:
            for successor in SUCCESSORS:
                tasks.append((dataset, seed, "all", successor, 1.0, n_pool))
                for acquirer in ACQUIRERS:
                    for frac in FRACTIONS:
                        n = min(budget, max(warm, round(frac * n_pool)))
                        tasks.append((dataset, seed, acquirer, successor, frac, n))
    print(f"{len(tasks)} train/test runs on {args.workers} workers")

    rows, problems = [], []
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.threads,)) as pool:
        for i, (task, metrics, problem) in enumerate(pool.map(_run, tasks)):
            if problem:
                problems.append((task, problem))
            else:
                rows.append(dict(zip(FIELDS, (*task, metrics["nll"], metrics["rmse"]))))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(tasks)} done")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")
    if problems:
        print(f"{len(problems)} runs skipped:")
        for task, problem in problems[:20]:
            print("  ", task, problem)
        sys.exit(1)


if __name__ == "__main__":
    main()
