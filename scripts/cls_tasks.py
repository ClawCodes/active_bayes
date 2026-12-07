"""Write the task lists of the classification transfer study.

One JSON line per task: {"tag": {...}, "argv": [...]}, where argv is passed to
``src.pipeline.main`` by ``scripts/run_task.py``.  Tasks are split by stage and by
the resource they need, so each file maps to one Slurm array (or one local run):

    tasks/<dataset>/acquire_cpu.txt   random and GP acquisitions
    tasks/<dataset>/acquire_gpu.txt   ssvae-bald acquisitions
    tasks/<dataset>/train_cpu.txt     gpc successors
    tasks/<dataset>/train_gpu.txt     ssvae successors

Train tasks need their acquisition first.  Every task is idempotent: finished
acquisitions and runs are reused, partial acquisitions resume from checkpoints.

Usage (from the repository root):
    uv run python scripts/cls_tasks.py [--datasets two_moons fashion_mnist] [--seeds 0 1 2 3 4]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CONFIG = {"two_moons": "configs/cls_two_moons_transfer.yaml", "fashion_mnist": "configs/cls_fashion_mnist_transfer.yaml"}
BUDGETS = {"two_moons": [5, 10, 25, 50, 100], "fashion_mnist": [100, 250, 500, 1000]}
# Acquirer name -> overrides.  "gp-bald" uses the config's GP features (raw inputs for
# two moons, 32 PCA components for Fashion-MNIST).  "gp-bald-pca" is kept for a
# config whose GP uses VAE latents; it is not in the default grid.
ACQUIRERS = {
    "random": ["--acquisition.method", "random"],
    "gp-bald": ["--acquisition.method", "BALD"],
    "gp-entropy": ["--acquisition.method", "entropy"],
    "gp-bald-pca": ["--acquisition.method", "BALD", "--acquisition.features", "pca"],
    "ssvae-bald": ["--acquisition.method", "ssvae-bald"],
}
DATASET_ACQUIRERS = {
    "two_moons": ["random", "gp-bald", "gp-entropy", "ssvae-bald"],
    "fashion_mnist": ["random", "gp-bald", "gp-entropy", "ssvae-bald"],
}
SUCCESSORS = {"ssvae": "gpu", "gpc": "cpu"}
# Full-label upper bounds (an exact GP on all 60k Fashion-MNIST labels is infeasible).
UPPER_BOUNDS = {"two_moons": ["ssvae", "gpc"], "fashion_mnist": ["ssvae"]}


def tasks_for(dataset: str, seeds: list[int]) -> dict[str, list[dict]]:
    base = ["--config", CONFIG[dataset]]
    files = {"acquire_cpu": [], "acquire_gpu": [], "train_cpu": [], "train_gpu": []}
    for seed in seeds:
        common = base + ["--seed", str(seed)]
        for acq in DATASET_ACQUIRERS[dataset]:
            resource = "gpu" if acq == "ssvae-bald" else "cpu"
            files[f"acquire_{resource}"].append({
                "tag": {"stage": "acquire", "dataset": dataset, "seed": seed, "acquirer": acq},
                "argv": common + ACQUIRERS[acq] + ["--steps", "[acquire]"],
            })
            for succ, resource in SUCCESSORS.items():
                for n in BUDGETS[dataset]:
                    files[f"train_{resource}"].append({
                        "tag": {"stage": "train", "dataset": dataset, "seed": seed, "acquirer": acq,
                                "successor": succ, "n": n},
                        "argv": common + ACQUIRERS[acq] + ["--model", succ, "--data.labels.n_labeled", str(n),
                                                           "--steps", "[train,test]"],
                    })
        for succ in UPPER_BOUNDS[dataset]:
            files[f"train_{SUCCESSORS[succ]}"].append({
                "tag": {"stage": "train", "dataset": dataset, "seed": seed, "acquirer": "all",
                        "successor": succ, "n": None},
                "argv": common + ["--model", succ, "--data.labels.strategy", "all", "--data.labels.n_labeled", "null",
                                  "--steps", "[train,test]"],
            })
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(CONFIG))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    for dataset in args.datasets:
        out = Path("tasks") / dataset
        out.mkdir(parents=True, exist_ok=True)
        for name, tasks in tasks_for(dataset, args.seeds).items():
            (out / f"{name}.txt").write_text("".join(json.dumps(t) + "\n" for t in tasks))
            print(f"{out / name}.txt: {len(tasks)} tasks")


if __name__ == "__main__":
    main()
