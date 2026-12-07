"""Run one task (or all tasks) from a task list written by scripts/cls_tasks.py.

Each line is {"tag": {...}, "argv": [...]}; argv goes to ``src.pipeline.main``.
On a cluster, run one line per Slurm array task:

    uv run python scripts/run_task.py tasks/fashion_mnist/acquire_gpu.txt $SLURM_ARRAY_TASK_ID

Locally, run a whole file with a few processes in parallel:

    uv run python scripts/run_task.py tasks/two_moons/acquire_cpu.txt --all --workers 4

A train task whose acquisition is missing or too short fails (exit code 3)
instead of silently starting the acquisition itself.  Torch threads follow
SLURM_CPUS_PER_TASK when it is set.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_tasks(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def config_from_argv(argv: list[str]):
    from src.experiment_config import ExperimentConfig
    from src.pipeline import build_parser

    args = build_parser().parse_args(argv).as_dict()
    steps = args.pop("steps")
    for key in ("overwrite", "config", "__path__"):
        args.pop(key, None)
    return ExperimentConfig.from_dict(args), steps


def run_one(task: dict) -> None:
    import torch

    from src import acquired_store
    from src.pipeline import main as pipeline_main

    if os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    print(f"[task] {json.dumps(task['tag'])}", flush=True)
    cfg, steps = config_from_argv(task["argv"])
    if "train" in steps and "acquire" not in steps and cfg.data.labels.strategy == "acquired":
        stored = acquired_store.load_acquired(cfg)
        have = 0 if stored is None else len(stored)
        if have < cfg.data.labels.n_labeled:
            print(f"[task] acquisition has {have} of {cfg.data.labels.n_labeled} points; run it first.", flush=True)
            sys.exit(3)
    pipeline_main(task["argv"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks")
    parser.add_argument("index", nargs="?", type=int)
    parser.add_argument("--all", action="store_true", help="run every task in the file")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = load_tasks(args.tasks)

    if not args.all:
        if args.index is None:
            parser.error("give a task index or --all")
        run_one(tasks[args.index])
        return

    log_dir = Path("logs") / Path(args.tasks).parent.name / Path(args.tasks).stem
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": str(max(1, (os.cpu_count() or 4) // args.workers))}

    def launch(i: int) -> int:
        with open(log_dir / f"{i}.log", "w") as log:
            return subprocess.run([sys.executable, __file__, args.tasks, str(i)], stdout=log,
                                  stderr=subprocess.STDOUT, env=env).returncode

    with ThreadPoolExecutor(args.workers) as pool:
        codes = list(pool.map(launch, range(len(tasks))))
    failed = [i for i, c in enumerate(codes) if c != 0]
    print(f"{len(tasks) - len(failed)}/{len(tasks)} tasks succeeded; logs in {log_dir}")
    if failed:
        print("failed task indices:", " ".join(map(str, failed)))
        sys.exit(1)


if __name__ == "__main__":
    main()
