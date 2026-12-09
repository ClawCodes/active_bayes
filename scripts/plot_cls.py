"""Collect the classification transfer study's metrics and draw its learning curves.

Reads the train task lists (tasks/<dataset>/train_*.txt), looks up each run's
metrics.json, writes results/cls_transfer.csv (one row per run) and the index
results/cls_index.csv (one row per dataset x acquirer x successor x budget, over
the seeds: where the acquired data and the trained successors are, and mean / SE
metrics), and draws one figure per dataset:
rows = test accuracy and test NLL, columns = successor (SSVAE, GP classifier),
one line per acquirer (mean ± SE over seeds), dashed line = all pool labels.
Missing runs are counted and reported, not plotted.

Usage (from the repository root):
    uv run python scripts/plot_cls.py [--datasets two_moons fashion_mnist]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# Fixed colour (and marker, the non-colour cue) per acquirer, in categorical slot order.
STYLE = {
    "random": ("#257de0", "o", "Uniform random"),
    "gp-bald": ("#f47230", "s", "GP BALD"),
    "ssvae-bald": ("#00b894", "^", "SSVAE-ensemble BALD"),
    "gp-entropy": ("#f2a600", "D", "GP entropy"),
    "gp-bald-pca": ("#ee7fac", "v", "GP BALD on PCA features"),
}
SUCCESSOR_TITLE = {"ssvae": "SSVAE successor", "gpc": "GP classifier successor"}
GP_FEATURES = {"two_moons": "raw inputs", "fashion_mnist": "32 PCA components"}
FIELDS = ["dataset", "seed", "acquirer", "successor", "n", "accuracy", "nll"]
ACQUIRER_MODEL = {"random": "none", "gp-bald": "gp", "gp-entropy": "gp", "gp-bald-pca": "gp",
                  "ssvae-bald": "ssvae-ensemble", "all": "none"}
INDEX_FIELDS = ["dataset", "acquirer", "acquirer_model", "successor", "n_labeled", "n_seeds", "acquisition_dir",
                "run_dirs", "accuracy_mean", "accuracy_se", "nll_mean", "nll_se"]


def collect(datasets: list[str]) -> tuple[list[dict], int]:
    from scripts.run_task import config_from_argv, load_tasks
    from src import acquired_store, run_store

    rows, missing = [], 0
    for dataset in datasets:
        for path in sorted(Path("tasks", dataset).glob("train_*.txt")):
            for task in load_tasks(str(path)):
                cfg, _ = config_from_argv(task["argv"])
                metrics_file = run_store.run_dir(cfg) / "metrics.json"
                if not metrics_file.exists():
                    missing += 1
                    continue
                metrics = json.loads(metrics_file.read_text())
                acquired = cfg.data.labels.strategy == "acquired"
                rows.append({**{k: task["tag"][k] for k in ("dataset", "seed", "acquirer", "successor", "n")},
                             "accuracy": metrics["accuracy"], "nll": metrics["nll"],
                             "run_dir": run_store.run_dir(cfg).as_posix() + "/",
                             # The acquisition's parent folder, holding seed_0/ ... seed_N/ (order.npz each).
                             "acquisition_dir": acquired_store.acquired_dir(cfg).parent.as_posix() + "/" if acquired else ""})
    return rows, missing


def write_index(rows: list[dict], path: Path) -> None:
    """One row per dataset x acquirer x successor x budget, aggregated over seeds."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["acquirer"], r["successor"], r["n"]), []).append(r)
    acq_order = list(ACQUIRER_MODEL)
    out = []
    for (dataset, acq, succ, n), rs in sorted(
            groups.items(), key=lambda kv: (kv[0][0], kv[0][2], acq_order.index(kv[0][1]), kv[0][3] or 0)):
        rs = sorted(rs, key=lambda r: r["seed"])
        acq_dirs = {r["acquisition_dir"] for r in rs}
        assert len(acq_dirs) == 1, f"seeds of one row point to different acquisitions: {acq_dirs}"
        row = {"dataset": dataset, "acquirer": acq, "acquirer_model": ACQUIRER_MODEL[acq], "successor": succ,
               "n_labeled": "" if n is None else n, "n_seeds": len(rs), "acquisition_dir": acq_dirs.pop(),
               "run_dirs": ";".join(r["run_dir"] for r in rs)}
        for metric in ("accuracy", "nll"):
            v = np.array([r[metric] for r in rs])
            row[f"{metric}_mean"] = round(float(v.mean()), 4)
            row[f"{metric}_se"] = round(float(v.std(ddof=1) / np.sqrt(len(v))), 4) if len(v) > 1 else ""
        out.append(row)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(out)
    print(f"Wrote {len(out)} rows to {path}")


def plot_dataset(rows: list[dict], dataset: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if r["dataset"] == dataset]
    successors = [s for s in SUCCESSOR_TITLE if any(r["successor"] == s for r in rows)]
    budgets = sorted({r["n"] for r in rows if r["n"] is not None})
    fig, axes = plt.subplots(2, len(successors), figsize=(5.2 * len(successors), 7.2), squeeze=False)
    for col, succ in enumerate(successors):
        for row, metric in enumerate(("accuracy", "nll")):
            ax = axes[row][col]
            for acq, (color, marker, label) in STYLE.items():
                means, ses, xs = [], [], []
                for n in budgets:
                    v = [r[metric] for r in rows if r["successor"] == succ and r["acquirer"] == acq and r["n"] == n]
                    if v:
                        xs.append(n)
                        means.append(np.mean(v))
                        ses.append(np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
                if not xs:
                    continue
                means, ses = np.array(means), np.array(ses)
                ax.fill_between(xs, means - ses, means + ses, color=color, alpha=0.15, linewidth=0)
                ax.plot(xs, means, color=color, linewidth=2, marker=marker, markersize=7,
                        markeredgecolor="white", markeredgewidth=1.2, label=label)
            upper = [r[metric] for r in rows if r["successor"] == succ and r["acquirer"] == "all"]
            if upper:
                ax.axhline(np.mean(upper), color=INK2, linewidth=1, linestyle=(0, (4, 3)))
                ax.annotate("all pool labels", (budgets[0], np.mean(upper)), xytext=(0, 4),
                            textcoords="offset points", color=INK2, fontsize=8)
            ax.set_xscale("log")
            ax.set_xticks(budgets, [str(b) for b in budgets])
            ax.minorticks_off()
            ax.grid(axis="y", color=GRID)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=INK2)
            if row == 0:
                ax.set_title(SUCCESSOR_TITLE[succ], loc="left", color=INK, fontsize=11)
            if row == 1:
                ax.set_xlabel("Labeled points", color=INK2)
            if col == 0:
                ax.set_ylabel("Test accuracy" if metric == "accuracy" else "Test NLL", color=INK2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(f"{dataset}: test metrics by labeling budget (mean ± SE over seeds; GP on {GP_FEATURES[dataset]})",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=len(labels), frameon=False,
               fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["two_moons", "fashion_mnist"])
    args = parser.parse_args()
    datasets = [d for d in args.datasets if Path("tasks", d).exists()]
    rows, missing = collect(datasets)
    Path("results").mkdir(exist_ok=True)
    with open("results/cls_transfer.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to results/cls_transfer.csv ({missing} runs missing)")
    write_index(rows, Path("results/cls_index.csv"))
    for dataset in datasets:
        if any(r["dataset"] == dataset for r in rows):
            out = Path("figures/cls") / f"{dataset}_learning_curves.png"
            plot_dataset(rows, dataset, out)
            print(f"Wrote {out}")


if __name__ == "__main__":
    main()
