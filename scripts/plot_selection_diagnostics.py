"""What do the actively acquired regression sets look like?  Two diagnostic panels.

multimodal (active learning helps the MDN): the labeled points of one seed at 20% of
the pool, per acquirer, over the pool.  GP variance spreads labels evenly in x
(space-filling), the MDN ensemble clusters them.
energy (active learning hurts the GP, even with its own picks): the share of labeled
feature values in the outer 5% of each feature's range, against the pool's share
(diag_energy_edges.png), and the labeled points of one seed at 10% over heating load
vs relative compactness (diag_energy_picks.png).  Uncertainty sampling labels the
edges of the design space: the most / least compact shapes and, for GP variance, the
extreme orientations (which do not affect heating load).

Also writes results/regression_selection_diagnostics.csv (per dataset, budget, seed
and acquirer).  Uses only stored orders and results/transfer.csv; nothing is trained.

Usage (from the repository root):
    uv run python scripts/plot_selection_diagnostics.py [--seed 1]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ACQ = ["random", "variance", "mdn-bald"]
STYLE = {"random": ("#257de0", "o", "Uniform random"), "variance": ("#f47230", "s", "GP variance"),
         "mdn-bald": ("#00b894", "^", "MDN-ensemble BALD")}
INK, INK2, GRID, POOL = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#c9c9c9"
EDGE = 0.05  # "extreme" = outer 5% of a feature's pool range


def diagnostics() -> tuple[pd.DataFrame, dict]:
    from scipy.stats import ks_2samp

    from scripts.train_transfer import make_cfg
    from src import acquired_store
    from src.datasets import load_dataset

    res = pd.read_csv("results/transfer.csv")
    res["pct"] = (res.frac * 100).round(1)
    rows, cache = [], {}
    for ds, succ in (("multimodal", "mdn"), ("energy", "gp")):
        for seed in range(5):
            split = load_dataset(make_cfg(ds, seed, "random", "mdn", 1).data, seed)
            lo, span = split.x_pool.min(0), np.ptp(split.x_pool, 0) + 1e-12
            xp, xt = (split.x_pool - lo) / span, (split.x_test - lo) / span
            orders = {a: acquired_store.load_acquired(make_cfg(ds, seed, a, "mdn", 1)).pool_index for a in ACQ}
            cache[(ds, seed)] = (split, orders)
            for pct in (10.0, 20.0):
                sel = res[(res.dataset == ds) & (res.successor == succ) & (res.pct == pct) & (res.seed == seed)]
                n = int(sel.n.iloc[0])
                for acq in ACQ:
                    order = orders[acq][:n]
                    xl, yl = xp[order], split.y_pool[order]
                    dist = np.sqrt(((xt[:, None, :] - xl[None, :, :]) ** 2).sum(-1)).min(1)
                    r = {"dataset": ds, "pct": pct, "seed": seed, "acquirer": acq, "n": n, "successor": succ,
                         "successor_nll": float(sel[sel.acquirer == acq].nll.iloc[0]),
                         "test_to_labeled_mean": dist.mean(), "test_to_labeled_p90": np.quantile(dist, 0.9)}
                    if ds == "multimodal":
                        x0 = split.x_pool[order, 0]
                        r["max_gap_x"] = np.diff(np.concatenate([[-np.pi], np.sort(x0), [np.pi]])).max()
                        s = np.sin(2 * x0)
                        branch, sep = np.sign(yl * s), np.abs(s) > 0.3
                        idx = np.digitize(x0, np.linspace(-np.pi, np.pi, 17)) - 1
                        r["bins_both_branches_of16"] = int(sum(
                            ((branch[(idx == b) & sep] > 0).sum() >= 2) and ((branch[(idx == b) & sep] < 0).sum() >= 2)
                            for b in range(16)))
                    else:
                        r["frac_feature_at_extreme"] = float(np.mean((xl < EDGE) | (xl > 1 - EDGE)))
                        r["pool_frac_feature_at_extreme"] = float(np.mean((xp < EDGE) | (xp > 1 - EDGE)))
                        r["y_ks_vs_pool"] = ks_2samp(yl, split.y_pool).statistic
                    rows.append(r)
    return pd.DataFrame(rows), cache


def _style(ax):
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2)


def plot_multimodal(d: pd.DataFrame, cache: dict, seed: int, out: Path) -> None:
    import matplotlib.pyplot as plt

    split, orders = cache[("multimodal", seed)]
    sub = d[(d.dataset == "multimodal") & (d.pct == 20.0) & (d.seed == seed)].set_index("acquirer")
    n = int(sub.n.iloc[0])
    xs = np.linspace(-np.pi, np.pi, 400)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharex=True, sharey=True)
    for ax, acq in zip(axes, ACQ):
        color, marker, label = STYLE[acq]
        ax.scatter(split.x_pool[:, 0], split.y_pool, s=4, color=POOL, linewidths=0, zorder=1)
        for sign in (1, -1):
            ax.plot(xs, sign * np.sin(2 * xs), color=INK2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=2)
        idx = orders[acq][:n]
        ax.scatter(split.x_pool[idx, 0], split.y_pool[idx], s=14, color=color, marker=marker,
                   edgecolors="white", linewidths=0.4, zorder=3)
        # Rug of labeled x positions: gaps are where the MDN has no data.
        ax.plot(split.x_pool[idx, 0], np.full(n, -1.62), "|", color=color, markersize=7, zorder=3)
        r = sub.loc[acq]
        ax.set_title(label, loc="center", color=INK, fontsize=11, fontweight="bold", pad=17)
        ax.text(0.5, 1.015, f"largest gap in x {r.max_gap_x:.2f} · MDN NLL {r.successor_nll:.2f}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color=INK2)
        ax.set_xlabel("x", color=INK, fontweight="bold")
        _style(ax)
    axes[0].set_ylabel("y", color=INK, fontweight="bold")
    axes[0].set_ylim(-1.75, 1.6)
    fig.suptitle(f"Multimodal: labeled points at 20% of the pool ({n} labels, seed {seed}); grey = pool, dashed = the two branches",
                 x=0.5, ha="center", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)


def plot_energy(d: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    e = d[d.dataset == "energy"]
    pool_share = 100 * e.pool_frac_feature_at_extreme.mean()
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    width, groups = 0.26, [10.0, 20.0]
    for j, acq in enumerate(ACQ):
        color, _, label = STYLE[acq]
        for i, pct in enumerate(groups):
            v = 100 * e[(e.acquirer == acq) & (e.pct == pct)].frac_feature_at_extreme
            nll = e[(e.acquirer == acq) & (e.pct == pct)].successor_nll.mean()
            x = i + (j - 1) * (width + 0.02)
            ax.bar(x, v.mean(), width, color=color, yerr=v.std(ddof=1) / np.sqrt(len(v)), capsize=3,
                   error_kw={"ecolor": INK2, "elinewidth": 1}, label=label if i == 0 else None, zorder=2)
            ax.text(x, v.mean() + 2.2, f"GP NLL\n{nll:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.axhline(pool_share, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(f"pool: {pool_share:.0f}%", (0.5, pool_share), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=8.5, color=INK2)
    n10, n20 = (int(e[e.pct == p].n.iloc[0]) for p in groups)
    ax.set_xticks([0, 1], [f"10% of pool ({n10} labels)", f"20% of pool ({n20} labels)"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 75)
    ax.set_ylabel("Feature values in the outer 5%\nof their range (%)", color=INK, fontweight="bold")
    _style(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Energy: uncertainty sampling labels the edges of the design space (mean ± SE, 5 seeds)",
                 x=0.5, ha="center", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)


def plot_energy_data(d: pd.DataFrame, cache: dict, seed: int, out: Path) -> None:
    """Heating load vs relative compactness (building shape), labeled points of one seed at 10%."""
    import matplotlib.pyplot as plt

    split, orders = cache[("energy", seed)]
    sub = d[(d.dataset == "energy") & (d.pct == 10.0) & (d.seed == seed)].set_index("acquirer")
    n = int(sub.n.iloc[0])
    compact, orient = split.x_pool[:, 0], split.x_pool[:, 5]
    at_shape_edge = np.isin(compact, [compact.min(), compact.max()])
    at_orient_edge = np.isin(orient, [orient.min(), orient.max()])
    # 12 discrete shapes: jitter x so points stacked on one shape stay visible.
    jitter = np.random.default_rng(0).uniform(-0.007, 0.007, len(compact))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharex=True, sharey=True)
    for ax, acq in zip(axes, ACQ):
        color, marker, label = STYLE[acq]
        ax.scatter(compact + jitter, split.y_pool, s=5, color=POOL, linewidths=0, zorder=1)
        idx = orders[acq][:n]
        ax.scatter(compact[idx] + jitter[idx], split.y_pool[idx], s=22, color=color, marker=marker,
                   edgecolors="white", linewidths=0.5, zorder=3)
        ax.set_title(label, loc="center", color=INK, fontsize=11, fontweight="bold", pad=29)
        ax.text(0.5, 1.015, f"most / least compact shapes: {100 * at_shape_edge[idx].mean():.0f}% of picks (pool {100 * at_shape_edge.mean():.0f}%)\n"
                            f"extreme orientations: {100 * at_orient_edge[idx].mean():.0f}% (pool {100 * at_orient_edge.mean():.0f}%)"
                            f" · GP NLL {sub.loc[acq].successor_nll:.2f}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=INK2, linespacing=1.3)
        ax.set_xlabel("Relative compactness (building shape)", color=INK2)
        _style(ax)
    axes[0].set_ylabel("Heating load", color=INK, fontweight="bold")
    fig.suptitle(f"Energy: labeled points at 10% of the pool ({n} labels, seed {seed}); grey = pool",
                 x=0.5, ha="center", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)


# Energy input features compared in diag_energy_feature_extremes.png: (column, name, plain description).
ENERGY_FEATURES = [(5, "Orientation", "the direction a building faces"),
                   (1, "Surface area", "the building's outer surface area")]


def plot_energy_feature_extremes(cache: dict, out: Path, pct: float = 10.0) -> None:
    """Share of labeled buildings at a feature's two extreme values, for a feature that
    barely affects heating load (orientation) and one that strongly does (surface area).

    Uncertainty sampling over-samples the extremes of both: it is pulled to the edges
    of every input, whether or not that input matters for the target.
    """
    import matplotlib.pyplot as plt

    res = pd.read_csv("results/transfer.csv")
    res["pct"] = (res.frac * 100).round(1)
    n = int(res[(res.dataset == "energy") & (res.pct == pct)].n.iloc[0])
    fig, axes = plt.subplots(1, len(ENERGY_FEATURES), figsize=(10.5, 4.2), sharey=True)
    for ax, (col, name, description) in zip(axes, ENERGY_FEATURES):
        shares, corrs = {a: [] for a in ACQ}, []
        for seed in range(5):
            split, orders = cache[("energy", seed)]
            values = split.x_pool[:, col]
            extreme = np.isin(values, [values.min(), values.max()])
            corrs.append(np.corrcoef(values, split.y_pool)[0, 1])
            for acq in ACQ:
                shares[acq].append(extreme[orders[acq][:n]].mean())
        for i, acq in enumerate(ACQ):
            v = 100 * np.array(shares[acq])
            ax.bar(i, v.mean(), 0.52, color=STYLE[acq][0], yerr=v.std(ddof=1) / np.sqrt(len(v)), capsize=3,
                   error_kw={"ecolor": INK2, "elinewidth": 1}, zorder=2)
            ax.text(i, v.mean() + 3.5, f"{v.mean():.0f}%", ha="center", va="bottom", fontsize=10, color=INK)
        r = np.mean(corrs)
        strength = "barely affects" if abs(r) < 0.2 else "strongly affects"
        ax.set_title(f"{name}\n", loc="center", color=INK, fontsize=11, fontweight="bold")
        ax.text(0.5, 1.02, f"{description}; {strength} heating load (correlation {r:.2f})",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.set_xticks(range(len(ACQ)), [STYLE[a][2] for a in ACQ])
        ax.set_ylim(0, 100)
        _style(ax)
    axes[0].set_ylabel("Labeled buildings at the feature's\nlowest or highest value (%)", color=INK, fontweight="bold")
    fig.suptitle(f"Energy: uncertainty sampling picks extreme values of every input, relevant or not\n"
                 f"({n} labeled buildings, 10% of the pool; mean ± SE over 5 seeds)",
                 x=0.5, ha="center", color=INK, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150)


def main():
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1, help="seed shown in the multimodal panel")
    parser.add_argument("--energy-seed", type=int, default=4, help="seed shown in the energy data panel")
    args = parser.parse_args()
    d, cache = diagnostics()
    Path("results").mkdir(exist_ok=True)
    d.to_csv("results/regression_selection_diagnostics.csv", index=False)
    out = Path("figures/transfer")
    out.mkdir(parents=True, exist_ok=True)
    plot_multimodal(d, cache, args.seed, out / "diag_multimodal_picks.png")
    plot_energy(d, out / "diag_energy_edges.png")
    plot_energy_data(d, cache, args.energy_seed, out / "diag_energy_picks.png")
    plot_energy_feature_extremes(cache, out / "diag_energy_feature_extremes.png")
    print("Wrote results/regression_selection_diagnostics.csv and figures/transfer/diag_{multimodal_picks,"
          "energy_edges,energy_picks,energy_feature_extremes}.png")


if __name__ == "__main__":
    main()
