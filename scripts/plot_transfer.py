"""Figures for the regression transfer study (reads results/transfer.csv and stored orders).

F1  learning curves: test NLL vs % of pool, rows = dataset, columns = successor
F2  Lowell-style table: NLL change vs random at 10% and 20% of the pool
F3  where each acquirer's picks land (1-D datasets) under the true data structure
F4  the specification test: ensemble-vs-GP acquirer advantage for the MDN successor,
    ordered by how badly a GP fits each dataset

Usage (from the repository root):
    uv run python scripts/plot_transfer.py [--csv results/transfer.csv] [--out figures/transfer]
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
ACQ = {  # fixed categorical order and colours (validated palette, slots 1-3)
    "random": ("Uniform random", "#257de0"),
    "variance": ("GP variance", "#f47230"),
    "mdn-bald": ("MDN-ensemble BALD", "#00b894"),
}
SUCC = {"gp": "GP successor", "mdn": "MDN successor"}
ORDER = ["homoscedastic", "heteroscedastic", "multimodal", "concrete", "energy"]
NATIVE = {("variance", "gp"), ("mdn-bald", "mdn")}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def se(x):
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0


def fig1(df, datasets, out):
    curves = df[df.acquirer != "all"]
    upper = df[df.acquirer == "all"]
    fig, axes = plt.subplots(len(datasets), 2, figsize=(10, 2.7 * len(datasets)), squeeze=False)
    for r, ds in enumerate(datasets):
        for c, succ in enumerate(SUCC):
            ax = axes[r][c]
            style(ax)
            sub = curves[(curves.dataset == ds) & (curves.successor == succ)]
            tops = []
            stats = {}
            for acq, (label, color) in ACQ.items():
                g = sub[sub.acquirer == acq].groupby("frac").nll
                if g.ngroups == 0:
                    continue
                m, s = g.mean(), g.apply(se)
                stats[acq] = (m, s)
                tops.extend(m[m.index >= 0.05].values + s[m.index >= 0.05].values)
            lo = min(min(m.values - s.values) for m, s in stats.values()) if stats else 0
            up_rows = upper[(upper.dataset == ds) & (upper.successor == succ)].nll
            if len(up_rows):
                lo = min(lo, up_rows.mean())
            hi = max(tops) if tops else lo + 1
            pad = 0.08 * (hi - lo if hi > lo else 1)
            ax.set_ylim(lo - pad, hi + pad)
            for acq, (m, s) in stats.items():
                label, color = ACQ[acq]
                x = 100 * m.index.values
                ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, linewidth=0)
                ax.plot(x, m, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor="white",
                        markeredgewidth=1.5, label=label, zorder=3)
                clipped = m.values > hi + pad
                if clipped.any():
                    ax.plot(x[clipped], np.full(clipped.sum(), hi + pad * 0.6), linestyle="none", marker="^",
                            color=color, markersize=7, clip_on=False, zorder=4)
            if len(up_rows):
                ax.axhline(up_rows.mean(), color=INK2, linewidth=1, linestyle=(0, (4, 3)))
                ax.annotate("all pool labels", (2.5, up_rows.mean()), xytext=(0, 4), textcoords="offset points",
                            ha="left", color=INK2, fontsize=8)
            ax.set_xticks([2.5, 5, 10, 15, 20, 25], ["2.5", "5", "10", "15", "20", "25"])
            if r == 0:
                ax.set_title(SUCC[succ], loc="left", fontsize=11)
            if c == 0:
                ax.set_ylabel(f"{ds}\ntest NLL", color=INK)
            if r == len(datasets) - 1:
                ax.set_xlabel("Labeled points (% of pool)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Test NLL by labeling budget (mean ± SE over seeds; ▲ = off the top of the axis)",
                 x=0.01, ha="left", color=INK, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / fig.get_figheight()))
    fig.legend(handles, labels, loc="upper left", ncol=3, frameon=False,
               bbox_to_anchor=(0.005, 1 - 0.28 / fig.get_figheight()))
    fig.savefig(out / "f1_learning_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def paired_delta(df, ds, acq, succ, frac):
    """Per-seed NLL(acq) - NLL(random), for the same successor and budget."""
    a = df[(df.dataset == ds) & (df.successor == succ) & (df.frac == frac)]
    x = a[a.acquirer == acq].set_index("seed").nll
    r = a[a.acquirer == "random"].set_index("seed").nll
    d = (x - r).dropna()
    return d


def fig2(df, datasets, out):
    rows = [(acq, succ) for acq in ("variance", "mdn-bald") for succ in SUCC]
    cols = [(ds, f) for ds in datasets for f in (0.10, 0.20)]
    vals = np.full((len(rows), len(cols)), np.nan)
    sig = np.zeros_like(vals, dtype=bool)
    counts = defaultdict(lambda: [0, 0])
    for i, (acq, succ) in enumerate(rows):
        for j, (ds, f) in enumerate(cols):
            d = paired_delta(df, ds, acq, succ, f)
            if len(d):
                vals[i, j] = d.mean()
                sig[i, j] = len(d) > 1 and abs(d.mean()) > 2 * se(d)
                kind = "native" if (acq, succ) in NATIVE else "transfer"
                counts[kind][0] += int(d.mean() < 0)
                counts[kind][1] += 1
    lim = max(0.05, np.nanpercentile(np.abs(vals), 90)) if np.isfinite(vals).any() else 1
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#f47230"])
    fig, ax = plt.subplots(figsize=(max(1.0 * len(cols), 2.4) + 3.2, 0.75 * len(rows) + 2.0))
    ax.imshow(np.clip(vals, -lim, lim), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isfinite(vals[i, j]):
                ax.text(j, i, f"{vals[i, j]:+.2f}", ha="center", va="center", color=INK, fontsize=9,
                        fontweight="bold" if sig[i, j] else "normal")
    ax.set_yticks(range(len(rows)), [f"{ACQ[a][0]} → {SUCC[s].split()[0]}" + ("  (native)" if (a, s) in NATIVE else "")
                                      for a, s in rows])
    ax.set_xticks(range(len(cols)), [f"{int(f * 100)}%" for ds, f in cols], fontsize=9)
    for j, ds in enumerate(datasets):
        ax.text(2 * j + 0.5, -0.6, ds, ha="center", va="bottom", fontsize=9, color=INK)
        if j:
            ax.axvline(2 * j - 0.5, color="white", linewidth=3)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    n, t = counts["native"], counts["transfer"]
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_title(f"NLL change vs random (blue = better than random; bold = beyond 2 SE)\n"
                 f"Beats random: native {n[0]} of {n[1]} cells, transfer {t[0]} of {t[1]} cells",
                 loc="left", fontsize=10, pad=22)
    fig.tight_layout()
    fig.savefig(out / "f2_delta_vs_random.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig3(datasets, seeds, out):
    from src import acquired_store
    from src.datasets import load_dataset
    from scripts.train_transfer import make_cfg

    one_d = [d for d in ("homoscedastic", "heteroscedastic", "multimodal") if d in datasets]
    if not one_d:
        return
    truth = {
        "homoscedastic": ("noise std σ(x)", lambda x: np.full_like(x, 0.15)),
        "heteroscedastic": ("noise std σ(x)", lambda x: 0.05 + 0.3 * np.abs(x)),
        "multimodal": ("gap between branches", lambda x: 2 * np.abs(np.sin(2 * x))),
    }
    fig, axes = plt.subplots(1 + len(ACQ), len(one_d), figsize=(4.2 * len(one_d), 1.35 * (1 + len(ACQ)) + 0.8),
                             sharex="col", squeeze=False, gridspec_kw={"height_ratios": [1.2] + [1] * len(ACQ)})
    for c, ds in enumerate(one_d):
        split = load_dataset(make_cfg(ds, 0, "variance", "mdn", 1).data, 0)
        lo, hi = float(split.x_pool.min()), float(split.x_pool.max())
        xs = np.linspace(lo, hi, 300)
        label, f = truth[ds]
        ax = axes[0][c]
        ax.fill_between(xs, 0, f(xs), color=INK2, alpha=0.25, linewidth=0)
        ax.plot(xs, f(xs), color=INK2, linewidth=1.5)
        ax.set_title(ds, loc="left", fontsize=11)
        ax.set_ylabel(label, fontsize=8)
        ax.set_ylim(0, None)
        n10 = None
        for r, (acq, (alabel, color)) in enumerate(ACQ.items(), start=1):
            ax = axes[r][c]
            style(ax)
            xs_sel = []
            for seed in seeds:
                cfg = make_cfg(ds, seed, acq, "mdn", 1)
                n10 = max(cfg.acquisition.warm_start, round(0.10 * len(split.x_pool)))
                stored = acquired_store.load_acquired(cfg)
                if stored is None or len(stored) < n10:
                    continue
                picks = stored.pool_index[cfg.acquisition.warm_start:n10]
                xs_sel.append(split.x_pool[picks, 0])
            if xs_sel:
                ax.hist(np.concatenate(xs_sel), bins=30, range=(lo, hi), color=color, alpha=0.85,
                        edgecolor="white", linewidth=0.5)
            if c == 0:
                ax.set_ylabel(alabel, fontsize=8, color=INK)
        axes[-1][c].set_xlabel("x")
    fig.suptitle("Where each acquirer labels (picks after the warm start, up to 10% of pool, all seeds)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / "f3_where_picks_land.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig4(df, datasets, out):
    upper = df[df.acquirer == "all"]
    rows = []
    for ds in datasets:
        u = upper[upper.dataset == ds].pivot_table(index="seed", columns="successor", values="nll")
        if not {"gp", "mdn"} <= set(u.columns):
            continue
        gap = float((u["gp"] - u["mdn"]).mean())
        sub = df[(df.dataset == ds) & (df.successor == "mdn") & (df.frac >= 0.05)]
        p = sub.pivot_table(index=["seed", "frac"], columns="acquirer", values="nll")
        if not {"variance", "mdn-bald"} <= set(p.columns):
            continue
        adv = (p["variance"] - p["mdn-bald"]).groupby("seed").mean()
        rows.append((ds, gap, adv.mean(), se(adv)))
    if not rows:
        return
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    style(ax)
    ax.axhline(0, color=INK2, linewidth=1)
    x = np.arange(len(rows))
    ax.errorbar(x, [r[2] for r in rows], yerr=[r[3] for r in rows], fmt="o", color=ACQ["mdn-bald"][1],
                markersize=9, markeredgecolor="white", markeredgewidth=1.5, capsize=4, linewidth=2)
    ax.set_xticks(x, [f"{r[0]}\nGP misfit {r[1]:+.2f}" for r in rows])
    ax.set_ylabel("MDN-successor NLL: GP acquirer − ensemble\n(above 0 = ensemble picked better data)")
    ax.set_title("Does the better-specified acquirer help more as the GP's misfit grows?\n"
                 "Datasets ordered by GP misfit = full-pool NLL(GP) − NLL(MDN); mean ± SE over seeds, budgets 5–25%",
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "f4_specification_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/transfer.csv")
    parser.add_argument("--out", default="figures/transfer")
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    datasets = [d for d in ORDER if d in set(df.dataset)]
    seeds = sorted(set(df.seed))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig1(df, datasets, out)
    fig2(df, datasets, out)
    fig3(datasets, seeds, out)
    fig4(df, datasets, out)
    print(f"Wrote figures to {out}/")


if __name__ == "__main__":
    main()
