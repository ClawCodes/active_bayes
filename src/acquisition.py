"""The acquire step: build a priority-ordered dataset from the pool.

Terminology (pool-based active learning):
    U       the pool (``split.x_pool``), everything except the held-out test set
    W       warm start: the first ``warm_start`` points of the seeded uniform
            permutation of U, labeled before any acquisition
    L       labeled set; starts as W and grows by ``k`` points per step
    U \\ L   candidates; every step scores all of them with the acquisition
            function and labels the top ``k`` (labels are read from ``y_pool``)

The result is an order over pool indices.  Because selection is greedy, the
first ``n`` points of an order acquired up to ``max_budget`` are exactly what
an acquisition run with budget ``n`` would have produced, so successors are
trained on prefixes of a single run.

``random`` uses the uniform permutation itself, so it shares the warm start of
every other method with the same seed.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pyro
import torch
from linear_operator.utils.warnings import NumericalWarning
from sklearn.decomposition import PCA

from .acquisition_functions import finalize, score
from .datasets import DatasetSplit, uniform_acquisition_order
from .experiment_config import ENSEMBLE_METHODS, AcquisitionConfig, MDNHyperparams
from .gp_models import AcquisitionGP
from .mdn_ensemble import bald_scores, fit_ensemble


@dataclass
class AcquiredDataset:
    """A priority order over the pool, in acquisition order."""

    pool_index: np.ndarray  # (n,) int64, index into split.x_pool
    step: np.ndarray  # (n,) int64, 0 for the warm start
    rank: np.ndarray  # (n,) int64, rank within its step (0 = best)
    score: np.ndarray  # (n,) float64, acquisition score when selected (NaN for W / random)
    is_initial: np.ndarray  # (n,) bool, part of the warm start

    def __len__(self) -> int:
        return len(self.pool_index)

    def append(self, pool_index, step, scores) -> None:
        n = len(pool_index)
        self.pool_index = np.concatenate([self.pool_index, np.asarray(pool_index, dtype=np.int64)])
        self.step = np.concatenate([self.step, np.full(n, step, dtype=np.int64)])
        self.rank = np.concatenate([self.rank, np.arange(n, dtype=np.int64)])
        self.score = np.concatenate([self.score, np.asarray(scores, dtype=np.float64)])
        self.is_initial = np.concatenate([self.is_initial, np.zeros(n, dtype=bool)])

    @classmethod
    def warm_start(cls, pool_index: np.ndarray) -> "AcquiredDataset":
        n = len(pool_index)
        return cls(
            pool_index=np.asarray(pool_index, dtype=np.int64),
            step=np.zeros(n, dtype=np.int64),
            rank=np.arange(n, dtype=np.int64),
            score=np.full(n, np.nan),
            is_initial=np.ones(n, dtype=bool),
        )


def gp_features(split: DatasetSplit, cfg: AcquisitionConfig, seed: int) -> torch.Tensor:
    """GP input space: optional PCA of the pool, then min-max scaling to [0, 1].

    Only pool inputs are used (they are unlabeled data, available before any
    label is revealed); the test set is never touched.
    """
    x = split.x_pool.astype(np.float64)
    if cfg.pca_dim is not None and x.shape[1] > cfg.pca_dim:
        x = PCA(n_components=cfg.pca_dim, random_state=seed).fit_transform(x)
    lo, hi = x.min(axis=0), x.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return torch.as_tensor((x - lo) / span, dtype=torch.float64)


def _step_seed(seed: int, step: int) -> int:
    return int(np.random.SeedSequence([seed, 2, step]).generate_state(1)[0])


def acquire(
    split: DatasetSplit,
    cfg: AcquisitionConfig,
    seed: int,
    existing: AcquiredDataset | None = None,
    verbose: bool = True,
    checkpoint: Callable[[AcquiredDataset], None] | None = None,
    mdn_hp: MDNHyperparams | None = None,
) -> AcquiredDataset:
    """Acquire up to ``cfg.max_budget`` points, extending ``existing`` if given.

    ``checkpoint(acquired)`` is called after the warm start and then after every
    step (MAP, ensemble) or every NUTS refit boundary (NUTS), so a crashed run can
    resume and make the same choices as an uninterrupted one.

    ``mdn_hp`` configures the ensemble members for ``mdn-bald`` (required there).
    The ensemble is retrained from scratch every step on the raw inputs (each MDN
    standardizes its own data), so resumed runs also match uninterrupted ones.
    """
    n_pool = len(split.x_pool)
    budget = min(cfg.max_budget, n_pool)
    order = uniform_acquisition_order(n_pool, seed)

    if cfg.method == "random":
        acquired = AcquiredDataset.warm_start(order[: cfg.warm_start])
        rest = order[cfg.warm_start : budget]
        for i in range(0, len(rest), cfg.k):
            acquired.append(rest[i : i + cfg.k], step=1 + i // cfg.k, scores=np.full(len(rest[i : i + cfg.k]), np.nan))
        return acquired

    acquired = existing if existing is not None else AcquiredDataset.warm_start(order[: cfg.warm_start])
    if len(acquired) >= budget:
        return acquired

    use_ensemble = cfg.method in ENSEMBLE_METHODS
    if use_ensemble and mdn_hp is None:
        raise ValueError(f"Acquisition '{cfg.method}' needs the MDN settings (mdn_hp).")

    if (not use_ensemble and existing is not None and cfg.resolved_inference() == 'nuts'
            and int(existing.step.max()) % cfg.nuts_refit_every != 0):
        raise ValueError('Cannot extend this NUTS order between refit boundaries: cached hyperparameter samples were not saved.')

    if checkpoint is not None and existing is None:
        checkpoint(acquired)

    x_all = gp_features(split, cfg, seed)
    y_all = torch.as_tensor(split.y_pool)
    if split.task == "regression":
        y_all = y_all.to(torch.float64)

    inference = f"ensemble of {cfg.ensemble_size} MDNs" if use_ensemble else cfg.resolved_inference()
    gp = None if use_ensemble else AcquisitionGP(
        task=split.task,
        num_classes=split.num_classes,
        inference=inference,
        ard=cfg.ard,
        lr=cfg.gp_lr,
        epochs=cfg.gp_epochs,
        nuts_samples=cfg.nuts_samples,
        nuts_warmup=cfg.nuts_warmup,
        nuts_chains=cfg.nuts_chains,
    )

    labeled_mask = np.zeros(n_pool, dtype=bool)
    labeled_mask[acquired.pool_index] = True
    step = int(acquired.step.max()) + 1
    start, t0 = len(acquired), time.time()
    if verbose:
        print(
            f"[acquire] {cfg.method} ({inference}) on {split.name}: "
            f"{len(acquired)} -> {budget} labeled, pool={n_pool}, gp_dim={x_all.shape[1]}"
        )

    while len(acquired) < budget:
        step_seed = _step_seed(seed, step)
        torch.manual_seed(step_seed)
        pyro.set_rng_seed(step_seed)
        generator = torch.Generator().manual_seed(step_seed)

        candidates = np.flatnonzero(~labeled_mask)
        if use_ensemble:
            idx = acquired.pool_index
            members = fit_ensemble(split.x_pool[idx], split.y_pool[idx], mdn_hp, cfg.ensemble_size, step_seed)
            scores = torch.cat(
                [
                    bald_scores(members, split.x_pool[candidates[i : i + cfg.chunk_size]], cfg.ensemble_mc_samples, generator)
                    for i in range(0, len(candidates), cfg.chunk_size)
                ]
            )
            if not torch.isfinite(scores).all():
                raise RuntimeError(
                    f'Acquisition stopped at step {step} with {len(acquired)} labels because the '
                    f'ensemble gave non-finite BALD scores. The last completed checkpoint is retained.'
                )
        else:
            labeled = torch.as_tensor(acquired.pool_index)
            x_l, y_l = x_all[labeled], y_all[labeled]
            if split.task == "regression":
                y_l = (y_l - y_l.mean()) / (y_l.std() + 1e-8)  # standardize, as in the partner code
            run_nuts = (step - 1) % cfg.nuts_refit_every == 0
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings('error', message='CG terminated.*', category=NumericalWarning)
                    gp.fit(x_l, y_l, run_nuts=run_nuts)
                    raw = torch.cat(
                        [score(cfg.method, gp, x_all[candidates[i : i + cfg.chunk_size]], cfg, generator)
                         for i in range(0, len(candidates), cfg.chunk_size)]
                    )
                    scores = finalize(cfg.method, raw, cfg)
                    if not torch.isfinite(raw).all() or not torch.isfinite(scores).all():
                        raise FloatingPointError('Non-finite acquisition scores')
            except (NumericalWarning, FloatingPointError) as exc:
                raise RuntimeError(
                    f'Acquisition stopped at step {step} with {len(acquired)} labels because '
                    f'the GP calculation was unreliable: {exc}. The last completed checkpoint is retained.'
                ) from exc
        k = min(cfg.k, budget - len(acquired))
        top = torch.topk(scores, k)
        chosen = candidates[top.indices.numpy()]
        acquired.append(chosen, step=step, scores=top.values.numpy())
        labeled_mask[chosen] = True

        # A resumed NUTS run must start at a refit boundary: cached posterior
        # samples from intermediate steps are not stored in the checkpoint.
        if checkpoint is not None and (inference != 'nuts' or step % cfg.nuts_refit_every == 0):
            checkpoint(acquired)

        if verbose and (step % 10 == 0 or len(acquired) == budget):
            done = len(acquired) - start
            rate = (time.time() - t0) / max(done, 1)
            print(
                f"[acquire]   step {step}: labeled={len(acquired)}/{budget}, "
                f"last score={top.values[0].item():.4g}, {rate:.2f}s/point"
            )
        step += 1
    return acquired
