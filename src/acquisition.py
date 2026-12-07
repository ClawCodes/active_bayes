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

from . import mdn_ensemble, ssvae_ensemble
from .acquisition_functions import finalize, score
from .datasets import DatasetSplit, uniform_acquisition_order
from .experiment_config import ENSEMBLE_METHODS, AcquisitionConfig, MDNHyperparams, SSVAEHyperparams
from .features import feature_maps
from .gp_models import AcquisitionGP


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


def gp_features(split: DatasetSplit, cfg: AcquisitionConfig, seed: int, features_file=None) -> torch.Tensor:
    """GP input space for the pool: PCA (or raw) inputs or VAE latents, scaled to [0, 1].

    Only pool inputs are used (they are unlabeled data, available before any
    label is revealed); see ``features.feature_maps``.
    """
    pool, _ = feature_maps(split, cfg.features, cfg.pca_dim, seed, features_file)
    return torch.as_tensor(pool, dtype=torch.float64)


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
    ssvae_hp: SSVAEHyperparams | None = None,
    ssvae_build: dict | None = None,
    features_file=None,
    device: torch.device | str = "cpu",
) -> AcquiredDataset:
    """Acquire up to ``cfg.max_budget`` points, extending ``existing`` if given.

    ``checkpoint(acquired)`` is called after the warm start and then after every
    step (MAP, ensemble) or every NUTS refit boundary (NUTS), so a crashed run can
    resume and make the same choices as an uninterrupted one.

    ``mdn_hp`` configures the ensemble members for ``mdn-bald``, and ``ssvae_hp`` /
    ``ssvae_build`` (hyperparameters and constructor kwargs) those for ``ssvae-bald``.
    Ensembles are retrained from scratch every step on the raw inputs, so resumed
    runs also match uninterrupted ones.  SSVAE members train on ``device``; the GP
    always runs on the CPU.  ``features_file`` is the VAE feature file when
    ``cfg.features == "vae"``.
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
    if cfg.method == "mdn-bald" and mdn_hp is None:
        raise ValueError("Acquisition 'mdn-bald' needs the MDN settings (mdn_hp).")
    if cfg.method == "ssvae-bald" and (ssvae_hp is None or ssvae_build is None):
        raise ValueError("Acquisition 'ssvae-bald' needs the SSVAE settings (ssvae_hp, ssvae_build).")

    if (not use_ensemble and existing is not None and cfg.resolved_inference() == 'nuts'
            and int(existing.step.max()) % cfg.nuts_refit_every != 0):
        raise ValueError('Cannot extend this NUTS order between refit boundaries: cached hyperparameter samples were not saved.')

    if checkpoint is not None and existing is None:
        checkpoint(acquired)

    if use_ensemble:
        x_all = y_all = None
        if cfg.method == "ssvae-bald":
            x_dev = torch.as_tensor(split.x_pool, device=device)
            y_dev = torch.as_tensor(split.y_pool, device=device)
    else:
        x_all = gp_features(split, cfg, seed, features_file)
        y_all = torch.as_tensor(split.y_pool)
        if split.task == "regression":
            y_all = y_all.to(torch.float64)

    member = {"mdn-bald": "MDNs", "ssvae-bald": "SSVAEs"}.get(cfg.method)
    inference = f"ensemble of {cfg.ensemble_size} {member}" if use_ensemble else cfg.resolved_inference()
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
        dirichlet=cfg.dirichlet,
    )

    labeled_mask = np.zeros(n_pool, dtype=bool)
    labeled_mask[acquired.pool_index] = True
    step = int(acquired.step.max()) + 1
    start, t0 = len(acquired), time.time()
    if verbose:
        print(
            f"[acquire] {cfg.method} ({inference}) on {split.name}: "
            f"{len(acquired)} -> {budget} labeled, pool={n_pool}"
            + ("" if x_all is None else f", gp_dim={x_all.shape[1]}")
        )

    while len(acquired) < budget:
        step_seed = _step_seed(seed, step)
        torch.manual_seed(step_seed)
        pyro.set_rng_seed(step_seed)
        generator = torch.Generator().manual_seed(step_seed)

        candidates = np.flatnonzero(~labeled_mask)
        if cfg.method == "mdn-bald":
            idx = acquired.pool_index
            members = mdn_ensemble.fit_ensemble(split.x_pool[idx], split.y_pool[idx], mdn_hp, cfg.ensemble_size, step_seed)
            scores = torch.cat(
                [
                    mdn_ensemble.bald_scores(
                        members, split.x_pool[candidates[i : i + cfg.chunk_size]], cfg.ensemble_mc_samples, generator
                    )
                    for i in range(0, len(candidates), cfg.chunk_size)
                ]
            )
        elif cfg.method == "ssvae-bald":
            members = ssvae_ensemble.fit_ensemble(
                x_dev, y_dev, acquired.pool_index, ssvae_hp, ssvae_build, cfg.ensemble_size, step_seed
            )
            cand_dev = torch.as_tensor(candidates, device=device)
            scores = torch.cat(
                [
                    ssvae_ensemble.bald_scores(members, x_dev[cand_dev[i : i + cfg.chunk_size]])
                    for i in range(0, len(candidates), cfg.chunk_size)
                ]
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
        if use_ensemble and not torch.isfinite(scores).all():
            raise RuntimeError(
                f'Acquisition stopped at step {step} with {len(acquired)} labels because the '
                f'ensemble gave non-finite BALD scores. The last completed checkpoint is retained.'
            )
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
