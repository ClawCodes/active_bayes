"""SSVAE-ensemble acquisition model: disagreement between independently trained SSVAEs.

Each member is an SSVAE with the successor's settings, trained semi-supervised
exactly as the successor is: the labeled set plus the rest of the pool as
unlabeled data.  Members differ only in their initialization and batch order.
Each gives class probabilities p_m(y | x) from its classifier head, so BALD is
exact (a sum over classes, no Monte Carlo):

    BALD(x) = H[ p_bar(y | x) ] - mean_m H[ p_m(y | x) ],   p_bar = mean_m p_m
"""

from __future__ import annotations

import numpy as np
import torch

from .experiment_config import SSVAEHyperparams
from .ssvae import SSVAE, SSVAEConfig
from .ssvae_training import fit_ssvae


def member_seed(step_seed: int, member: int) -> int:
    return int(np.random.SeedSequence([step_seed, 4, member]).generate_state(1)[0])


def fit_ensemble(
    x_pool: torch.Tensor,
    y_pool: torch.Tensor,
    labeled_idx: np.ndarray,
    hp: SSVAEHyperparams,
    build_kwargs: dict,
    size: int,
    step_seed: int,
) -> list[SSVAE]:
    """Train ``size`` SSVAEs on the labeled points plus the rest of the pool (unlabeled).

    ``x_pool`` / ``y_pool`` are tensors on the training device; only the labels of
    ``labeled_idx`` are read.
    """
    device = x_pool.device
    unlabeled = np.ones(len(x_pool), dtype=bool)
    unlabeled[labeled_idx] = False
    labeled_t = torch.as_tensor(labeled_idx, device=device)
    x_l, y_l = x_pool[labeled_t], y_pool[labeled_t]
    x_u = x_pool[torch.as_tensor(unlabeled, device=device)]
    kwargs = dict(build_kwargs, hidden_dims=tuple(build_kwargs["hidden_dims"]))
    members = []
    for m in range(size):
        seed = member_seed(step_seed, m)
        torch.manual_seed(seed)
        model = SSVAE(SSVAEConfig(**kwargs)).to(device)
        fit_ssvae(model, x_l, y_l, x_u, hp, seed=seed, verbose=False)
        model.eval()
        members.append(model)
    return members


def _entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


@torch.no_grad()
def bald_scores(members: list[SSVAE], x: torch.Tensor) -> torch.Tensor:
    """BALD for each candidate in x (N, d) -> (N,) on the CPU, in float64."""
    probs = torch.stack([m.predict_proba(x).double() for m in members])  # (M, N, C)
    scores = _entropy(probs.mean(0)) - _entropy(probs).mean(0)
    return scores.clamp_min(0.0).cpu()
