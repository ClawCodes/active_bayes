"""MDN-ensemble acquisition model: approximate epistemic uncertainty from a deep ensemble.

Each member is an MDN (same architecture and settings as the MDN successor) trained
from a different random initialization on the labeled set.  Each member m gives a
full conditional density p_m(y | x), so total and aleatoric uncertainty can be
separated:

    BALD(x) = H[ p_bar(y | x) ] - mean_m H[ p_m(y | x) ],   p_bar = mean_m p_m
            = mean_m KL( p_m(y | x) || p_bar(y | x) )

It is estimated in the KL form by Monte Carlo: draw y from each member's mixture
and average log p_m(y) - log p_bar(y).  Both densities are Gaussian mixtures,
evaluated exactly, so the estimate stays accurate even when a member's
components are very narrow.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import mdn as mdn_module
from .experiment_config import MDNHyperparams
from .models import ACTIVATIONS


def member_seed(step_seed: int, member: int) -> int:
    return int(np.random.SeedSequence([step_seed, 3, member]).generate_state(1)[0])


def fit_ensemble(x: np.ndarray, y: np.ndarray, hp: MDNHyperparams, size: int, step_seed: int) -> list:
    """Train ``size`` MDNs on (x, y), each from its own seeded initialization.

    With early stopping, the epoch count is found once per step (on member 0's
    initialization) and every member is then trained on all points for that long.
    """
    kwargs = dict(lr=hp.lr, batch_size=hp.batch_size, weight_decay=hp.weight_decay, grad_clip=hp.grad_clip)
    epochs = hp.epochs
    members = []
    for m in range(size):
        seed = member_seed(step_seed, m)
        torch.manual_seed(seed)
        model = mdn_module.MDN(
            in_dim=x.shape[1],
            out_dim=1,
            n_components=hp.n_components,
            hidden_dims=tuple(hp.hidden_dims),
            activation=ACTIVATIONS[hp.activation],
            min_sigma=hp.min_sigma,
        )
        if hp.early_stopping and m == 0:
            epochs = mdn_module.early_stopping_epochs(
                model, x, y, max_epochs=hp.epochs, patience=hp.patience,
                val_fraction=hp.val_fraction, seed=seed, **kwargs,
            )
        mdn_module.fit(model, x, y, epochs=epochs, seed=seed, **kwargs)
        members.append(model)
    return members


def _log_mixture(y: torch.Tensor, log_pi: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """log p(y) for y (S, N) under per-point mixtures with params (N, K) -> (S, N)."""
    z = (y.unsqueeze(-1) - mu) / sigma
    comp = -0.5 * z**2 - torch.log(sigma) - 0.5 * math.log(2 * math.pi) + log_pi
    return torch.logsumexp(comp, dim=-1)


@torch.no_grad()
def bald_scores(members: list, x: np.ndarray, n_samples: int, generator: torch.Generator) -> torch.Tensor:
    """BALD for each candidate in x (N, d) -> (N,), estimated as mean_m KL(p_m || p_bar)."""
    params = []
    for model in members:
        pi, mu, sigma = model.mixture_params(x)  # (N, K), (N, K, 1), (N, K, 1)
        params.append((pi.clamp_min(1e-30).log().double(), mu[..., 0].double(), sigma[..., 0].double()))
    n, n_members = params[0][0].shape[0], len(params)
    total = torch.zeros(n, dtype=torch.float64)
    for log_pi, mu, sigma in params:
        comp = torch.multinomial(log_pi.exp(), n_samples, replacement=True, generator=generator)  # (N, S)
        eps = torch.randn(n, n_samples, generator=generator, dtype=torch.float64)
        y = (mu.gather(1, comp) + sigma.gather(1, comp) * eps).T  # (S, N)
        log_p_member = _log_mixture(y, log_pi, mu, sigma)
        log_p_all = torch.stack([_log_mixture(y, *p) for p in params])  # (M, S, N)
        log_p_bar = torch.logsumexp(log_p_all, dim=0) - math.log(n_members)
        total += (log_p_member - log_p_bar).mean(0)
    return (total / n_members).clamp_min(0.0).float()
