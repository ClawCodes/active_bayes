"""Acquisition functions: GP posterior at candidate points -> one score per candidate.

Higher score = more useful to label.  The regression formulas follow
``Hessian_Active_Learning_new.py`` (VarianceAcquisition,
VarianceHessianAcquisition, BALD, BQBC); they are rewritten here as plain
functions of an :class:`~src.gp_models.AcquisitionGP` so they can score a
finite pool instead of being optimized over a continuous box.

Regression (latent mean/variance with S hyperparameter samples, S = 1 for MAP):
    variance          mean_s std_s(x)
    variance-hessian  lambda * std~(x) + (1 - lambda) * trH~(x), where std = mean_s std_s(x),
                      trH = mean_s tr H_s(x) (H_s = Hessian of the posterior mean w.r.t. x),
                      and ~ is min-max scaling to [0, 1] over the current candidates
    BALD              0.5 log(mean_s var_s) - mean_s 0.5 log var_s
    bqbc              Var_s[mean_s(x)]

Classification (T = S * n_latent Monte Carlo class-probability vectors p_t):
    entropy           H[mean_t p_t]
    BALD              H[mean_t p_t] - mean_t H[p_t]
    vote-entropy      entropy of the argmax-vote proportions across the T committee members
"""

from __future__ import annotations

import torch

from .experiment_config import AcquisitionConfig
from .gp_models import AcquisitionGP

EPS = 1e-9


def _entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * torch.log(p + EPS)).sum(-1)


def _posterior_mean_hessian_trace(gp: AcquisitionGP, x: torch.Tensor) -> torch.Tensor:
    """mean_s tr H_s(x) for every candidate, using one backward pass per input dimension.

    The posterior mean at one candidate does not depend on the other candidates,
    so derivatives of the summed mean give per-candidate derivatives.
    """
    x = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        mean = gp.latent_mean(x)  # (S, n)
        (grad,) = torch.autograd.grad(mean.sum(), x, create_graph=True)  # (n, d)
        trace = torch.zeros(len(x), dtype=x.dtype, device=x.device)
        for j in range(x.shape[1]):
            (second,) = torch.autograd.grad(grad[:, j].sum(), x, retain_graph=True)
            trace = trace + second[:, j]
    return trace.detach() / mean.shape[0]


def score(
    method: str,
    gp: AcquisitionGP,
    x: torch.Tensor,
    cfg: AcquisitionConfig,
    generator: torch.Generator,
) -> torch.Tensor:
    """Acquisition scores for candidates ``x`` (n, d) -> (n,)."""
    if gp.task == "regression":
        mean, var = gp.latent(x)  # (S, n)
        if method == "variance":
            return var.sqrt().mean(0)
        if method == "variance-hessian":
            # Raw terms (n, 2); they are normalized over all candidates in finalize().
            trace = _posterior_mean_hessian_trace(gp, x)
            if cfg.hessian_abs:
                trace = trace.abs()
            return torch.stack([var.sqrt().mean(0), trace], dim=-1)
        if method == "BALD":
            return 0.5 * torch.log(var.mean(0) + EPS) - 0.5 * torch.log(var + EPS).mean(0)
        if method == "bqbc":
            return mean.var(0, unbiased=False)
    else:
        probs = gp.class_probs(x, cfg.n_latent_samples, generator)  # (T, n, C)
        mean_probs = probs.mean(0)
        if method == "entropy":
            return _entropy(mean_probs)
        if method == "BALD":
            return _entropy(mean_probs) - _entropy(probs).mean(0)
        if method == "vote-entropy":
            votes = torch.nn.functional.one_hot(probs.argmax(-1), probs.shape[-1])  # (T, n, C)
            return _entropy(votes.to(probs.dtype).mean(0))
    raise ValueError(f"Acquisition '{method}' is not defined for {gp.task}.")


def _min_max(t: torch.Tensor) -> torch.Tensor:
    span = t.max() - t.min()
    return (t - t.min()) / span if span > 0 else torch.zeros_like(t)


def finalize(method: str, raw: torch.Tensor, cfg: AcquisitionConfig) -> torch.Tensor:
    """Turn the concatenated per-chunk output of :func:`score` into final scores.

    variance-hessian: std and curvature live on unrelated scales (curvature can be
    hundreds of times larger), so each is min-max scaled to [0, 1] over the
    current candidates before mixing; otherwise lambda would not weight them.
    """
    if method == "variance-hessian":
        std, trace = raw[:, 0], raw[:, 1]
        if cfg.hessian_normalize:
            std, trace = _min_max(std), _min_max(trace)
        lam = cfg.hessian_lambda
        return lam * std + (1 - lam) * trace
    return raw
