"""Input features for the GP acquirer and the GP classification successor.

``pca``: PCA of the pool when the input has more than ``pca_dim`` dimensions,
otherwise the raw inputs.  ``vae``: latent means of an unsupervised VAE trained on
the pool images, precomputed by ``scripts/train_vae_features.py`` and read from
``<data_dir>/features/<dataset>_vae.npz``.  Neither uses any labels, so both are
available before the first label is revealed.

Both are min-max scaled to [0, 1] with pool statistics.  The test set is only
transformed, never fitted on.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.nn import functional as F

from .datasets import DatasetSplit


def feature_maps(
    split: DatasetSplit, kind: str, pca_dim: int | None, seed: int, path=None
) -> tuple[np.ndarray, np.ndarray]:
    """(pool features, test features), float64, scaled to [0, 1] by the pool's range."""
    if kind == "vae":
        stored = np.load(path)
        pool, test = stored["pool"].astype(np.float64), stored["test"].astype(np.float64)
        if pool.shape[0] != len(split.x_pool) or test.shape[0] != len(split.x_test):
            raise ValueError(
                f"{path} has {pool.shape[0]} pool / {test.shape[0]} test rows, but the split has "
                f"{len(split.x_pool)} / {len(split.x_test)}."
            )
    elif kind == "pca":
        pool = split.x_pool.astype(np.float64)
        test = split.x_test.astype(np.float64)
        if pca_dim is not None and pool.shape[1] > pca_dim:
            pca = PCA(n_components=pca_dim, random_state=seed).fit(pool)
            pool, test = pca.transform(pool), pca.transform(test)
    else:
        raise ValueError(f"Unknown feature kind '{kind}'.")
    lo, hi = pool.min(axis=0), pool.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return (pool - lo) / span, (test - lo) / span


# ----------------------------------------------------------------------------- VAE


class VAE(nn.Module):
    """Plain VAE with a Bernoulli decoder, for inputs in [0, 1] (e.g. flattened images)."""

    def __init__(self, input_dim: int, latent_dim: int = 16, hidden_dims: tuple[int, ...] = (512, 256)):
        super().__init__()
        layers, d = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.encoder = nn.Sequential(*layers, nn.Linear(d, 2 * latent_dim))
        layers, d = [], latent_dim
        for h in reversed(hidden_dims):
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.decoder = nn.Sequential(*layers, nn.Linear(d, input_dim))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_var = self.encoder(x).chunk(2, dim=-1)
        return mean, log_var

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        """Negative ELBO per item, averaged over the batch."""
        mean, log_var = self.encode(x)
        z = mean + torch.randn_like(mean) * torch.exp(0.5 * log_var)
        recon = F.binary_cross_entropy_with_logits(self.decoder(z), x, reduction="none").sum(-1)
        kl = 0.5 * (mean.square() + log_var.exp() - 1.0 - log_var).sum(-1)
        return (recon + kl).mean()


def fit_vae(model: VAE, x: torch.Tensor, epochs: int, batch_size: int = 256, lr: float = 1e-3,
            seed: int = 0, verbose: bool = True) -> list[float]:
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x), device=x.device)
        total = 0.0
        for i in range(0, len(x), batch_size):
            loss = model.loss(x[perm[i:i + batch_size]])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(perm[i:i + batch_size])
        history.append(total / len(x))
        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
            print(f"[vae] epoch {epoch + 1}/{epochs}: negative ELBO {history[-1]:.2f}", flush=True)
    return history


@torch.no_grad()
def encode_means(model: VAE, x: torch.Tensor, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    return torch.cat([model.encode(x[i:i + batch_size])[0] for i in range(0, len(x), batch_size)]).cpu().numpy()
