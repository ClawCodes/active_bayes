"""Model registry giving MDN and SSVAE a uniform build / train / evaluate interface."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn

import gpytorch

from . import mdn as mdn_module
from .datasets import DatasetSplit
from .experiment_config import GPCHyperparams, GPHyperparams, MDNHyperparams, SSVAEHyperparams
from .features import feature_maps
from .gp_models import _ExactGP, _exact, dirichlet_targets
from .ssvae import SSVAE, SSVAEConfig
from .ssvae_training import evaluate_ssvae, fit_ssvae

ACTIVATIONS: dict[str, type[nn.Module]] = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}


@dataclass(frozen=True)
class ModelSpec:
    # (hyperparams, split, dataset_name) -> JSON-serializable constructor kwargs
    build_kwargs: Callable[..., dict]
    # constructor kwargs -> fresh module
    construct: Callable[[dict], nn.Module]
    # (model, hyperparams, split, labeled_idx, seed, device) -> history dict
    train: Callable[..., dict]
    # (model, split, device) -> metrics dict
    evaluate: Callable[..., dict]


# ----------------------------------------------------------------------------- MDN


def _mdn_build_kwargs(hp: MDNHyperparams, split: DatasetSplit, dataset_name: str) -> dict:
    return {
        "in_dim": split.input_dim,
        "out_dim": 1,
        "n_components": hp.n_components,
        "hidden_dims": list(hp.hidden_dims),
        "activation": hp.activation,
        "min_sigma": hp.min_sigma,
    }


def _mdn_construct(kwargs: dict) -> nn.Module:
    kwargs = dict(kwargs)
    kwargs["activation"] = ACTIVATIONS[kwargs["activation"]]
    kwargs["hidden_dims"] = tuple(kwargs["hidden_dims"])
    return mdn_module.MDN(**kwargs)


def _mdn_train(model, hp: MDNHyperparams, split: DatasetSplit, labeled_idx: np.ndarray, seed: int, device) -> dict:
    # Only the labeled points are used (early stopping holds out some of them); the
    # test set stays untouched.
    x, y = split.x_pool[labeled_idx], split.y_pool[labeled_idx]
    kwargs = dict(lr=hp.lr, batch_size=hp.batch_size, weight_decay=hp.weight_decay, grad_clip=hp.grad_clip)
    if hp.early_stopping:
        return mdn_module.fit_early_stopped(model, x, y, max_epochs=hp.epochs, patience=hp.patience,
                                            val_fraction=hp.val_fraction, seed=seed, **kwargs)
    return mdn_module.fit(model, x, y, epochs=hp.epochs, verbose=True, seed=seed, **kwargs)


def _mdn_evaluate(model, split: DatasetSplit, device) -> dict:
    return {
        "nll": model.nll(split.x_test, split.y_test),
        "rmse": mdn_module.rmse(model, split.x_test, split.y_test),
    }


# ----------------------------------------------------------------------------- SSVAE


def _ssvae_build_kwargs(hp: SSVAEHyperparams, split: DatasetSplit, dataset_name: str) -> dict:
    likelihood = hp.likelihood
    if likelihood == "auto":
        likelihood = "bernoulli" if dataset_name == "fashion_mnist" else "gaussian"
    return asdict(
        SSVAEConfig(
            input_dim=split.input_dim,
            num_classes=split.num_classes,
            latent_dim=hp.latent_dim,
            hidden_dims=tuple(hp.hidden_dims),
            likelihood=likelihood,
            classifier_dropout=hp.classifier_dropout,
        )
    )


def _ssvae_construct(kwargs: dict) -> nn.Module:
    kwargs = dict(kwargs)
    kwargs["hidden_dims"] = tuple(kwargs["hidden_dims"])
    return SSVAE(SSVAEConfig(**kwargs))


def _ssvae_train(model, hp: SSVAEHyperparams, split: DatasetSplit, labeled_idx: np.ndarray, seed: int, device) -> dict:
    # Labeled: the selected pool points. Unlabeled: the rest of the pool, labels discarded.
    unlabeled_mask = np.ones(len(split.x_pool), dtype=bool)
    unlabeled_mask[labeled_idx] = False
    x = torch.as_tensor(split.x_pool, device=device)
    y = torch.as_tensor(split.y_pool, device=device)
    labeled_t = torch.as_tensor(labeled_idx, device=device)
    return fit_ssvae(
        model,
        x[labeled_t],
        y[labeled_t],
        x[torch.as_tensor(unlabeled_mask, device=device)],
        hp,
        seed=seed,
    )


def _ssvae_evaluate(model, split: DatasetSplit, device) -> dict:
    return evaluate_ssvae(
        model,
        torch.as_tensor(split.x_test, device=device),
        torch.as_tensor(split.y_test, device=device),
    )


# ----------------------------------------------------------------------------- GP


class GPSuccessor(nn.Module):
    """Exact GP regression successor with the acquisition GP's assumptions.

    RBF kernel (ARD), zero mean on standardized y, one Gaussian noise level for
    every x, hyperparameters fit by MAP.  Inputs are min-max scaled with the
    pool's range.  The training data are buffers, so the model reloads from its
    state_dict.
    """

    def __init__(self, in_dim: int, ard: bool = True):
        super().__init__()
        f64 = torch.float64
        self.register_buffer("train_x", torch.zeros(1, in_dim, dtype=f64))  # raw inputs
        self.register_buffer("train_y", torch.zeros(1, dtype=f64))  # standardized targets
        self.register_buffer("x_lo", torch.zeros(in_dim, dtype=f64))
        self.register_buffer("x_span", torch.ones(in_dim, dtype=f64))
        self.register_buffer("y_mean", torch.zeros((), dtype=f64))
        self.register_buffer("y_std", torch.ones((), dtype=f64))
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_prior=gpytorch.priors.LogNormalPrior(0.0, 1.73),
            noise_constraint=gpytorch.constraints.Positive(),
        )
        self.gp = _ExactGP(self.train_x, self.train_y, likelihood, None, ard).to(f64)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # The number of training points is only known after training: resize first.
        for name in ("train_x", "train_y"):
            if prefix + name in state_dict:
                setattr(self, name, torch.empty_like(state_dict[prefix + name]))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _scale(self, x) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(x), dtype=torch.float64, device=self.train_x.device)
        return (x - self.x_lo) / self.x_span

    def set_data(self, x_pool: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
        f64 = torch.float64
        lo, hi = x_pool.min(axis=0), x_pool.max(axis=0)
        self.x_lo = torch.as_tensor(lo, dtype=f64)
        self.x_span = torch.as_tensor(np.where(hi > lo, hi - lo, 1.0), dtype=f64)
        y = torch.as_tensor(y, dtype=f64)
        self.y_mean, self.y_std = y.mean(), (y.std() if len(y) > 1 else torch.ones((), dtype=f64)) + 1e-8
        self.train_x = torch.as_tensor(x, dtype=f64)
        self.train_y = (y - self.y_mean) / self.y_std
        self._sync()

    def _sync(self) -> None:
        self.gp.set_train_data(self._scale(self.train_x), self.train_y, strict=False)

    @torch.no_grad()
    def predict_dist(self, x) -> tuple[torch.Tensor, torch.Tensor]:
        """Predictive mean and variance of y (noise included) in original units."""
        self._sync()
        self.gp.eval()
        self.gp.likelihood.eval()
        with _exact():
            pred = self.gp.likelihood(self.gp(self._scale(x)))
            mean, var = pred.mean, pred.variance
        return mean * self.y_std + self.y_mean, var * self.y_std**2

    def nll(self, x, y) -> float:
        mean, var = self.predict_dist(x)
        y = torch.as_tensor(np.asarray(y), dtype=torch.float64)
        return float((0.5 * torch.log(2 * np.pi * var) + 0.5 * (y - mean) ** 2 / var).mean())

    def rmse(self, x, y) -> float:
        mean, _ = self.predict_dist(x)
        return float(torch.sqrt(torch.mean((torch.as_tensor(np.asarray(y), dtype=torch.float64) - mean) ** 2)))


def _gp_build_kwargs(hp: GPHyperparams, split: DatasetSplit, dataset_name: str) -> dict:
    return {"in_dim": split.input_dim, "ard": hp.ard}


def _gp_train(model: GPSuccessor, hp: GPHyperparams, split: DatasetSplit, labeled_idx: np.ndarray, seed: int, device) -> dict:
    model.set_data(split.x_pool, split.x_pool[labeled_idx], split.y_pool[labeled_idx])
    gp, likelihood = model.gp, model.gp.likelihood
    likelihood.noise = 0.1
    gp.train()
    likelihood.train()
    optimizer = torch.optim.Adam(gp.parameters(), lr=hp.lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, gp)
    x = model._scale(model.train_x)
    losses = []
    with _exact():
        for _ in range(hp.epochs):
            optimizer.zero_grad()
            loss = -mll(gp(x), model.train_y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return {"train_neg_mll": losses}


def _gp_evaluate(model: GPSuccessor, split: DatasetSplit, device) -> dict:
    return {"nll": model.nll(split.x_test, split.y_test), "rmse": model.rmse(split.x_test, split.y_test)}


# ----------------------------------------------------------------------------- GP classifier


class GPCSuccessor(nn.Module):
    """Dirichlet GP classifier (Milios et al.), the acquisition GP used as a successor.

    One exact GP per class on Dirichlet-transformed labels, RBF (ARD) kernel,
    hyperparameters fit by MAP.  ``dirichlet="shared"`` (default) uses one kernel for
    all classes and no extra learned noise, which stays sensible with few labels.  Inputs are the GP features (PCA / raw inputs or
    VAE latents, see ``features.feature_maps``); test features are recomputed from
    the same settings at evaluation.  Class probabilities average the softmax of
    ``n_samples`` latent-function draws.  The labeled features and labels are
    buffers, so the model reloads from its state_dict.
    """

    def __init__(self, in_dim: int, num_classes: int, ard: bool = True, features: str = "pca",
                 pca_dim: int | None = 32, features_file: str | None = None, n_samples: int = 256,
                 dirichlet: str = "shared"):
        super().__init__()
        self.num_classes, self.features, self.pca_dim = num_classes, features, pca_dim
        self.features_file, self.n_samples = features_file, n_samples
        self.register_buffer("train_x", torch.zeros(1, in_dim, dtype=torch.float64))  # scaled features
        self.register_buffer("train_y", torch.zeros(1, dtype=torch.long))
        self.register_buffer("feature_seed", torch.zeros((), dtype=torch.long))  # PCA random_state
        targets, noise = dirichlet_targets(self.train_y, num_classes)
        likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
            noise=noise, learn_additional_noise=dirichlet == "legacy", batch_shape=torch.Size([num_classes])
        )
        self.gp = _ExactGP(self.train_x, targets, likelihood, num_classes, ard,
                           shared_kernel=dirichlet == "shared").to(torch.float64)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # The number of training points is only known after training: resize first.
        for name in ("train_x", "train_y"):
            if prefix + name in state_dict:
                setattr(self, name, torch.empty_like(state_dict[prefix + name]))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _sync(self) -> torch.Tensor:
        targets, noise = dirichlet_targets(self.train_y, self.num_classes)
        self.gp.likelihood.noise = noise
        self.gp.set_train_data(self.train_x, targets, strict=False)
        return targets

    def test_features(self, split: DatasetSplit) -> np.ndarray:
        _, test = feature_maps(split, self.features, self.pca_dim, int(self.feature_seed), self.features_file)
        return test

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray, batch_size: int = 2048) -> torch.Tensor:
        self._sync()
        self.gp.eval()
        generator = torch.Generator().manual_seed(0)
        out = []
        with _exact():
            for i in range(0, len(x), batch_size):
                dist = self.gp(torch.as_tensor(x[i:i + batch_size], dtype=torch.float64, device=self.train_x.device))
                mean, std = dist.mean, dist.variance.clamp_min(1e-12).sqrt()  # (C, n)
                eps = torch.randn((self.n_samples, *mean.shape), generator=generator, dtype=mean.dtype).to(mean.device)
                out.append(torch.softmax(mean + std * eps, dim=1).mean(0).T)  # (n, C)
        return torch.cat(out)


def _gpc_build_kwargs(hp: GPCHyperparams, split: DatasetSplit, dataset_name: str) -> dict:
    # For "vae" the pipeline fills in in_dim and features_file from the feature file.
    d = split.input_dim
    in_dim = None if hp.features == "vae" else (hp.pca_dim if hp.pca_dim is not None and d > hp.pca_dim else d)
    return {"in_dim": in_dim, "num_classes": split.num_classes, "ard": hp.ard, "features": hp.features,
            "pca_dim": hp.pca_dim, "features_file": None, "n_samples": hp.n_samples, "dirichlet": hp.dirichlet}


def _gpc_train(model: GPCSuccessor, hp: GPCHyperparams, split: DatasetSplit, labeled_idx: np.ndarray, seed: int, device) -> dict:
    pool, _ = feature_maps(split, hp.features, hp.pca_dim, seed, model.features_file)
    model.feature_seed = torch.tensor(seed)
    model.train_x = torch.as_tensor(pool[labeled_idx], dtype=torch.float64, device=device)
    model.train_y = torch.as_tensor(split.y_pool[labeled_idx], dtype=torch.long, device=device)
    targets = model._sync()
    gp = model.gp
    gp.train()
    gp.likelihood.train()
    optimizer = torch.optim.Adam(gp.parameters(), lr=hp.lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(gp.likelihood, gp)
    losses = []
    with _exact():
        for _ in range(hp.epochs):
            optimizer.zero_grad()
            loss = -mll(gp(model.train_x), targets).sum()  # sum over the per-class GPs
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return {"train_neg_mll": losses}


def _gpc_evaluate(model: GPCSuccessor, split: DatasetSplit, device) -> dict:
    probs = model.predict_proba(model.test_features(split))
    y = torch.as_tensor(split.y_test, dtype=torch.long, device=probs.device)
    return {
        "accuracy": (probs.argmax(-1) == y).double().mean().item(),
        "nll": -probs[torch.arange(len(y)), y].clamp_min(1e-12).log().mean().item(),
    }


MODELS: dict[str, ModelSpec] = {
    "mdn": ModelSpec(_mdn_build_kwargs, _mdn_construct, _mdn_train, _mdn_evaluate),
    "ssvae": ModelSpec(_ssvae_build_kwargs, _ssvae_construct, _ssvae_train, _ssvae_evaluate),
    "gp": ModelSpec(_gp_build_kwargs, lambda kw: GPSuccessor(**kw), _gp_train, _gp_evaluate),
    "gpc": ModelSpec(_gpc_build_kwargs, lambda kw: GPCSuccessor(**kw), _gpc_train, _gpc_evaluate),
}
