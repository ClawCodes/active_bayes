"""Gaussian-process acquisition models for the acquire step.

Regression: exact GP with an RBF (ARD) kernel and the log-normal hyperparameter
priors used in ``Hessian_Active_Learning_new.py`` (``MAPGaussianProcess`` with
``covar_prior="lalprior"``).

Classification: Dirichlet-based GP (Milios et al., 2018).  Class labels are
mapped to per-class regression targets with heteroscedastic fixed noise and one
independent exact GP is fit per class (a batch of ``C`` GPs).  Class
probabilities are obtained by sampling the latent functions and applying a
softmax across classes.

Hyperparameters are either point estimates (``inference="map"``: Adam on the
marginal likelihood plus log-priors) or posterior samples (``inference="nuts"``:
Pyro NUTS over the hyperparameters).  Every prediction is returned with a
leading sample axis ``S`` (``S = 1`` for MAP) so acquisition functions can treat
both cases uniformly.
"""

from __future__ import annotations

import math
from typing import Literal

import gpytorch
import pyro
import torch
from linear_operator.utils.errors import NanError, NotPSDError
from pyro.infer.mcmc import MCMC, NUTS
from pyro.ops.integrator import register_exception_handler

# Extreme hyperparameters proposed during NUTS can make the kernel matrix
# numerically singular, or overflow it to NaN; treat either as a rejected
# (NaN-energy) proposal instead of crashing the sampler.
register_exception_handler(
    "gpytorch_not_psd", lambda e: isinstance(e, (NotPSDError, NanError))
)

Inference = Literal["map", "nuts"]


def _exact():
    """Always use Cholesky solves.

    By default gpytorch switches to iterative CG/Lanczos solvers once the kernel
    matrix exceeds 800 x 800.  With the extreme hyperparameters NUTS proposes,
    CG returns NaN and crashes the sampler; at our sizes Cholesky is cheap and exact.
    """
    return gpytorch.settings.max_cholesky_size(1_000_000)


def _hyper_prior() -> gpytorch.priors.Prior:
    # Same prior as the partner code: LogNormal(0, sqrt(3)) on lengthscale and outputscale.
    return gpytorch.priors.LogNormalPrior(0.0, math.sqrt(3.0))


# Classification, dirichlet="shared": one kernel for all classes, with this prior on
# the lengthscale (inputs are scaled to [0, 1]: centred on a third of the range).
SHARED_LENGTHSCALE_PRIOR = (math.log(0.3), 0.5)


def dirichlet_targets(y: torch.Tensor, num_classes: int, alpha_epsilon: float = 0.01):
    """Dirichlet label transform (Milios et al.) with a fixed number of classes.

    GPyTorch's ``DirichletClassificationLikelihood`` infers the number of classes
    from the observed labels, which breaks when the labeled set does not yet
    contain every class.  Returns ``(targets, noise)``, both of shape ``(C, N)``.
    """
    alpha = torch.full((len(y), num_classes), alpha_epsilon, dtype=torch.float64, device=y.device)
    alpha[torch.arange(len(y)), y] += 1.0
    sigma2 = torch.log(alpha.reciprocal() + 1.0)
    targets = alpha.log() - 0.5 * sigma2
    return targets.T.contiguous(), sigma2.T.contiguous()


class _ExactGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood, num_classes: int | None, ard: bool, shared_kernel: bool = False):
        """``shared_kernel`` (classification): one set of kernel hyperparameters for every
        class, with the SHARED_LENGTHSCALE_PRIOR; otherwise one set per class."""
        super().__init__(x, y, likelihood)
        batch = torch.Size([num_classes]) if num_classes else torch.Size()
        self._shared_batch = batch if (num_classes and shared_kernel) else None
        kernel_batch = torch.Size() if self._shared_batch else batch
        lengthscale_prior = (gpytorch.priors.LogNormalPrior(*SHARED_LENGTHSCALE_PRIOR) if self._shared_batch
                             else _hyper_prior())
        if num_classes:
            # Dirichlet targets have a non-zero (negative) mean, so learn a constant per class.
            self.mean_module = gpytorch.means.ConstantMean(batch_shape=batch)
        else:
            self.mean_module = gpytorch.means.ZeroMean()  # y is standardized
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(
                ard_num_dims=x.shape[-1] if ard else None,
                batch_shape=kernel_batch,
                lengthscale_prior=lengthscale_prior,
            ),
            batch_shape=kernel_batch,
            outputscale_prior=_hyper_prior(),
        )

    def forward(self, x):
        covar = self.covar_module(x)
        if self._shared_batch:
            covar = covar.expand(*self._shared_batch, *covar.shape[-2:])
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), covar)


class AcquisitionGP:
    """Fits the acquisition GP on the labeled set and predicts latent posteriors.

    Usage per active-learning step::

        gp.fit(x_labeled, y_labeled, run_nuts=True)
        mean, var = gp.latent(x_candidates)   # (S, n) or (S, C, n)
    """

    def __init__(
        self,
        task: str,
        num_classes: int | None,
        inference: Inference,
        ard: bool = True,
        lr: float = 0.1,
        epochs: int = 100,
        nuts_samples: int = 16,
        nuts_warmup: int = 100,
        nuts_chains: int = 1,
        dirichlet: str = "legacy",
    ):
        self.task = task
        self.dirichlet = dirichlet
        self.num_classes = num_classes if task == "classification" else None
        self.inference = inference
        self.ard = ard
        self.lr = lr
        self.epochs = epochs
        self.nuts_samples = nuts_samples
        self.nuts_warmup = nuts_warmup
        self.nuts_chains = nuts_chains
        self.model: _ExactGP | None = None
        self.hyper_samples: dict | None = None  # kept between steps when NUTS is not rerun

    # ------------------------------------------------------------------ fitting

    def _build(self, x: torch.Tensor, y: torch.Tensor) -> tuple[_ExactGP, torch.Tensor]:
        if self.task == "regression":
            likelihood = gpytorch.likelihoods.GaussianLikelihood(
                noise_prior=gpytorch.priors.LogNormalPrior(0.0, 1.73),
                noise_constraint=gpytorch.constraints.Positive(),
            )
            likelihood.noise = 0.1
            targets = y
        else:
            targets, noise = dirichlet_targets(y, self.num_classes)
            likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
                noise=noise,
                # The extra learned noise has no prior, so it is only used for MAP ("legacy").
                learn_additional_noise=self.inference == "map" and self.dirichlet == "legacy",
                batch_shape=torch.Size([self.num_classes]),
            )
        shared = self.task == "classification" and self.dirichlet == "shared"
        model = _ExactGP(x, targets, likelihood, self.num_classes, self.ard, shared_kernel=shared).to(x.dtype)
        return model, targets

    def fit(self, x: torch.Tensor, y: torch.Tensor, run_nuts: bool = True) -> None:
        """Condition on the labeled set ``(x, y)``.

        With NUTS, ``run_nuts=False`` reuses the previous step's hyperparameter
        samples and only re-conditions the GP on the enlarged labeled set.
        """
        model, targets = self._build(x, y)
        if self.inference == "map":
            self._fit_map(model, x, targets)
        else:
            if run_nuts or self.hyper_samples is None:
                self.hyper_samples = self._run_nuts(model, x, targets)
            model.pyro_load_from_samples(self.hyper_samples)
            if self.num_classes:
                # pyro_load_from_samples expands the inputs to (S, N, d); the batched
                # class GP needs (S, C, N, d) to match hyperparameters of shape (S, C, ...).
                s = self.num_hyper_samples
                model.train_inputs = (x.expand(s, self.num_classes, *x.shape),)
        model.eval()
        model.likelihood.eval()
        self.model = model

    def _fit_map(self, model: _ExactGP, x: torch.Tensor, targets: torch.Tensor) -> None:
        with _exact():
            self._fit_map_inner(model, x, targets)

    def _fit_map_inner(self, model: _ExactGP, x: torch.Tensor, targets: torch.Tensor) -> None:
        model.train()
        model.likelihood.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
        for _ in range(self.epochs):
            optimizer.zero_grad()
            loss = -mll(model(x), targets).sum()  # sum over classes for the batched GP
            loss.backward()
            optimizer.step()

    def _run_nuts(self, model: _ExactGP, x: torch.Tensor, targets: torch.Tensor) -> dict:
        model.train()
        model.likelihood.train()

        def pyro_model(x, y):
            with gpytorch.settings.fast_computations(False, False, False), _exact():
                sampled = model.pyro_sample_from_prior()
                output = sampled.likelihood(sampled(x))
                pyro.sample("obs", output, obs=y)
            return y

        mcmc = MCMC(
            NUTS(pyro_model, adapt_step_size=True),
            num_samples=self.nuts_samples,
            warmup_steps=self.nuts_warmup,
            num_chains=self.nuts_chains,
            disable_progbar=True,
        )
        mcmc.run(x, targets)
        return {k: v.detach() for k, v in mcmc.get_samples().items()}

    # ------------------------------------------------------------------ prediction

    @property
    def num_hyper_samples(self) -> int:
        if self.inference == "map":
            return 1
        return self.nuts_samples * self.nuts_chains

    def _expand(self, x: torch.Tensor) -> torch.Tensor:
        """Shape test inputs to broadcast against the (sampled) hyperparameters."""
        if self.inference == "map":
            return x
        s = self.num_hyper_samples
        if self.task == "classification":
            return x.expand(s, self.num_classes, *x.shape)  # hyperparameters are (S, C, ...)
        return x.expand(s, *x.shape)

    def _with_sample_axis(self, t: torch.Tensor) -> torch.Tensor:
        """Return predictions as (S, n) for regression or (S, C, n) for classification."""
        if self.inference == "map":
            return t.unsqueeze(0)
        return t

    def latent_dist(self, x: torch.Tensor):
        return self.model(self._expand(x))

    def latent(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and variance of the latent function(s) at ``x``."""
        with torch.no_grad(), _exact():
            dist = self.latent_dist(x)
            return self._with_sample_axis(dist.mean), self._with_sample_axis(dist.variance.clamp_min(1e-12))

    def latent_mean(self, x: torch.Tensor) -> torch.Tensor:
        """Differentiable posterior mean, for curvature-based acquisitions."""
        with _exact():
            return self._with_sample_axis(self.latent_dist(x).mean)

    def class_probs(self, x: torch.Tensor, n_latent: int, generator: torch.Generator) -> torch.Tensor:
        """Monte Carlo class probabilities, shape (S * n_latent, n, C)."""
        mean, var = self.latent(x)  # (S, C, n)
        eps = torch.randn((n_latent, *mean.shape), generator=generator, dtype=mean.dtype, device=mean.device)
        f = mean + var.sqrt() * eps  # (M, S, C, n)
        probs = torch.softmax(f, dim=-2)
        return probs.reshape(-1, *probs.shape[-2:]).transpose(-1, -2)
