"""Experiment configuration for the successor-model training pipeline.

An :class:`ExperimentConfig` fully specifies one run: which dataset, how the
labeled subset of the pool is chosen (including, for actively acquired
subsets, the acquisition settings), which successor model, its
hyperparameters, and the seed.  ``run_id()`` hashes everything that affects the
trained network, so each distinct configuration maps to exactly one stored run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

DatasetName = Literal[
    "homoscedastic", "heteroscedastic", "multimodal", "energy", "concrete", "two_moons", "fashion_mnist"
]
ModelName = Literal["mdn", "ssvae", "gp", "gpc"]

REGRESSION_DATASETS = {"homoscedastic", "heteroscedastic", "multimodal", "energy", "concrete"}
CLASSIFICATION_DATASETS = {"two_moons", "fashion_mnist"}
MODEL_TASK = {"mdn": "regression", "ssvae": "classification", "gp": "regression", "gpc": "classification"}

AcquisitionMethod = Literal[
    "random", "variance", "variance-hessian", "BALD", "bqbc", "mdn-bald", "entropy", "vote-entropy", "ssvae-bald"
]
# Which acquisition functions are defined for which task.
ACQUISITION_METHODS = {
    "regression": ("random", "variance", "variance-hessian", "BALD", "bqbc", "mdn-bald"),
    "classification": ("random", "entropy", "BALD", "vote-entropy", "ssvae-bald"),
}
# Methods that measure disagreement between posterior samples.  They use NUTS
# hyperparameter samples by default (inference="auto").
DISAGREEMENT_METHODS = {"BALD", "bqbc", "vote-entropy"}
# Methods whose acquisition model is an ensemble of successor-type models instead of a
# GP; the value is the ExperimentConfig field holding the members' settings.
ENSEMBLE_MODEL = {"mdn-bald": "mdn", "ssvae-bald": "ssvae"}
ENSEMBLE_METHODS = set(ENSEMBLE_MODEL)
# GP input features: "pca" = PCA of the pool when input_dim > pca_dim (else the raw
# inputs), "vae" = latent means of an unsupervised VAE trained on the pool, read from
# <data_dir>/features/<dataset>_vae.npz (made by scripts/train_vae_features.py).
FeatureKind = Literal["pca", "vae"]


@dataclass
class LabelConfig:
    """How the labeled subset of the pool is chosen.

    all:      every pool point is labeled (upper-bound baseline).
    random:   uniform sampling. A single seeded permutation of the pool is drawn
              and its first ``n_labeled`` entries are used, so budgets are nested
              (the 50-point set is contained in the 100-point set) like an
              actively acquired dataset.
    acquired: the first ``n_labeled`` points of the priority order produced by
              the acquire step with the settings in ``ExperimentConfig.acquisition``.
    """

    strategy: Literal["all", "random", "acquired"] = "all"
    n_labeled: int | None = None

    def __post_init__(self) -> None:
        if self.strategy in ("random", "acquired") and (self.n_labeled is None or self.n_labeled < 1):
            raise ValueError(f"labels.strategy='{self.strategy}' requires a positive labels.n_labeled.")


@dataclass
class AcquisitionConfig:
    """Settings of the acquire step, which builds a priority-ordered dataset.

    The warm start W is the first ``warm_start`` points of the seeded uniform
    permutation of the pool (shared by every method for a given seed).  Each
    step fits the acquisition GP on the labeled set, scores every unlabeled pool
    point, and labels the top ``k``, until ``max_budget`` points are labeled.
    """

    method: AcquisitionMethod = "random"
    warm_start: int = 10
    max_budget: int = 200  # not part of the id: a longer run extends a shorter one
    k: int = 1  # points labeled per step (plain top-k when > 1)
    # map: point-estimate hyperparameters; nuts: posterior samples.
    # auto: nuts for disagreement methods (BALD, bqbc, vote-entropy), map otherwise.
    inference: Literal["auto", "map", "nuts"] = "auto"
    gp_lr: float = 0.1
    gp_epochs: int = 100
    ard: bool = True
    nuts_samples: int = 16
    nuts_warmup: int = 100
    nuts_chains: int = 1
    nuts_refit_every: int = 1  # rerun NUTS every n steps, re-conditioning in between
    n_latent_samples: int = 64  # classification: latent-function draws per hyperparameter sample
    hessian_lambda: float = 0.5  # variance-hessian: lambda * std + (1 - lambda) * tr(H)
    hessian_abs: bool = False  # use |tr(H)| instead of the signed trace
    hessian_normalize: bool = True  # min-max scale both terms over the candidates before mixing
    pca_dim: int | None = 32  # GP input features: PCA of the pool when input_dim > pca_dim
    chunk_size: int = 2048  # candidates scored per batch; not part of the id
    ensemble_size: int = 5  # mdn-bald: number of MDNs in the acquisition ensemble
    ensemble_mc_samples: int = 128  # mdn-bald: Monte Carlo samples per member for BALD
    features: FeatureKind = "pca"  # GP input features (see FeatureKind)
    # Classification GP.  "legacy": per-class kernels plus a learned noise on top of the
    # Dirichlet label noise (MAP) -- with few labels MAP can explain every label as
    # noise and predict one class everywhere.  "shared": the standard Dirichlet GP (no
    # extra noise) with one kernel for all classes and a lengthscale prior; MAP only.
    # "legacy" reproduces the orders made before this option.
    dirichlet: Literal["legacy", "shared"] = "legacy"

    def __post_init__(self) -> None:
        if self.warm_start < 1 or self.k < 1 or self.nuts_refit_every < 1:
            raise ValueError("acquisition.warm_start, k and nuts_refit_every must be >= 1.")
        if self.max_budget < self.warm_start:
            raise ValueError("acquisition.max_budget must be >= acquisition.warm_start.")
        if self.dirichlet == "shared" and self.resolved_inference() == "nuts":
            raise ValueError("acquisition.dirichlet='shared' is implemented for MAP inference only.")

    def resolved_inference(self) -> str:
        if self.inference != "auto":
            return self.inference
        return "nuts" if self.method in DISAGREEMENT_METHODS else "map"

    def identity(self) -> dict:
        """Everything that determines the acquisition order (except the data and seed)."""
        if self.method == "random":
            return {"method": "random", "warm_start": self.warm_start}
        if self.method in ENSEMBLE_METHODS:
            # The members' settings are added by ExperimentConfig.acquisition_id().
            keys = ("method", "warm_start", "k", "ensemble_size")
            if self.method == "mdn-bald":
                keys += ("ensemble_mc_samples",)  # ssvae-bald computes BALD exactly
            return {key: getattr(self, key) for key in keys}
        d = asdict(self)
        d.pop("ensemble_size")
        d.pop("ensemble_mc_samples")
        if self.dirichlet == "legacy":
            d.pop("dirichlet")  # the old behaviour; keeps ids from before the option
        if self.features == "pca":
            d.pop("features")  # the default; keeps ids from before the option existed
        else:
            d.pop("pca_dim")  # the VAE file's hash is added by ExperimentConfig
        for key in ("max_budget", "chunk_size", "inference"):
            d.pop(key)
        d["inference"] = self.resolved_inference()
        if d["inference"] == "map":
            for key in [k for k in d if k.startswith("nuts_")]:
                d.pop(key)
        if self.method != "variance-hessian":
            d.pop("hessian_lambda")
            d.pop("hessian_abs")
            d.pop("hessian_normalize")
        return d


@dataclass
class DataConfig:
    name: DatasetName
    n_samples: int = 2000  # synthetic datasets only
    test_fraction: float = 0.2  # ignored for fashion_mnist (official split)
    moons_noise: float = 0.18
    data_dir: str = "data"  # download/cache location; not part of the run id
    labels: LabelConfig = field(default_factory=LabelConfig)

    @property
    def task(self) -> str:
        return "regression" if self.name in REGRESSION_DATASETS else "classification"


@dataclass
class MDNHyperparams:
    n_components: int = 5
    hidden_dims: tuple[int, ...] = (64, 64)
    activation: Literal["tanh", "relu", "silu"] = "tanh"
    min_sigma: float = 1e-3
    lr: float = 1e-3
    epochs: int = 2000
    batch_size: int | None = None  # None = full batch
    weight_decay: float = 0.0
    grad_clip: float | None = 5.0
    # Early stopping: hold out val_fraction of the labeled points, stop when their NLL
    # has not improved for `patience` epochs (epochs is then the maximum), and retrain
    # on all labeled points for the best epoch count.
    early_stopping: bool = False
    patience: int = 300
    val_fraction: float = 0.2


@dataclass
class SSVAEHyperparams:
    latent_dim: int = 16
    hidden_dims: tuple[int, ...] = (256, 256)
    likelihood: Literal["auto", "gaussian", "bernoulli"] = "auto"
    lr: float = 1e-3
    epochs: int = 50
    labeled_batch_size: int = 64
    unlabeled_batch_size: int = 256
    classification_weight: float = 1.0  # alpha
    weight_decay: float = 0.0
    # Regularization against overfitting the labeled set (defaults = the original model):
    classifier_dropout: float = 0.0  # dropout in q(y|x)
    # Passes over the labeled set per epoch.  None: a labeled batch accompanies every
    # unlabeled batch, so each labeled point is reused ~n_unlabeled / n_labeled times
    # per epoch (about 150x for 100 labels on Fashion-MNIST).
    labeled_passes: float | None = None

    def identity(self) -> dict:
        """Hyperparameters for run ids; options left at their defaults are omitted so
        ids from before they existed stay valid."""
        d = asdict(self)
        for key, default in (("classifier_dropout", 0.0), ("labeled_passes", None)):
            if d[key] == default:
                d.pop(key)
        return d


@dataclass
class GPHyperparams:
    """GP regression successor: exact GP, RBF kernel, one noise level, MAP-fitted (as the acquisition GP)."""

    ard: bool = True
    lr: float = 0.1
    epochs: int = 100


@dataclass
class GPCHyperparams:
    """GP classification successor: the acquisition model's Dirichlet GP (RBF, MAP)."""

    features: FeatureKind = "pca"
    pca_dim: int | None = 32
    ard: bool = True
    lr: float = 0.1
    epochs: int = 100
    dirichlet: Literal["legacy", "shared"] = "shared"  # see AcquisitionConfig.dirichlet
    n_samples: int = 256  # latent-function draws for the predictive class probabilities


def features_path(data: "DataConfig") -> Path:
    return Path(data.data_dir) / "features" / f"{data.name}_vae.npz"


@lru_cache(maxsize=None)
def _file_sha(path: str, mtime: float, size: int) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def features_sha(data: "DataConfig") -> str:
    """Content hash of the VAE feature file, so different VAEs never share an id."""
    path = features_path(data)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/train_vae_features.py first.")
    stat = path.stat()
    return _file_sha(str(path), stat.st_mtime, stat.st_size)


@dataclass
class ExperimentConfig:
    data: DataConfig
    model: ModelName
    mdn: MDNHyperparams = field(default_factory=MDNHyperparams)
    ssvae: SSVAEHyperparams = field(default_factory=SSVAEHyperparams)
    gp: GPHyperparams = field(default_factory=GPHyperparams)
    gpc: GPCHyperparams = field(default_factory=GPCHyperparams)
    acquisition: AcquisitionConfig = field(default_factory=AcquisitionConfig)
    seed: int = 0
    device: str = "auto"  # not part of the run id
    output_root: str = "runs"  # not part of the run id
    acquired_root: str = "acquired"  # not part of the run id

    def __post_init__(self) -> None:
        expected = MODEL_TASK[self.model]
        if self.data.task != expected:
            raise ValueError(
                f"Model '{self.model}' is a {expected} successor, but dataset "
                f"'{self.data.name}' is a {self.data.task} task (see proposal Table 1)."
            )
        acq = self.acquisition
        allowed = ACQUISITION_METHODS[self.data.task]
        if acq.method not in allowed:
            raise ValueError(
                f"Acquisition '{acq.method}' is not defined for {self.data.task} "
                f"(dataset '{self.data.name}'); choose one of {allowed}."
            )
        if (
            self.data.task == "regression"
            and acq.method in DISAGREEMENT_METHODS
            and acq.resolved_inference() == "map"
        ):
            raise ValueError(
                f"'{acq.method}' needs hyperparameter samples for regression (it is identically "
                "zero with a single MAP GP); use acquisition.inference 'nuts' or 'auto'."
            )
        labels = self.data.labels
        if labels.strategy == "acquired" and labels.n_labeled > acq.max_budget:
            raise ValueError(
                f"labels.n_labeled={labels.n_labeled} exceeds acquisition.max_budget={acq.max_budget}."
            )

    def active_hyperparams(self) -> MDNHyperparams | SSVAEHyperparams | GPHyperparams | GPCHyperparams:
        return {"mdn": self.mdn, "ssvae": self.ssvae, "gp": self.gp, "gpc": self.gpc}[self.model]

    @staticmethod
    def _hp_identity(hp) -> dict:
        return hp.identity() if hasattr(hp, "identity") else asdict(hp)

    def _acquisition_extras(self) -> dict:
        """Settings outside AcquisitionConfig that also determine the acquired order."""
        acq = self.acquisition
        if acq.method in ENSEMBLE_MODEL:
            name = ENSEMBLE_MODEL[acq.method]
            return {name: self._hp_identity(getattr(self, name))}
        if acq.method != "random" and acq.features == "vae":
            return {"features_sha": features_sha(self.data)}
        return {}

    def data_identity(self) -> dict:
        """Everything that determines the pool / test split (labels excluded)."""
        data = asdict(self.data)
        data.pop("data_dir")
        data.pop("labels")
        return data

    def identity(self) -> dict:
        """Everything that determines the trained network."""
        identity = {
            "data": {**self.data_identity(), "labels": asdict(self.data.labels)},
            "model": self.model,
            "hyperparams": self._hp_identity(self.active_hyperparams()),
            "seed": self.seed,
        }
        if self.model == "gpc" and self.gpc.features == "vae":
            identity["features_sha"] = features_sha(self.data)
        if self.data.labels.strategy == "acquired":
            identity["acquisition"] = self.acquisition.identity()
            identity.update({f"acquisition_{k}": v for k, v in self._acquisition_extras().items()})
        return identity

    def acquisition_id(self) -> str:
        """Hash of everything that determines the acquired order, except the seed."""
        content = {"data": self.data_identity(), "acquisition": self.acquisition.identity()}
        content.update(self._acquisition_extras())
        canonical = json.dumps(content, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    def run_id(self) -> str:
        canonical = json.dumps(self.identity(), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        data = dict(d["data"])
        data["labels"] = LabelConfig(**data.get("labels", {}))
        mdn = dict(d.get("mdn", {}))
        ssvae = dict(d.get("ssvae", {}))
        for hp in (mdn, ssvae):
            if "hidden_dims" in hp:
                hp["hidden_dims"] = tuple(hp["hidden_dims"])
        rest = {k: v for k, v in d.items() if k not in {"data", "mdn", "ssvae", "gp", "gpc", "acquisition"}}
        return cls(
            data=DataConfig(**data),
            mdn=MDNHyperparams(**mdn),
            ssvae=SSVAEHyperparams(**ssvae),
            gp=GPHyperparams(**d.get("gp", {})),
            gpc=GPCHyperparams(**d.get("gpc", {})),
            acquisition=AcquisitionConfig(**d.get("acquisition", {})),
            **rest,
        )
