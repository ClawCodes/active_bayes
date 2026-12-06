# active_bayes

Bayesian active learning (BAL) with a **Gaussian-process acquisition model** and
**deep successor models**, as described in `proposal/main.tex`:

- A GP selects which pool points to label (the *acquire* step).
- A successor model is then trained on the acquired labels and evaluated on a held-out test set:
  - a **Mixture Density Network (MDN)** for regression;
  - a **semi-supervised VAE (SSVAE, M2)** for classification.

The question we study is whether points chosen by a GP also help a different,
more expressive model, compared with uniform random sampling.

| Task | Successor | Datasets | Acquisition methods |
|---|---|---|---|
| Regression | MDN | `heteroscedastic`, `multimodal`, `energy`, `concrete` | `random`, `variance`, `variance-hessian`, `BALD`, `bqbc` |
| Classification | SSVAE | `two_moons`, `fashion_mnist` | `random`, `entropy`, `BALD`, `vote-entropy` |

---

## Quick start

```bash
uv sync                                  # install dependencies (Python >= 3.13)

# Upper bound: MDN trained on every pool label
uv run python -m src.pipeline --config configs/mdn_heteroscedastic.yaml

# Uniform baseline: SSVAE with 100 random labels
uv run python -m src.pipeline --config configs/ssvae_two_moons.yaml

# Active learning: acquire with GP variance, then train the MDN on the first 50 acquired points
uv run python -m src.pipeline --config configs/mdn_heteroscedastic_al.yaml

# Active learning for classification, overriding the method from the command line
uv run python -m src.pipeline --config configs/ssvae_two_moons_al.yaml --acquisition.method BALD
```

Run every command from the repository root, as a module (`python -m src.pipeline`),
because the package uses relative imports.

---

## The pipeline

```
acquire ──► train ──► test ──► plot
   │          │         │
   ▼          ▼         ▼
acquired/   runs/     runs/.../metrics.json
```

Choose which steps to run with `--steps`. The default is `[train,test,plot]`.

```bash
uv run python -m src.pipeline --config <yaml> --steps '[acquire]'
uv run python -m src.pipeline --config <yaml> --steps '[train,test]'
uv run python -m src.pipeline --config <yaml> --overwrite true   # recompute the requested steps
```

Steps always run in the order `acquire → train → test → plot`. A step reuses
stored results when they exist, unless you pass `--overwrite true`.

### Steps: inputs and outputs

| Step | Input | What it does | Output |
|---|---|---|---|
| **acquire** | `data`, `acquisition`, `seed` | 1. Loads the pool. 2. Labels the warm start W. 3. Repeatedly fits the GP on the labeled set, scores every unlabeled pool point and labels the top `k`, until `max_budget` points are labeled. | `acquired/<dataset>/<method>/<acq_id>/seed_<seed>/order.npz` and `config.json` |
| **train** | `data`, `model`, model hyperparameters, `seed`, and the acquired order if `labels.strategy: acquired` | 1. Selects the labeled subset of the pool. 2. Builds a fresh successor and trains it. If the acquired order is missing or too short, acquire runs automatically first. | `runs/<dataset>/<model>/<run_id>/`: `config.json`, `model.pt`, `history.json`, `labeled_indices.npy` |
| **test** | the trained model (in memory, or loaded from `runs/`) | Evaluates on the held-out test set. | `metrics.json`. MDN: `nll`, `rmse`. SSVAE: `accuracy`, `nll`. |
| **plot** | `RunContext`: the model in memory or loaded, plus history, metrics and split | **Stub, not implemented yet.** | none |

### Overriding any setting

Configuration uses `jsonargparse`, so every field of `ExperimentConfig` can be set from a
YAML file or the command line. **Put command-line overrides after `--config`**;
anything given before it is replaced by the file's values.

```bash
uv run python -m src.pipeline --config configs/mdn_concrete.yaml --mdn.lr 1e-4 --seed 3
uv run python -m src.pipeline --config configs/mdn_heteroscedastic_al.yaml \
    --acquisition.method bqbc --acquisition.max_budget 200 --data.labels.n_labeled 100
uv run python -m src.pipeline --help        # every option with its default
```

### Running an experiment grid

A comparison (method × budget × seed) is a loop over the CLI. Acquire once per
(method, seed) at the largest budget. Each training run then uses a prefix of
that stored order, so no acquisition is repeated.

```bash
for seed in 0 1 2 3 4; do
  for method in random variance variance-hessian BALD bqbc; do
    for n in 10 25 50 100 200; do
      uv run python -m src.pipeline --config configs/mdn_heteroscedastic_al.yaml \
        --seed $seed --acquisition.method $method --acquisition.max_budget 200 \
        --data.labels.n_labeled $n --steps '[train,test]'
    done
  done
done
```

From Python you can call `src.pipeline.run(cfg, steps=[...])` directly. It returns the
`RunContext` with the split, model, history and metrics.

---

## Configuration (`src/experiment_config.py`)

`ExperimentConfig` specifies a run completely:

| Section | Key fields |
|---|---|
| `data` | `name`; `n_samples` (synthetic only, default 2000); `test_fraction` (0.2); `moons_noise`; `data_dir` |
| `data.labels` | `strategy`; `n_labeled` |
| `model` | `mdn` or `ssvae`. It must match the dataset's task, so the MDN cannot run on two-moons. |
| `mdn` | `n_components`, `hidden_dims`, `activation`, `min_sigma`, `lr`, `epochs`, `batch_size`, `weight_decay`, `grad_clip` |
| `ssvae` | `latent_dim`, `hidden_dims`, `likelihood` (`auto` means Bernoulli for Fashion-MNIST and Gaussian otherwise), `lr`, `epochs`, `labeled_batch_size`, `unlabeled_batch_size`, `classification_weight` (α), `weight_decay` |
| `acquisition` | see [Acquisition](#acquisition) |
| other | `seed`; `device`; `output_root` (`runs`); `acquired_root` (`acquired`) |

The three label strategies:

- **`all`:** every pool point is labeled. This is the upper bound.
- **`random`:** the first `n_labeled` points of a seeded uniform permutation of the pool.
- **`acquired`:** the first `n_labeled` points of the acquired order.

**Validation.** An invalid combination raises an error when the config is constructed:

- a model on the wrong task;
- an acquisition method not defined for the task, e.g. `variance` on `fashion_mnist`;
- `BALD` or `bqbc` for regression with `inference: map`, which would score exactly zero;
- `n_labeled > max_budget`.

### One stored result per configuration

- **Training run id:** `run_id()` hashes everything that affects the trained network:
  - the data settings, label strategy and `n_labeled`;
  - the active model's hyperparameters;
  - the seed;
  - the acquisition settings, when `strategy: acquired`.

  `device`, `data_dir` and the output folders are not included. Changing an SSVAE
  hyperparameter therefore does not invalidate an MDN run.
- **Acquisition id:** `acquisition_id()` hashes the data settings and the acquisition
  settings that affect the order. `max_budget` is excluded, so asking for a larger
  budget **extends** a stored order rather than recomputing it. Extending from 40 to 60
  points was verified to give exactly the same order as acquiring 60 directly. The seed
  is a separate `seed_<k>` folder.

---

## Data (`src/datasets.py`)

`load_dataset(cfg.data, seed)` wraps the loaders in `src/render_all_datasets.py` and
returns a `DatasetSplit`: `x_pool`, `y_pool`, `x_test`, `y_test` (float32
inputs; float32 targets for regression, int64 for classification).

| Dataset | Source | Split | Notes |
|---|---|---|---|
| `heteroscedastic`, `multimodal` | synthetic 1-D generators, `n_samples` points, seeded | 80/20 `train_test_split` (seed) | |
| `energy` | UCI Energy Efficiency, all 8 features | 80/20 | target: Heating Load (Y1) |
| `concrete` | UCI Concrete, all 8 features | 80/20 | |
| `two_moons` | `sklearn.make_moons(noise=0.18)` | 80/20 | standardized with pool statistics |
| `fashion_mnist` | torchvision | official 60k/10k | flattened to 784 values, divided by 255 |

- **The pool 𝒰** is all data except the test set. All label selection happens inside the pool.
- **The test set** is never used by acquisition or training.

---

## Acquisition

### Terminology

| Symbol | Meaning |
|---|---|
| 𝒰 | the pool (`x_pool`) |
| W | the warm start: `warm_start` points labeled before any acquisition |
| L | the labeled set: starts as W and grows by `k` points per step |
| 𝒰 ∖ L | the candidates: unlabeled pool points |
| `k` | points labeled per step (a count) |
| `max_budget` | how many points to acquire in total |

### The loop (`src/acquisition.py`)

1. **Warm start:** W is the first `warm_start` indices of the seeded uniform permutation
   (`uniform_acquisition_order`). Every method with the same seed therefore starts from
   the same W, and `random` is simply that permutation continued.
2. **Each step:**
   1. Fit the GP on L.
   2. Score **every** candidate in 𝒰 ∖ L with the acquisition function.
   3. Label the top `k` (labels are read from `y_pool`, which acts as the oracle).
3. **Stop** when |L| = `max_budget`.

The result is a priority order over pool indices. Selection is greedy, so the first `n`
points of an order acquired up to `max_budget` are exactly what a run with budget `n`
would have chosen. Successors at different budgets are therefore trained on prefixes of
one acquisition run.

**GP input space.**
- Inputs are min-max scaled to [0, 1] using the pool's range. Using the inputs of
  unlabeled points is legitimate, since only their labels are hidden.
- If `input_dim > pca_dim` (default 32), the inputs are first reduced by PCA fitted on
  the pool. In practice this applies only to Fashion-MNIST.
- Regression targets are standardized on L at every step.
- The GP always runs on CPU in float64. The successor models still train on the original features.

### Acquisition GPs (`src/gp_models.py`)

- **Regression: exact GP.**
  - Zero mean.
  - Scaled RBF kernel with ARD (one lengthscale per input; set `ard: false` to share one).
  - Priors from the partner code (`MAPGaussianProcess`, `lalprior`): LogNormal(0, √3) on
    the lengthscale and outputscale; LogNormal(0, 1.73) on the noise.
- **Classification: Dirichlet-based GP** (Milios et al., 2018). Each class label becomes a
  per-class regression target with heteroscedastic fixed noise, and one exact GP is fit
  per class (a batch of C GPs).
  - The label transform is computed in `dirichlet_targets` and does not use GPyTorch's
    `DirichletClassificationLikelihood`, which infers the number of classes from the
    labels seen so far and breaks when L does not yet contain every class.
  - Class probabilities come from sampling the latent functions (`n_latent_samples` draws,
    default 64) and applying a softmax across classes.
- **Hyperparameter inference** (`acquisition.inference`):
  - **`map`:** Adam (`gp_lr` 0.1, `gp_epochs` 100) on the marginal likelihood plus log-priors, refit from scratch at every step.
  - **`nuts`:** Pyro NUTS over the kernel hyperparameters. Settings: `nuts_samples` (16), `nuts_warmup` (100), `nuts_chains` (1). Predictions are averaged over the S posterior samples.
    - `nuts_refit_every: n` reruns NUTS only every n steps; in between, the GP is
      re-conditioned on the enlarged L using the previous samples.
    - Proposals that make the kernel matrix numerically singular are rejected rather than crashing the sampler.
  - **`auto`** (default): `nuts` for the methods that measure disagreement between
    samples (`BALD`, `bqbc`, `vote-entropy`), and `map` for the others.

### Acquisition methods (`src/acquisition_functions.py`)

Notation:
- σ²ₛ(x) and μₛ(x) are the GP latent variance and mean under hyperparameter sample s; S = 1 for MAP.
- pₜ(x) are Monte Carlo class-probability vectors, T = S × `n_latent_samples` of them.
- H is entropy.

A higher score means a more useful point to label.

| Method | Task | Inference (auto) | Score | Intuition |
|---|---|---|---|---|
| `random` | both | — | no GP; the uniform permutation | baseline |
| `variance` | regression | MAP | meanₛ σₛ(x) | label where the GP is least certain |
| `variance-hessian` | regression | MAP | λ·norm(meanₛ σₛ(x)) + (1−λ)·norm(meanₛ tr ∇²μₛ(x)) | uncertainty plus where the predicted function bends sharply |
| `BALD` | regression | NUTS | ½ log meanₛ σ²ₛ − meanₛ ½ log σ²ₛ | where the hyperparameter samples disagree about the uncertainty |
| `bqbc` | regression | NUTS | Varₛ[μₛ(x)] | where the hyperparameter samples disagree about the prediction |
| `entropy` | classification | MAP | H[meanₜ pₜ] | total predictive uncertainty |
| `BALD` | classification | NUTS | H[meanₜ pₜ] − meanₜ H[pₜ] | mutual information between label and model (Houlsby et al., 2011) |
| `vote-entropy` | classification | NUTS | entropy of the argmax-vote proportions across the T members | committee disagreement (query-by-committee) |

Methods line up across the two tasks as follows:

| Idea | Regression | Classification |
|---|---|---|
| total uncertainty | `variance` | `entropy` |
| mutual information | `BALD` | `BALD` |
| committee disagreement | `bqbc` | `vote-entropy` |
| uncertainty plus curvature | `variance-hessian` | none |

`variance-hessian` has no classification counterpart: the curvature term would need one
backward pass per input dimension, and in 784-dimensional pixel space it is neither
affordable nor meaningful.

### Implementation notes for the report

- **Pool-based acquisition.** We score every candidate and take the argmax. The partner
  code (`Hessian_Active_Learning_new.py`) instead optimizes the acquisition over a
  continuous box with L-BFGS and snaps to the nearest unlabeled point; that only works for
  simulators with a grid. Our version needs no snapping, and the only distances involved
  are those inside the kernel.
- **`k > 1` is plain top-k**, which is not batch-aware: the k points can be redundant.
  `k = 1` is the faithful greedy setting; larger `k` trades quality for speed. A greedy
  batch alternative would need no labels, because GP variance does not depend on y.
- **The `variance-hessian` terms are normalized.**
  - The raw std (about 0–1 for standardized y) and the raw curvature (tens to hundreds,
    because x is in [0, 1]) are on unrelated scales.
  - Unnormalized, curvature dominated and all picks collapsed into one region: on
    heteroscedastic, 55 picks covered 2 of 20 bins of width 0.1.
  - Each term is therefore min-max scaled to [0, 1] over the current candidates at every
    step before mixing with λ (`hessian_lambda`, 0.5), so λ really is the weighting. After
    the fix, the same 55 picks covered 15 of 20 bins. `hessian_normalize: false` restores
    the partner's raw formula.
  - The curvature is the **signed** Hessian trace of the posterior mean, as in the partner
    code. It favours regions where the curve bends upward and penalizes peaks;
    `hessian_abs: true` uses |tr ∇²μ| instead.
  - The Hessian trace is computed with one backward pass per input dimension for all
    candidates at once. This is exact, because the posterior mean at one candidate does
    not depend on the other candidates.
- **BALD and bqbc for regression need NUTS.** With a single MAP GP, both are identically
  zero (one sample cannot disagree with itself). The closed-form BALD over f, ½ log(1 + σ²/σ²ₙ),
  increases with σ², so it would just reproduce `variance`. Config validation forbids the MAP case.
- **`ALM` from the partner code equals `variance` in practice.** ALM scores the variance and
  `variance` scores the standard deviation, so with one GP they rank points identically
  and only `variance` is kept.
- **`vote-entropy` replaces the partner's `BQBCClassification`.** Despite its name, that
  class computes the entropy of the *averaged* probabilities, which is the same as
  `entropy`. It also casts inputs to integer indices. `vote-entropy` uses each committee
  member's hard vote.
- **The committee and samples for classification** are S NUTS hyperparameter samples ×
  `n_latent_samples` latent-function draws. Classification `BALD` and `vote-entropy`
  are therefore nonzero even with `inference: map` (latent draws only), which is allowed.
- **Fashion-MNIST.** The GP works on 32 PCA components of the pool, not on raw pixels.
  For NUTS there, `ard: false` is recommended (10 classes × 32 lengthscales is a large
  space for NUTS).
- **`random` with `labels.strategy: acquired`** produces exactly the same labeled set as
  `labels.strategy: random` with the same seed (verified), so either can serve as the
  uniform baseline.
- **Reproducibility.** Each acquisition step reseeds torch, Pyro and the latent-sampling
  generator from (seed, step). Checkpoints with reused NUTS samples are saved at refit
  boundaries, since the intermediate hyperparameter samples are not stored. Extending
  an order ending between those boundaries is rejected instead of silently changing it.

### Cost per acquired point (16 NUTS samples, 100 warmup, laptop CPU)

| Setting | Time |
|---|---|
| MAP, 1-D regression (1,600 candidates) | ~0.1 s |
| NUTS, 1-D regression / 8-D concrete | ~3 s / ~5 s |
| NUTS, two-moons classifier | ~2.5 s |
| MAP entropy, Fashion-MNIST (60k candidates, 32 PCA dims, k=10) | ~0.4 s |
| NUTS BALD, Fashion-MNIST (no ARD, k=10) | ~13 s |

Exact GP cost grows as O(|L|³) per fit, so acquire only up to the largest budget you
will train on. Ways to cut NUTS time: `nuts_refit_every`, `nuts_samples`, `nuts_warmup`, or a larger `k`.

---

## Successor models

### SSVAE comparison grid

Run `python -m src.run_ssvae_grid two_moons` or `python -m src.run_ssvae_grid fashion_mnist`
from the project environment. Two-moons defaults to five seeds and all four classification
methods. Fashion-MNIST defaults to three seeds, random, entropy and BALD, and budgets
100, 250 and 500. Use `--seeds`, `--methods`, or `--max-budget` to change the grid;
for example, `--max-budget 1000` includes the 1,000-label budget. Existing
acquisitions and trained models are reused. Summarize completed matching runs with
`python -m src.plot_ssvae_results two_moons` (or `fashion_mnist`). This writes a CSV
and accuracy/NLL figures under `figures/ssvae`. Error bars are standard errors across
available seeds; check the CSV for missing runs before interpreting a partial grid.
For a qualitative comparison, pass saved two-moons run directories to
`python -m src.plot_ssvae_boundary <random-run-dir> <active-run-dir>`. The figure
shows the SSVAE classifier's decision boundary and the selected pool labels.

For NVIDIA GPU training, install matching CUDA-enabled PyTorch and torchvision
builds in the project environment, then run `python -u -m src.run_ssvae_grid
fashion_mnist --device cuda`. The command fails early if CUDA is unavailable,
prints the selected GPU, and skips runs with saved metrics. Acquisition remains
on the CPU. Active acquisition saves the warm start and checkpoints completed batches
atomically (for NUTS, at refit boundaries); a restart reuses the last checkpoint.
CG non-convergence warnings and non-finite scores stop acquisition before selection;
the last checkpoint is retained for diagnosis. Use the
environment's Python directly: `uv run` can replace manually installed CUDA
packages with the versions in the lockfile.

| | MDN (`src/mdn.py`) | SSVAE M2 (`src/ssvae.py` + `src/ssvae_training.py`) |
|---|---|---|
| Trains on | the labeled points only | the labeled points, **plus the rest of the pool as unlabeled data** (proposal §3.1) |
| Training | `mdn.fit`: Adam, full batch by default, inputs and targets standardized with the labeled set's statistics, gradient clipping; no validation split (the test set stays untouched) | `fit_ssvae`: Adam; an epoch is one pass over the unlabeled data, with labeled batches cycled alongside; loss = labeled ELBO + α·classification + unlabeled ELBO |
| Test metrics | `nll` (mixture NLL), `rmse` (mean of the most heavily weighted component, as in the proposal) | `accuracy`, `nll` (cross-entropy of `predict_proba`) |

Each training run builds a fresh model seeded by `seed`, so runs are deterministic.

---

## Module map

| File | Purpose |
|---|---|
| `src/pipeline.py` | CLI and steps (`step_acquire`, `step_train`, `step_test`, `step_plot`), `RunContext`, `run()` |
| `src/experiment_config.py` | All config dataclasses, method/task tables, validation, run and acquisition ids |
| `src/datasets.py` | `DatasetSplit`, `load_dataset`, `uniform_acquisition_order`, `select_labeled` |
| `src/acquisition.py` | The acquire loop, `AcquiredDataset`, GP feature scaling and PCA |
| `src/acquisition_functions.py` | Scoring functions (`score`, plus `finalize` for normalizing across all candidates) |
| `src/gp_models.py` | `AcquisitionGP`: regression and Dirichlet GPs, MAP and NUTS fitting, latent predictions |
| `src/acquired_store.py` | Save/load acquired orders (`order.npz`) |
| `src/models.py` | `MODELS` registry: build / train / evaluate for `mdn` and `ssvae` |
| `src/run_store.py` | Save/load trained runs |
| `src/ssvae_training.py` | SSVAE training loop and evaluation |
| `src/mdn.py`, `src/ssvae.py` | Model definitions (unchanged by the pipeline) |
| `src/render_all_datasets.py` | Raw dataset loaders and generators, and dataset figures |
| `src/Hessian_Active_Learning_new.py`, `src/Active_Learning_experiments_new.py`, `src/config_new.py` | Partner's simulator-based BAL code. Its formulas and priors are reused here, but the pipeline does not import it. |
| `src/Hessian_Active_Learning.py`, `src/Active_Learning_experiments-1.py` | Older versions of the above |

### Stored files

```
acquired/<dataset>/<method>/<acq_id>/seed_<k>/
    config.json      data + acquisition settings, seed, number acquired
    order.npz        same format as the partner's save_active_learning_dataset:
                     x, y, selection_order, selection_step (0 = warm start),
                     selection_rank, repeat_id, acquisition_score (NaN for W / random),
                     raw_index (index into x_pool), is_initial
runs/<dataset>/<model>/<run_id>/
    config.json  model.pt  history.json  labeled_indices.npy  metrics.json
```

Both folders are git-ignored. Delete a folder, or pass `--overwrite true`, to recompute it.

### Common edits

- **New acquisition method:**
  1. Add its name to `AcquisitionMethod` and `ACQUISITION_METHODS` in `experiment_config.py`, and to `DISAGREEMENT_METHODS` if it needs posterior samples.
  2. Add a branch to `score()` in `acquisition_functions.py`, plus `finalize()` if it must be normalized over all candidates.
- **New dataset:**
  1. Add a loader branch in `datasets._load_full` (or in `load_dataset` for a custom split).
  2. Add its name to `DatasetName` and to the regression or classification set in `experiment_config.py`.
- **New successor hyperparameter:** add it to `MDNHyperparams` / `SSVAEHyperparams` and pass it through in `models.py`.
- **Plotting:** implement `step_plot(ctx)` in `pipeline.py`. `ctx.ensure_model()` returns
  the model whether it was just trained or must be loaded; `ctx.history`, `ctx.metrics`,
  `ctx.split` and `ctx.acquired` hold the rest.

### Not done yet

- Plotting (`step_plot` is a stub).
- Batch-aware selection for `k > 1`.
- No method comparison has been run over several seeds; the numbers so far come from short smoke tests only.
