"""Train an unsupervised VAE on a dataset's pool and save its latent means as GP features.

No labels are used for training, so the features are available before the first
label is revealed (like PCA).  Writes ``<data_dir>/features/<dataset>_vae.npz``
(``pool``, ``test``: latent means, in split order) plus a ``.json`` with the
settings.  GP runs with ``features: vae`` include this file's hash in their ids,
so retraining the VAE never mixes with orders made from an older file.

Train it once and copy the .npz to every machine that runs the study, rather
than retraining there.

As a diagnostic only, it prints k-NN test accuracy from 1000 random labeled pool
points for PCA vs VAE features (it does not influence the features).

Usage (from the repository root):
    uv run python scripts/train_vae_features.py [--dataset fashion_mnist] [--epochs 50] [--latent-dim 16]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from sklearn.neighbors import KNeighborsClassifier

    from src.datasets import load_dataset
    from src.experiment_config import DataConfig, features_path
    from src.features import VAE, encode_means, feature_maps, fit_vae

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="fashion_mnist")
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[512, 256])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    data = DataConfig(name=args.dataset, data_dir=args.data_dir)
    split = load_dataset(data, 0)  # fashion_mnist uses the official split for every seed
    device = torch.device(args.device)
    x_pool = torch.as_tensor(split.x_pool, dtype=torch.float32, device=device)
    x_test = torch.as_tensor(split.x_test, dtype=torch.float32, device=device)

    torch.manual_seed(args.seed)
    model = VAE(split.input_dim, args.latent_dim, tuple(args.hidden_dims)).to(device)
    t0 = time.time()
    history = fit_vae(model, x_pool, args.epochs, args.batch_size, args.lr, seed=args.seed)
    print(f"[vae] trained in {time.time() - t0:.0f}s")

    out = features_path(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, pool=encode_means(model, x_pool), test=encode_means(model, x_test))
    meta = {**vars(args), "final_negative_elbo": history[-1], "pool_size": len(x_pool), "test_size": len(x_test)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"[vae] wrote {out}")

    # Diagnostic: how class-informative are the features with 1000 labels?
    idx = np.random.default_rng(0).choice(len(split.x_pool), 1000, replace=False)
    for kind in ("pca", "vae"):
        pool, test = feature_maps(split, kind, 32, 0, out)
        knn = KNeighborsClassifier(n_neighbors=10).fit(pool[idx], split.y_pool[idx])
        print(f"[diagnostic] {kind} features ({pool.shape[1]}-d): 10-NN test accuracy from 1000 labels = "
              f"{knn.score(test, split.y_test):.3f}")


if __name__ == "__main__":
    main()
