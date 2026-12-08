"""Visualize saved classification acquisitions; run from the project root."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from src.datasets import load_dataset
from src.experiment_config import DataConfig
from src.gp_models import AcquisitionGP

OUT = Path('figures/cls')
MOONS = Path('acquired/two_moons/BALD/dd1e7798e3ec/seed_0/order.npz')
FASHION = {'Random': 'random/59ecc0e02ccc', 'GP BALD': 'BALD/52da721dd03c',
           'SSVAE BALD': 'ssvae-bald/54e70c35eb88'}
NAMES = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

def moons():
    split = load_dataset(DataConfig(name='two_moons'), 0)
    x, y = split.x_pool, split.y_pool
    order = np.load(MOONS)['raw_index']
    lo, hi = x.min(0), x.max(0)
    gridx, gridy = np.meshgrid(np.linspace(lo[0]-.15, hi[0]+.15, 100), np.linspace(lo[1]-.15, hi[1]+.15, 100))
    grid = np.column_stack((gridx.ravel(), gridy.ravel()))
    scaled = torch.tensor((grid-lo)/(hi-lo), dtype=torch.float64)
    fig, axes = plt.subplots(4, 3, figsize=(13, 15), constrained_layout=True)
    for row, n in enumerate([5, 25, 50, 100]):
        idx = order[:n]
        gp = AcquisitionGP('classification', 2, 'map', ard=True, epochs=100, dirichlet='shared')
        gp.fit(torch.tensor((x[idx]-lo)/(hi-lo), dtype=torch.float64), torch.tensor(y[idx]))
        gen = torch.Generator().manual_seed(1234+n)
        p = gp.class_probs(scaled, 256, gen)
        mean = p.mean(0)
        entropy = lambda a: -(a * a.clamp_min(1e-12).log()).sum(-1)
        fields = [mean[:,1], entropy(mean)-entropy(p).mean(0), p[:,:,1].std(0)]
        for col, (field, title) in enumerate(zip(fields, ['P(class 1)', 'BALD score', 'Posterior probability SD'])):
            ax = axes[row,col]
            im = ax.contourf(gridx, gridy, field.numpy().reshape(gridx.shape), levels=20, cmap='coolwarm' if col == 0 else 'viridis', vmin=0, vmax=1 if col == 0 else None)
            ax.scatter(x[:,0], x[:,1], s=2, c='gray', alpha=.18)
            ax.scatter(x[idx,0], x[idx,1], c=y[idx], cmap='coolwarm', vmin=0, vmax=1, s=22, edgecolor='black', linewidth=.4)
            ax.set_title(f'{n} labels: {title}')
            ax.set_aspect('equal'); fig.colorbar(im, ax=ax, shrink=.8)
    fig.suptitle('GP BALD on two moons, seed 0: refitted posterior after each saved prefix', fontsize=14)
    fig.savefig(OUT/'two_moons_bald_diagnostics.png', dpi=160); plt.close(fig)

def fashion():
    split = load_dataset(DataConfig(name='fashion_mnist'), 0)
    fig, ax = plt.subplots(figsize=(11,5), constrained_layout=True)
    width=.24
    for j,(name,path) in enumerate(FASHION.items()):
        counts=[]
        for seed in range(5):
            idx=np.load(Path('acquired/fashion_mnist')/path/f'seed_{seed}'/'order.npz')['raw_index'][:1000]
            counts.append(np.bincount(split.y_pool[idx], minlength=10))
        ax.bar(np.arange(10)+(j-1)*width, np.mean(counts,axis=0), width, yerr=np.std(counts,axis=0,ddof=1)/np.sqrt(5), capsize=2, label=name)
    ax.set_xticks(range(10), NAMES, rotation=35, ha='right'); ax.set_ylabel('Labels among first 1,000 (mean ± SE, 5 seeds)'); ax.legend()
    fig.savefig(OUT/'fashion_selection_classes.png',dpi=160); plt.close(fig)
    fig, axes=plt.subplots(3,10,figsize=(14,5),constrained_layout=True)
    for row,(name,path) in enumerate(FASHION.items()):
        idx=np.load(Path('acquired/fashion_mnist')/path/'seed_0'/'order.npz')['raw_index'][100:110]
        for col,i in enumerate(idx):
            axes[row,col].imshow(split.x_pool[i].reshape(28,28),cmap='gray',vmin=0,vmax=1)
            axes[row,col].set_title(NAMES[split.y_pool[i]],fontsize=8); axes[row,col].axis('off')
        axes[row,0].text(-.13,.5,name,transform=axes[row,0].transAxes,rotation=90,ha='right',va='center')
    fig.suptitle('First 10 selections after the shared 100-label warm start, seed 0')
    fig.savefig(OUT/'fashion_selection_examples.png',dpi=160); plt.close(fig)

if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    moons(); fashion()
