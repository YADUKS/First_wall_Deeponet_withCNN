"""Validation-only frequency/LR diagnostics; these do not inspect test data."""
from pathlib import Path
import numpy as np


def plot(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frequencies = sorted({row['trunk_first_omega'] for row in rows})
    rates = sorted({row['lr'] for row in rows})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
    for ax, key, title in zip(axes, ('train_rmse_K_at_best', 'val_rmse_K', 'val_response_alignment'),
                              ('Training RMSE at selected epoch (K)', 'Validation RMSE (K)', 'Validation response alignment')):
        grid = np.full((len(frequencies), len(rates)), np.nan)
        for i, frequency in enumerate(frequencies):
            for j, rate in enumerate(rates):
                values = [r[key] for r in rows if r['trunk_first_omega'] == frequency and r['lr'] == rate and r[key] is not None]
                if values:
                    grid[i, j] = np.mean(values)
        im = ax.imshow(grid, origin='lower', aspect='auto', cmap='viridis')
        ax.set(xticks=range(len(rates)), xticklabels=[f'{r:g}' for r in rates],
               yticks=range(len(frequencies)), yticklabels=frequencies,
               xlabel='Initial learning rate', ylabel='Trunk first-layer omega', title=title)
        for i in range(len(frequencies)):
            for j in range(len(rates)):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, f'{grid[i,j]:.3g}', ha='center', va='center', color='white', fontsize=8)
        fig.colorbar(im, ax=ax)
    for suffix in ('png', 'pdf'):
        fig.savefig(Path(output)/f'tuning_diagnostics.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)
