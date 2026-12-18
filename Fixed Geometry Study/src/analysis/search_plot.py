"""Validation-only architecture heatmaps and modes/LR curves."""
from pathlib import Path
import numpy as np
from src.analysis.metrics import write_rows


def export(candidates, model, stage, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = Path(folder)
    rows = []
    for candidate in candidates:
        settings = candidate['settings']
        for item in candidate['runs']:
            rows.append(dict(model=model, stage=stage,
                layers=len(settings['branch_hidden']), neurons=settings['branch_hidden'][0],
                fno_blocks=settings['fno_blocks'], fno_width=settings['fno_width'],
                modes_y=settings['fno_modes_y'], modes_x=settings['fno_modes_x'],
                lr=settings['lr'], **item))
    stem = folder/f'{model}_{stage}_validation'
    write_rows(stem.with_suffix('.csv'), rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, metric, label in zip(axes, ('val_relative_l2', 'val_rmse_K'),
                               ('Mean-case relative L2', 'Global RMSE (K)')):
        if stage == 'architecture':
            xkey, ykey = ('neurons', 'layers') if model == 'deeponet' else ('fno_width', 'fno_blocks')
            xs, ys = sorted({r[xkey] for r in rows}), sorted({r[ykey] for r in rows})
            grid = np.array([[np.mean([r[metric] for r in rows if r[xkey] == x and r[ykey] == y])
                              for x in xs] for y in ys])
            picture = ax.imshow(grid, origin='lower', aspect='auto', cmap='viridis')
            ax.set(xticks=range(len(xs)), xticklabels=xs, yticks=range(len(ys)), yticklabels=ys,
                   xlabel='Neurons' if model == 'deeponet' else 'FNO width',
                   ylabel='Hidden layers in each network' if model == 'deeponet' else 'FNO blocks')
            fig.colorbar(picture, ax=ax, label=label)
        else:
            key = 'lr' if stage == 'lr' else 'modes_y'
            xs = sorted({r[key] for r in rows})
            ax.plot(xs, [np.mean([r[metric] for r in rows if r[key] == x]) for x in xs], 'o-')
            if stage == 'lr':
                ax.set_xscale('log')
            ax.set(xlabel='Initial learning rate' if stage == 'lr' else 'Fourier modes (y)', ylabel=label)
            ax.grid(alpha=.25)
        ax.set_title('Validation '+label)
    fig.suptitle(('GELU-DeepONet' if model == 'deeponet' else 'FNO')+' / '+stage)
    fig.savefig(stem.with_suffix('.png'), dpi=180)
    fig.savefig(stem.with_suffix('.pdf'))
    plt.close(fig)
