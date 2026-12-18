"""Joint architecture/frequency/LR validation figures; never inspect test data."""
from pathlib import Path
import numpy as np


def plot(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from src.analysis.metrics import write_rows
    output = Path(output)
    depths = sorted({r['layers'] for r in rows})
    widths = sorted({r['neurons'] for r in rows})
    omegas = sorted({r['trunk_first_omega'] for r in rows})
    rates = sorted({r['lr'] for r in rows})
    def save(fig,name):
        for suffix in ('png','pdf'):fig.savefig(output/f'{name}.{suffix}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    for metric,name,label,factor in (
        ('val_relative_l2','joint_relative_l2','Validation mean-case relative L2 (%)',100.),
        ('val_rmse_K','joint_rmse','Validation global RMSE (K)',1.)):
        values = [r[metric]*factor for r in rows]
        norm = LogNorm(max(min(values),1e-10),max(max(values),min(values)*1.001))
        fig,axes = plt.subplots(len(rates),len(omegas),squeeze=False,
                                figsize=(4*len(omegas),3.3*len(rates)),layout='constrained')
        for i,rate in enumerate(rates):
            for j,omega in enumerate(omegas):
                grid = np.array([[np.mean([r[metric]*factor for r in rows if r['layers']==d
                    and r['neurons']==w and r['lr']==rate and r['trunk_first_omega']==omega])
                    for w in widths] for d in depths])
                ax = axes[i,j]
                im = ax.imshow(grid,origin='lower',aspect='auto',norm=norm,cmap='viridis')
                ax.set(xticks=range(len(widths)),xticklabels=widths,
                    yticks=range(len(depths)),yticklabels=depths,xlabel='Neurons in each hidden layer',
                    ylabel='Hidden layers in each network',title=f'LR {rate:g}; first omega {omega:g}')
        fig.colorbar(im,ax=axes.ravel().tolist(),label=label)
        fig.suptitle(label+'; shared logarithmic colour scale')
        save(fig,name)
    # A projection of the joint search, explicitly taking the best architecture.
    fig,ax = plt.subplots(figsize=(7,5),layout='constrained')
    grid = np.array([[min(r['val_relative_l2']*100 for r in rows
        if r['lr']==rate and r['trunk_first_omega']==omega) for rate in rates] for omega in omegas])
    im = ax.imshow(grid,origin='lower',aspect='auto',cmap='viridis')
    ax.set(xticks=range(len(rates)),xticklabels=[f'{r:g}' for r in rates],
        yticks=range(len(omegas)),yticklabels=omegas,xlabel='Initial learning rate',
        ylabel='First trunk-layer omega',title='Lowest validation relative L2 across tested architectures')
    fig.colorbar(im,ax=ax,label='Validation relative L2 (%)')
    save(fig,'tuning_diagnostics')
    fig,ax = plt.subplots(figsize=(7,5),layout='constrained')
    ax.scatter([r['parameters'] for r in rows],[r['val_rmse_K'] for r in rows],
        c=[r['trunk_first_omega'] for r in rows],cmap='viridis',s=22,alpha=.7)
    ax.set(xscale='log',yscale='log',xlabel='Real trainable parameters',
           ylabel='Validation global RMSE (K)',title='Joint-search accuracy and model size')
    ax.grid(alpha=.2)
    save(fig,'validation_parameters')
    write_rows(output/'tuning_ranked.csv',sorted(rows,key=lambda r:r['val_relative_l2']))
