"""Validation figures for one phase of the sequential hybrid search."""
from pathlib import Path
import numpy as np


def plot(rows, output, stage):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.analysis.metrics import write_rows
    output=Path(output)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,(metric,label,factor) in zip(axes,(
            ('val_relative_l2','Validation mean-case relative L2 (%)',100.),
            ('val_rmse_K','Validation global RMSE (K)',1.))):
        if stage=='architecture':
            depths=sorted({r['layers'] for r in rows});widths=sorted({r['neurons'] for r in rows})
            values=np.array([[np.mean([r[metric]*factor for r in rows
                if r['layers']==d and r['neurons']==w]) for w in widths] for d in depths])
            im=ax.imshow(values,origin='lower',aspect='auto',cmap='viridis')
            ax.set(xticks=range(len(widths)),xticklabels=widths,
                   yticks=range(len(depths)),yticklabels=depths,
                   xlabel='Neurons in each hidden layer',ylabel='Hidden layers in each network')
            fig.colorbar(im,ax=ax,label=label)
        else:
            key='trunk_first_omega' if stage=='frequency' else 'lr'
            x=sorted({r[key] for r in rows})
            y=[np.mean([r[metric]*factor for r in rows if r[key]==value]) for value in x]
            ax.plot(x,y,marker='o')
            ax.set(xlabel='First trunk-layer omega' if stage=='frequency' else 'Initial learning rate',ylabel=label)
            if stage=='lr':ax.set_xscale('log')
            ax.grid(alpha=.25)
        ax.set_title(label)
    fig.suptitle(f'{stage.capitalize()} stage; validation only')
    for suffix in ('png','pdf'):fig.savefig(output/f'{stage}_validation.{suffix}',dpi=180)
    plt.close(fig)
    write_rows(output/'tuning_ranked.csv',sorted(rows,key=lambda r:r['val_relative_l2']))
