"""All six validation candidates, explicitly marking the reused frequency 30."""
from pathlib import Path


def plot(rows,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);rows=sorted(rows,key=lambda r:r['hidden_omega'])
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,(key,label,factor) in zip(axes,(
            ('val_relative_l2','Validation mean-case relative L2 (%)',100.),
            ('val_rmse_K','Validation global RMSE (K)',1.))):
        x=[r['hidden_omega'] for r in rows];y=[r[key]*factor for r in rows]
        ax.plot(x,y,marker='o',label='All candidates')
        reused=[r for r in rows if r['reused']]
        ax.scatter([r['hidden_omega'] for r in reused],[r[key]*factor for r in reused],
            marker='*',s=170,color='#c0392b',label='Reused completed candidate',zorder=4)
        ax.set(xlabel='Hidden trunk-layer frequency',ylabel=label,xticks=x)
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Hidden-frequency study; validation only')
    for suffix in ('png','pdf'):fig.savefig(output/f'hidden_frequency_validation.{suffix}',dpi=180)
    plt.close(fig)
