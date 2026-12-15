"""Figure from the four exact terminal summaries supplied by the researcher."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_comparison import STYLE,LABEL
p=argparse.ArgumentParser()
p.add_argument("--out",type=Path,default=Path("."))
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(Path(__file__).with_name("reported_metrics.csv")).set_index("method")
methods=("deeponet","cnn_profile","fno","fno_c")
fig,ax=plt.subplots(2,2,figsize=(10.2,6.6),layout="constrained")
metrics=["validation_rmse_K","global_test_rmse_K","solid_rmse_K","interface_rmse_K"]
titles=["Validation","Global test","Solid domain","Interface"]
for j,m in enumerate(methods):
    st=STYLE[m];row=d.loc[LABEL[m]]
    ax[0,0].plot(np.arange(4)+(j-1.5)*.12,row[metrics].to_numpy(float),label=LABEL[m],ms=6,color=st["color"],marker=st["marker"],ls="none")
ax[0,0].set(xticks=range(4),xticklabels=titles,ylabel="RMSE (K)",yscale="log")
ax[0,0].legend(fontsize=8,ncol=2)
for a1,k,yl in zip(ax.flat[1:],["relative_L2_pct","best_epoch","parameters"],
                   ["Mean relative $L^2$ error (%)","Best validation epoch","Trainable parameters (million)"]):
    for j,m in enumerate(methods):
        st=STYLE[m];v=float(d.loc[LABEL[m],k])
        if k=="parameters":v/=1e6
        a1.plot(j,v,color=st["color"],marker=st["marker"],ls="none",ms=7)
        a1.annotate(f"{v:.3g}" if k!="best_epoch" else f"{int(v)}",(j,v),xytext=(0,8),textcoords="offset points",ha="center",fontsize=9)
    a1.set(xticks=range(4),xticklabels=["DeepONet","CNN-DeepONet-P","FNO-P","FNO-C"],ylabel=yl,xlim=(-.45,3.45))
    a1.tick_params(axis="x",rotation=15)
    if k!="parameters":a1.set_yscale("log")
    a1.margins(y=.23)
fig.suptitle("$N=800$, seed 321 — matched single-run comparison",fontsize=12)
fig.savefig(a.out/"N800_reported_comparison.pdf",bbox_inches="tight")
fig.savefig(a.out/"N800_reported_comparison.png",dpi=300,bbox_inches="tight")
plt.close(fig)
