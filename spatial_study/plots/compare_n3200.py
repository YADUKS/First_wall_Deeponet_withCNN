"""Compare the original N=1600 and enlarged N=3200 vanilla DeepONet runs."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def read(p): return json.loads(Path(p).read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",required=True,type=Path)
    p.add_argument("--plan",type=Path,default=Path("plans/deeponet_n3200.json"))
    p.add_argument("--out",type=Path,default=Path("figures_n3200"))
    a=p.parse_args()
    plan=read(a.plan); new=plan["tasks"][0]
    # Import unified config from the repository regardless of script path.
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from src.config import Settings
    cfg=Settings(**new)
    tag="first_wall_631869f3694f"
    name="scale_deeponet_N0800_seed321"
    oldlog=a.original/"outputs/logs"/tag/name
    oldres=a.original/"outputs/study_results"/tag/name
    pairs=[(1600,oldlog,oldres),(3200,Path(cfg.log_outdir),Path(cfg.outdir))]
    records=[]; histories=[]; cases=[]
    for n,l,r in pairs:
        s=read(l/"training_summary.json"); t=read(r/"all_test_cases_grid_summary.json")
        assert s["train_cases"]==n and s["seed"]==321 and s["operator"]=="deeponet"
        assert s["architecture"].get("branch_type","mlp")=="mlp"
        assert s["dataset_sha256"]==t["dataset_sha256"] and not s["test_used_for_selection"]
        records.append(dict(N=n,parameters=s["parameters"],epoch=s["best_epoch"],
                    val_rmse_K=s["best_val_rmse_K"],test_rmse_K=t["global_point_weighted_rmse_K"],
                    relative_l2_pct=100*t["mean_case_relative_l2"]))
        hist=pd.read_csv(l/"loss_history.csv").merge(pd.read_csv(l/"epoch_timing.csv")[["epoch","elapsed_training_s"]],on="epoch",validate="one_to_one")
        span=s["normalization"]["T_max"]-s["normalization"]["T_min"]
        hist["training_K"]=np.sqrt(hist.train_point_weighted_mse)*span
        hist["validation_K"]=np.sqrt(hist.val_point_weighted_mse)*span
        histories.append(hist)
        case=pd.read_csv(r/"all_test_cases_grid_metrics.csv")
        if case.geometry_key.duplicated().any(): raise ValueError("Duplicate test geometries")
        cases.append(case.set_index("geometry_key").sort_index())
    if records[0]["parameters"]!=records[1]["parameters"]: raise ValueError("Architectures differ")
    a0,a1=cases
    cols=["family","truth_sum","truth_square_sum","reference_max_K","mass_flow_per_hole_kg_s",
          "q0_W_m2","a1_W_m2","b1_W_m2","a2_W_m2","b2_W_m2"]
    pd.testing.assert_frame_equal(a0[cols],a1[cols],check_exact=True)
    a.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(a.out/"metrics.csv",index=False)
    joint=pd.DataFrame({"N1600_rmse_K":a0.rmse_K,"N3200_rmse_K":a1.rmse_K})
    joint.to_csv(a.out/"paired_case_errors.csv")
    plt.rcParams.update({"font.family":"sans-serif","font.size":10,"xtick.direction":"in","ytick.direction":"in","axes.spines.top":True,"axes.spines.right":True})
    fig,axs=plt.subplots(1,3,figsize=(12,3.4),layout="constrained")
    for (n,_,_),h,c in zip(pairs,histories,["#b22222","#174e89"]):
        axs[0].plot(h.epoch,h.training_K,label=f"N = {n}",color=c,lw=.9)
        axs[1].plot(h.epoch,h.validation_K,label=f"N = {n}",color=c,lw=.9)
        axs[2].plot(h.elapsed_training_s/3600,h.validation_K,label=f"N = {n}",color=c,lw=.9)
    for ax,y,x in zip(axs,["Training RMSE (K)","Validation RMSE (K)","Validation RMSE (K)"],["Epoch","Epoch","Training + validation time (h)"]):
        ax.set(yscale="log",xlabel=x,ylabel=y);ax.legend(frameon=False)
    fig.savefig(a.out/"convergence.pdf");fig.savefig(a.out/"convergence.png",dpi=600);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4),layout="constrained")
    m=max(joint.max())
    ax.plot([0,m],[0,m],color=".4",lw=1)
    ax.scatter(joint.N1600_rmse_K,joint.N3200_rmse_K,s=18,facecolors="none",edgecolors="#174e89")
    ax.set(xlabel="N = 1600 case RMSE (K)",ylabel="N = 3200 case RMSE (K)",aspect="equal")
    fig.savefig(a.out/"paired_errors.pdf");fig.savefig(a.out/"paired_errors.png",dpi=600)
    print(pd.DataFrame(records).to_string(index=False))
if __name__=="__main__": main()
