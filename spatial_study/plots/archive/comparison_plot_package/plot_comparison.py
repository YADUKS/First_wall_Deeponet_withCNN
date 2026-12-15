"""Reproducible plotting of the first-wall DeepONet and FNO study exports.

No torch, NGSolve, training, or model checkpoint is needed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter
import numpy as np
import pandas as pd

TAG = "first_wall_631869f3694f"
SHA = "d8aac205509d7b069a640e9f8134d1215f9772f23431cf2e3cd015d0f4ee59e6"
SIZES = (100, 200, 400, 800, 1600)
SEEDS = (321, 777, 2026, 31415, 27182)
METHODS = ("deeponet", "fno")
LABEL = {"deeponet": "DeepONet", "fno": "FNO"}
STYLE = {"deeponet": dict(color="#b22222", marker="s", ls="--"),
         "fno": dict(color="#174e89", marker="o", ls="-")}
plt.rcParams.update({"font.family": "serif", "font.size": 10,
    "mathtext.fontset": "stix", "axes.linewidth": .8, "axes.labelsize": 10,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
    "ytick.minor.visible": True, "legend.frameon": False,
    "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "axes.formatter.use_mathtext": True})

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def locate(root):
    candidates = set()
    for p in (root, root/"outputs", *root.rglob("study_results")):
        q = p.parent if p.name == "study_results" else p
        if (q/"study_results"/TAG).is_dir() and (q/"logs"/TAG).is_dir():
            candidates.add(q.resolve())
    require(len(candidates) == 1, f"Expected one matching outputs directory, found {sorted(map(str,candidates))}. Extract the exported archive first.")
    return candidates.pop()

def save(fig, out, name):
    fig.savefig(out/f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out/f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf / .png", flush=True)

def csv(df, out, name):
    df.to_csv(out/"csv"/f"{name}.csv", index=False)

def run_name(method, n, seed):
    return f"scale_{method}_N{n//2:04d}_seed{seed}"

def read_study(root, methods):
    """Verify a complete, matched test set and training histories."""
    res, logs = root/"study_results"/TAG, root/"logs"/TAG
    cases, histories, runs, paths = [], [], [], {}
    reference = None
    reference_norm = {}
    for method in methods:
        for n in SIZES:
            for seed in SEEDS:
                name = run_name(method, n, seed)
                r, l = res/name, logs/name
                s = read_json(l/"training_summary.json")
                t = read_json(r/"all_test_cases_grid_summary.json")
                v = read_json(r/"all_val_cases_grid_summary.json")
                p = read_json(r/"physical_complete.json")
                require(s["dataset_sha256"] == t["dataset_sha256"] ==
                        v["dataset_sha256"] == p["dataset_sha256"] == SHA
                        and t["evaluation_dataset_sha256"] == SHA
                        and v["evaluation_dataset_sha256"] == SHA, f"Dataset mismatch: {name}")
                require(t["checkpoint_sha256"] == v["checkpoint_sha256"] == p["checkpoint_sha256"],
                        f"Checkpoint mismatch: {name}")
                require(s["train_cases"] == n and s["seed"] == seed
                        and s["operator"] == method, f"Run identity mismatch: {name}")
                require(all(d["test_used_for_selection"] is False for d in (s,t,v)),
                        f"Unexpected test-set selection: {name}")
                require(len(set(t["case_ids"])) == len(set(v["case_ids"])) == 100 and
                        not set(t["case_ids"]) & set(v["case_ids"]), f"Invalid split: {name}")
                g = pd.read_csv(r/"all_test_cases_grid_metrics.csv")
                phy = pd.read_csv(r/"test_physical_metrics.csv")
                resp = pd.read_csv(r/"test_response_metrics.csv")
                for table in (g,phy,resp):
                    require(len(table) == 100 and set(table.case_id) == set(t["case_ids"]),
                            f"Incomplete per-case data: {name}")
                unique = ["case_id","family","geometry_key","solid_points","truth_sum","truth_square_sum",
                          "reference_max_K","mass_flow_per_hole_kg_s","q0_W_m2","a1_W_m2","b1_W_m2","a2_W_m2","b2_W_m2"]
                this = g[unique].sort_values("case_id").reset_index(drop=True)
                if reference is None:
                    reference=this
                else:
                    pd.testing.assert_frame_equal(reference,this,check_exact=True)
                if n in reference_norm:
                    require(reference_norm[n] == s["normalization"], f"Normalization mismatch at matched size: {name}")
                else:
                    reference_norm[n] = s["normalization"]
                g = g.merge(phy,on=["case_id","family"],validate="one_to_one").merge(
                    resp,on=["case_id","family"],validate="one_to_one")
                g["method"],g["N"],g["seed"] = method,n,seed
                g["signed_peak_error_K"] = g.predicted_max_K - g.reference_max_K
                g["flux_rms_W_m2"] = np.sqrt(g.q0_W_m2**2 + .5*sum(g[k]**2 for k in
                    ("a1_W_m2","b1_W_m2","a2_W_m2","b2_W_m2")))
                cases.append(g)
                h = pd.read_csv(l/"loss_history.csv")
                require(len(h) == s["epochs_completed"] and h.epoch.tolist() ==
                        list(range(1,s["epochs_completed"]+1)), f"Incomplete epoch history: {name}")
                span=s["normalization"]["T_max"]-s["normalization"]["T_min"]
                h["train_rmse_K"] = np.sqrt(h.train_point_weighted_mse)*span
                h["val_rmse_K"] = np.sqrt(h.val_point_weighted_mse)*span
                h["best_epoch"] = h.epoch.eq(s["best_epoch"])
                h["method"],h["N"],h["seed"] = method,n,seed
                require(np.isclose(h.loc[h.best_epoch,"val_rmse_K"].item(),s["best_val_rmse_K"],rtol=1e-6),
                        f"Best epoch discrepancy: {name}")
                h["elapsed_training_s"] = np.nan
                ep_s=np.nan
                timing=l/"epoch_timing.csv"
                if s.get("timing_covers_full_history") and timing.exists():
                    tm=pd.read_csv(timing)
                    require(tm.epoch.tolist()==h.epoch.tolist() and
                            np.all(np.diff(tm.elapsed_training_s)>=0), f"Incomplete timing: {name}")
                    h["elapsed_training_s"]=tm.elapsed_training_s.to_numpy()
                    ep_s=float((tm.training_s+tm.validation_s).median())
                histories.append(h)
                hardware=read_json(l/"hardware.json") if (l/"hardware.json").exists() else {}
                runs.append(dict(method=method,N=n,seed=seed,best_epoch=s["best_epoch"],
                    epochs=s["epochs_completed"],parameters=s["parameters"],
                    gpu=hardware.get("gpu","unknown"),
                    elapsed_s=h.elapsed_training_s.iloc[-1],median_epoch_s=ep_s,
                    time_to_best_s=h.loc[h.best_epoch,"elapsed_training_s"].item(),
                    val_global_rmse_K=v["global_point_weighted_rmse_K"],
                    test_global_rmse_K=t["global_point_weighted_rmse_K"],
                    test_mean_rmse_K=t["mean_case_rmse_K"],
                    test_relative_l2_pct=100*t["mean_case_relative_l2"],
                    solid_rmse_K=g.solid_rmse_K.mean(),interface_rmse_K=g.interface_rmse_K.mean(),
                    near_interface_1mm_rmse_K=g.near_interface_1mm_rmse_K.mean(),
                    peak_error_K=g.max_temperature_error_K.mean(),
                    response_relative_l2_pct=100*g.response_relative_l2.mean(),
                    gain_error_pct=100*g.gain_relative_error.mean(),alignment=g.alignment.mean(),
                    response_defined_cases=g.response_relative_l2.count(),
                    gain_defined_cases=g.gain_relative_error.count(),
                    alignment_defined_cases=g.alignment.count()))
                paths[method,n,seed] = (r,t["checkpoint_sha256"])
    return pd.concat(cases,ignore_index=True),pd.concat(histories,ignore_index=True),pd.DataFrame(runs),paths

def convergence(history, out, methods):
    """Show the fixed seed in full and all other seeds faintly; no padding."""
    h=history[history.N==max(SIZES)]
    fig,axes=plt.subplots(1,3,figsize=(11.8,3.25),layout="constrained")
    specs=[("epoch","train_rmse_K","Training RMSE (K)","Epoch"),
           ("epoch","val_rmse_K","Validation RMSE (K)","Epoch"),
           ("elapsed_training_s","val_rmse_K","Validation RMSE (K)","Computation time (h)")]
    for ax,(x,y,yl,xl) in zip(axes,specs):
        for method in methods:
            st=STYLE[method]
            for seed in (*SEEDS[1:],SEEDS[0]):
                g=h[(h.method==method)&(h.seed==seed)].dropna(subset=[x,y])
                if g.empty: continue
                xv=g[x]/3600 if x=="elapsed_training_s" else g[x]
                focus=seed==321
                ax.plot(xv,g[y],color=st["color"],ls=st["ls"],lw=1.05 if focus else .55,
                        alpha=1 if focus else .18,label=LABEL[method] if focus else None)
                if focus and y=="val_rmse_K":
                    b=g[g.best_epoch]
                    ax.plot(b[x]/3600 if x=="elapsed_training_s" else b[x],b[y],
                            marker=st["marker"],ms=5,color=st["color"],ls="none")
        ax.set(xlabel=xl,ylabel=yl,yscale="log")
        if ax.has_data(): ax.legend()
        else: ax.text(.5,.5,"Complete timing unavailable",transform=ax.transAxes,ha="center")
    fig.suptitle("$N=1600$: seed 321 highlighted; other seeds shown faintly",fontsize=10)
    save(fig,out,"01_convergence")
    # One panel for every training size, no extrapolated convergence.
    fig,axes=plt.subplots(2,3,figsize=(10,6),layout="constrained")
    for ax,n in zip(axes.flat,SIZES):
        for method in methods:
            for seed in SEEDS:
                g=history[(history.method==method)&(history.N==n)&(history.seed==seed)]
                st=STYLE[method]; focus=seed==321
                ax.plot(g.epoch,g.val_rmse_K,color=st["color"],ls=st["ls"],
                    alpha=1 if focus else .18,lw=1 if focus else .55,
                    label=LABEL[method] if focus else None)
        ax.set(title=f"$N={n}$",xlabel="Epoch",ylabel="Validation RMSE (K)",yscale="log")
    axes.flat[-1].axis("off")
    axes.flat[0].legend()
    save(fig,out,"02_convergence_by_size")
    fig,axes=plt.subplots(1,2,figsize=(7.5,3.15),layout="constrained")
    for ax,k,label in zip(axes,("train_point_weighted_mse","val_point_weighted_mse"),
                          ("Training normalized MSE","Validation normalized MSE")):
        for method in methods:
            for seed in (*SEEDS[1:],SEEDS[0]):
                a=h[(h.method==method)&(h.seed==seed)]
                focus=seed==321;st=STYLE[method]
                ax.plot(a.epoch,a[k],color=st["color"],ls=st["ls"],lw=1.1 if focus else .55,
                        alpha=1 if focus else .18,label=LABEL[method] if focus else None)
        ax.set(xlabel="Epoch",ylabel=label,yscale="log");ax.legend()
    save(fig,out,"02b_normalized_loss")

def scaling(runs,out,methods):
    metrics=["test_global_rmse_K","test_relative_l2_pct","solid_rmse_K","interface_rmse_K",
        "near_interface_1mm_rmse_K","peak_error_K","response_relative_l2_pct",
        "gain_error_pct","alignment","elapsed_s","median_epoch_s","time_to_best_s","parameters"]
    stat=runs.groupby(["method","N"])[metrics].agg(["mean","std","count"])
    stat.columns=["_".join(c) for c in stat.columns]
    stat=stat.reset_index()
    csv(stat,out,"seed_scaling_mean_sd")
    sets=[("03_accuracy_scaling",[("test_global_rmse_K","Global RMSE (K)"),
             ("test_relative_l2_pct","Mean relative $L^2$ error (%)"),
             ("peak_error_K","Mean peak-temperature error (K)")]),
          ("04_physical_scaling",[("solid_rmse_K","Solid RMSE (K)"),
             ("near_interface_1mm_rmse_K","Near-interface RMSE (K)"),
             ("interface_rmse_K","Interface RMSE (K)")]),
          ("05_response_scaling",[("response_relative_l2_pct","Response relative $L^2$ (%)"),
             ("gain_error_pct","Relative gain error (%)"),("alignment","Response alignment")]),
          ("06_computational_cost",[("elapsed_s","Training + validation time (h)"),
             ("median_epoch_s","Median epoch time (s)"),("time_to_best_s","Time to best epoch (h)")])]
    for name,spec in sets:
        fig,axes=plt.subplots(1,3,figsize=(10.5,3.1),layout="constrained")
        for ax,(k,yl) in zip(axes,spec):
            good=True
            for method in methods:
                d=stat[stat.method==method].sort_values("N")
                d=d[d[k+"_count"]==5]
                if d.empty: good=False;continue
                factor=3600 if k in ("elapsed_s","time_to_best_s") else 1
                y=d[k+"_mean"]/factor; sd=d[k+"_std"]/factor
                ax.errorbar(d.N,y,yerr=sd,label=LABEL[method],capsize=3,ms=4,lw=1.15,**STYLE[method])
            # Linear scale when uncertainty would cross zero, or for alignment.
            if k!="alignment" and all((line.get_ydata()>0).all() for line in ax.lines if len(line.get_ydata())) and ax.has_data():
                ax.set_yscale("log")
            ax.set(xscale="log",xlabel="Training cases, $N$",ylabel=yl,xticks=SIZES)
            ax.set_xticklabels([str(n) for n in SIZES]);ax.xaxis.set_minor_formatter(NullFormatter())
            if not good: ax.text(.04,.04,"Incomplete timing/metric omitted",transform=ax.transAxes,fontsize=7)
            if ax.has_data(): ax.legend()
        save(fig,out,name)

def casewise(cases,out,methods):
    g=cases[cases.N==1600].copy()
    # Seed-matched paired errors; compare each held-out case, not pooled mismatched cases.
    fig,axes=plt.subplots(1,3,figsize=(10.6,3.25),layout="constrained")
    for ax,k,yl in zip(axes,("rmse_K","interface_rmse_K","max_temperature_error_K"),
                         ("Grid RMSE (K)","Interface RMSE (K)","Peak-temperature error (K)")):
        for method in methods:
            d=g[g.method==method]
            # Seed-average case error: exactly 100 independent geometry/loading cases.
            y=np.sort(d.groupby("case_id")[k].mean())
            ax.step(y,np.arange(1,len(y)+1)/len(y),where="post",
                    color=STYLE[method]["color"],ls=STYLE[method]["ls"],lw=1.4,label=LABEL[method])
        ax.set(xlabel=yl,ylabel="Empirical cumulative probability",ylim=(0,1.02))
        ax.legend()
    save(fig,out,"07_case_error_distributions")
    d=g[g.seed==321]
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.4),layout="constrained")
    low=min(d.reference_max_K.min(),d.predicted_max_K.min())
    high=max(d.reference_max_K.max(),d.predicted_max_K.max())
    axes[0].plot([low,high],[low,high],color=".25",lw=.8,label="Perfect agreement")
    for method in methods:
        a=d[d.method==method]; st=STYLE[method]
        axes[0].scatter(a.reference_max_K,a.predicted_max_K,marker=st["marker"],
                        s=14,facecolors="none",edgecolors=st["color"],linewidths=.8,label=LABEL[method])
        axes[1].scatter(a.reference_max_K,a.signed_peak_error_K,marker=st["marker"],
                        s=14,facecolors="none",edgecolors=st["color"],linewidths=.8,label=LABEL[method])
    axes[0].set(xlabel="FEM peak temperature (K)",ylabel="Predicted peak temperature (K)",
                xlim=(low,high),ylim=(low,high),aspect="equal")
    axes[1].axhline(0,color=".25",lw=.8)
    axes[1].set(xlabel="FEM peak temperature (K)",ylabel="Signed peak-temperature error (K)")
    for ax in axes: ax.legend()
    save(fig,out,"08_peak_temperature")
    fig,axes=plt.subplots(1,3,figsize=(10.6,3.2),layout="constrained")
    for method in methods:
        a=d[d.method==method];st=STYLE[method]
        for ax,x,y,xl,yl in [
                (axes[0],a.mass_flow_per_hole_kg_s,a.rmse_K,"Mass flow rate (kg/s)","Grid RMSE (K)"),
                (axes[1],a.flux_rms_W_m2/1e6,a.rmse_K,"RMS wall flux (MW/m²)","Grid RMSE (K)"),
                (axes[2],a.reference_response_rms_K,a.prediction_response_rms_K,
                 "FEM response RMS (K)","Predicted response RMS (K)")]:
            ax.scatter(x,y,s=14,marker=st["marker"],facecolors="none",edgecolors=st["color"],
                       linewidths=.8,label=LABEL[method])
            ax.set(xlabel=xl,ylabel=yl)
    lo,hi=0,max(d.reference_response_rms_K.max(),d.prediction_response_rms_K.max())
    axes[2].plot([lo,hi],[lo,hi],color=".25",lw=.8,zorder=0)
    for ax in axes: ax.legend()
    save(fig,out,"09_operating_conditions_and_response")
    fig,axes=plt.subplots(1,3,figsize=(10.6,3.2),layout="constrained")
    for method in methods:
        a=g[g.method==method].groupby("case_id")[["reference_gain_m2K_W","prediction_gain_m2K_W","alignment","response_relative_l2"]].mean()
        st=STYLE[method]
        axes[0].scatter(a.reference_gain_m2K_W*1e6,a.prediction_gain_m2K_W*1e6,
                        marker=st["marker"],s=14,facecolors="none",edgecolors=st["color"],label=LABEL[method])
        for ax,k,xl,factor in [(axes[1],"alignment","Response alignment",1),
                                (axes[2],"response_relative_l2","Response relative $L^2$ (%)",100)]:
            z=np.sort(a[k].dropna().to_numpy()*factor)
            if len(z):ax.step(z,np.arange(1,len(z)+1)/len(z),where="post",
                             color=st["color"],ls=st["ls"],label=LABEL[method])
            ax.set(xlabel=xl,ylabel="Empirical cumulative probability",ylim=(0,1.02))
    lo,hi=0,1e6*max(g.reference_gain_m2K_W.max(),g.prediction_gain_m2K_W.max())
    axes[0].plot([lo,hi],[lo,hi],color=".25",lw=.8)
    axes[0].set(xlabel="FEM gain (K per MW/m²)",ylabel="Predicted gain (K per MW/m²)")
    for ax in axes:ax.legend()
    save(fig,out,"09b_response_fidelity")
    family_seed=cases.groupby(["method","N","seed","family"])[["rmse_K","interface_rmse_K"]].mean().reset_index()
    csv(family_seed,out,"family_seed_metrics")
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.25),layout="constrained")
    for ax,family in zip(axes,("circle","rectangle")):
        for method in methods:
            a=family_seed[(family_seed.family==family)&(family_seed.method==method)].groupby("N").rmse_K.agg(["mean","std"])
            ax.errorbar(a.index,a["mean"],yerr=a["std"],capsize=3,ms=4,lw=1.15,label=LABEL[method],**STYLE[method])
        ax.set(title=family.capitalize(),xlabel="Training cases, $N$",ylabel="Mean grid RMSE (K)",xscale="log",yscale="log",xticks=SIZES)
        ax.set_xticklabels([str(n) for n in SIZES]);ax.xaxis.set_minor_formatter(NullFormatter());ax.legend()
    save(fig,out,"09c_geometry_family_scaling")

def load_field(paths,method,n,seed,cid):
    folder,checkpoint=paths[method,n,seed]
    path=folder/"predictions"/"test"/f"case_{cid:06d}.npz"
    if not path.exists(): raise FileNotFoundError(f"Missing cached temperature field: {path}")
    with np.load(path,allow_pickle=False) as f: data=dict(f)
    require(str(data["checkpoint_sha256"].item())==checkpoint,f"Field checkpoint mismatch: {path}")
    return data

def field_bundle(paths,methods,case):
    cid=int(case.case_id)
    fields={m:load_field(paths,m,1600,321,cid) for m in methods}
    ref=fields[methods[0]]
    shape=(int(ref["Ny"].item()),int(ref["Nx"].item()))
    mask=ref["mask"].reshape(shape).astype(bool)
    truth=ref["truth"].reshape(shape)
    for m,f in fields.items():
        require(np.array_equal(f["truth"],ref["truth"]) and np.array_equal(f["mask"],ref["mask"])
                and str(f["metadata_json"].item())==str(ref["metadata_json"].item()),
                f"Unmatched fields: case {cid} / {m}")
    prediction={m:f["prediction"].reshape(shape) for m,f in fields.items()}
    require(np.isfinite(truth[mask]).all() and all(np.isfinite(v[mask]).all() for v in prediction.values()),
            f"Nonfinite solid temperatures in case {cid}")
    x=np.linspace(0,float(ref["Lx"].item())*1000,shape[1])
    y=np.linspace(0,float(ref["Ly"].item())*1000,shape[0])
    q=case.q0_W_m2+case.a1_W_m2*np.cos(2*np.pi*x/x[-1])+case.b1_W_m2*np.sin(2*np.pi*x/x[-1])+case.a2_W_m2*np.cos(4*np.pi*x/x[-1])+case.b2_W_m2*np.sin(4*np.pi*x/x[-1])
    return dict(case=case,x=x,y=y,q=q/1e6,truth=truth,pred=prediction,mask=mask,
                meta=json.loads(str(ref["metadata_json"].item())))

def field_plots(cases,paths,out,methods,atlas=False):
    """Choose cases by symmetric mean error, never model-specific case IDs."""
    g=cases[(cases.N==1600)&(cases.seed==321)]
    base=g[g.method==methods[0]].set_index("case_id")
    ranking=g.groupby(["family","case_id"]).rmse_K.mean().rename("mean_model_rmse_K").reset_index()
    selected=[]; bundles={}
    for family in ("circle","rectangle"):
        a=ranking[ranking.family==family].sort_values(["mean_model_rmse_K","case_id"])
        for rank,idx in (("Low",0),("Median",len(a)//2),("High",-1)):
            row=a.iloc[idx]; case=base.loc[int(row.case_id)].copy()
            case["case_id"]=int(row.case_id)
            selected.append(dict(family=family,rank=rank,case_id=int(row.case_id),
                                 mean_model_rmse_K=row.mean_model_rmse_K))
            bundles[family,rank]=field_bundle(paths,methods,case)
    csv(pd.DataFrame(selected),out,"contour_case_selection")
    if atlas:
        with PdfPages(out/"13_full_test_atlas.pdf") as pdf:
            for cid in base.index:
                case=base.loc[cid].copy();case["case_id"]=int(cid)
                b=field_bundle(paths,methods,case)
                fig,axes=plt.subplots(1,1+2*len(methods),figsize=(11,2.6),layout="constrained")
                render_atlas(axes,b,methods,fig)
                pdf.savefig(fig);plt.close(fig)
    for family in ("circle","rectangle"):
        bs=[bundles[family,k] for k in ("Low","Median","High")]
        nrows=2+2*len(methods)
        fig,axes=plt.subplots(nrows,3,figsize=(10.5,1.65*nrows),layout="constrained",
                             gridspec_kw={"height_ratios":[.68]+[1]*(nrows-1)})
        all_t=[a[b["mask"]] for b in bs for a in [b["truth"],*b["pred"].values()]]
        lo=min(v.min() for v in all_t);hi=max(v.max() for v in all_t)
        err=max(np.abs(b["pred"][m]-b["truth"])[b["mask"]].max() for b in bs for m in methods)
        for j,(rank,b) in enumerate(zip(("Low","Median","High"),bs)):
            ax=axes[0,j];ax.plot(b["x"],b["q"],color=".16",lw=1.1)
            ax.set(xlim=(0,b["x"][-1]),ylabel="$q$ (MW/m²)",xticklabels=[],
                   title=f"{rank} error | case {int(b['case'].case_id)}")
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            images=[("FEM",b["truth"],lo,hi)]+[(LABEL[m],b["pred"][m],lo,hi) for m in methods]+[
                    (f"|{LABEL[m]} − FEM|",np.abs(b["pred"][m]-b["truth"]),0,max(err,1e-12)) for m in methods]
            for i,(label,z,vmin,vmax) in enumerate(images,1):
                ax=axes[i,j]
                im=draw_field(ax,b,z,vmin,vmax)
                if i<=1+len(methods): temp_im=im
                else: err_im=im
                if j==0: ax.set_ylabel(label+"\n$y$ (mm)")
                else: ax.set_yticklabels([])
                if i==nrows-1: ax.set_xlabel("$x$ (mm)")
                else: ax.set_xticklabels([])
            # Machine-readable fields, including true NaN cavity samples for plotting.
            xx,yy=np.meshgrid(b["x"],b["y"]);m=b["mask"]
            table=pd.DataFrame(dict(x_mm=xx.ravel(),y_mm=yy.ravel(),solid=m.ravel(),
                  FEM_K=np.where(m,b["truth"],np.nan).ravel()))
            for method in methods:
                table[LABEL[method]+"_K"]=np.where(m,b["pred"][method],np.nan).ravel()
                table[LABEL[method]+"_absolute_error_K"]=np.where(m,np.abs(b["pred"][method]-b["truth"]),np.nan).ravel()
            csv(table,out,f"field_case_{int(b['case'].case_id)}")
            csv(pd.DataFrame(dict(x_mm=b["x"],heat_flux_MW_m2=b["q"])),out,f"flux_case_{int(b['case'].case_id)}")
        fig.colorbar(temp_im,ax=axes[1:2+len(methods),:].ravel().tolist(),label="$T$ (K)",shrink=.82,pad=.015)
        fig.colorbar(err_im,ax=axes[2+len(methods):,:].ravel().tolist(),label="$|\\Delta T|$ (K)",shrink=.82,pad=.015)
        save(fig,out,f"10_contours_{family}")
    # Probe paths at median case for each geometry. Cavity gaps remain NaN.
    profile_rows=[]
    for family in ("circle","rectangle"):
        b=bundles[family,"Median"]; hole=b["meta"]["holes"][0]
        cx,cy=1000*hole["cx"],1000*hole["cy"]
        ix=int(np.argmin(abs(b["x"]-cx)));iy=int(np.argmin(abs(b["y"]-cy)))
        fig,axes=plt.subplots(2,2,figsize=(7.9,5.5),layout="constrained")
        ax=axes[0,0];z=b["truth"];draw_field(ax,b,z,z[b["mask"]].min(),z[b["mask"]].max())
        ax.axvline(b["x"][ix],color="k",ls="--",lw=.85);ax.axhline(b["y"][iy],color="k",ls=":",lw=.85)
        ax.plot(b["x"],np.full(len(b["x"]),b["y"][-1]),color="k",lw=1.15)
        ax.set(xlabel="$x$ (mm)",ylabel="$y$ (mm)",title=f"Case {int(b['case'].case_id)}: probe locations")
        for ax,(label,coord,index,xl) in zip([axes[0,1],axes[1,0],axes[1,1]],[
                    ("Heated wall",b["x"],(-1,slice(None)),"$x$ (mm)"),
                    ("Vertical centreline",b["y"],(slice(None),ix),"$y$ (mm)"),
                    ("Horizontal centreline",b["x"],(iy,slice(None)),"$x$ (mm)")]):
            mask=b["mask"][index]
            series={"FEM":b["truth"][index],**{m:b["pred"][m][index] for m in methods}}
            for method,vals in series.items():
                vals=np.where(mask,vals,np.nan)
                ax.plot(coord,vals,color="k" if method=="FEM" else STYLE[method]["color"],
                        ls="-" if method=="FEM" else STYLE[method]["ls"],lw=1.15,
                        label="FEM" if method=="FEM" else LABEL[method],
                        marker=None if method=="FEM" else STYLE[method]["marker"],markevery=12,ms=3)
                profile_rows.extend(dict(family=family,case_id=int(b["case"].case_id),
                    probe=label,method=method,coordinate_mm=x,temperature_K=y) for x,y in zip(coord,vals))
            ax.set(title=label,xlabel=xl,ylabel="$T$ (K)");ax.legend()
        save(fig,out,f"11_profiles_{family}")
    csv(pd.DataFrame(profile_rows),out,"probe_profiles")

def draw_field(ax,b,z,lo,hi):
    cmap=plt.get_cmap("coolwarm").copy();cmap.set_bad("white")
    im=ax.pcolormesh(b["x"],b["y"],np.ma.array(z,mask=~b["mask"]),cmap=cmap,
                     shading="nearest",vmin=lo,vmax=hi,rasterized=True)
    ax.set(xlim=(0,b["x"][-1]),ylim=(0,b["y"][-1]),aspect="equal",
           xticks=[0,12,24,36],yticks=[0,7,14,21])
    return im

def render_atlas(axes,b,methods,fig):
    ts=[b["truth"],*b["pred"].values()]
    lo=min(t[b["mask"]].min() for t in ts);hi=max(t[b["mask"]].max() for t in ts)
    e=max(abs(t-b["truth"])[b["mask"]].max() for t in ts[1:])
    values=[("FEM",ts[0],lo,hi)]+[(LABEL[m],b["pred"][m],lo,hi) for m in methods]+[
        (LABEL[m]+" absolute error",abs(b["pred"][m]-ts[0]),0,max(e,1e-12)) for m in methods]
    for ax,(label,z,a,c) in zip(axes,values):
        im=draw_field(ax,b,z,a,c);ax.set(title=label,xlabel="$x$ (mm)",ylabel="$y$ (mm)")
        fig.colorbar(im,ax=ax,label="K",shrink=.56)
    fig.suptitle(f"Test case {int(b['case'].case_id)} | {b['case'].family}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True,help="Directory containing extracted outputs/ tree")
    p.add_argument("--out",type=Path,default=Path("Comparison_Figures"))
    p.add_argument("--atlas",action="store_true",help="Also produce a 100-page full held-out contour atlas")
    p.add_argument("--metrics-only",action="store_true",help="Skip contours and probes if NPZ fields not exported")
    p.add_argument("--fno-check-only",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    root=locate(a.root);out=a.out.resolve();(out/"csv").mkdir(parents=True,exist_ok=True)
    methods=("fno",) if a.fno_check_only else METHODS
    print("Reading",root,flush=True)
    cases,history,runs,paths=read_study(root,methods)
    print(f"Verified {len(runs)} runs, {len(cases)} test case records, {len(history)} epochs.",flush=True)
    csv(runs,out,"per_seed_results");csv(cases,out,"all_test_case_metrics");csv(history,out,"all_loss_histories")
    convergence(history,out,methods);scaling(runs,out,methods);casewise(cases,out,methods)
    if not a.metrics_only:field_plots(cases,paths,out,methods,a.atlas)
    print("Completed:",out,flush=True)

if __name__=="__main__":
    main()
