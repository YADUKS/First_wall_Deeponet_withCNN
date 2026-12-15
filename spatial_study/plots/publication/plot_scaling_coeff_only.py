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
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter, MultipleLocator, MaxNLocator
from matplotlib.tri import Triangulation
from matplotlib.patches import Polygon
from matplotlib import patheffects
from geometry import hole_boundary, signed_distance, geometry_key
import numpy as np
import pandas as pd

TAG = "first_wall_631869f3694f"
SHA = "d8aac205509d7b069a640e9f8134d1215f9772f23431cf2e3cd015d0f4ee59e6"
SIZES = (100, 200, 400, 800, 1600)
SEEDS = (321, 777, 2026, 31415, 27182)
METHODS = ("deeponet", "fno_c")
LABEL = {"deeponet": "DeepONet", "fno": "FNO-P", "fno_c": "FNO"}
STYLE = {"deeponet": dict(color="#b22222", marker="s", ls="--"),
         "fno": dict(color="#174e89", marker="o", ls="-"),
         "fno_c": dict(color="#087b51", marker="^", ls="-.")}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 10,
    "mathtext.fontset": "dejavusans", "axes.linewidth": .8, "axes.labelsize": 10,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
    "ytick.minor.visible": True, "legend.frameon": False,
    "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "axes.formatter.use_mathtext": True})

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
    fig.savefig(out/f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf / .png", flush=True)

def csv(df, out, name):
    # Display names only; internal method identifiers remain unchanged.
    table = df.copy()
    if "method" in table.columns:
        table["method"] = table["method"].replace(LABEL)
    labels = {**LABEL, **{f"{key}_rmse_K": f"{value}_rmse_K" for key, value in LABEL.items()}}
    table = table.rename(columns=labels)
    table.to_csv(out/"csv"/f"{name}.csv", index=False)

def run_name(method, n, seed):
    return f"scale_{'fno' if method == 'fno_c' else method}_N{n//2:04d}_seed{seed}"

def read_study(roots, methods):
    """Verify a complete, matched test set and training histories."""
    cases, histories, runs, paths = [], [], [], {}
    reference = None
    reference_norm = {}
    for method in methods:
        root=roots[method]
        res, logs = root/"study_results"/TAG, root/"logs"/TAG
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
                        and s["operator"] == ("fno" if method == "fno_c" else method), f"Run identity mismatch: {name}")
                if method in ("fno","fno_c"):
                    expected=9 if method=="fno_c" else 5
                    require(s["architecture"]["input_channels"]==expected, f"{method}: unexpected input channels in {l}")
                    require(s["settings"].get("fno_load_encoding","profile")==("coefficients" if method=="fno_c" else "profile"), f"{method}: encoding mismatch in {l}")
                require(s["architecture"]==v["architecture"]==t["architecture"], f"Architecture mismatch: {name}")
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

def triangles_for_grid(mask, x, y, polygon):
    """Only native solid samples; reject triangles intersecting the cavity.

    A convex polygon and a triangle overlap in their interiors exactly when
    no separating axis exists. Test axes of both shapes. No extrapolation.
    """
    ny,nx=mask.shape
    xx,yy=np.meshgrid(x,y)
    points=np.column_stack([xx.ravel(),yy.ravel()])
    rows,cols=np.meshgrid(np.arange(ny-1),np.arange(nx-1),indexing="ij")
    a=(rows*nx+cols).ravel(); b=a+1; c=a+nx; d=c+1
    flat=mask.ravel()
    alternate=~flat[a] | ~flat[d]
    t1=np.where(alternate[:,None],np.column_stack([a,b,c]),np.column_stack([a,b,d]))
    t2=np.where(alternate[:,None],np.column_stack([b,d,c]),np.column_stack([a,d,c]))
    tri=np.concatenate([t1,t2])
    invalid=~flat[tri].all(axis=1)
    vertices=points[tri]
    tol=1e-9  # mm: only contact within roundoff permitted
    nearby=(vertices.max(axis=1)>=polygon.min(axis=0)-tol).all(axis=1)&(
        vertices.min(axis=1)<=polygon.max(axis=0)+tol).all(axis=1)&~invalid
    ids=np.flatnonzero(nearby)
    if len(ids):
        v=vertices[ids]
        ep=np.roll(polygon,-1,axis=0)-polygon
        normals=np.column_stack([-ep[:,1],ep[:,0]])
        normals/=np.linalg.norm(normals,axis=1)[:,None]
        pp=polygon@normals.T
        tp=v@normals.T
        separated=((tp.max(axis=1)<=pp.min(axis=0)+tol)|
                   (tp.min(axis=1)>=pp.max(axis=0)-tol)).any(axis=1)
        et=np.roll(v,-1,axis=1)-v
        nt=np.stack([-et[:,:,1],et[:,:,0]],axis=-1)
        nt/=np.linalg.norm(nt,axis=2)[:,:,None]
        tp=np.einsum("nvc,nac->nva",v,nt)
        pp=np.einsum("pc,nac->npa",polygon,nt)
        separated|=((tp.max(axis=1)<=pp.min(axis=1)+tol)|
                    (tp.min(axis=1)>=pp.max(axis=1)-tol)).any(axis=1)
        invalid[ids[~separated]]=True
    require(np.any(~invalid),"No supported solid triangles")
    t=Triangulation(points[:,0],points[:,1],triangles=tri)
    t.set_mask(invalid)
    return t


def load_interfaces(paths,methods,cid,seed,all_rows):
    result={}
    reference=None
    for m in methods:
        folder,checkpoint=paths[m,1600,seed]
        p=folder/"probes"/"test"/f"case_{cid:06d}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing interface probe archive: {p}. Run export_study.sh on Sunbird.")
        with np.load(p,allow_pickle=False) as f: d=dict(f)
        require(str(d["dataset_sha256"].item())==SHA and str(d["checkpoint_sha256"].item())==checkpoint,
                f"Stale interface export {p}")
        require(int(d["case_id"])==cid,f"Incorrect case in {p}")
        expected_kind="direct_trunk_query" if m=="deeponet" else "native_grid_visible_reconstruction"
        require(str(d["method"].item())==expected_kind,f"Incorrect probe method: {p}")
        for k in ("s_m","xy_m","weights_m","truth_K","prediction_K"):
            require(np.isfinite(d[k]).all(),f"Nonfinite {k} in {p}")
        require(np.all(np.diff(d["s_m"])>0) and np.all(d["weights_m"]>0),f"Invalid arclength or weights {p}")
        if reference is None: reference=d
        else:
            for k in ("s_m","xy_m","weights_m","truth_K","perimeter_m"):
                np.testing.assert_array_equal(d[k],reference[k],err_msg=f"Unmatched interface {k}: {p}")
        w=d["weights_m"]
        r=np.sqrt(np.average((d["prediction_K"]-d["truth_K"])**2,weights=w))
        require(np.isclose(r,float(d["export_interface_rmse_K"]),atol=1e-9,rtol=1e-9),f"Probe RMSE mismatch {p}")
        expected=float(all_rows.loc[all_rows.method==m,"interface_rmse_K"].item())
        require(np.isclose(expected,float(d["original_interface_rmse_K"]),atol=1e-10,rtol=1e-10),
                f"Original physical metric mismatch {p}")
        require(abs(r-expected)<=(0.005 if m=="deeponet" else 0.001),f"Interface RMSE discrepancy {p}")
        result[m]=d
    return result


def probe_rows(b,methods):
    """Every curve uses native grid nodes or saved physical quadrature queries."""
    cid=int(b["case"].case_id);hole=b["meta"]["holes"][0]
    ix=int(np.argmin(abs(b["x"]-1000*hole["cx"])))
    iy=int(np.argmin(abs(b["y"]-1000*hole["cy"])))
    x,y=b["x"],b["y"]
    definitions=[
        ("vertical",y,(slice(None),ix),np.full(len(y),x[ix]),y),
        ("horizontal",x,(iy,slice(None)),x,np.full(len(x),y[iy])),
        ("heated_wall",x,(-1,slice(None)),x,np.full(len(x),y[-1])),
        ("bottom_wall",x,(0,slice(None)),x,np.full(len(x),y[0])),
        ("left_wall",y,(slice(None),0),np.full(len(y),x[0]),y),
        ("right_wall",y,(slice(None),-1),np.full(len(y),x[-1]),y),
    ]
    frames=[]
    for name,coord,index,xs,ys in definitions:
        mask=b["mask"][index]
        truth=np.where(mask,b["truth"][index],np.nan)
        df=pd.DataFrame(dict(case_id=cid,probe=name,coordinate_mm=coord,x_mm=xs,y_mm=ys,
                             solid=mask,weight_m=np.nan,FEM_K=truth))
        for m in methods:
            df[LABEL[m]+"_K"]=np.where(mask,b["pred"][m][index],np.nan)
            df[LABEL[m]+"_signed_error_K"]=df[LABEL[m]+"_K"]-truth
            df[LABEL[m]+"_absolute_error_K"]=df[LABEL[m]+"_signed_error_K"].abs()
        frames.append(df)
    d=b["interface"][methods[0]]
    df=pd.DataFrame(dict(case_id=cid,probe="cavity_interface",coordinate_mm=1000*d["s_m"],
        x_mm=1000*d["xy_m"][:,0],y_mm=1000*d["xy_m"][:,1],solid=True,weight_m=d["weights_m"],
        FEM_K=d["truth_K"]))
    for m in methods:
        df[LABEL[m]+"_K"]=b["interface"][m]["prediction_K"]
        df[LABEL[m]+"_signed_error_K"]=df[LABEL[m]+"_K"]-df.FEM_K
        df[LABEL[m]+"_absolute_error_K"]=df[LABEL[m]+"_signed_error_K"].abs()
    frames.append(df)
    return pd.concat(frames,ignore_index=True)


def probe_plate(b,rows,methods,kind,seed):
    fig,axes=plt.subplots(4,2,figsize=(10,11),layout="constrained")
    ax=axes[0,0]
    draw_field(ax,b,b["truth"],*nice_bounds([b["truth"][b["mask"]]]))
    vert=rows[rows.probe=="vertical"];horiz=rows[rows.probe=="horizontal"]
    # Plot only supported points on probe lines; cavity does not get a line.
    ax.plot(vert.x_mm.where(vert.solid),vert.y_mm.where(vert.solid),"--",color="white",lw=1.3,zorder=12)
    ax.plot(horiz.x_mm.where(horiz.solid),horiz.y_mm.where(horiz.solid),":",color="white",lw=1.3,zorder=12)
    ax.set_title("FEM reference and probe locations")
    captions={"vertical":("Vertical centreline","$y$ (mm)"),
              "horizontal":("Horizontal centreline","$x$ (mm)"),
              "heated_wall":("Heated wall","$x$ (mm)"),
              "bottom_wall":("Bottom wall","$x$ (mm)"),
              "left_wall":("Left wall","$y$ (mm)"),
              "right_wall":("Right wall","$y$ (mm)"),
              "cavity_interface":("Cavity interface","Arclength $s$ (mm)")}
    for ax,(name,(title,xl)) in zip(axes.flat[1:],captions.items()):
        d=rows[rows.probe==name]
        if kind=="temperature":
            ax.plot(d.coordinate_mm,d.FEM_K,color="black",lw=1.1,label="FEM",zorder=3)
        else:
            ax.axhline(0,color=".3",lw=.8)
        for m in methods:
            col=LABEL[m]+("_K" if kind=="temperature" else "_signed_error_K")
            st=STYLE[m]
            ax.plot(d.coordinate_mm,d[col],color=st["color"],ls=st["ls"],marker=st["marker"],
                    markevery=max(1,len(d)//15),ms=2.7,lw=1.1,label=LABEL[m])
        ax.set(title=title,xlabel=xl,ylabel="Temperature (K)" if kind=="temperature" else "$T_{NN}-T_{FEM}$ (K)")
        ax.grid(which="major",color=".90",lw=.55)
        ax.legend(ncol=2,fontsize=8,loc="best")
        if name=="cavity_interface":
            ax.text(.02,.02,"FNO: visible-grid reconstruction",transform=ax.transAxes,fontsize=7,
                    ha="left",va="bottom",color=".3")
    fig.suptitle(f"Case {int(b['case'].case_id)} | {b['case'].family} | seed {seed} | N = 1600\n"
                 "Centreline probes on nearest native grid row/column; gaps retain cavity mask",
                 fontsize=11)
    return fig


def export_case_fields(out,b,methods):
    cid=int(b["case"].case_id);m=b["mask"];xx,yy=np.meshgrid(b["x"],b["y"])
    table=pd.DataFrame(dict(x_mm=xx.ravel(),y_mm=yy.ravel(),solid=m.ravel(),
                            FEM_K=np.where(m,b["truth"],np.nan).ravel()))
    for method in methods:
        z=b["pred"][method]
        table[LABEL[method]+"_K"]=np.where(m,z,np.nan).ravel()
        table[LABEL[method]+"_absolute_error_K"]=np.where(m,np.abs(z.astype(float)-b["truth"].astype(float)),np.nan).ravel()
    csv(table,out,f"field_case_{cid}")
    csv(pd.DataFrame(dict(x_mm=b["x"],heat_flux_MW_m2=b["q"])),out,f"flux_case_{cid}")
    csv(pd.DataFrame(b["polygon"],columns=["x_mm","y_mm"]),out,f"boundary_case_{cid}")
    csv(pd.DataFrame(b["tri"].triangles[~b["tri"].mask],columns=["v0","v1","v2"]),out,f"triangles_case_{cid}")


def field_bundle(paths,methods,case,all_rows,seed):
    cid=int(case.case_id)
    fields={m:load_field(paths,m,1600,seed,cid) for m in methods}
    ref=fields[methods[0]]
    shape=(int(ref["Ny"].item()),int(ref["Nx"].item()))
    require(shape==(96,128),"Unexpected native grid")
    mask=ref["mask"].reshape(shape).astype(bool)
    truth=ref["truth"].reshape(shape)
    meta=json.loads(str(ref["metadata_json"].item()))
    require(len(meta["holes"])==1,"Expected one cavity")
    # This is exactly the original source polygon, NOT a circle fitted to mask pixels.
    polygon=hole_boundary(meta["holes"][0],96)*1000
    require(geometry_key(meta)==str(case.geometry_key),f"Geometry fingerprint mismatch: {cid}")
    for m,f in fields.items():
        require(np.array_equal(f["truth"],ref["truth"]) and np.array_equal(f["mask"],ref["mask"])
                and json.loads(str(f["metadata_json"].item()))==meta,
                f"Unmatched fields: case {cid} / {m}")
        require(all(f[k].item()==ref[k].item() for k in ("Nx","Ny","Lx","Ly")),
                f"Unmatched grid: case {cid} / {m}")
    prediction={m:f["prediction"].reshape(shape) for m,f in fields.items()}
    require(np.isfinite(truth[mask]).all() and all(np.isfinite(v[mask]).all() for v in prediction.values()),
            f"Nonfinite solid temperatures in case {cid}")
    rmse={}
    for m in methods:
        err=prediction[m][mask].astype(float)-truth[mask].astype(float)
        rmse[m]=np.sqrt(np.mean(err**2))
        expected=all_rows.loc[all_rows.method==m,"rmse_K"].item()
        require(np.isclose(rmse[m],expected,rtol=1e-6,atol=1e-7),
                f"Native RMSE mismatch: {m}, case {cid}")
    x=np.linspace(0,float(ref["Lx"].item())*1000,shape[1])
    y=np.linspace(0,float(ref["Ly"].item())*1000,shape[0])
    xx,yy=np.meshgrid(x,y)
    sdf=signed_distance(xx,yy,polygon)
    require(not np.any((mask!=(sdf>=0)) & (np.abs(sdf)>1e-7)),f"Geometric mask mismatch: {cid}")
    q=case.q0_W_m2+case.a1_W_m2*np.cos(2*np.pi*x/x[-1])+case.b1_W_m2*np.sin(2*np.pi*x/x[-1])+case.a2_W_m2*np.cos(4*np.pi*x/x[-1])+case.b2_W_m2*np.sin(4*np.pi*x/x[-1])
    return dict(case=case,x=x,y=y,q=q/1e6,truth=truth,pred=prediction,mask=mask,
                meta=meta,polygon=polygon,tri=triangles_for_grid(mask,x,y,polygon),rmse=rmse,
                interface=load_interfaces(paths,methods,cid,seed,all_rows))


def nice_bounds(values, error=False):
    low=0 if error else min(float(v.min()) for v in values)
    high=max(float(v.max()) for v in values)
    high=max(high, low+1e-9)
    ticks=MaxNLocator(nbins=5).tick_values(low,high)
    if error:
        return 0.,float(ticks[-1])
    return float(ticks[0]),float(ticks[-1])


def draw_field(ax,b,z,lo,hi):
    """Piecewise linear contour drawing only on valid native grid triangles.

    The background identifies unsampled solid in grey; the actual cavity
    polygon is white with vector outline. No extrapolated boundary samples,
    smoothing, resampling or cavity temperatures are generated.
    """
    mask=b["mask"]
    vals=np.asarray(z,dtype=float).ravel()
    ax.set_facecolor("#e6e6e6")
    # Matplotlib requires finite values on non-masked triangles only. Values in
    # the masked region are never used by any accepted triangle.
    image=ax.tricontourf(b["tri"],vals,levels=np.linspace(lo,hi,101),
                         cmap="viridis",extend="neither")
    low,high=float(z[mask].min()),float(z[mask].max())
    levels=MaxNLocator(nbins=5).tick_values(lo,hi)
    levels=levels[(levels>low)&(levels<high)]
    if len(levels):
        cs=ax.tricontour(b["tri"],vals,levels=levels,colors="black",linewidths=.42,alpha=.75)
        # One label on long paths only, avoid dense tiny labels around noise.
        manual=[]
        for segs in cs.allsegs:
            good=[seg for seg in segs if len(seg)>2 and
                  np.linalg.norm(np.diff(seg,axis=0),axis=1).sum()>8]
            if good:
                seg=max(good,key=lambda z:np.linalg.norm(np.diff(z,axis=0),axis=1).sum())
                interior=seg[(seg[:,0]>2)&(seg[:,0]<34)&(seg[:,1]>2)&(seg[:,1]<19)]
                if len(interior): manual.append(tuple(interior[len(interior)//2]))
        if manual:
            labels=ax.clabel(cs,fmt="%.3g",fontsize=6.5,inline=True,manual=manual)
            for label in labels: label.set_path_effects([patheffects.withStroke(linewidth=1.2,foreground="white",alpha=.8)])
    # Geometry is a vector path with the same discretization used by the FE mesh.
    ax.add_patch(Polygon(b["polygon"],closed=True,facecolor="white",edgecolor="#151515",
                         linewidth=.85,zorder=10,joinstyle="round"))
    ax.set(xlim=(0,b["x"][-1]),ylim=(0,b["y"][-1]),aspect="equal",
           xlabel="$x$ (mm)",ylabel="$y$ (mm)")
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.tick_params(which="major",direction="in",top=True,right=True,length=3.5,labelsize=8)
    ax.tick_params(which="minor",direction="in",top=True,right=True,length=1.8)
    return image


def add_bar(fig,im,cax,unit,bounds):
    ticks=MaxNLocator(nbins=5).tick_values(*bounds)
    ticks=ticks[(ticks>=bounds[0]-1e-10)&(ticks<=bounds[1]+1e-10)]
    cax.set_box_aspect(13)
    cb=fig.colorbar(im,cax=cax,ticks=ticks,format="%.4g")
    cb.set_label(unit,fontsize=8,labelpad=4)
    cb.ax.tick_params(labelsize=7,direction="in",length=3)
    cb.outline.set_linewidth(.6)


def case_plate(bundles,methods,kind,seed):
    """A per-row shared scale, matching the presentation's comparison layout."""
    nrows=len(bundles)
    fig=plt.figure(figsize=(13.7,2.50*nrows+.35),layout="constrained")
    # Flux + reference + reference bar + each operator + shared error bar.
    grid=fig.add_gridspec(nrows,len(methods)+4,width_ratios=[.85,1,.055]+[1]*len(methods)+[.055])
    for i,(rank,b) in enumerate(bundles):
        m=b["mask"]
        truth=b["truth"]
        if kind=="errors":
            pred_values=[np.abs(b["pred"][method].astype(float)-truth.astype(float)) for method in methods]
            tb=nice_bounds([truth[m]]); eb=nice_bounds([z[m] for z in pred_values],error=True)
        else:
            pred_values=[b["pred"][method] for method in methods]
            tb=nice_bounds([truth[m]]+[z[m] for z in pred_values]);eb=tb
        qax=fig.add_subplot(grid[i,0]);qax.plot(b["x"],b["q"],color="#242424",lw=1.25)
        qax.set(xlim=(0,36),ylim=(.18,.52),xlabel="$x$ (mm)",ylabel="$q$ (MW/m²)",
                title=f"{rank} | Case {int(b['case'].case_id)}\n$\\dot m$ = {b['case'].mass_flow_per_hole_kg_s:.3f} kg/s")
        qax.xaxis.set_major_locator(MultipleLocator(10));qax.xaxis.set_minor_locator(MultipleLocator(2))
        qax.yaxis.set_major_locator(MultipleLocator(.1));qax.yaxis.set_minor_locator(MultipleLocator(.02))
        qax.grid(which="major",color=".91",linewidth=.5)
        qax.set_box_aspect(21/36)
        ax=fig.add_subplot(grid[i,1]);im=draw_field(ax,b,truth,*tb);ax.set_title("FEM reference (grid samples)",fontsize=9)
        if kind=="errors":
            add_bar(fig,im,fig.add_subplot(grid[i,2]),"Temperature (K)",tb)
        else:
            fig.add_subplot(grid[i,2]).set_axis_off()
        for j,(method,z) in enumerate(zip(methods,pred_values)):
            ax=fig.add_subplot(grid[i,3+j]);im=draw_field(ax,b,z,*eb)
            title=f"{LABEL[method]} | RMSE {b['rmse'][method]:.3g} K"
            ax.set_title(title,fontsize=9)
        add_bar(fig,im,fig.add_subplot(grid[i,-1]),"Absolute error (K)" if kind=="errors" else "Temperature (K)",eb)
    fig.suptitle(f"{kind.capitalize()} | $N$ = 1600, seed {seed}  •  grey: no supported grid triangle; white: cavity",
                 fontsize=10)
    return fig


def field_plots(cases,paths,out,methods,atlas=False,seed=321):
    g=cases[(cases.N==1600)&(cases.seed==seed)]
    base=g[g.method==methods[0]].set_index("case_id")
    ranking=g.groupby(["family","case_id"]).rmse_K.mean().rename("mean_model_rmse_K").reset_index()
    selected=[]; bundles={}
    for family in ("circle","rectangle"):
        a=ranking[ranking.family==family].sort_values(["mean_model_rmse_K","case_id"])
        for rank,idx in (("Low",0),("Median",len(a)//2),("High",-1)):
            row=a.iloc[idx]; cid=int(row.case_id)
            case=base.loc[cid].copy();case["case_id"]=cid
            b=field_bundle(paths,methods,case,g[g.case_id==cid],seed)
            selected.append(dict(family=family,rank=rank,case_id=cid,seed=seed,
                                 mean_model_rmse_K=row.mean_model_rmse_K,
                                 **{f"{m}_rmse_K":b["rmse"][m] for m in methods}))
            bundles[family,rank]=b
    csv(pd.DataFrame(selected),out,"contour_case_selection")
    for family in ("circle","rectangle"):
        bs=[(k,bundles[family,k]) for k in ("Low","Median","High")]
        for kind in ("errors","predictions"):
            save(case_plate(bs,methods,kind,seed),out,f"10_{kind}_{family}")
        for rank,b in bs:
            export_case_fields(out,b,methods)
    # One fixed common seed and every held-out geometry; separate atlases avoid
    # an impractically large single PDF. Selected plates remain immediate outputs.
    if atlas:
        with PdfPages(out/"13_full_test_contour_atlas.pdf") as contours, PdfPages(out/"14_full_test_probe_atlas.pdf") as probes:
            for cid in base.index:
                case=base.loc[cid].copy();case["case_id"]=int(cid)
                b=field_bundle(paths,methods,case,g[g.case_id==cid],seed)
                for kind in ("predictions","errors"):
                    fig=case_plate([(case.family,b)],methods,kind,seed)
                    contours.savefig(fig,bbox_inches="tight");plt.close(fig)
                export_case_fields(out,b,methods)
                rows=probe_rows(b,methods)
                csv(rows,out,f"probes_case_{cid}")
                for kind in ("temperature","signed_error"):
                    fig=probe_plate(b,rows,methods,kind,seed)
                    probes.savefig(fig,bbox_inches="tight");plt.close(fig)
                print(f"Atlas: case {cid} complete",flush=True)
    # Low/median/high per geometry profiles as individual print-ready pages.
    for (family,rank),b in bundles.items():
        rows=probe_rows(b,methods)
        csv(rows,out,f"probes_case_{int(b['case'].case_id)}")
        for kind in ("temperature","signed_error"):
            save(probe_plate(b,rows,methods,kind,seed),out,f"11_{family}_{rank.lower()}_{kind}_probes")


def main():
    global TAG, SHA
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True,help="Original DeepONet exported directory")
    p.add_argument("--fno-c-root",type=Path,help="Separate coefficient-conditioned FNO exported directory")
    p.add_argument("--seed",type=int,choices=SEEDS,default=321,help="Predeclared common seed for contour panels")
    p.add_argument("--out",type=Path,default=Path("Comparison_Figures"))
    p.add_argument("--atlas",action="store_true",default=False,help="Optional full 100-case contour and probe atlases")
    p.add_argument("--selected-only",dest="atlas",action="store_false",help="Only six selected cases for quick checks")
    p.add_argument("--metrics-only",action="store_true",help="Skip contours and probes if NPZ fields not exported")
    p.add_argument("--fno-check-only",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--dataset-sha", help="SHA256 of regenerated common dataset; defaults to archived study")
    p.add_argument("--tag",default=TAG)
    a=p.parse_args()
    TAG=a.tag
    if a.dataset_sha: SHA=a.dataset_sha
    root=locate(a.root);out=a.out.resolve();(out/"csv").mkdir(parents=True,exist_ok=True)
    methods=("fno",) if a.fno_check_only else METHODS
    roots={m:root for m in methods}
    if not a.fno_check_only:
        require(a.fno_c_root is not None,"Supply --fno-c-root pointing to the separate coefficient-conditioned FNO results.")
        roots["fno_c"]=locate(a.fno_c_root)
        require(roots["fno_c"]!=root,"FNO must have a separate output directory.")
    print("Reading",roots,flush=True)
    cases,history,runs,paths=read_study(roots,methods)
    print(f"Verified {len(runs)} runs, {len(cases)} test case records, {len(history)} epochs.",flush=True)
    csv(runs,out,"per_seed_results");csv(cases,out,"all_test_case_metrics");csv(history,out,"all_loss_histories")
    # Pair comparisons: no aggregate reduction across geometries before pairing.
    keys=["N","seed","case_id","family"]
    pairs=cases.pivot(index=keys,columns="method",values="rmse_K").reset_index()
    if "fno_c" in methods:
        pairs["FNO_minus_DeepONet_K"]=pairs.fno_c-pairs.deeponet
    csv(pairs,out,"paired_grid_rmse")
    print(runs.assign(method=runs.method.replace(LABEL)).groupby(["method","N"])[["test_global_rmse_K","interface_rmse_K","response_relative_l2_pct"]].mean().to_string(),flush=True)
    convergence(history,out,methods);scaling(runs,out,methods);casewise(cases,out,methods)
    if not a.metrics_only:field_plots(cases,paths,out,methods,a.atlas,a.seed)
    print("Completed:",out,flush=True)

if __name__=="__main__":
    main()
