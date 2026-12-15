"""Sunbird postprocessing only: exact cavity quadrature queries and cached predictions.

Run from the corresponding trained study's project root. No training or FE
solve is performed and the original metrics/checkpoints are never replaced.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

# Use the executing project's own source (including 9-channel FNO-C).
sys.path.insert(0, str(Path.cwd()))
from src.config import Settings
from src.data.dataset import load_bundle
from src.data.design import file_digest
from src.fem.geometry import case_boundaries
from src.fem.quadrature import boundary_rule
from src.analysis.reconstruction import stencil, reconstruct, rmse

EXPECTED="d8aac205509d7b069a640e9f8134d1215f9772f23431cf2e3cd015d0f4ee59e6"
TAG="first_wall_631869f3694f"

def require(ok,message):
    if not ok: raise ValueError(message)

def read(path):
    return json.loads(path.read_text())

def run(operator,encoding,seed,cnn=False):
    settings=read(Path("study.json"))
    settings.update(operator=operator, use_ood=False, output_mode="temperature",
                    train_size=400,training_seed=seed,device="cpu",
                    run_name=f"scale_{operator}_N0400_seed{seed}")
    if cnn:
        require(operator=="deeponet" and encoding=="profile","Invalid CNN encoding")
        settings.update(deeponet_branch="cnn_profile",lr=1e-4,run_name=f"scale_cnn_profile_N0400_seed{seed}_lr1e4")
    cfg=Settings(**settings)
    require(cfg.case_tag==TAG, "Unexpected study tag")
    digest=file_digest(cfg.dataset_path)
    require(digest==EXPECTED,"Wrong dataset")
    export_run(cfg, expected_count=100, historical=True)

def export_run(cfg, expected_count, historical=False):
    operator=cfg.operator
    encoding=cfg.fno_load_encoding if operator=="fno" else "profile"
    seed=cfg.training_seed
    cnn=cfg.deeponet_branch=="cnn_profile"
    digest=file_digest(cfg.dataset_path)
    r=Path(cfg.outdir)
    summary=read(Path(cfg.log_outdir)/"training_summary.json")
    grid_summary=read(r/"all_test_cases_grid_summary.json")
    mark=read(r/"physical_complete.json")
    checkpoint_sha=file_digest(cfg.model_path)
    require(grid_summary["checkpoint_sha256"]==mark["checkpoint_sha256"]==checkpoint_sha,
            "Checkpoint / physical metric mismatch")
    require(summary["dataset_sha256"]==grid_summary["dataset_sha256"]==mark["dataset_sha256"]==digest,
            "Dataset mismatch")
    require(summary["train_cases"]==2*cfg.train_size and summary["seed"]==seed,"Wrong scaling experiment")
    if cnn:
        require(summary["architecture"]["branch_type"]=="cnn" and summary["architecture"]["input_channels"]==5,"Wrong CNN checkpoint")
        if historical: require(summary["settings"]["lr"]==1e-4 and summary["best_epoch"]>1,"Wrong or failed CNN run")
    if operator=="fno":
        require(summary["architecture"]["input_channels"]==(9 if encoding=="coefficients" else 5),
                "Wrong FNO representation")
    with (r/"test_physical_metrics.csv").open(newline="") as f:
        ref_metrics={int(row["case_id"]):float(row["interface_rmse_K"]) for row in csv.DictReader(f)}
    data=load_bundle(cfg)
    ids=data["test_idx"]
    require(len(ids)==expected_count and set(ids)==set(ref_metrics)==set(grid_summary["case_ids"]),"Unexpected test cases")
    if operator=="deeponet":
        import torch
        from src.training.runtime import configure_device,load_checkpoint,predict_query_points
        device=configure_device(cfg)
        model,checkpoint,_=load_checkpoint(cfg,data,device)
        norm=checkpoint["normalization"]
        pred_path="direct_trunk_query"
    else:
        pred_path="native_grid_visible_reconstruction"
    gx,gy=np.meshgrid(np.linspace(0,cfg.Lx,cfg.Nx),np.linspace(0,cfg.Ly,cfg.Ny))
    grid_xy=np.column_stack([gx.ravel(),gy.ravel()])
    dest=r/"probes"/"test"
    dest.mkdir(parents=True,exist_ok=True)
    for cid in ids:
        k=int(cid)
        case=json.loads(str(data["metadata_json"][k]))
        polygon=case_boundaries(cfg,case)[0]
        with np.load(Path(cfg.dataset_path).parent/str(data["fe_paths"][k]),allow_pickle=False) as fe:
            xy=fe["interface_xy"].copy();weights=fe["interface_weights"].copy()
            truth=fe["interface_temperature"].copy();sdf=fe["interface_sdf"].copy()
        expected_xy,expected_w=boundary_rule(polygon)
        np.testing.assert_allclose(xy,expected_xy,rtol=0,atol=1e-12)
        np.testing.assert_allclose(weights,expected_w,rtol=1e-12,atol=1e-15)
        cache=r/"predictions"/"test"/f"case_{k:06d}.npz"
        with np.load(cache,allow_pickle=False) as f:
            require(str(f["checkpoint_sha256"].item())==checkpoint_sha,f"Stale grid cache {cache}")
            require(np.array_equal(f["truth"],data["temp_physical"][k]),f"Grid truth mismatch {cache}")
            require(np.array_equal(f["mask"],data["mask"][k]>.5),f"Grid mask mismatch {cache}")
            require(str(f["metadata_json"].item())==str(data["metadata_json"][k]),f"Metadata mismatch {cache}")
            grid_pred=f["prediction"].copy()
        if operator=="deeponet":
            st=torch.as_tensor(data["sdf"][k][None],device=device,dtype=torch.float32)
            op=torch.as_tensor(data["operating"][k][None],device=device,dtype=torch.float32)
            query=torch.as_tensor(xy/np.array([cfg.Lx,cfg.Ly]),device=device,dtype=torch.float32)
            qs=torch.as_tensor(sdf[None]/max(cfg.Lx,cfg.Ly),device=device,dtype=torch.float32)
            # Same physical evaluator and conversion, with inference only.
            with torch.inference_mode():
                z=predict_query_points(model,st,query,qs,norm,cfg.point_chunk,operating=op)
            pred=z[0].cpu().numpy().astype(float)*(norm["T_max"]-norm["T_min"])+norm["T_min"]
        else:
            ii,ww=stencil(grid_xy,data["mask"][k],xy,polygon,cfg.Nx,cfg.Ny)
            pred=reconstruct(grid_pred,ii,ww)
        observed=rmse(truth,pred,weights)
        # On CPU DeepONet may differ slightly from GPU floating point evaluation.
        # Never alter original metric; record discrepancy explicitly.
        tolerance=0.005 if operator=="deeponet" else 0.001
        require(abs(observed-ref_metrics[k])<=tolerance,
                f"Interface RMSE mismatch case {k}: original={ref_metrics[k]:.8g}, export={observed:.8g}")
        edge=np.roll(polygon,-1,axis=0)-polygon
        lengths=np.linalg.norm(edge,axis=1)
        t,_=np.polynomial.legendre.leggauss(4);t=(t+1)/2
        arc=(np.r_[0.,np.cumsum(lengths)[:-1]][:,None]+lengths[:,None]*t[None,:]).ravel()
        require(len(arc)==len(xy) and np.all(np.diff(arc)>0),"Unexpected quadrature order")
        target=dest/f"case_{k:06d}.npz"
        temporary=target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary,xy_m=xy,s_m=arc,weights_m=weights,
            truth_K=truth,prediction_K=pred,perimeter_m=lengths.sum(),
            dataset_sha256=digest,checkpoint_sha256=checkpoint_sha,case_id=k,
            method=pred_path,original_interface_rmse_K=ref_metrics[k],export_interface_rmse_K=observed)
        temporary.replace(target)
        print(f"{operator} {encoding} case {k}: interface RMSE {observed:.6g} K",flush=True)
    (dest/"complete.json").write_text(json.dumps(dict(dataset_sha256=digest,checkpoint_sha256=checkpoint_sha,
        cases=len(ids),seed=seed,method=pred_path),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--operator",choices=["deeponet","fno"],required=True)
    p.add_argument("--encoding",choices=["profile","coefficients"],default="profile")
    p.add_argument("--seed",type=int,choices=[321,777,2026,31415,27182],default=321)
    p.add_argument("--cnn",action="store_true")
    a=p.parse_args()
    run(a.operator,a.encoding,a.seed,a.cnn)
