"""Common physical quadrature evaluation, independent of plotting and training."""
import argparse
import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from src.analysis.reconstruction import stencil, reconstruct, rmse
from src.analysis.response import compare_response
from src.fem.geometry import case_boundaries
from src.analysis.metrics import write_rows


def physical_metrics(truth, pred, grid_ref, reconstructed_pred, weights):
    """Compare native predictions and isolate grid reconstruction error."""
    return dict(rmse_K=rmse(truth,pred,weights),
                grid_roundtrip_rmse_K=rmse(truth,grid_ref,weights),
                reconstructed_prediction_rmse_K=rmse(grid_ref,reconstructed_pred,weights))


def evaluate(cfg, split="test", pairs=False, allocation=None):
    import torch
    from src.data.dataset import load_bundle
    from src.training.runtime import configure_device, load_checkpoint, predict_tensor, predict_query_points
    from src.fem.process_solver import solve_case
    data=load_bundle(cfg)
    device=configure_device(cfg)
    model, checkpoint, coords=load_checkpoint(cfg,data,device)
    norm=checkpoint["normalization"]
    span=norm["T_max"]-norm["T_min"]
    def predict(sdf, operating, query=None, query_sdf=None):
        s=torch.as_tensor(sdf[None],device=device,dtype=torch.float32)
        op=torch.as_tensor(np.asarray(operating)[None],device=device,dtype=torch.float32)
        if query is None:
            pred=predict_tensor(model,s,coords,norm,cfg.point_chunk,operating=op)
        else:
            xy=torch.as_tensor(query/np.array([cfg.Lx,cfg.Ly]),device=device,dtype=torch.float32)
            qs=torch.as_tensor(query_sdf[None]/max(cfg.Lx,cfg.Ly),device=device,dtype=torch.float32)
            pred=predict_query_points(model,s,xy,qs,norm,cfg.point_chunk,operating=op)
        return pred[0].cpu().numpy().astype(float)*span+norm["T_min"]
    gx,gy=np.meshgrid(np.linspace(0,cfg.Lx,cfg.Nx),np.linspace(0,cfg.Ly,cfg.Ny))
    grid_xy=np.column_stack((gx.ravel(),gy.ravel()))
    from src.continuation import CaseJournal
    from src.data.design import file_digest
    journal=CaseJournal(cfg,f'{split}_physical',dict(dataset_sha256=file_digest(cfg.dataset_path),
        checkpoint_sha256=file_digest(cfg.model_path),pairs=pairs)) if allocation else None
    rows=[]
    response_rows=[]
    for k in data[split+"_idx"]:
        saved=journal.get(k) if journal else None
        if saved is not None:
            rows.append(saved['row']); response_rows.extend(saved['response']); continue
        if allocation: allocation.check()
        response_start=len(response_rows)
        case=json.loads(str(data["metadata_json"][k]))
        polygon=case_boundaries(cfg,case)[0]
        with np.load(Path(cfg.dataset_path).parent/str(data["fe_paths"][k]),allow_pickle=False) as cache:
            fe=dict(cache)
        if "solid_xy" not in fe:
            raise ValueError("Missing FE quadrature cache; regenerate dataset with current protocol")
        grid_prediction=predict(data["sdf"][k],data["operating"][k])
        row=dict(case_id=int(k),family=case["family"])
        for region in ("solid","interface"):
            xy,weights,truth=(fe[region+"_"+s] for s in ("xy","weights","temperature"))
            i,w=stencil(grid_xy,data["mask"][k],xy,polygon,cfg.Nx,cfg.Ny)
            ref_grid=reconstruct(fe["temp_physical"],i,w)
            pred_grid=reconstruct(grid_prediction,i,w)
            pred=pred_grid if cfg.operator=="fno" else predict(data["sdf"][k],data["operating"][k],xy,fe[region+"_sdf"])
            for key,val in physical_metrics(truth,pred,ref_grid,pred_grid,weights).items():
                row[region+"_"+key]=val
            if region=="solid":
                near=fe["solid_sdf"]<=.001
                row["near_interface_1mm_rmse_K"]=rmse(truth[near],pred[near],weights[near])
                if pairs:
                    # Reflect Fourier perturbations about the same mean. Bounds remain valid.
                    alt=dict(case)
                    c=np.asarray(case["heat_flux_coefficients"])
                    c2=c.copy(); c2[1:]*=-1
                    alt["heat_flux_coefficients"]=c2.tolist()
                    paired=solve_case(cfg,alt,quadrature=True)
                    np.testing.assert_allclose(paired["solid_xy"],xy,rtol=0,atol=1e-12)
                    np.testing.assert_allclose(paired["solid_weights"],weights,rtol=1e-10,atol=1e-15)
                    op=[case["mass_flow_rate"],*c2]
                    alt_grid=predict(paired["sdf"],op)
                    alt_pred=reconstruct(alt_grid,i,w) if cfg.operator=="fno" else predict(paired["sdf"],op,xy,fe["solid_sdf"])
                    # Exact RMS of the Fourier perturbation by orthogonality.
                    q_rms=np.sqrt((c2[0]-c[0])**2+np.sum((c2[1:]-c[1:])**2)/2)
                    if q_rms>0:
                        metrics=compare_response([q_rms],paired["solid_temperature"]-truth,alt_pred-pred,[1.],weights)
                        response_rows.append(dict(case_id=int(k),family=case["family"],**asdict(metrics)))
        rows.append(row)
        if journal: journal.put(k,dict(row=row,response=response_rows[response_start:]))
        print(row,flush=True)
    write_rows(Path(cfg.outdir)/f"{split}_physical_metrics.csv",rows)
    if response_rows:
        write_rows(Path(cfg.outdir)/f"{split}_response_metrics.csv",response_rows)


if __name__=="__main__":
    from src.config import Settings
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--operator",choices=["fno","deeponet"],required=True)
    p.add_argument("--run-name",required=True)
    p.add_argument("--split",choices=["val","test"],default="test")
    p.add_argument("--pairs",action="store_true")
    a=p.parse_args()
    cfg=Settings(**{**json.loads(Path(a.config).read_text()),"operator":a.operator,"run_name":a.run_name,"use_ood":False})
    evaluate(cfg,a.split,a.pairs)
