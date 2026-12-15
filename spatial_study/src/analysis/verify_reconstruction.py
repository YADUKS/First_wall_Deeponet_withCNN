"""CPU-only FE round-trip verification; independent of training and test data."""
import csv
from pathlib import Path
import argparse
import numpy as np
from src.config import Settings
from src.data.spatial_design import plan
from src.fem.geometry import case_boundaries, area_perimeter
from src.fem.solver import solve_case
from src.analysis.reconstruction import stencil, reconstruct, rmse


def run(output, count=2):
    cfg=Settings(cpu_threads=1)
    sizes=((64,48),(128,96),(256,192),(512,384))
    rows=[]
    for family in ("circle","rectangle"):
        stream=plan(cfg,family,"train")
        for case_index in range(count):
            _,_,_,case=next(stream)
            polygon=case_boundaries(cfg,case)[0]
            result=solve_case(cfg,case,quadrature=True,grid_sizes=sizes)
            area,perimeter=area_perimeter(polygon)
            np.testing.assert_allclose(result["solid_weights"].sum(),cfg.Lx*cfg.Ly-area,rtol=1e-8)
            np.testing.assert_allclose(result["interface_weights"].sum(),perimeter,rtol=1e-8)
            for nx,ny in sizes:
                x,y=np.meshgrid(np.linspace(0,cfg.Lx,nx),np.linspace(0,cfg.Ly,ny))
                grid=np.column_stack((x.ravel(),y.ravel()))
                field=result[f"grid_{nx}_{ny}"]
                mask=result[f"mask_{nx}_{ny}"]
                row=dict(family=family,case=case_index,nx=nx,ny=ny)
                for region in ("solid","interface"):
                    query=result[region+"_xy"]
                    weights=result[region+"_weights"]
                    truth=result[region+"_temperature"]
                    i,w=stencil(grid,mask,query,polygon,nx,ny)
                    predicted=reconstruct(field,i,w)
                    np.testing.assert_allclose(w.sum(axis=1),1,atol=1e-10)
                    row[region+"_rmse_K"]=rmse(truth,predicted,weights)
                    if region=="solid":
                        near=result["solid_sdf"]<=0.001
                        row["near_interface_1mm_rmse_K"]=rmse(truth[near],predicted[near],weights[near])
                rows.append(row)
                print(row,flush=True)
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="verification/spatial_roundtrip.csv")
    parser.add_argument("--count",type=int,default=2)
    args=parser.parse_args()
    run(args.output,args.count)
