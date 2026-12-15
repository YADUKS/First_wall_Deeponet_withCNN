"""Extend the frozen 1600-case Halton training pool to 3200 cases.

The original dataset rows, validation/test IDs and physical cache files remain
unchanged. Only new training cases invoke FEM. No warm start or retuning.
"""
import argparse
from dataclasses import asdict, fields, replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from run import read, write
from src.config import Settings, FAMILIES, PROTOCOL
from src.data.dataset import _read
from src.data.design import file_digest
from src.data.generate import _atomic_npz, has_quadrature
from src.data.spatial_design import plan as spatial_plan
from src.fem.geometry import geometry_key

OLD = 800
NEW = 1600
TAG = "first_wall_631869f3694f"
SEED = 321
ROW_KEYS = ("sdf", "mask", "temp_physical", "cooling_json",
            "heat_balance_relative", "metadata_json", "geometry_keys", "case_keys",
            "roles", "geometry_family", "candidate_ids", "hole_count", "operating",
            "halton_seed", "unit_coordinates", "fe_paths")


def original_config(root):
    root = Path(root).resolve()
    name = f"scale_deeponet_N{OLD:04d}_seed{SEED}"
    # Read the actual completed scaling run, never infer the selected LR/architecture.
    summary = read(root/"outputs/logs"/TAG/name/"training_summary.json")
    if (summary["operator"] != "deeponet" or summary["train_cases"] != 2*OLD
        or summary["seed"] != SEED or summary["test_used_for_selection"]
        or summary["architecture"].get("branch_type", "mlp") != "mlp"):
        raise ValueError("Expected the original N=1600 vanilla DeepONet summary")
    permitted = {f.name for f in fields(Settings)}
    values = {k:v for k,v in summary["settings"].items() if k in permitted}
    old = Settings(**values)
    old = replace(old, data_root=str((root/old.data_root).resolve()),
                  results_root=str((root/old.results_root).resolve()),
                  use_ood=False, deeponet_branch="mlp")
    if old.training_cases_per_family != OLD or old.train_size!=OLD or old.case_tag!=TAG:
        raise ValueError("Unexpected original dataset configuration")
    if file_digest(old.dataset_path)!=summary["dataset_sha256"]:
        raise ValueError("Original dataset does not match original training summary")
    return old, summary


def new_config(old, output):
    return replace(old, training_cases_per_family=NEW, train_size=NEW,
                   scaling_sizes=tuple(sorted(set((*old.scaling_sizes,NEW)))),
                   results_root=str(Path(output).resolve()), training_seed=SEED,
                   run_name=f"scale_deeponet_N{NEW:04d}_seed{SEED}", resume=False)


def find_new_cases(old, data, target=NEW):
    """Verify every original Halton prefix point before using its continuation."""
    seen = set(map(str,data["geometry_keys"]))
    pending=[]
    for family in FAMILIES:
        ids=np.flatnonzero((data["roles"]=="train")&(data["geometry_family"]==family))
        if len(ids)!=old.training_cases_per_family or target<=len(ids):
            raise ValueError("Unexpected original family count")
        original={int(data["candidate_ids"][i]):i for i in ids}
        if len(original)!=len(ids): raise ValueError("Duplicate original Halton indices")
        last=max(original)
        matched=set()
        count=0
        for index, seed, u, case in spatial_plan(old,family,"train"):
            if index<=last:
                if index in original:
                    i=original[index]
                    if (seed!=int(data["halton_seed"][i]) or
                        not np.array_equal(np.asarray(u),np.asarray(json.loads(str(data["unit_coordinates"][i])))) or
                        json.loads(str(data["metadata_json"][i]))!=case):
                        raise ValueError("Halton prefix mismatch: use the original Python/SciPy environment")
                    matched.add(index)
                continue
            if matched!=set(original): raise ValueError("Original Halton prefix is incomplete")
            key=geometry_key(case)
            if key in seen: continue
            seen.add(key); pending.append((family,index,seed,u,case,key)); count+=1
            if count==target-len(ids): break
    return pending


def check_extension(old, new, original, combined, old_hash, manifest):
    n=len(original["roles"])
    if manifest["source_dataset_sha256"]!=old_hash or manifest["dataset_sha256"]!=file_digest(new.dataset_path):
        raise ValueError("Extension provenance mismatch")
    if len(combined["roles"])!=n+2*(NEW-OLD): raise ValueError("Wrong extension count")
    for k in ROW_KEYS:
        if k=="fe_paths":
            paths=lambda a,c:[(Path(c.dataset_path).parent/str(p)).resolve() for p in a]
            if paths(original[k],old)!=paths(combined[k][:n],new):
                raise ValueError("Original FE cache paths changed")
        elif not np.array_equal(original[k],combined[k][:n]):
            raise ValueError("Original rows changed: "+k)
    for split in ("val","test"):
        if not np.array_equal(original[split+"_idx"],combined[split+"_idx"]):
            raise ValueError("Held-out indices changed")
    for family in FAMILIES:
        if np.sum((combined["roles"]=="train")&(combined["geometry_family"]==family))!=NEW:
            raise ValueError("Incorrect training quota")
    if len(set(combined["geometry_keys"]))!=len(combined["roles"]):
        raise ValueError("Duplicate geometries")


def extend(a):
    old, summary=original_config(a.original)
    new=new_config(old,a.output)
    old_hash=summary["dataset_sha256"]
    data=_read(old,old.dataset_path,False)
    if set(ROW_KEYS)-set(data): raise ValueError("Unsupported original dataset schema")
    dest=Path(new.dataset_path)
    meta=dest.with_name("extension_n3200.json")
    if dest.exists():
        if not meta.is_file(): raise FileExistsError(f"Existing dataset lacks extension manifest: {dest}")
        combined=_read(new,dest,False)
        check_extension(old,new,data,combined,old_hash,read(meta))
        print("Existing extension verified",dest,flush=True)
    else:
        for i,p in enumerate(data["fe_paths"]):
            path=Path(old.dataset_path).parent/str(p)
            if not path.is_file(): raise FileNotFoundError(path)
            if data["roles"][i]!="train" and not has_quadrature(path): raise ValueError(f"Missing quadrature: {path}")
        pending=find_new_cases(old,data)
        print(f"Verified original {2*OLD} training cases; new FEM cases: {len(pending)}",flush=True)
        if len(pending)!=2*(NEW-OLD): raise ValueError("Wrong extension count")
        # Keep original fields and IDs byte-identical; append new rows after all original rows.
        from src.fem.solver import solve_case
        physics_hash=hashlib.sha256(json.dumps(new.physics,sort_keys=True).encode()).hexdigest()[:16]
        cache_root=Path(new.data_root)/"case_cache"/physics_hash
        rows=[]
        for number,(family,index,seed,u,case,key) in enumerate(pending,1):
            record=json.dumps(case,sort_keys=True)
            case_id=hashlib.sha256(record.encode()).hexdigest()
            cache=cache_root/(case_id+".npz")
            if not cache.exists():
                result=solve_case(new,case,quadrature=False)
                _atomic_npz(cache,**result,case_json=np.array([record]))
            with np.load(cache,allow_pickle=False) as f:
                if str(f["case_json"][0])!=record: raise ValueError("Cache identity mismatch")
                row={k:f[k].copy() for k in ("sdf","mask","temp_physical")}
                row.update(cooling_json=str(f["cooling_json"][0]),
                           heat_balance_relative=float(f["heat_balance_relative"][0]))
            row.update(metadata_json=record,geometry_keys=key,case_keys=case_id,
                       roles="train",geometry_family=family,candidate_ids=index,
                       hole_count=1,operating=[case["mass_flow_rate"],*case["heat_flux_coefficients"]],
                       halton_seed=seed,unit_coordinates=json.dumps(u),
                       fe_paths=Path(os.path.relpath(cache,dest.parent)).as_posix())
            rows.append(row)
            print(f"New training case {number}/{len(pending)} | {family} | Halton {index}",flush=True)
        combined=dict(data)
        for k in ROW_KEYS:
            prior=data[k] if k!="fe_paths" else np.array([
                os.path.relpath(Path(old.dataset_path).parent/str(p),dest.parent) for p in data[k]])
            combined[k]=np.concatenate((prior,np.asarray([r[k] for r in rows])),axis=0)
        for split in ("train","val","test"):
            combined[split+"_idx"]=np.flatnonzero(combined["roles"]==split)
        ids=combined["train_idx"]
        solid=combined["temp_physical"][ids][combined["mask"][ids]>.5]
        combined["T_min"]=np.array([solid.min()],dtype=float)
        combined["T_max"]=np.array([solid.max()],dtype=float)
        identity=dict(physics=new.physics,data_id=new.data_id,scope="single_hole",
                      ood_count=None,source_training_sha256="")
        combined["generation_identity"]=np.array([json.dumps(identity,sort_keys=True)])
        _atomic_npz(dest,**combined)
        provenance=dict(source_dataset_sha256=old_hash,dataset_sha256=file_digest(dest),
                        original_training=1600,added_training=1600,total_training=3200,
                        validation=100,test=100,old_rows_preserved=True,
                        normalization="recomputed using expanded training pool only")
        write(meta,provenance)
        dest.with_suffix(".json").write_text(json.dumps(dict(protocol=PROTOCOL,
            physics=new.physics,counts_per_family=dict(train=NEW,val=new.validation_cases_per_family,test=new.test_cases_per_family),
            cases=len(combined["roles"]),dataset_sha256=provenance["dataset_sha256"],
            max_heat_balance_relative=float(combined["heat_balance_relative"].max())),indent=2)+"\n")
        check_extension(old,new,data,combined,old_hash,provenance)
    # The unified worker expects the full immutable settings and hash.
    payload=dict(model="deeponet",stage="scaling",dataset_sha256=file_digest(dest),tasks=[asdict(new)])
    p=Path(a.plan)
    if p.exists() and read(p)!=payload: raise FileExistsError(f"Existing plan differs: {p}")
    write(p,payload)
    print("Ready:",p,"case tag:",new.case_tag,flush=True)
    print("Original architecture:",summary["architecture"],"LR:",new.lr,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",required=True,help="Original Sunbird Feature_Learning project root")
    p.add_argument("--output",default="experiments/deeponet_n3200/outputs")
    p.add_argument("--plan",default="plans/deeponet_n3200.json")
    a=p.parse_args()
    extend(a)


if __name__=="__main__":
    main()
