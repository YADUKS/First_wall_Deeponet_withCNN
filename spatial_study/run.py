"""Independent, immutable Slurm experiment plans for the spatial-load study."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path

from src.config import Settings
from src.data.design import file_digest

MODELS = ("deeponet", "fno", "cnn")
STAGES = ("activation", "architecture", "joint-grid", "modes", "lr", "scaling")
ROOTS = {"deeponet":"Feature_Learning", "fno":"Feature_Learning_FNO_C",
         "cnn":"Feature_Learning_CNN"}
ARCH = ("branch_hidden","trunk_hidden","latent_dim","deeponet_activation",
        "fno_blocks","fno_width","fno_modes_y","fno_modes_x","fno_padding",
        "fno_activation","lr")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2)+"\n")
    tmp.replace(path)


def settings(path, model):
    values = read(path)
    overrides = values.pop("model_overrides", {})
    root = Path(values.pop("experiment_root", "experiments")).resolve()
    values.update(operator="fno" if model=="fno" else "deeponet",
                  deeponet_branch="cnn_profile" if model=="cnn" else "mlp",
                  fno_load_encoding="coefficients", use_ood=False,
                  results_root=str(root/ROOTS[model]/"outputs"))
    values["data_root"] = str(Path(values.get("data_root","data")).resolve())
    if model=="cnn":
        values.update(lr=1e-4, trunk_hidden=[40]*4, latent_dim=128,
                      deeponet_activation="gelu")
    values.update(overrides.get(model, {}))
    cfg=Settings(**values)
    if cfg.fno_load_encoding!="coefficients" or cfg.deeponet_branch!=("cnn_profile" if model=="cnn" else "mlp") or cfg.use_ood:
        raise ValueError("Published study requires coefficient FNO, profile CNN and single-hole ID data")
    return cfg


def candidates(cfg, model, stage):
    act = "fno_activation" if model=="fno" else "deeponet_activation"
    acts = cfg.tuning_activations if model!="fno" else cfg.fno_tuning_activations
    if stage=="activation":
        return [(str(a), {act:a}) for a in acts]
    if stage in ("architecture","joint-grid"):
        if model=="fno":
            pairs=[(f"B{b}_W{w}",dict(fno_blocks=b,fno_width=w))
                   for b in cfg.fno_tuning_blocks for w in cfg.fno_tuning_widths]
        else:
            pairs=[(f"L{d}_N{w}",dict(trunk_hidden=[w]*d, **(
                   {"branch_hidden":[w]*d} if model=="deeponet" else {})))
                   for d in cfg.tuning_layers for w in cfg.tuning_neurons]
        if stage=="joint-grid":
            return [(f"{a}_{label}",{**fields,act:a}) for a in acts for label,fields in pairs]
        return pairs
    if stage=="modes":
        if model!="fno":
            raise ValueError("Fourier modes apply only to FNO")
        return [(f"M{m}",dict(fno_modes_y=m,fno_modes_x=max(1,round(m*cfg.Nx/cfg.Ny))))
                for m in cfg.fno_tuning_modes]
    if stage=="lr":
        return [(f"lr{lr:.0e}",dict(lr=lr)) for lr in cfg.tuning_learning_rates]
    raise ValueError(stage)


def make_plan(a):
    cfg=settings(a.config,a.model)
    if a.activations:
        cfg=replace(cfg,**{("fno_tuning_activations" if a.model=="fno" else "tuning_activations"):tuple(a.activations)})
    # A previous winner transfers architecture only; physics and budget stay explicit.
    if a.winner:
        w=read(a.winner)
        if w["model"]!=a.model or w["dataset_sha256"]!=file_digest(cfg.dataset_path):
            raise ValueError("Winner belongs to another model/dataset")
        cfg=replace(cfg, **{k:w["settings"][k] for k in ARCH})
    digest=file_digest(cfg.dataset_path) if Path(cfg.dataset_path).exists() else None
    if digest is None and not a.preview:
        raise FileNotFoundError(cfg.dataset_path)
    rows=[]
    if a.stage=="scaling":
        sizes=a.sizes or ([400] if a.model=="cnn" else cfg.scaling_sizes)
        seeds=a.seeds or ([321] if a.model=="cnn" else cfg.study_seeds)
        for n in sizes:
            for seed in seeds:
                tag="cnn_profile" if a.model=="cnn" else a.model
                suffix="_lr1e4" if a.model=="cnn" and cfg.lr==1e-4 else ""
                name=f"scale_{tag}_N{n:04d}_seed{seed}{suffix}"
                rows.append(asdict(replace(cfg,train_size=n,training_seed=seed,
                                           run_name=name,resume=False)))
    else:
        seeds=a.seeds or cfg.tuning_seeds
        for label,fields in candidates(cfg,a.model,a.stage):
            for seed in seeds:
                name=f"stage_{a.model}_{a.stage}_{label}_seed{seed}"
                rows.append(asdict(replace(cfg,**fields,train_size=cfg.tuning_size,
                              epochs=cfg.tuning_epochs,training_seed=seed,run_name=name,resume=False)))
    # Namespace all tuning runs by complete candidate settings, not stage labels alone.
    if a.stage!="scaling":
        for row in rows:
            token=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()[:10]
            row["run_name"] += "_"+token
    payload=dict(model=a.model,stage=a.stage,dataset_sha256=digest,tasks=rows)
    if not a.preview:
        path=Path(a.plan)
        if path.exists() and read(path)!=payload:
            raise FileExistsError(f"Plan differs: choose a new path: {path}")
        if not path.exists(): write(path,payload)
    print(len(rows))


def same_run(cfg, plan):
    path=Path(cfg.log_outdir)/"training_summary.json"
    if not path.exists(): return False
    s=read(path)
    if s["dataset_sha256"]!=plan["dataset_sha256"]:
        raise ValueError("Existing run dataset mismatch")
    saved=s["settings"]
    for k in (*ARCH,"operator","deeponet_branch","fno_load_encoding","train_size",
              "training_seed","epochs","batch_size","point_chunk","grad_clip",
              "early_stop_patience","scheduler_patience","scheduler_factor","precision"):
        if json.dumps(saved.get(k))!=json.dumps(asdict(cfg)[k]):
            raise ValueError(f"Existing run {cfg.run_name}: mismatched {k}; use a new experiment_root")
    if not Path(cfg.model_path).is_file(): raise FileNotFoundError(cfg.model_path)
    return True


def worker(a):
    p=read(a.plan)
    i=a.index if a.index is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID","0"))
    if not 0<=i<len(p["tasks"]): raise IndexError(i)
    cfg=Settings(**p["tasks"][i])
    cfg=replace(cfg,device=a.device or cfg.device,cpu_threads=a.cpu_threads or cfg.cpu_threads)
    if file_digest(cfg.dataset_path)!=p["dataset_sha256"]: raise ValueError("Dataset changed")
    from src.training.trainer import train_model
    from src.analysis.metrics import evaluate
    from src.analysis.benchmark import hardware_report
    if not same_run(cfg,p):
        cfg.resume=(Path(cfg.checkpoint_outdir)/"last_checkpoint.pt").exists()
        train_model(cfg,score_validation=True)
        write(Path(cfg.log_outdir)/"hardware.json",hardware_report())
    r=Path(cfg.outdir)
    val=r/"all_val_cases_grid_summary.json"
    if not val.exists() or read(val)["checkpoint_sha256"]!=file_digest(cfg.model_path):
        evaluate(cfg,split="val")
    if p["stage"]=="scaling":
        from src.training.scaling_runs import physical_complete
        if not physical_complete(cfg):
            from src.analysis.physical_evaluation import evaluate as physical
            evaluate(cfg,split="test",cache_fields=True)
            physical(cfg,split="test",pairs=True)
            write(r/"physical_complete.json",dict(checkpoint_sha256=file_digest(cfg.model_path),
                  dataset_sha256=p["dataset_sha256"]))
        # Exact original quadrature probes (no training and no new target labels).
        from plots.publication.export_probes_n800 import export_run
        export_run(cfg,expected_count=2*cfg.test_cases_per_family)
    print("Completed",cfg.run_name,flush=True)


def select(a):
    p=read(a.plan)
    if p["stage"]=="scaling": raise ValueError("Scaling is not a tuning stage")
    groups={}
    for row in p["tasks"]:
        cfg=Settings(**row)
        if not same_run(cfg,p) or file_digest(cfg.dataset_path)!=p["dataset_sha256"]:
            raise RuntimeError(f"Missing or mismatched run: {cfg.run_name}")
        s=read(Path(cfg.log_outdir)/"training_summary.json")
        v=read(Path(cfg.outdir)/"all_val_cases_grid_summary.json")
        if v["dataset_sha256"]!=p["dataset_sha256"] or v["checkpoint_sha256"]!=file_digest(cfg.model_path):
            raise ValueError("Stale validation metrics")
        if s["test_used_for_selection"] or v["test_used_for_selection"]: raise ValueError("Test leakage")
        key=json.dumps({k:row[k] for k in ARCH},sort_keys=True)
        groups.setdefault(key,[]).append(dict(run=cfg.run_name,seed=cfg.training_seed,
            val_relative_l2=v["mean_case_relative_l2"],val_rmse_K=v["global_point_weighted_rmse_K"]))
    candidates=[]
    for key, rows in groups.items():
        candidates.append(dict(settings=json.loads(key),runs=rows,
           val_relative_l2=sum(r["val_relative_l2"] for r in rows)/len(rows)))
    best=min(candidates,key=lambda r:r["val_relative_l2"])
    output=dict(model=p["model"],stage=p["stage"],dataset_sha256=p["dataset_sha256"],
                **best,criterion="lowest mean validation relative L2",candidates=candidates)
    write(a.winner,output)
    print(json.dumps(best,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    g=sub.add_parser("generate");g.add_argument("--config",default="study.json")
    g.add_argument("--cpu-threads",type=int)
    l=sub.add_parser("plan");l.add_argument("--config",default="study.json")
    l.add_argument("--model",choices=MODELS,required=True);l.add_argument("--stage",choices=STAGES,required=True)
    l.add_argument("--plan",required=True);l.add_argument("--winner")
    l.add_argument("--sizes",type=int,nargs="+",help="Cases PER family")
    l.add_argument("--activations",choices=["tanh","gelu","silu","relu"],nargs="+")
    l.add_argument("--seeds",type=int,nargs="+");l.add_argument("--preview",action="store_true")
    r=sub.add_parser("run");r.add_argument("--plan",required=True);r.add_argument("--index",type=int)
    r.add_argument("--device",choices=["cpu","cuda"]);r.add_argument("--cpu-threads",type=int)
    s=sub.add_parser("select");s.add_argument("--plan",required=True);s.add_argument("--winner",required=True)
    a=parser.parse_args()
    if a.command=="generate":
        from src.data.generate import generate
        cfg=settings(a.config,"deeponet")
        if a.cpu_threads: cfg=replace(cfg,cpu_threads=a.cpu_threads)
        generate(cfg)
    elif a.command=="plan": make_plan(a)
    elif a.command=="run": worker(a)
    else: select(a)


if __name__=="__main__":
    main()
