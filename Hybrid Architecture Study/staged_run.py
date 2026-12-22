"""Manual staged GELU-SIREN architecture -> frequency -> LR -> final experiment."""
import argparse
from dataclasses import asdict,replace
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import uuid
from src.config import Settings
from src.data.design import file_digest

ROOT=Path(__file__).resolve().parent
PROTOCOL='hybrid_architecture_v1'
FIELDS=('branch_hidden','trunk_hidden','latent_dim','siren_trunk_first_omega',
        'siren_trunk_hidden_omega','lr','train_size','training_seed','epochs','batch_size',
        'precision','point_chunk','grad_clip','scheduler_patience','scheduler_factor',
        'early_stop_patience','diagnostics_every')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def local_path(path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'All new writes must stay inside Hybrid Architecture Study: {path}')
    return path


def write(path,value):
    path=local_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        from src.continuation import atomic_replace
        atomic_replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


STAGES=('architecture','frequency','lr','final')
PREVIOUS={'frequency':'architecture','lr':'frequency','final':'lr'}


def load_binding(path):
    import run as joint
    binding=joint.load_binding(path)
    control=binding['control']
    if control.get('search_mode')!='staged':raise ValueError('Expected a separate staged-study binding.')
    if control['architecture_lr'] not in control['learning_rates']:
        raise ValueError('Architecture learning rate must lie in the declared LR grid.')
    if control['architecture_omega'] not in control['trunk_first_omegas']:
        raise ValueError('Architecture frequency must lie in the declared frequency grid.')
    return binding


def tasks(binding,stage,selected=None):
    cfg=Settings(**binding['template']);control=binding['control'];rows=[]
    if stage not in STAGES:raise ValueError('Unknown staged-search phase.')
    if stage!='architecture' and selected is None:raise ValueError('This phase requires the preceding winner.')
    if stage=='architecture':
        choices=[dict(layers=d,neurons=w,trunk_first_omega=control['architecture_omega'],lr=control['architecture_lr'])
                 for d in control['layers'] for w in control['neurons']]
    elif stage=='frequency':
        choices=[dict(layers=selected['layers'],neurons=selected['neurons'],
                      trunk_first_omega=omega,lr=selected['lr']) for omega in control['trunk_first_omegas']]
    elif stage=='lr':
        choices=[dict(layers=selected['layers'],neurons=selected['neurons'],
                      trunk_first_omega=selected['trunk_first_omega'],lr=rate) for rate in control['learning_rates']]
    else:choices=[{k:selected[k] for k in ('layers','neurons','trunk_first_omega','lr')}]
    for choice in choices:
        row=replace(cfg,branch_hidden=(choice['neurons'],)*choice['layers'],
            trunk_hidden=(choice['neurons'],)*choice['layers'],
            siren_trunk_first_omega=float(choice['trunk_first_omega']),lr=float(choice['lr']))
        seeds=cfg.study_seeds if stage=='final' else cfg.tuning_seeds
        for seed in seeds:
            current=replace(row,train_size=cfg.scaling_sizes[0] if stage=='final' else cfg.tuning_size,
                epochs=cfg.epochs if stage=='final' else cfg.tuning_epochs,training_seed=seed)
            token=hashlib.sha256(json.dumps(asdict(current),sort_keys=True).encode()).hexdigest()[:10]
            current.run_name=(f'scale_staged_hybrid_N{current.train_size:04d}_seed{seed}' if stage=='final' else
                f'staged_{stage}_L{choice["layers"]}_N{choice["neurons"]}_w{choice["trunk_first_omega"]:g}_lr{choice["lr"]:g}_seed{seed}_{token}')
            rows.append(asdict(current))
    return json.loads(json.dumps(rows))


def checked_winner(winner,binding,binding_path,stage):
    selected=read(winner)
    if (selected.get('protocol')!=PROTOCOL or selected.get('search_mode')!='staged'
            or selected.get('stage')!=PREVIOUS[stage] or selected['test_used_for_selection']
            or selected['dataset_sha256']!=binding['dataset_sha256']
            or selected['binding_sha256']!=file_digest(binding_path)):
        raise ValueError('Winner does not belong to the preceding staged-search phase.')
    for key,axis in (('layers','layers'),('neurons','neurons'),('lr','learning_rates'),('trunk_first_omega','trunk_first_omegas')):
        if selected[key] not in binding['control'][axis]:raise ValueError('Winner is outside the declared grid.')
    return selected


def make_plan(binding_path,stage,target,winner=None):
    binding=load_binding(binding_path);selected=None
    if stage in PREVIOUS:
        if not winner:raise ValueError(f'{stage} requires the {PREVIOUS[stage]} winner.')
        selected=checked_winner(winner,binding,binding_path,stage)
    elif winner:raise ValueError('Architecture is the first phase; it has no parent winner.')
    plan=dict(protocol=PROTOCOL,search_mode='staged',stage=stage,
        binding_path=str(local_path(binding_path)),binding_sha256=file_digest(binding_path),
        dataset_sha256=binding['dataset_sha256'],parent_winner_path=str(local_path(winner)) if winner else None,
        parent_winner_sha256=file_digest(winner) if winner else None,tasks=tasks(binding,stage,selected))
    target=local_path(target)
    if target.exists() and read(target)!=plan:raise FileExistsError(f'Immutable staged plan differs: {target}')
    if not target.exists():write(target,plan)
    return plan


def load_plan(path):
    plan=read(path)
    if plan.get('protocol')!=PROTOCOL or plan.get('search_mode')!='staged' or plan['stage'] not in STAGES:
        raise ValueError('Expected a staged GELU-SIREN plan, separate from the joint search.')
    if file_digest(plan['binding_path'])!=plan['binding_sha256']:raise ValueError('Staged binding changed.')
    binding=load_binding(plan['binding_path']);selected=None
    if plan['dataset_sha256']!=binding['dataset_sha256']:raise ValueError('Staged dataset changed.')
    if plan['stage'] in PREVIOUS:
        if file_digest(plan['parent_winner_path'])!=plan['parent_winner_sha256']:
            raise ValueError('The preceding stage winner changed.')
        selected=checked_winner(plan['parent_winner_path'],binding,plan['binding_path'],plan['stage'])
    elif plan.get('parent_winner_path') is not None:
        raise ValueError('Unexpected parent for architecture phase.')
    if plan['tasks']!=tasks(binding,plan['stage'],selected):
        raise ValueError('Staged task changed its phase grid, parent winner or frozen settings.')
    return plan


def same_run(cfg,plan):
    path=Path(cfg.log_outdir)/'training_summary.json'
    if not path.exists():return False
    summary=read(path)
    if not summary.get('training_complete',False):return False
    if summary['dataset_sha256']!=plan['dataset_sha256'] or summary['architecture'].get('branch_type')!='hybrid':
        raise ValueError('Existing training belongs to another experiment.')
    for key in FIELDS:
        if json.dumps(summary['settings'].get(key))!=json.dumps(asdict(cfg)[key]):
            raise ValueError(f'Existing run differs: {key}')
    if not Path(cfg.model_path).is_file():raise FileNotFoundError(cfg.model_path)
    return True


def physical_complete(cfg,split,identity):
    path=Path(cfg.outdir)/f'{split}_physical_complete.json'
    return (path.exists() and read(path)==identity and all((Path(cfg.outdir)/name).is_file()
        for name in (f'{split}_physical_metrics.csv',f'{split}_response_metrics.csv')))


def identity(plan,path,index):
    return dict(protocol=PROTOCOL,search_mode='staged',plan_sha256=file_digest(path),dataset_sha256=plan['dataset_sha256'],
                run_name=plan['tasks'][index]['run_name'],stage=plan['stage'],index=index)


def task_complete(cfg,plan,path,index,runtime=None):
    marker=Path(cfg.outdir)/'run_status.json'
    if not marker.exists():return False
    saved=read(marker)
    expected=identity(plan,path,index) if runtime is None else runtime.identity(plan,path,index)
    if any(saved.get(k)!=v for k,v in expected.items()):raise ValueError('Trial status provenance mismatch.')
    if saved['state']!='complete':return False
    if not same_run(cfg,plan):raise ValueError('Complete marker without completed training.')
    checkpoint=file_digest(cfg.model_path)
    split='test' if plan['stage']=='final' else 'val'
    grid=read(Path(cfg.outdir)/f'all_{split}_cases_grid_summary.json')
    report=dict(dataset_sha256=plan['dataset_sha256'],checkpoint_sha256=checkpoint)
    if any(grid.get(k)!=v for k,v in report.items()) or grid['test_used_for_selection']:
        raise ValueError('Complete marker has stale grid metrics.')
    if not physical_complete(cfg,split,report):raise ValueError('Complete marker lacks physical diagnostics.')
    if plan['stage']=='final':
        probes=read(Path(cfg.outdir)/'probes/test/complete.json')
        if any(probes.get(k)!=v for k,v in report.items()):raise ValueError('Stale final probes.')
        if read(Path(cfg.outdir)/'benchmarks/benchmark_summary.json')['checkpoint_sha256']!=checkpoint:
            raise ValueError('Stale final benchmark.')
    return True


def worker(path,index=None,device=None,threads=None,seconds=None,reserve=None,epoch_limit=0,runtime=None):
    from src.continuation import Allocation,FileLock,Paused
    # Extensions can share checkpoint/evaluation handling without changing the
    # existing staged protocol or writing to its completed run directories.
    load=load_plan if runtime is None else runtime.load_plan
    complete=task_complete if runtime is None else runtime.task_complete
    run_identity=identity if runtime is None else runtime.identity
    matches=same_run if runtime is None else runtime.same_run
    plan=load(path)
    index=int(os.environ.get('SLURM_ARRAY_TASK_ID','0')) if index is None else index
    if not 0<=index<len(plan['tasks']):raise IndexError(index)
    cfg=Settings(**plan['tasks'][index]);cfg=replace(cfg,device=device or cfg.device,cpu_threads=threads or cfg.cpu_threads)
    control=read(plan['binding_path'])['control']
    seconds=control.get('allocation_seconds',86400.) if seconds is None else seconds
    reserve=control.get('reserve_seconds',900.) if reserve is None else reserve
    expected=run_identity(plan,path,index);marker=Path(cfg.outdir)/'run_status.json'
    with FileLock(ROOT/'plans/locks'/f'{cfg.run_name}.lock'):
        if complete(cfg,plan,path,index):
            print('Reusing completed trial',cfg.run_name,flush=True);return 'complete'
        old=read(marker) if marker.exists() else {}
        if old and any(old.get(k)!=v for k,v in expected.items()):raise ValueError('Trial identity changed.')
        allocations=old.get('allocations',0)+1
        owner=os.environ.get('SLURM_ARRAY_JOB_ID',os.environ.get('SLURM_JOB_ID','local'))
        if 'SLURM_ARRAY_TASK_ID' in os.environ:owner+='_'+os.environ['SLURM_ARRAY_TASK_ID']
        phase='setup'
        def status(state,**extra):
            write(marker,dict(**expected,state=state,phase=phase,allocations=allocations,owner=owner,
                updated_utc=datetime.now(timezone.utc).isoformat(),**extra))
        status('running')
        try:
            with Allocation(seconds,reserve,epoch_limit) as budget:
                from src.training.trainer import train_model
                from src.analysis.metrics import evaluate
                from src.analysis.physical_evaluation import evaluate as physical
                from src.analysis.probes import export_run
                from src.analysis.benchmark import benchmark_model,hardware_report
                phase='training'
                if not matches(cfg,plan):
                    cfg.resume=any(p.exists() for p in (Path(cfg.checkpoint_outdir)/'last_checkpoint.pt',Path(cfg.model_path)))
                    train_model(cfg,score_validation=False,allocation=budget)
                    write(Path(cfg.log_outdir)/'hardware.json',hardware_report())
                report=dict(dataset_sha256=plan['dataset_sha256'],checkpoint_sha256=file_digest(cfg.model_path))
                split='test' if plan['stage']=='final' else 'val';phase='grid_evaluation'
                budget.check()
                grid=Path(cfg.outdir)/f'all_{split}_cases_grid_summary.json'
                if not grid.exists() or any(read(grid).get(k)!=v for k,v in report.items()):
                    evaluate(cfg,split=split,cache_fields=split=='test',allocation=budget)
                phase='physical_evaluation';budget.check()
                if not physical_complete(cfg,split,report):
                    physical(cfg,split=split,pairs=True,allocation=budget)
                    write(Path(cfg.outdir)/f'{split}_physical_complete.json',report)
                if plan['stage']=='final':
                    write(Path(cfg.outdir)/'physical_complete.json',report)
                    phase='probes';budget.check()
                    probes=Path(cfg.outdir)/'probes/test/complete.json'
                    if not probes.exists() or any(read(probes).get(k)!=v for k,v in report.items()):
                        export_run(cfg,expected_count=2*cfg.test_cases_per_family,allocation=budget)
                    phase='benchmark';budget.check()
                    bench=Path(cfg.outdir)/'benchmarks/benchmark_summary.json'
                    if not bench.exists() or read(bench)['checkpoint_sha256']!=report['checkpoint_sha256']:
                        benchmark_model(cfg)
                phase='finished';status('complete',checkpoint_sha256=report['checkpoint_sha256'])
                print('Completed',cfg.run_name,flush=True);return 'complete'
        except Paused as exc:
            status('paused',reason=str(exc))
            print('PAUSED:',cfg.run_name,'/',phase,'/',exc,flush=True);return 'paused'
        except BaseException as exc:
            status('failed',error=f'{type(exc).__name__}: {exc}')
            raise


def select(path,target):
    import csv
    import numpy as np
    from src.analysis.metrics import write_rows
    plan=load_plan(path)
    if plan['stage']=='final':raise ValueError('Final tests cannot select hyperparameters.')
    rows=[]
    for index,row in enumerate(plan['tasks']):
        cfg=Settings(**row)
        if not task_complete(cfg,plan,path,index):raise ValueError(f'Incomplete candidate: {cfg.run_name}')
        summary=read(Path(cfg.log_outdir)/'training_summary.json')
        grid=read(Path(cfg.outdir)/'all_val_cases_grid_summary.json')
        with (Path(cfg.outdir)/'val_response_metrics.csv').open(newline='',encoding='utf-8') as stream:response=list(csv.DictReader(stream))
        with (Path(cfg.log_outdir)/'loss_history.csv').open(newline='',encoding='utf-8') as stream:history=list(csv.DictReader(stream))
        best=next(r for r in history if int(r['epoch'])==summary['best_epoch'])
        span=summary['normalization']['T_max']-summary['normalization']['T_min']
        values=[float(r['alignment']) for r in response if r['alignment'] not in ('','None')]
        rows.append(dict(run_name=cfg.run_name,seed=cfg.training_seed,layers=len(cfg.branch_hidden),
            neurons=cfg.branch_hidden[0],lr=cfg.lr,trunk_first_omega=cfg.siren_trunk_first_omega,
            best_epoch=summary['best_epoch'],parameters=summary['parameters'],
            train_rmse_K_at_best=float(np.sqrt(float(best['train_point_weighted_mse']))*span),
            val_rmse_K=grid['global_point_weighted_rmse_K'],val_relative_l2=grid['mean_case_relative_l2'],
            val_response_alignment=float(np.mean(values)) if values else None))
    groups={}
    for row in rows:groups.setdefault((row['layers'],row['neurons'],row['trunk_first_omega'],row['lr']),[]).append(row)
    candidates=[dict(layers=k[0],neurons=k[1],trunk_first_omega=k[2],lr=k[3],
        val_relative_l2=float(np.mean([r['val_relative_l2'] for r in v])),runs=v) for k,v in groups.items()]
    best=min(candidates,key=lambda c:c['val_relative_l2'])
    result=dict(protocol=PROTOCOL,search_mode='staged',stage=plan['stage'],dataset_sha256=plan['dataset_sha256'],
        binding_sha256=plan['binding_sha256'],plan_sha256=file_digest(path),
        test_used_for_selection=False,criterion='lowest mean validation mean-case relative L2 (kelvin)',
        **best,candidates=candidates)
    write(target,result)
    diagnostics=local_path(target).parent/plan['stage']
    diagnostics.mkdir(parents=True,exist_ok=True)
    write_rows(diagnostics/'tuning_diagnostics.csv',rows)
    from src.analysis.staged_tuning import plot
    plot(rows,diagnostics,plan['stage'])
    print(json.dumps(best,indent=2));return result


def main():
    os.chdir(ROOT);parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('config','prepare'):
        child=sub.add_parser(name);child.add_argument('--config',default='staged_study.json')
        if name=='prepare':child.add_argument('--binding',default='plans/staged/binding.json')
    child=sub.add_parser('plan');child.add_argument('--binding',default='plans/staged/binding.json')
    child.add_argument('--stage',choices=STAGES,required=True);child.add_argument('--plan',required=True);child.add_argument('--winner')
    child=sub.add_parser('run');child.add_argument('--plan',required=True);child.add_argument('--index',type=int)
    child.add_argument('--device',choices=('cpu','cuda'));child.add_argument('--cpu-threads',type=int)
    child.add_argument('--slice-seconds',type=float);child.add_argument('--reserve-seconds',type=float)
    child.add_argument('--epoch-limit',type=int,default=0)
    child=sub.add_parser('select');child.add_argument('--plan',required=True);child.add_argument('--winner',required=True)
    child=sub.add_parser('status');child.add_argument('--plan',required=True)
    child=sub.add_parser('compare');child.add_argument('--plan',default='plans/staged/final.json')
    child.add_argument('--out',default='staged/outputs/comparison');child.add_argument('--all-cases',action='store_true');child.add_argument('--baseline-root')
    args=parser.parse_args()
    if args.command=='config':print(json.dumps(read(args.config),indent=2))
    elif args.command=='prepare':
        from src.baselines import prepare
        prepare(args.config,args.binding)
        load_binding(args.binding)
    elif args.command=='plan':print(len(make_plan(args.binding,args.stage,args.plan,args.winner)['tasks']))
    elif args.command=='run':
        from src.continuation import Busy
        try:result=worker(args.plan,args.index,args.device,args.cpu_threads,args.slice_seconds,args.reserve_seconds,args.epoch_limit)
        except Busy as exc:print(exc,flush=True);raise SystemExit(76)
        if result=='paused':raise SystemExit(75)
    elif args.command=='select':select(args.plan,args.winner)
    elif args.command=='status':
        from collections import Counter
        plan=load_plan(args.plan);counts=Counter()
        for i,row in enumerate(plan['tasks']):
            cfg=Settings(**row);marker=Path(cfg.outdir)/'run_status.json'
            saved=read(marker) if marker.exists() else {}
            state='complete' if task_complete(cfg,plan,args.plan,i) else saved.get('state','not_started')
            counts[state]+=1
        print(json.dumps(dict(stage=plan['stage'],trials=len(plan['tasks']),states=dict(counts)),indent=2))
    else:
        plan=read(args.plan)
        if (plan.get('protocol')!=PROTOCOL or plan.get('search_mode')!='staged' or plan['stage']!='final'):
            raise ValueError('Compare requires the final staged plan.')
        from src.analysis.comparison import compare
        compare(args.plan,str(local_path(args.out)),args.all_cases,args.baseline_root,
                results_prefix='staged/experiments/Hybrid_DeepONet/outputs')


if __name__=='__main__':main()
