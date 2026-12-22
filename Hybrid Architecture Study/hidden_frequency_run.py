"""Five new hidden-frequency trials plus one frozen staged-study candidate."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import staged_run as staged
from run import ROOT, PROTOCOL, read, write, local_path
from src.config import Settings
from src.data.design import file_digest

MODE='hidden_frequency'
same_run=staged.same_run


def validate_control(control):
    for name in ('layers','neurons','latent_dim'):
        value=control[name]
        if isinstance(value,bool) or int(value)!=value or value<1:
            raise ValueError(f'{name} must be a positive integer.')
    if control['layers']<2:raise ValueError('A hidden-frequency sweep needs at least two sine layers.')
    for name in ('first_omega','lr','baseline_hidden_omega'):
        value=control[name]
        if isinstance(value,bool) or not math.isfinite(value) or value<=0:
            raise ValueError(f'{name} must be finite and positive.')
    values=control['hidden_omegas']
    if (len(values)<2 or len(set(values))!=len(values)
            or any(isinstance(v,bool) or not math.isfinite(v) or v<=0 for v in values)
            or control['baseline_hidden_omega'] not in values):
        raise ValueError('Use distinct positive hidden frequencies, including the reused baseline.')
    if control['baseline_hidden_omega']!=30.:
        raise ValueError('The completed staged reference has hidden frequency 30.')
    duration=control.get('allocation_seconds',86400.)
    reserve=control.get('reserve_seconds',900.)
    if not math.isfinite(duration) or not math.isfinite(reserve) or not 0<=reserve<duration:
        raise ValueError('Allocation duration must exceed its finite checkpoint reserve.')
    for name in ('output_root','plan_root'):local_path(control[name])


def under(path,root):
    path=local_path(path);root=local_path(root)
    if not path.is_relative_to(root):raise ValueError(f'New artifact must stay under {root}: {path}')
    return path


def expected_architecture(cfg,architecture):
    expected=dict(branch_type='hybrid',branch_hidden=list(cfg.branch_hidden),
        trunk_hidden=list(cfg.trunk_hidden),latent=cfg.latent_dim,branch_activation='gelu',
        trunk_first_omega=cfg.siren_trunk_first_omega,trunk_hidden_omega=cfg.siren_trunk_hidden_omega)
    if any(architecture.get(k)!=v for k,v in expected.items()):
        raise ValueError('Saved model does not match its declared GELU-SIREN frequencies/architecture.')


def validate_fixed(cfg,control):
    if (cfg.branch_hidden!=(control['neurons'],)*control['layers'] or cfg.trunk_hidden!=cfg.branch_hidden
            or cfg.latent_dim!=control['latent_dim'] or cfg.siren_trunk_first_omega!=control['first_omega']
            or cfg.siren_trunk_hidden_omega!=control['baseline_hidden_omega'] or cfg.lr!=control['lr']
            or cfg.operator!='deeponet' or cfg.deeponet_activation!='gelu'):
        raise ValueError('Existing winner differs from the frozen architecture, first frequency or LR.')
    if cfg.tuning_seeds!=(123,):raise ValueError('This extension retains tuning seed 123.')


def freeze_run(cfg,plan,path,index,snapshots):
    if not staged.task_complete(cfg,plan,path,index):
        raise ValueError(f'Reused staged trial is incomplete: {cfg.run_name}')
    split='test' if plan['stage']=='final' else 'val'
    folder=Path(cfg.outdir);logs=Path(cfg.log_outdir)
    summary=read(logs/'training_summary.json');grid=read(folder/f'all_{split}_cases_grid_summary.json')
    expected_architecture(cfg,summary['architecture'])
    if (grid['architecture']!=summary['architecture'] or grid['split']!=split
            or summary['test_used_for_selection'] or summary['seed']!=cfg.training_seed
            or summary['train_cases']!=2*cfg.train_size):
        raise ValueError('Reused trial has inconsistent split, seed, size or model metadata.')
    paths=[Path(cfg.model_path),logs/'training_summary.json',logs/'loss_history.csv',logs/'epoch_timing.csv',
        folder/'run_status.json',folder/f'all_{split}_cases_grid_summary.json',
        folder/f'all_{split}_cases_grid_metrics.csv',folder/f'{split}_physical_metrics.csv',
        folder/f'{split}_response_metrics.csv',folder/f'{split}_physical_complete.json']
    if split=='test':
        paths += [folder/'physical_complete.json',folder/'probes/test/complete.json',
                  folder/'benchmarks/benchmark_summary.json']
        for cid in grid['case_ids']:
            paths += [folder/'predictions/test'/f'case_{cid:06d}.npz',
                      folder/'probes/test'/f'case_{cid:06d}.npz']
    for artifact in paths:
        if not artifact.is_file():raise FileNotFoundError(f'Reused run is missing {artifact}')
        snapshots[str(artifact.resolve())]=file_digest(artifact)
    return summary,grid


def prepare(config,target):
    from src.baselines import normalization
    from src.data.dataset import load_bundle
    control=read(config);validate_control(control)
    source_tune=local_path(control['source_tuning_plan']);source_final=local_path(control['source_final_plan'])
    source_winner=local_path(control['source_winner'])
    tune=staged.load_plan(source_tune);final=staged.load_plan(source_final);winner=read(source_winner)
    if (tune['stage']!='lr' or final['stage']!='final' or winner.get('search_mode')!='staged'
            or winner.get('stage')!='lr' or winner['test_used_for_selection']
            or winner['plan_sha256']!=file_digest(source_tune)
            or winner['binding_sha256']!=tune['binding_sha256']
            or final['binding_sha256']!=tune['binding_sha256']
            or final['parent_winner_sha256']!=file_digest(source_winner)):
        raise ValueError('Expected the completed staged LR winner and its matching final plan.')
    source_binding=staged.load_binding(tune['binding_path'])
    if winner['dataset_sha256']!=source_binding['dataset_sha256']:
        raise ValueError('Source winner dataset differs.')
    names={row['run'] if 'run' in row else row['run_name'] for row in winner['runs']}
    indices=[i for i,row in enumerate(tune['tasks']) if row['run_name'] in names]
    if len(indices)!=1 or len(names)!=1:raise ValueError('Expected one completed seed-123 baseline trial.')
    baseline=Settings(**tune['tasks'][indices[0]]);validate_fixed(baseline,control)
    if baseline.training_seed!=123 or baseline.train_size!=baseline.tuning_size:
        raise ValueError('The reused candidate must be the original 400-case tuning run.')
    defaults=Settings(**source_binding['template'])
    if len(final['tasks'])!=len(defaults.study_seeds):raise ValueError('Incomplete source final seed set.')
    if {row['training_seed'] for row in final['tasks']}!=set(defaults.study_seeds):
        raise ValueError('Source final seeds differ from the frozen study.')
    protected=[Path(baseline.results_root).resolve(),Path(baseline.data_root).resolve(),
        Path(baseline.auxiliary_root).resolve(),source_tune.parent,Path(source_binding['baseline_root']).resolve()]
    for name in ('output_root','plan_root'):
        destination=local_path(control[name])
        if destination==ROOT or any(destination.is_relative_to(p) or p.is_relative_to(destination) for p in protected):
            raise ValueError('New output namespace overlaps a read-only source.')
    snapshots={}
    for artifact in (source_tune,source_winner,source_final,Path(tune['binding_path']),Path(tune['parent_winner_path'])):
        snapshots[str(artifact.resolve())]=file_digest(artifact)
    summary,grid=freeze_run(baseline,tune,source_tune,indices[0],snapshots)
    if grid['case_ids']!=source_binding['val_indices']:
        raise ValueError('Reused candidate validation split differs.')
    norm=normalization(load_bundle(baseline),baseline)
    import numpy as np
    if any(not np.allclose(summary['normalization'][k],v,rtol=1e-12,atol=1e-12) for k,v in norm.items()):
        raise ValueError('Reused candidate normalization differs from the current tuning prefix.')
    if not math.isclose(winner['val_relative_l2'],grid['mean_case_relative_l2'],rel_tol=1e-12,abs_tol=1e-15):
        raise ValueError('Existing winner metric differs from its saved validation result.')
    for i,row in enumerate(final['tasks']):
        cfg=Settings(**row);validate_fixed(cfg,control)
        if cfg.train_size!=defaults.scaling_sizes[0]:raise ValueError('Source final training size differs.')
        freeze_run(cfg,final,source_final,i,snapshots)
    output=local_path(control['output_root'])
    template=replace(baseline,results_root=str(output/'experiments/Hybrid_DeepONet/outputs'),
        auxiliary_root=str(output/'data'),run_name='',train_size=0,resume=False,epochs=defaults.epochs)
    binding={**source_binding,'search_mode':MODE,'control':control,'template':asdict(template),
        'reused_files_sha256':snapshots,'source_tuning_plan':str(source_tune),
        'source_tuning_index':indices[0],'source_final_plan':str(source_final),
        'baseline_task':asdict(baseline),'source_final_tasks':final['tasks']}
    binding=json.loads(json.dumps(binding));target=under(target,control['plan_root'])
    if target.exists() and read(target)!=binding:raise FileExistsError('Immutable hidden-frequency binding differs.')
    if not target.exists():write(target,binding)
    print('Bound one completed tuning candidate and all source final seeds; source files stay read-only.',flush=True)
    return binding


def load_binding(path):
    from src.baselines import verify
    binding=read(path)
    if binding.get('search_mode')!=MODE:raise ValueError('Expected a hidden-frequency binding.')
    validate_control(binding['control']);verify(binding)
    for artifact,digest in binding['reused_files_sha256'].items():
        if file_digest(artifact)!=digest:raise ValueError(f'Reused source changed: {artifact}')
    return binding


def tasks(binding,stage,selected=None):
    cfg=Settings(**binding['template']);control=binding['control'];rows=[]
    if stage not in ('tune','final'):raise ValueError('Expected tune or final.')
    if stage=='final':
        if selected is None:raise ValueError('Final requires the six-candidate winner.')
        if selected['hidden_omega']==control['baseline_hidden_omega']:
            return json.loads(json.dumps(binding['source_final_tasks']))
        frequencies=[selected['hidden_omega']];seeds=cfg.study_seeds
    else:
        frequencies=[v for v in control['hidden_omegas'] if v!=control['baseline_hidden_omega']]
        seeds=cfg.tuning_seeds
    for omega in frequencies:
        for seed in seeds:
            current=replace(cfg,siren_trunk_hidden_omega=float(omega),training_seed=seed,
                train_size=cfg.scaling_sizes[0] if stage=='final' else cfg.tuning_size,
                epochs=cfg.epochs if stage=='final' else cfg.tuning_epochs,resume=False)
            token=hashlib.sha256(json.dumps(asdict(current),sort_keys=True).encode()).hexdigest()[:10]
            current.run_name=f'hidden_frequency_{stage}_h{omega:g}_N{current.train_size:04d}_seed{seed}_{token}'
            rows.append(asdict(current))
    return json.loads(json.dumps(rows))


def checked_winner(path,binding,binding_path):
    winner=read(path)
    if (winner.get('protocol')!=PROTOCOL or winner.get('search_mode')!=MODE or winner.get('stage')!='tune'
            or winner['test_used_for_selection'] or winner['binding_sha256']!=file_digest(binding_path)
            or winner['dataset_sha256']!=binding['dataset_sha256']
            or winner['hidden_omega'] not in binding['control']['hidden_omegas']):
        raise ValueError('Expected the validation-only winner of this hidden-frequency study.')
    tune_path=Path(winner['plan_path'])
    if file_digest(tune_path)!=winner['plan_sha256']:raise ValueError('Winner tuning plan changed.')
    tune=load_plan(tune_path)
    if tune['stage']!='tune' or tune['binding_sha256']!=file_digest(binding_path):raise ValueError('Winner plan differs.')
    candidates=candidate_rows(tune,tune_path,binding)
    best=min(candidates,key=lambda r:(r['val_relative_l2'],not r['reused'],r['hidden_omega']))
    if winner['hidden_omega']!=best['hidden_omega'] or winner['val_relative_l2']!=best['val_relative_l2']:
        raise ValueError('Winner differs from the completed six-candidate validation ranking.')
    return winner


def make_plan(binding_path,stage,target,winner=None):
    binding=load_binding(binding_path);selected=None
    if stage=='final':
        if not winner:raise ValueError('Final requires the hidden-frequency winner.')
        selected=checked_winner(winner,binding,binding_path)
    elif winner:raise ValueError('Tuning has no parent winner.')
    plan=dict(protocol=PROTOCOL,search_mode=MODE,stage=stage,binding_path=str(local_path(binding_path)),
        binding_sha256=file_digest(binding_path),dataset_sha256=binding['dataset_sha256'],
        winner_path=str(local_path(winner)) if winner else None,winner_sha256=file_digest(winner) if winner else None,
        reuse_final=bool(selected and selected['hidden_omega']==binding['control']['baseline_hidden_omega']),
        tasks=tasks(binding,stage,selected))
    target=under(target,binding['control']['plan_root'])
    if target.exists() and read(target)!=plan:raise FileExistsError('Immutable hidden-frequency plan differs.')
    if not target.exists():write(target,plan)
    return plan


def load_plan(path):
    plan=read(path)
    if plan.get('protocol')!=PROTOCOL or plan.get('search_mode')!=MODE or plan['stage'] not in ('tune','final'):
        raise ValueError('Expected a hidden-frequency plan.')
    if file_digest(plan['binding_path'])!=plan['binding_sha256']:raise ValueError('Hidden-frequency binding changed.')
    binding=load_binding(plan['binding_path'])
    if plan['dataset_sha256']!=binding['dataset_sha256']:raise ValueError('Hidden-frequency dataset changed.')
    selected=None
    if plan['stage']=='final':
        if file_digest(plan['winner_path'])!=plan['winner_sha256']:raise ValueError('Hidden-frequency winner changed.')
        selected=checked_winner(plan['winner_path'],binding,plan['binding_path'])
    elif plan.get('winner_path') is not None:raise ValueError('Tuning cannot inherit a hidden-frequency winner.')
    reuse=bool(selected and selected['hidden_omega']==binding['control']['baseline_hidden_omega'])
    if plan['reuse_final']!=reuse or plan['tasks']!=tasks(binding,plan['stage'],selected):
        raise ValueError('Hidden-frequency plan changed the grid, frozen settings or reuse decision.')
    return plan


def identity(plan,path,index):
    return {**staged.identity(plan,path,index),'search_mode':MODE}


def task_complete(cfg,plan,path,index):
    if plan['reuse_final']:
        binding=read(plan['binding_path']);source=read(binding['source_final_plan'])
        return staged.task_complete(cfg,source,binding['source_final_plan'],index)
    return staged.task_complete(cfg,plan,path,index,runtime=sys.modules[__name__])


def worker(path,index=None,device=None,threads=None,seconds=None,reserve=None,epoch_limit=0):
    plan=load_plan(path);index=int(os.environ.get('SLURM_ARRAY_TASK_ID','0')) if index is None else index
    if not 0<=index<len(plan['tasks']):raise IndexError(index)
    if plan['reuse_final']:
        if not task_complete(Settings(**plan['tasks'][index]),plan,path,index):raise ValueError('Reused final run is incomplete.')
        print('Reusing original final run without writing to it:',plan['tasks'][index]['run_name'],flush=True)
        return 'complete'
    return staged.worker(path,index,device,threads,seconds,reserve,epoch_limit,runtime=sys.modules[__name__])


def validation_row(cfg,reused):
    import csv
    import numpy as np
    grid=read(Path(cfg.outdir)/'all_val_cases_grid_summary.json')
    summary=read(Path(cfg.log_outdir)/'training_summary.json')
    if grid['split']!='val' or grid['test_used_for_selection'] or summary['test_used_for_selection']:
        raise ValueError('Hidden-frequency selection requires validation-only results.')
    expected_architecture(cfg,grid['architecture'])
    with (Path(cfg.outdir)/'val_response_metrics.csv').open(newline='',encoding='utf-8') as stream:
        values=[float(r['alignment']) for r in csv.DictReader(stream) if r['alignment'] not in ('','None')]
    metric=float(grid['mean_case_relative_l2']);rmse=float(grid['global_point_weighted_rmse_K'])
    if not all(math.isfinite(v) and v>=0 for v in (metric,rmse)):raise ValueError('Nonfinite validation metric.')
    return dict(run_name=cfg.run_name,seed=cfg.training_seed,hidden_omega=cfg.siren_trunk_hidden_omega,
        first_omega=cfg.siren_trunk_first_omega,lr=cfg.lr,layers=len(cfg.branch_hidden),neurons=cfg.branch_hidden[0],
        latent_dim=cfg.latent_dim,reused=reused,val_relative_l2=metric,val_rmse_K=rmse,
        val_response_alignment=float(np.mean(values)) if values else None,
        parameters=summary['parameters'],best_epoch=summary['best_epoch'])


def candidate_rows(plan,path,binding):
    if plan['stage']!='tune':raise ValueError('Final tests cannot select hidden frequency.')
    rows=[validation_row(Settings(**binding['baseline_task']),True)]
    for i,row in enumerate(plan['tasks']):
        cfg=Settings(**row)
        if not task_complete(cfg,plan,path,i):raise ValueError(f'Incomplete new frequency candidate: {cfg.run_name}')
        rows.append(validation_row(cfg,False))
    if {r['hidden_omega'] for r in rows}!=set(binding['control']['hidden_omegas']):
        raise ValueError('Candidate list does not cover the complete hidden-frequency grid.')
    return sorted(rows,key=lambda r:r['hidden_omega'])


def select(path,target):
    from src.analysis.metrics import write_rows
    plan=load_plan(path);binding=read(plan['binding_path']);rows=candidate_rows(plan,path,binding)
    best=min(rows,key=lambda r:(r['val_relative_l2'],not r['reused'],r['hidden_omega']))
    result=dict(protocol=PROTOCOL,search_mode=MODE,stage='tune',binding_sha256=plan['binding_sha256'],
        dataset_sha256=plan['dataset_sha256'],plan_path=str(local_path(path)),plan_sha256=file_digest(path),
        test_used_for_selection=False,criterion='lowest validation mean-case relative L2 (kelvin); reuse baseline on exact ties',
        **best,candidates=rows)
    write(under(target,binding['control']['plan_root']),result)
    output=local_path(binding['control']['output_root'])/'outputs/tuning';output.mkdir(parents=True,exist_ok=True)
    write_rows(output/'tuning_diagnostics.csv',rows)
    write_rows(output/'tuning_ranked.csv',sorted(rows,key=lambda r:r['val_relative_l2']))
    from src.analysis.hidden_frequency_plot import plot
    plot(rows,output)
    print(json.dumps(best,indent=2));return result


def compare(path,output,all_cases=False,baseline_root=None):
    from src.analysis.comparison import compare as report,load_results
    # Like the existing report route, downloaded figures can be regenerated
    # from saved logs/fields without the FEM dataset or training checkpoints.
    plan=read(path)
    if plan.get('protocol')!=PROTOCOL or plan.get('search_mode')!=MODE or plan['stage']!='final':
        raise ValueError('Comparison requires the final hidden-frequency plan.')
    binding_path=Path(plan['binding_path'])
    if not binding_path.is_file():binding_path=ROOT/'plans/hidden_frequency/binding.json'
    if file_digest(binding_path)!=plan['binding_sha256']:raise ValueError('Comparison binding changed.')
    binding=read(binding_path);output=under(output,binding['control']['output_root'])
    winner_path=Path(plan['winner_path'])
    if not winner_path.is_file():winner_path=binding_path.parent/'winner.json'
    if file_digest(winner_path)!=plan['winner_sha256']:raise ValueError('Comparison winner changed.')
    winner=read(winner_path)
    if (winner.get('search_mode')!=MODE or winner['test_used_for_selection']
            or winner['binding_sha256']!=plan['binding_sha256']):raise ValueError('Comparison winner differs.')
    prefix='staged/experiments/Hybrid_DeepONet/outputs' if plan['reuse_final'] else 'hidden_frequency/experiments/Hybrid_DeepONet/outputs'
    located={**binding}
    if baseline_root is not None:located['baseline_root']=str(Path(baseline_root).resolve())
    results,_,_=load_results(path,located,results_prefix=prefix)
    for (model,_),result in results.items():
        if model=='hybrid':
            cfg=result['cfg'];validate_fixed(replace(cfg,siren_trunk_hidden_omega=30.),binding['control'])
            if cfg.siren_trunk_hidden_omega!=winner['hidden_omega']:raise ValueError('Final frequency differs from the winner.')
            expected_architecture(cfg,result['summary']['architecture'])
            if not result['summary'].get('training_complete') or result['grid']['split']!='test':
                raise ValueError('Final training/test evaluation is incomplete.')
    report(path,str(output),all_cases,baseline_root,results_prefix=prefix)
    write(output/'hidden_frequency_study.json',dict(search_mode=MODE,dataset_sha256=plan['dataset_sha256'],
        winning_hidden_omega=winner['hidden_omega'],first_omega=winner['first_omega'],lr=winner['lr'],
        layers=winner['layers'],neurons=winner['neurons'],latent_dim=winner['latent_dim'],
        reused_final_runs=plan['reuse_final'],test_used_for_selection=False))


def main():
    os.chdir(ROOT);parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('config','prepare'):
        child=sub.add_parser(name);child.add_argument('--config',default='hidden_frequency_study.json')
        if name=='prepare':child.add_argument('--binding',default='plans/hidden_frequency/binding.json')
    child=sub.add_parser('plan');child.add_argument('--binding',default='plans/hidden_frequency/binding.json')
    child.add_argument('--stage',choices=('tune','final'),required=True);child.add_argument('--plan',required=True);child.add_argument('--winner')
    child=sub.add_parser('run');child.add_argument('--plan',required=True);child.add_argument('--index',type=int)
    child.add_argument('--device',choices=('cpu','cuda'));child.add_argument('--cpu-threads',type=int)
    child.add_argument('--slice-seconds',type=float);child.add_argument('--reserve-seconds',type=float)
    child.add_argument('--epoch-limit',type=int,default=0)
    child=sub.add_parser('select');child.add_argument('--plan',required=True);child.add_argument('--winner',required=True)
    child=sub.add_parser('status');child.add_argument('--plan',required=True)
    child=sub.add_parser('compare');child.add_argument('--plan',default='plans/hidden_frequency/final.json')
    child.add_argument('--out',default='hidden_frequency/outputs/comparison');child.add_argument('--all-cases',action='store_true')
    child.add_argument('--baseline-root')
    args=parser.parse_args()
    if args.command=='config':print(json.dumps(read(args.config),indent=2))
    elif args.command=='prepare':prepare(args.config,args.binding)
    elif args.command=='plan':
        plan=make_plan(args.binding,args.stage,args.plan,args.winner)
        print(json.dumps(dict(tasks=len(plan['tasks']),reuse_final=plan['reuse_final'],
            new_training_tasks=0 if plan['reuse_final'] else len(plan['tasks'])),indent=2))
    elif args.command=='run':
        from src.continuation import Busy
        try:result=worker(args.plan,args.index,args.device,args.cpu_threads,args.slice_seconds,args.reserve_seconds,args.epoch_limit)
        except Busy as exc:print(exc,flush=True);raise SystemExit(76)
        if result=='paused':raise SystemExit(75)
    elif args.command=='select':select(args.plan,args.winner)
    elif args.command=='compare':compare(args.plan,args.out,args.all_cases,args.baseline_root)
    else:
        plan=load_plan(args.plan);counts=Counter()
        for i,row in enumerate(plan['tasks']):
            cfg=Settings(**row);marker=Path(cfg.outdir)/'run_status.json'
            state='complete' if task_complete(cfg,plan,args.plan,i) else (read(marker)['state'] if marker.exists() else 'not_started')
            counts[state]+=1
        print(json.dumps(dict(stage=plan['stage'],trials=len(plan['tasks']),reused_tuning_candidates=1,
            reuse_final=plan['reuse_final'],states=dict(counts)),indent=2))


if __name__=='__main__':main()
