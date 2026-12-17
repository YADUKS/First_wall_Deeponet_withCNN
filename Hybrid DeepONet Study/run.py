"""Read-only baseline reuse; GELU-branch/SIREN-trunk frequency x LR study."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
from src.config import Settings
from src.data.design import file_digest

ROOT = Path(__file__).resolve().parent
PROTOCOL = 'hybrid_first_wall_v1'
FIELDS = ('branch_hidden', 'trunk_hidden', 'latent_dim', 'siren_trunk_first_omega',
          'siren_trunk_hidden_omega', 'lr', 'train_size', 'training_seed', 'epochs',
          'batch_size', 'precision', 'point_chunk', 'grad_clip', 'scheduler_patience',
          'scheduler_factor', 'early_stop_patience', 'diagnostics_every')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def local_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'All new writes must stay inside Hybrid DeepONet Study: {path}')
    return path


def write(path, value):
    path = local_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def load_binding(path):
    binding = read(path)
    from src.baselines import verify
    verify(binding)
    for field in ('results_root', 'auxiliary_root'):
        local_path(binding['template'][field])
    return binding


def make_plan(binding_path, stage, target, winner=None):
    binding = load_binding(binding_path)
    cfg = Settings(**binding['template'])
    tasks = []
    parent = None
    if stage == 'tune':
        for omega in binding['control']['trunk_first_omegas']:
            for rate in binding['control']['learning_rates']:
                for seed in cfg.tuning_seeds:
                    row = replace(cfg, train_size=cfg.tuning_size, epochs=cfg.tuning_epochs,
                        training_seed=seed, siren_trunk_first_omega=float(omega), lr=float(rate))
                    token = hashlib.sha256(json.dumps(asdict(row), sort_keys=True).encode()).hexdigest()[:10]
                    row.run_name = f'tune_hybrid_omega{omega:g}_lr{rate:g}_seed{seed}_{token}'
                    tasks.append(asdict(row))
    elif stage == 'final':
        if not winner:
            raise ValueError('Final training requires the hybrid tuning winner.')
        selected = read(winner)
        if (selected.get('protocol') != PROTOCOL or selected['dataset_sha256'] != binding['dataset_sha256']
                or selected['binding_sha256'] != file_digest(binding_path) or selected['test_used_for_selection']):
            raise ValueError('Winner belongs to a different binding/dataset or used test data.')
        cfg = replace(cfg, lr=selected['lr'], siren_trunk_first_omega=selected['trunk_first_omega'])
        parent = file_digest(winner)
        for seed in cfg.study_seeds:
            tasks.append(asdict(replace(cfg, train_size=cfg.scaling_sizes[0], training_seed=seed,
                run_name=f'scale_hybrid_N{cfg.scaling_sizes[0]:04d}_seed{seed}')))
    else:
        raise ValueError('Stage must be tune or final.')
    plan = json.loads(json.dumps(dict(protocol=PROTOCOL, stage=stage,
        binding_path=str(local_path(binding_path)), binding_sha256=file_digest(binding_path),
        dataset_sha256=binding['dataset_sha256'], parent_winner_sha256=parent, tasks=tasks)))
    target = local_path(target)
    if target.exists() and read(target) != plan:
        raise FileExistsError(f'Immutable plan differs: {target}')
    if not target.exists():
        write(target, plan)
    return plan


def load_plan(path):
    plan = read(path)
    if plan.get('protocol') != PROTOCOL or plan['stage'] not in ('tune', 'final'):
        raise ValueError('Expected a hybrid plan.')
    if file_digest(plan['binding_path']) != plan['binding_sha256']:
        raise ValueError('Baseline binding changed.')
    binding = load_binding(plan['binding_path'])
    mutable = {'lr', 'siren_trunk_first_omega', 'train_size', 'training_seed', 'epochs', 'run_name'}
    for row in plan['tasks']:
        for key, value in binding['template'].items():
            if key not in mutable and json.dumps(row[key]) != json.dumps(value):
                raise ValueError(f'A task changed its frozen controlled-study setting: {key}')
        if row['data_root'] != binding['template']['data_root']:
            raise ValueError('A task changed the read-only source dataset.')
        for field in ('results_root', 'auxiliary_root'):
            local_path(row[field])
        if row['operator'] != 'deeponet' or row['deeponet_activation'] != 'gelu':
            raise ValueError('Only the GELU-branch/SIREN-trunk model is trained here.')
        if plan['stage'] == 'tune' and (row['lr'] not in binding['control']['learning_rates']
                or row['siren_trunk_first_omega'] not in binding['control']['trunk_first_omegas']
                or row['train_size'] != binding['template']['tuning_size']
                or row['epochs'] != binding['template']['tuning_epochs']
                or row['training_seed'] not in binding['template']['tuning_seeds']):
            raise ValueError('Tuning task is outside its declared validation-only grid.')
        if plan['stage'] == 'final' and (row['train_size'] != binding['template']['scaling_sizes'][0]
                or row['epochs'] != binding['template']['epochs']
                or row['training_seed'] not in binding['template']['study_seeds']):
            raise ValueError('Final task changed its frozen size, seed or epoch budget.')
    return plan


def same_run(cfg, plan):
    path = Path(cfg.log_outdir)/'training_summary.json'
    if not path.exists():
        return False
    summary = read(path)
    if summary['dataset_sha256'] != plan['dataset_sha256'] or summary['architecture'].get('branch_type') != 'hybrid':
        raise ValueError('Existing run is not the matching hybrid experiment.')
    for key in FIELDS:
        if json.dumps(summary['settings'].get(key)) != json.dumps(asdict(cfg)[key]):
            raise ValueError(f'Existing run differs: {key}')
    if not Path(cfg.model_path).is_file():
        raise FileNotFoundError(cfg.model_path)
    return True


def physical_complete(cfg, split, identity):
    mark = Path(cfg.outdir)/f'{split}_physical_complete.json'
    return (mark.exists() and read(mark) == identity and all((Path(cfg.outdir)/name).is_file()
        for name in (f'{split}_physical_metrics.csv', f'{split}_response_metrics.csv')))


def worker(path, index=None, device=None, threads=None):
    plan = load_plan(path)
    index = int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')) if index is None else index
    if not 0 <= index < len(plan['tasks']):
        raise IndexError(index)
    cfg = Settings(**plan['tasks'][index])
    cfg = replace(cfg, device=device or cfg.device, cpu_threads=threads or cfg.cpu_threads)
    from src.training.trainer import train_model
    from src.analysis.metrics import evaluate
    from src.analysis.physical_evaluation import evaluate as physical
    from src.analysis.benchmark import benchmark_model, hardware_report
    if not same_run(cfg, plan):
        cfg.resume = (Path(cfg.checkpoint_outdir)/'last_checkpoint.pt').exists()
        train_model(cfg)
        write(Path(cfg.log_outdir)/'hardware.json', hardware_report())
    identity = dict(dataset_sha256=plan['dataset_sha256'], checkpoint_sha256=file_digest(cfg.model_path))
    split = 'val' if plan['stage'] == 'tune' else 'test'
    grid_path = Path(cfg.outdir)/f'all_{split}_cases_grid_summary.json'
    if not grid_path.exists() or any(read(grid_path).get(k) != v for k, v in identity.items()):
        evaluate(cfg, split=split, cache_fields=split == 'test')
    if not physical_complete(cfg, split, identity):
        physical(cfg, split=split, pairs=True)
        write(Path(cfg.outdir)/f'{split}_physical_complete.json', identity)
    if plan['stage'] == 'final':
        from src.analysis.probes import export_run
        write(Path(cfg.outdir)/'physical_complete.json', identity)
        marker = Path(cfg.outdir)/'probes/test/complete.json'
        if not marker.exists() or any(read(marker).get(k) != v for k, v in identity.items()):
            export_run(cfg, expected_count=2*cfg.test_cases_per_family)
        marker = Path(cfg.outdir)/'benchmarks/benchmark_summary.json'
        if not marker.exists() or read(marker)['checkpoint_sha256'] != identity['checkpoint_sha256']:
            benchmark_model(cfg)
    print('Completed', cfg.run_name, flush=True)


def select(path, target):
    import csv
    import numpy as np
    from src.analysis.metrics import write_rows
    plan = load_plan(path)
    if plan['stage'] != 'tune':
        raise ValueError('Final test results cannot select hyperparameters.')
    rows = []
    for row in plan['tasks']:
        cfg = Settings(**row)
        if not same_run(cfg, plan):
            raise ValueError(f'Incomplete candidate: {cfg.run_name}')
        summary = read(Path(cfg.log_outdir)/'training_summary.json')
        grid = read(Path(cfg.outdir)/'all_val_cases_grid_summary.json')
        identity = dict(dataset_sha256=plan['dataset_sha256'], checkpoint_sha256=file_digest(cfg.model_path))
        if (summary['test_used_for_selection'] or grid['test_used_for_selection']
                or any(grid[k] != v for k, v in identity.items()) or not physical_complete(cfg, 'val', identity)):
            raise ValueError('Missing/stale validation diagnostics or test leakage.')
        with (Path(cfg.outdir)/'val_response_metrics.csv').open(newline='') as stream:
            response = list(csv.DictReader(stream))
        with (Path(cfg.log_outdir)/'loss_history.csv').open(newline='') as stream:
            history = list(csv.DictReader(stream))
        best = next(r for r in history if int(r['epoch']) == summary['best_epoch'])
        span = summary['normalization']['T_max']-summary['normalization']['T_min']
        def avg(key):
            values = [float(r[key]) for r in response if r[key] not in ('', 'None')]
            return float(np.mean(values)) if values else None
        rows.append(dict(run_name=cfg.run_name, seed=cfg.training_seed, lr=cfg.lr,
            trunk_first_omega=cfg.siren_trunk_first_omega, best_epoch=summary['best_epoch'],
            train_rmse_K_at_best=float(np.sqrt(float(best['train_point_weighted_mse']))*span),
            val_rmse_K=grid['global_point_weighted_rmse_K'], val_relative_l2=grid['mean_case_relative_l2'],
            val_response_alignment=avg('alignment'), val_response_relative_l2=avg('response_relative_l2')))
    groups = {}
    for row in rows:
        groups.setdefault((row['trunk_first_omega'], row['lr']), []).append(row)
    candidates = [dict(trunk_first_omega=key[0], lr=key[1],
        val_relative_l2=float(np.mean([r['val_relative_l2'] for r in values])), runs=values)
        for key, values in groups.items()]
    best = min(candidates, key=lambda item: item['val_relative_l2'])
    result = dict(protocol=PROTOCOL, stage='tune', dataset_sha256=plan['dataset_sha256'],
        binding_sha256=plan['binding_sha256'], plan_sha256=file_digest(path),
        test_used_for_selection=False, criterion='lowest mean validation mean-case relative L2 (kelvin)',
        **best, candidates=candidates)
    write(target, result)
    write_rows(local_path(target).parent/'tuning_diagnostics.csv', rows)
    from src.analysis.tuning_plot import plot
    plot(rows, Path(target).parent)
    print(json.dumps(best, indent=2))
    return result


def submit_job(arguments):
    output = subprocess.check_output(['sbatch', '--parsable', *arguments], text=True).strip().split(';')[0]
    if not output.isdigit():
        raise RuntimeError(f'Unexpected sbatch response: {output}')
    return output


def pipeline(config, step):
    account = os.environ.get('SBATCH_ACCOUNT')
    if not account:
        raise ValueError('Set SBATCH_ACCOUNT.')
    if step == 2:
        from src.analysis.comparison import compare
        compare('plans/hybrid_final.json', 'outputs/comparison')
        return
    if step == 0:
        from src.baselines import prepare
        prepare(config, 'plans/binding.json')
    stage = ('tune', 'final')[step]
    path = f'plans/hybrid_{stage}.json'
    plan = make_plan('plans/binding.json', stage, path, 'plans/hybrid.winner.json' if step else None)
    array = submit_job([f'--account={account}', f'--job-name=hybrid_{stage}',
        f'--array=0-{len(plan["tasks"])-1}%{int(os.environ.get("MAX_PARALLEL", "5"))}',
        'jobs/sunbird/gpu.sh', path])
    dependency = array
    if step == 0:
        dependency = submit_job([f'--account={account}', f'--dependency=afterok:{array}',
            '--job-name=hybrid_select', 'jobs/sunbird/cpu.sh', 'select', '--plan', path,
            '--winner', 'plans/hybrid.winner.json'])
    continuation = submit_job([f'--account={account}', f'--dependency=afterok:{dependency}',
        '--job-name=hybrid_pipeline', 'jobs/sunbird/cpu.sh', 'pipeline', '--config',
        str(Path(config).resolve()), '--step', str(step+1)])
    write(f'plans/submissions/step_{step}_{continuation}.json',
          dict(array=array, completion=dependency, continuation=continuation))
    print(f'{stage}: array {array}; continuation {continuation}', flush=True)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('config', 'prepare', 'pipeline'):
        child = sub.add_parser(name); child.add_argument('--config', default='study.json')
        if name == 'prepare': child.add_argument('--binding', default='plans/binding.json')
        if name == 'pipeline': child.add_argument('--step', type=int, choices=(0, 1, 2), default=0)
    child = sub.add_parser('plan')
    child.add_argument('--binding', default='plans/binding.json'); child.add_argument('--stage', choices=('tune', 'final'), required=True)
    child.add_argument('--plan', required=True); child.add_argument('--winner')
    child = sub.add_parser('run'); child.add_argument('--plan', required=True); child.add_argument('--index', type=int)
    child.add_argument('--device', choices=('cpu', 'cuda')); child.add_argument('--cpu-threads', type=int)
    child = sub.add_parser('select'); child.add_argument('--plan', required=True); child.add_argument('--winner', required=True)
    child = sub.add_parser('compare'); child.add_argument('--plan', default='plans/hybrid_final.json')
    child.add_argument('--out', default='outputs/comparison'); child.add_argument('--all-cases', action='store_true')
    child.add_argument('--baseline-root', help='Read-only relocated baselines for offline plotting')
    args = parser.parse_args()
    if args.command == 'config': print(json.dumps(read(args.config), indent=2))
    elif args.command == 'prepare':
        from src.baselines import prepare
        prepare(args.config, args.binding)
    elif args.command == 'plan': print(len(make_plan(args.binding, args.stage, args.plan, args.winner)['tasks']))
    elif args.command == 'run': worker(args.plan, args.index, args.device, args.cpu_threads)
    elif args.command == 'select': select(args.plan, args.winner)
    elif args.command == 'pipeline': pipeline(args.config, args.step)
    else:
        from src.analysis.comparison import compare
        compare(args.plan, str(local_path(args.out)), args.all_cases, args.baseline_root)


if __name__ == '__main__':
    main()
