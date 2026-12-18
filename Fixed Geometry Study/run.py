"""Isolated spatial GELU-DeepONet versus FNO experiment, from FEM to figures."""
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
MODELS = ('deeponet', 'fno')
STAGES = ('architecture', 'modes', 'lr', 'final')
PROTOCOL = 'fixed_geometry_comparison_v1'
ARCH = ('branch_hidden', 'trunk_hidden', 'latent_dim', 'deeponet_activation',
        'fno_blocks', 'fno_width', 'fno_modes_y', 'fno_modes_x', 'fno_padding',
        'fno_activation', 'lr')
RUN_FIELDS = (*ARCH, 'operator', 'deeponet_branch', 'fno_load_encoding', 'output_mode',
              'train_size', 'training_seed', 'epochs', 'batch_size', 'point_chunk',
              'grad_clip', 'early_stop_patience', 'scheduler_patience',
              'scheduler_factor', 'precision', 'checkpoint_every')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def local_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'New study files must stay inside {ROOT}: {path}')
    return path


def write(path, value):
    path = local_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def settings(path, model):
    values = read(path)
    root = local_path(values.pop('experiment_root', 'experiments'))
    values.update(operator='fno' if model == 'fno' else 'deeponet',
                  deeponet_branch='mlp', deeponet_activation='gelu',
                  fno_activation='gelu', fno_load_encoding='coefficients', use_ood=False,
                  results_root=str(root / ('FNO' if model == 'fno' else 'GELU_DeepONet') / 'outputs'))
    values['data_root'] = str(local_path(values.get('data_root', 'data')))
    cfg = Settings(**values)
    if len(cfg.scaling_sizes) != 1:
        raise ValueError('This experiment has one final training size, per family.')
    if not 0 < cfg.tuning_size <= cfg.training_cases_per_family:
        raise ValueError('Tuning size must fit the training pool.')
    if cfg.scaling_sizes[0] > cfg.training_cases_per_family:
        raise ValueError('Final size must fit the training pool.')
    return cfg


def candidates(cfg, model, stage):
    if stage == 'architecture':
        if model == 'fno':
            return [(f'B{b}_W{w}', dict(fno_blocks=b, fno_width=w))
                    for b in cfg.fno_tuning_blocks for w in cfg.fno_tuning_widths]
        return [(f'L{d}_N{w}', dict(branch_hidden=[w]*d, trunk_hidden=[w]*d))
                for d in cfg.tuning_layers for w in cfg.tuning_neurons]
    if stage == 'modes' and model == 'fno':
        return [(f'M{m}', dict(fno_modes_y=m, fno_modes_x=max(1, round(m*cfg.Nx/cfg.Ny))))
                for m in cfg.fno_tuning_modes]
    if stage == 'lr':
        return [(f'lr{lr:.0e}', dict(lr=lr)) for lr in cfg.tuning_learning_rates]
    raise ValueError(f'Unsupported {model} tuning stage: {stage}')


def expected_previous(model, stage):
    return {'modes': 'architecture', 'lr': 'modes' if model == 'fno' else 'architecture',
            'final': 'lr'}.get(stage)


def make_plan(config, model, stage, path, winner=None, preview=False):
    cfg = settings(config, model)
    expected = expected_previous(model, stage)
    if expected and not winner:
        raise ValueError(f'{model}/{stage} requires the {expected} winner.')
    digest = file_digest(cfg.dataset_path) if Path(cfg.dataset_path).is_file() else None
    if digest is None and not preview:
        raise FileNotFoundError(f'Generate FEM data first: {cfg.dataset_path}')
    parent_sha = None
    if winner:
        previous = read(winner)
        if (previous['model'] != model or previous['stage'] != expected
                or previous['dataset_sha256'] != digest or previous['protocol'] != PROTOCOL):
            raise ValueError('Winner belongs to a different model, stage or dataset.')
        # Validation choices carry architecture/LR only. Data and budgets remain explicit.
        cfg = replace(cfg, **{key: previous['settings'][key] for key in ARCH})
        parent_sha = file_digest(winner)
    rows = []
    if stage == 'final':
        size = cfg.scaling_sizes[0]
        for seed in cfg.study_seeds:
            rows.append(asdict(replace(cfg, train_size=size, training_seed=seed,
                run_name=f'scale_{model}_N{size:04d}_seed{seed}', resume=False)))
    else:
        for label, fields in candidates(cfg, model, stage):
            for seed in cfg.tuning_seeds:
                run = replace(cfg, **fields, train_size=cfg.tuning_size, training_seed=seed,
                              epochs=cfg.tuning_epochs, resume=False)
                token = hashlib.sha256(json.dumps(asdict(run), sort_keys=True).encode()).hexdigest()[:10]
                run.run_name = f'tune_{model}_{stage}_{label}_seed{seed}_{token}'
                rows.append(asdict(run))
    payload = dict(protocol=PROTOCOL, model=model, stage=stage, dataset_sha256=digest,
                   parent_winner_sha256=parent_sha, tasks=rows)
    # Canonical JSON values make repeated plan construction compare lists with lists.
    payload = json.loads(json.dumps(payload))
    if not preview:
        path = local_path(path)
        if path.exists() and read(path) != payload:
            raise FileExistsError(f'Immutable plan differs; use a new plan path: {path}')
        if not path.exists():
            write(path, payload)
    return payload


def load_plan(path):
    plan = read(path)
    if plan.get('protocol') != PROTOCOL or plan['model'] not in MODELS or plan['stage'] not in STAGES:
        raise ValueError('Not a Fixed Geometry Study plan.')
    for row in plan['tasks']:
        for key in ('data_root', 'results_root'):
            local_path(row[key])
        cfg = Settings(**row)
        if cfg.operator != ('fno' if plan['model'] == 'fno' else 'deeponet'):
            raise ValueError('Plan model/operator mismatch.')
    return plan


def same_run(cfg, plan):
    summary = Path(cfg.log_outdir) / 'training_summary.json'
    if not summary.exists():
        return False
    saved = read(summary)
    if saved['dataset_sha256'] != plan['dataset_sha256']:
        raise ValueError('Existing run dataset mismatch.')
    for key in RUN_FIELDS:
        if json.dumps(saved['settings'].get(key)) != json.dumps(asdict(cfg)[key]):
            raise ValueError(f'Existing run has different {key}; use a new experiment_root.')
    if not Path(cfg.model_path).is_file():
        raise FileNotFoundError(cfg.model_path)
    return True


def checked_metrics(cfg, plan, split):
    path = Path(cfg.outdir) / f'all_{split}_cases_grid_summary.json'
    if not path.is_file():
        return None
    result = read(path)
    if (result['dataset_sha256'] != plan['dataset_sha256']
            or result['checkpoint_sha256'] != file_digest(cfg.model_path)):
        return None
    if result['test_used_for_selection']:
        raise ValueError('Metrics report test leakage.')
    return result


def worker(plan_path, index=None, device=None, cpu_threads=None):
    plan = load_plan(plan_path)
    index = int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')) if index is None else index
    if not 0 <= index < len(plan['tasks']):
        raise IndexError(index)
    cfg = Settings(**plan['tasks'][index])
    cfg = replace(cfg, device=device or cfg.device, cpu_threads=cpu_threads or cfg.cpu_threads)
    if file_digest(cfg.dataset_path) != plan['dataset_sha256']:
        raise ValueError('Dataset changed after plan construction.')
    from src.training.trainer import train_model
    from src.analysis.metrics import evaluate
    from src.analysis.benchmark import hardware_report, benchmark_model
    if not same_run(cfg, plan):
        cfg.resume = (Path(cfg.checkpoint_outdir) / 'last_checkpoint.pt').exists()
        train_model(cfg, score_validation=True)
        write(Path(cfg.log_outdir) / 'hardware.json', hardware_report())
    if checked_metrics(cfg, plan, 'val') is None:
        evaluate(cfg, split='val')
    if plan['stage'] == 'final':
        from src.analysis.physical_evaluation import evaluate as physical
        from src.analysis.probes import export_run
        if checked_metrics(cfg, plan, 'test') is None:
            evaluate(cfg, split='test', cache_fields=True)
        mark = Path(cfg.outdir) / 'physical_complete.json'
        identity = dict(dataset_sha256=plan['dataset_sha256'],
                        checkpoint_sha256=file_digest(cfg.model_path))
        physical_files = [Path(cfg.outdir)/name for name in
                          ('test_physical_metrics.csv', 'test_response_metrics.csv')]
        if not mark.exists() or read(mark) != identity or not all(p.exists() for p in physical_files):
            physical(cfg, split='test', pairs=True)
            write(mark, identity)
        probes = Path(cfg.outdir) / 'probes/test/complete.json'
        if not probes.exists() or any(read(probes).get(k) != v for k, v in identity.items()):
            export_run(cfg, expected_count=2*cfg.test_cases_per_family)
        bench = Path(cfg.outdir) / 'benchmarks/benchmark_summary.json'
        if not bench.exists() or read(bench).get('checkpoint_sha256') != identity['checkpoint_sha256']:
            benchmark_model(cfg)
    print('Completed', cfg.run_name, flush=True)


def select(plan_path, winner):
    plan = load_plan(plan_path)
    if plan['stage'] == 'final':
        raise ValueError('Final test comparisons cannot select hyperparameters.')
    groups = {}
    for row in plan['tasks']:
        cfg = Settings(**row)
        if file_digest(cfg.dataset_path) != plan['dataset_sha256'] or not same_run(cfg, plan):
            raise RuntimeError(f'Missing or mismatched run: {cfg.run_name}')
        metrics = checked_metrics(cfg, plan, 'val')
        if metrics is None or read(Path(cfg.log_outdir)/'training_summary.json')['test_used_for_selection']:
            raise ValueError('Missing/stale validation metrics or test leakage.')
        key = json.dumps({key: row[key] for key in ARCH}, sort_keys=True)
        groups.setdefault(key, []).append(dict(run=cfg.run_name, seed=cfg.training_seed,
            val_relative_l2=metrics['mean_case_relative_l2'],
            val_rmse_K=metrics['global_point_weighted_rmse_K']))
    candidates_ = [dict(settings=json.loads(key), runs=runs,
        val_relative_l2=sum(r['val_relative_l2'] for r in runs)/len(runs))
        for key, runs in groups.items()]
    best = min(candidates_, key=lambda candidate: candidate['val_relative_l2'])
    result = dict(protocol=PROTOCOL, model=plan['model'], stage=plan['stage'],
        dataset_sha256=plan['dataset_sha256'], plan_sha256=file_digest(plan_path),
        criterion='lowest mean validation mean-case relative L2 (kelvin)',
        test_used_for_selection=False, **best, candidates=candidates_)
    write(winner, result)
    from src.analysis.search_plot import export
    export(candidates_, plan['model'], plan['stage'], local_path(winner).parent)
    print(json.dumps(best, indent=2))
    return result


def submit_job(arguments):
    output = subprocess.check_output(['sbatch', '--parsable', *arguments], text=True).strip()
    job = output.split(';')[0]
    if not job.isdigit():
        raise RuntimeError(f'Unexpected sbatch response: {output}')
    return job


def pipeline(config, step):
    """Submit one wave; a small dependent CPU job constructs the next wave's plans."""
    account = os.environ.get('SBATCH_ACCOUNT')
    if not account:
        raise ValueError('Set SBATCH_ACCOUNT to your Sunbird allocation.')
    waves = ((('deeponet', 'architecture'), ('fno', 'architecture')),
             (('deeponet', 'lr'), ('fno', 'modes')),
             (('fno', 'lr'),), (('deeponet', 'final'), ('fno', 'final')))
    if step == len(waves):
        from src.analysis.comparison import compare
        compare('plans/deeponet_final.json', 'plans/fno_final.json', 'outputs/comparison')
        return
    if not 0 <= step < len(waves):
        raise ValueError('Unknown pipeline step.')
    dependencies = []
    jobs = []
    for model, stage in waves[step]:
        previous = expected_previous(model, stage)
        winner = f'plans/{model}_{previous}.winner.json' if previous else None
        plan_path = f'plans/{model}_{stage}.json'
        plan = make_plan(config, model, stage, plan_path, winner)
        job = submit_job([f'--account={account}', f'--job-name=fixed_{model}_{stage}',
            f'--array=0-{len(plan["tasks"])-1}%{int(os.environ.get("MAX_PARALLEL", "5"))}',
            'jobs/sunbird/gpu.sh', plan_path])
        follow = job
        if stage != 'final':
            follow = submit_job([f'--account={account}', f'--dependency=afterok:{job}',
                f'--job-name=fixed_{model}_select', 'jobs/sunbird/cpu.sh', 'select',
                '--plan', plan_path, '--winner', f'plans/{model}_{stage}.winner.json'])
        dependencies.append(follow)
        jobs.append(dict(model=model, stage=stage, array=job, completion=follow))
    continuation = submit_job([f'--account={account}', '--dependency=afterok:'+':'.join(dependencies),
        '--job-name=fixed_pipeline', 'jobs/sunbird/cpu.sh', 'pipeline',
        '--config', str(Path(config).resolve()), '--step', str(step+1)])
    record = dict(step=step, jobs=jobs, continuation=continuation)
    write(f'plans/submissions/step_{step}_{continuation}.json', record)
    print(json.dumps(record, indent=2), flush=True)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('generate', 'config', 'audit'):
        child = sub.add_parser(command)
        child.add_argument('--config', default='study.json')
        if command == 'generate':
            child.add_argument('--cpu-threads', type=int)
    child = sub.add_parser('plan')
    child.add_argument('--config', default='study.json')
    child.add_argument('--model', choices=MODELS, required=True)
    child.add_argument('--stage', choices=STAGES, required=True)
    child.add_argument('--plan', required=True)
    child.add_argument('--winner')
    child.add_argument('--preview', action='store_true')
    child = sub.add_parser('run')
    child.add_argument('--plan', required=True)
    child.add_argument('--index', type=int)
    child.add_argument('--device', choices=('cpu', 'cuda'))
    child.add_argument('--cpu-threads', type=int)
    child = sub.add_parser('select')
    child.add_argument('--plan', required=True)
    child.add_argument('--winner', required=True)
    child = sub.add_parser('pipeline')
    child.add_argument('--config', default='study.json')
    child.add_argument('--step', type=int, default=0)
    child = sub.add_parser('compare')
    child.add_argument('--deeponet-plan', default='plans/deeponet_final.json')
    child.add_argument('--fno-plan', default='plans/fno_final.json')
    child.add_argument('--out', default='outputs/comparison')
    child.add_argument('--all-cases', action='store_true')
    args = parser.parse_args()
    if args.command == 'generate':
        from src.data.generate import generate
        from src.analysis.audit import audit
        cfg = settings(args.config, 'deeponet')
        if args.cpu_threads:
            cfg = replace(cfg, cpu_threads=args.cpu_threads)
        generate(cfg)
        audit(cfg)
    elif args.command == 'config':
        print(json.dumps(asdict(settings(args.config, 'deeponet')), indent=2))
    elif args.command == 'audit':
        from src.analysis.audit import audit
        audit(settings(args.config, 'deeponet'))
    elif args.command == 'plan':
        plan = make_plan(args.config, args.model, args.stage, args.plan, args.winner, args.preview)
        print(json.dumps(plan, indent=2) if args.preview else len(plan['tasks']))
    elif args.command == 'run':
        worker(args.plan, args.index, args.device, args.cpu_threads)
    elif args.command == 'select':
        select(args.plan, args.winner)
    elif args.command == 'pipeline':
        pipeline(args.config, args.step)
    else:
        from src.analysis.comparison import compare
        compare(args.deeponet_plan, args.fno_plan, str(local_path(args.out)), args.all_cases)


if __name__ == '__main__':
    main()
