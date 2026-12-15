"""Resume-aware Slurm planner for the spatial-loading study (no plotting)."""
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import shlex
import subprocess
import sys

MODELS = ('fno', 'deeponet')
PREFIX = 'fc_'          # job-name prefix of everything this planner submits
MAX_ATTEMPTS = 3        # --follow stops when one step is submitted this often in a row (24 h timeouts resume)


def model_settings(cfg, tag):
    return replace(cfg, operator=tag, use_ood=False, run_name='', output_mode='temperature')


def model_flags(config, cfg, tag):
    return ['--config', str(config), '--operator', tag, '--no-ood']


def tuning_stages(cfg):
    from src.activation_spec import grid_stage
    return [grid_stage(a) for a in cfg.active_tuning_activations] + (['modes'] if cfg.operator == 'fno' else []) + ['lr']


def missing_tuning_cells(cfg, stage):
    from src.training.tuning import cells, cell_settings
    missing = []
    for index, cell in enumerate(cells(cfg, stage)):
        for seed in cfg.tuning_seeds:
            run = cell_settings(cfg, stage, cell, seed)
            if not ((Path(run.log_outdir)/'training_summary.json').exists()
                    and (Path(run.outdir)/'all_val_cases_grid_summary.json').exists()):
                missing.append(index)
                break
    return missing


def scaling_runs(cfg):
    """Same order as run.py train-scaling: array index = size-major, seed-minor."""
    return [(size, seed) for size in cfg.scaling_sizes for seed in cfg.study_seeds]


def missing_scaling_runs(cfg):
    from src.training.tuning import final_settings, selection
    from src.training.scaling_runs import physical_complete
    selected = selection(cfg, 'lr')
    return [index for index, (size, seed) in enumerate(scaling_runs(cfg))
            if not physical_complete(final_settings(cfg, seed, size, scaling=True, selected=selected))]


def next_step(cfg, config, models=MODELS):
    """Return the next incomplete stage; never select models on test data."""
    from src.training.tuning import winner_path
    if cfg.fno_load_encoding != 'coefficients' or tuple(models) != ('fno',):
        raise ValueError('This isolated planner is for the coefficient-conditioned FNO only.')
    if not Path(cfg.dataset_path).is_file():
        raise FileNotFoundError('Frozen dataset missing; regeneration is prohibited for this ablation.')
    if not Path('ablation_preflight.json').is_file():
        raise RuntimeError('Run the read-only coefficient preflight first.')

    for operator in models:
        mc = model_settings(cfg, operator)
        flags = model_flags(config, cfg, operator)
        for stage in tuning_stages(mc):
            if winner_path(mc, stage).exists():
                continue
            missing = missing_tuning_cells(mc, stage)
            if missing:
                return 'gpu', f'{operator}_{stage}', ['tune', *flags, '--stage-name', stage], missing
            return 'cpu', f'{operator}_{stage}_select', ['tune-select', *flags, '--stage-name', stage], None
        missing = missing_scaling_runs(mc)
        if missing:
            return 'gpu', f'{operator}_scale', ['train-scaling', *flags], missing
    if not (cfg.study_dir/'fno_c_audit_complete.json').is_file():
        return 'audit', 'fno_audit', [str(config)], None
    return 'done', 'done', [], None


def queued_pipeline_jobs():
    import os
    own = os.environ.get('SLURM_JOB_ID', '')
    out = subprocess.run(['squeue', '--me', '-h', '-o', '%i %j %T'], capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines()
            if line.split()[1].startswith(PREFIX) and line.split()[0].split('_')[0] != own]


def sbatch(args):
    result = subprocess.run(['sbatch', '--parsable', *args], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'sbatch failed: {result.stderr.strip()}')
    return result.stdout.strip().split(';')[0]


def reproduce(cfg, config, models=MODELS, follow=False, dry_run=False):
    project = Path.cwd()
    if not models or any(m not in MODELS for m in models):
        raise ValueError("Select fno and/or deeponet only.")
    models = tuple(m for m in MODELS if m in models)
    log = project/'outputs'/'slurm'/'reproduce_log.txt'
    log.parent.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        busy = queued_pipeline_jobs()
        if busy:
            print('Pipeline jobs are still queued or running; nothing submitted:\n  '+'\n  '.join(busy))
            return
    kind, label, args, indices = next_step(cfg, config, models)
    if kind == 'done':
        print(f'Spatial study complete: {cfg.study_dir} ({models})')
        return
    launcher = f'jobs/slurm/{kind}.sh'
    submit = [f'--job-name={PREFIX}{label}']
    if indices is not None:
        # Leave slots for the follow-up planner and other jobs under the 30-job QOS.
        indices = indices[:25]
        submit += [f'--array={",".join(map(str, indices))}%14', f'--output=outputs/slurm/{PREFIX}{label}_%A_%a.out']
    submit += [launcher, *args]
    if indices is not None:
        label += "_"+str(indices[0])
    labels = [line.split()[1] for line in (log.read_text().splitlines() if log.exists() else [])
              if line[:1].isdigit()]
    if follow and labels[-MAX_ATTEMPTS:] == [label]*MAX_ATTEMPTS:
        print(f'Step {label} was submitted {MAX_ATTEMPTS} times in a row and is still not finished. '
              f'Stopping: read outputs/slurm/{PREFIX}{label}_*.out, fix the cause, then run this command again.')
        return
    print(f'Next step: {label}' + (f'  (array tasks {indices})' if indices else ''))
    print('  sbatch '+shlex.join(submit))
    if dry_run:
        return
    job = sbatch(submit)
    entries = [f'{datetime.now().isoformat(timespec="seconds")}  {label}  job {job}  commit {git_commit()}']
    if follow:
        again = ['--job-name='+PREFIX+'follow', f'--dependency=afterany:{job}', '--time=00:30:00',
                 'jobs/slurm/cpu.sh', 'reproduce', '--config', str(config), '--models', ','.join(models), '--follow']
        entries.append(f'    follow-up planner job {sbatch(again)} (afterany:{job})')
    with log.open('a') as stream:
        stream.write('\n'.join(entries)+'\n')
    print('\n'.join(entries))


def git_commit():
    result = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True)
    return result.stdout.strip() or 'unknown'
