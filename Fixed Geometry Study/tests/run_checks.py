"""Run unit checks and a tiny real-FEM, two-model tuning/final/report pipeline.

Each FEM or Torch stage starts a fresh process. All generated checks stay in
Fixed Geometry Study/verification/. Production datasets and results are never used.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def command(*arguments):
    print('CHECK:', ' '.join(map(str, arguments)), flush=True)
    subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, check=True,
                   env={**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MPLBACKEND': 'Agg'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-only', action='store_true')
    args = parser.parse_args()
    command('tests/test_study.py')
    if args.unit_only:
        return
    base = ROOT/'verification/smoke'
    base.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT/'study.json').read_text())
    config.update(data_root='verification/smoke/data', experiment_root='verification/smoke/experiments',
        source_dataset='', source_training_cases_per_family=3, source_validation_cases_per_family=1, source_test_cases_per_family=1,
        device='cpu', cpu_threads=1, Nx=24, Ny=16, maxh=.002, order=1, curved_boundary_segments=24,
        training_cases_per_family=3, validation_cases_per_family=1, test_cases_per_family=1,
        tuning_size=1, scaling_sizes=[2], study_seeds=[321, 777], tuning_layers=[1, 2],
        tuning_neurons=[4, 8], tuning_learning_rates=[.0003, .001], tuning_epochs=2, epochs=2,
        branch_hidden=[4], trunk_hidden=[4], latent_dim=8, fno_width=4, fno_blocks=2,
        fno_modes_y=2, fno_modes_x=3, fno_padding=2, fno_tuning_blocks=[1, 2],
        fno_tuning_widths=[4, 8], fno_tuning_modes=[2, 3], batch_size=2, point_chunk=64,
        checkpoint_every=1, early_stop_patience=8, scheduler_patience=3)
    path = base/'study.json'
    path.write_text(json.dumps(config, indent=2)+'\n')
    command('run.py', 'generate', '--config', path)
    plans = {}
    for model in ('deeponet', 'fno'):
        winner = None
        for stage in ('architecture', 'modes', 'lr', 'final'):
            if model == 'deeponet' and stage == 'modes':
                continue
            plan = base/f'{model}_{stage}.json'
            arguments = ['run.py', 'plan', '--config', path, '--model', model, '--stage', stage, '--plan', plan]
            if winner:
                arguments += ['--winner', winner]
            command(*arguments)
            rows = json.loads(plan.read_text())['tasks']
            for index in range(len(rows)):
                command('run.py', 'run', '--plan', plan, '--index', index, '--device', 'cpu', '--cpu-threads', 1)
            if stage == 'final':
                plans[model] = plan
            else:
                winner = base/f'{model}_{stage}.winner.json'
                command('run.py', 'select', '--plan', plan, '--winner', winner)
    # Repeating completed work checks cache/checkpoint identities without retraining.
    command('run.py', 'run', '--plan', plans['deeponet'], '--index', 0, '--device', 'cpu', '--cpu-threads', 1)
    command('tests/resume_check.py', '--plan', plans['deeponet'])
    command('run.py', 'compare', '--deeponet-plan', plans['deeponet'], '--fno-plan', plans['fno'],
            '--out', base/'comparison', '--all-cases')
    command('tests/validate_outputs.py', '--config', path, '--base', base)
    print('PASSED: real FEM generation, both tuning searches, held-out/physical/response evaluation,',
          'probes, inference timing, resume and comparison figures.', flush=True)


if __name__ == '__main__':
    main()
