"""Unit checks and real-FEM smoke test of reference binding, tuning and reports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]


def command(*arguments):
    print('CHECK:', ' '.join(map(str, arguments)), flush=True)
    subprocess.run([sys.executable, '-B', *map(str, arguments)], cwd=ROOT, check=True,
                   env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MPLBACKEND':'Agg'})


def snapshot(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-only', action='store_true')
    args = parser.parse_args()
    command('tests/test_study.py')
    if args.unit_only: return
    (ROOT/'verification').mkdir(exist_ok=True)
    command('tests/fixture.py','generate')
    for model in ('siren','fno'):
        for seed in (321,777): command('tests/fixture.py','reference',model,seed)
    command('tests/fixture.py','finish')
    frozen = snapshot(ROOT/'verification/reference')
    binding = 'verification/binding.json'
    command('run.py','prepare','--config','verification/study.json','--binding',binding)
    tune = 'verification/tune.json'
    command('run.py','plan','--binding',binding,'--stage','tune','--plan',tune)
    for index in range(4): command('run.py','run','--plan',tune,'--index',index,'--device','cpu','--cpu-threads',1)
    winner = 'verification/hybrid.winner.json'
    command('run.py','select','--plan',tune,'--winner',winner)
    final = 'verification/final.json'
    command('run.py','plan','--binding',binding,'--stage','final','--plan',final,'--winner',winner)
    for index in range(2): command('run.py','run','--plan',final,'--index',index,'--device','cpu','--cpu-threads',1)
    command('run.py','run','--plan',final,'--index',0,'--device','cpu','--cpu-threads',1)
    command('run.py','compare','--plan',final,'--out','verification/comparison','--all-cases')
    command('tests/resume_check.py','--plan',final)
    if snapshot(ROOT/'verification/reference') != frozen:
        raise AssertionError('A shared reference file was changed or created during hybrid work.')
    command('tests/validate_outputs.py')
    print('PASSED: real FEM/reference fixtures, frozen shared inputs, joint tuning, validation response',
          'diagnostics, final prediction/probes/timing, three-model plots and exact resume.',flush=True)


if __name__ == '__main__': main()
