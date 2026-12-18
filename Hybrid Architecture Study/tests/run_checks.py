"""Unit checks, real FEM references, forced pause, joint search and final report."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]


def command(*args,expected=0):
    print('CHECK:',' '.join(map(str,args)),flush=True)
    result=subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,
        env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MPLBACKEND':'Agg'})
    if result.returncode!=expected:raise RuntimeError(f'Expected exit {expected}; got {result.returncode}: {args}')


def snapshots(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--unit-only',action='store_true');args=parser.parse_args()
    command('tests/test_study.py')
    if args.unit_only:return
    command('tests/fixture.py','generate')
    for seed in (321,777):command('tests/fixture.py','reference','fno',seed)
    command('tests/fixture.py','finish')
    source=ROOT/'verification/reference';before=snapshots(source)
    config=ROOT/'verification/study.json';binding=ROOT/'verification/binding.json'
    tune=ROOT/'verification/hybrid_tune.json';winner=ROOT/'verification/hybrid.winner.json'
    final=ROOT/'verification/hybrid_final.json'
    command('run.py','prepare','--config',config,'--binding',binding)
    command('run.py','plan','--binding',binding,'--stage','tune','--plan',tune)
    plan=json.loads(tune.read_text(encoding='utf-8'))
    # A deliberate allocation boundary must not be accepted as a finished trial.
    sys.path.insert(0,str(ROOT))
    from src.config import Settings
    cfg=Settings(**plan['tasks'][0]);marker=Path(cfg.outdir)/'run_status.json'
    state=json.loads(marker.read_text(encoding='utf-8'))['state'] if marker.exists() else None
    if state!='complete':
        if state!='paused':command('run.py','run','--plan',tune,'--index',0,'--device','cpu','--cpu-threads',1,'--epoch-limit',1,expected=75)
        command('tests/paused_check.py','--plan',tune)
    for index in range(len(plan['tasks'])):
        command('run.py','run','--plan',tune,'--index',index,'--device','cpu','--cpu-threads',1)
    command('run.py','select','--plan',tune,'--winner',winner)
    command('run.py','plan','--binding',binding,'--stage','final','--plan',final,'--winner',winner)
    for index in range(len(json.loads(final.read_text(encoding='utf-8'))['tasks'])):
        command('run.py','run','--plan',final,'--index',index,'--device','cpu','--cpu-threads',1)
    command('run.py','run','--plan',final,'--index',0,'--device','cpu','--cpu-threads',1)
    command('tests/resume_check.py','--plan',tune)
    command('tests/evaluation_check.py','--plan',tune)
    command('run.py','compare','--plan',final,'--out','verification/comparison','--all-cases')
    command('tests/validate_outputs.py','--plan',tune,'--final',final)
    if before!=snapshots(source):raise AssertionError('Read-only FEM/FNO reference files changed.')
    print('PASSED: full real-FEM joint search, pause/resume, validation-only selection, final FNO comparison and frozen baselines.',flush=True)


if __name__=='__main__':main()
