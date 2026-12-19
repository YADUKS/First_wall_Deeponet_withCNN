"""Real FEM staged workflow, pause/resume and two-model report on tiny fixtures."""
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_checks import command,snapshots
import run
import staged_run as staged
from src.config import Settings


def main():
    command('tests/test_study.py')
    command('tests/test_staged.py')
    command('tests/fixture.py','generate')
    for seed in (321,777):command('tests/fixture.py','reference','fno',seed)
    command('tests/fixture.py','finish')
    source=ROOT/'verification/reference';before=snapshots(source)
    base=ROOT/'verification/staged';control=run.read(ROOT/'verification/study.json')
    control.update(search_mode='staged',architecture_lr=3e-5,architecture_omega=10.,
        experiment_root='verification/staged/experiments',auxiliary_root='verification/staged/auxiliary')
    config=base/'study.json';binding=base/'binding.json';run.write(config,control)
    command('staged_run.py','prepare','--config',config,'--binding',binding)
    previous=None;plans=[]
    for stage in staged.STAGES:
        plan_path=base/f'{stage}.json';plans.append(plan_path)
        arguments=['staged_run.py','plan','--binding',binding,'--stage',stage,'--plan',plan_path]
        if previous:arguments+=['--winner',previous]
        command(*arguments)
        plan=staged.load_plan(plan_path)
        if stage=='architecture':
            cfg=Settings(**plan['tasks'][0]);marker=Path(cfg.outdir)/'run_status.json'
            state=run.read(marker)['state'] if marker.exists() else None
            if state!='complete':
                if state!='paused':
                    command('staged_run.py','run','--plan',plan_path,'--index',0,
                            '--device','cpu','--cpu-threads',1,'--epoch-limit',1,expected=75)
                assert run.read(marker)['state']=='paused'
                assert not (Path(cfg.log_outdir)/'training_summary.json').exists()
                try:staged.select(plan_path,base/'rejected.winner.json')
                except ValueError:pass
                else:raise AssertionError('A paused trial reached selection.')
        for index in range(len(plan['tasks'])):
            command('staged_run.py','run','--plan',plan_path,'--index',index,'--device','cpu','--cpu-threads',1)
        command('staged_run.py','status','--plan',plan_path)
        for index,row in enumerate(plan['tasks']):
            cfg=Settings(**row);assert staged.task_complete(cfg,plan,plan_path,index)
            if stage!='final':assert not (Path(cfg.outdir)/'all_test_cases_grid_summary.json').exists()
            else:
                assert len(list((Path(cfg.outdir)/'predictions/test').glob('case_*.npz')))==2
                assert len(list((Path(cfg.outdir)/'probes/test').glob('case_*.npz')))==2
        if stage!='final':
            previous=base/f'{stage}.winner.json'
            command('staged_run.py','select','--plan',plan_path,'--winner',previous)
            assert not run.read(previous)['test_used_for_selection']
            assert (base/stage/'tuning_diagnostics.csv').exists()
            assert (base/stage/f'{stage}_validation.pdf').exists()
    command('staged_run.py','run','--plan',plans[-1],'--index',0,'--device','cpu','--cpu-threads',1)
    command('staged_run.py','compare','--plan',plans[-1],'--out',base/'comparison','--all-cases')
    with (base/'comparison/accuracy_by_seed.csv').open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==4 and {r['model'] for r in rows}=={'GELU-SIREN DeepONet','FNO'}
    assert list((base/'comparison/fields').glob('*_contours.png'))
    assert list((base/'comparison/fields').glob('*_probes.png'))
    if before!=snapshots(source):raise AssertionError('Read-only FEM/FNO files changed.')
    print('PASSED: architecture -> frequency -> LR -> final; validation-only selection, pause/resume, paired FNO report and unchanged references.',flush=True)


if __name__=='__main__':main()
