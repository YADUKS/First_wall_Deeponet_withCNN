"""Tiny real-FEM source reuse, five new trials, pause/resume and final report."""
from pathlib import Path
import csv
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_checks import command,snapshots
import run
import hidden_frequency_run as study
from src.config import Settings


def main():
    command('tests/test_study.py');command('tests/test_staged.py');command('tests/test_hidden_frequency.py')
    command('tests/fixture.py','generate')
    for seed in (321,777):command('tests/fixture.py','reference','fno',seed)
    command('tests/fixture.py','finish')
    frozen_fno=ROOT/'verification/reference';before_fno=snapshots(frozen_fno)
    # Construct a completed two-hidden-layer source using the unchanged staged CLI.
    source=ROOT/'verification/hidden_frequency_source';source_control=run.read(ROOT/'verification/study.json')
    source_control.update(search_mode='staged',layers=[2],neurons=[8],trunk_first_omegas=[10.],
        learning_rates=[3e-5],architecture_lr=3e-5,architecture_omega=10.,
        experiment_root='verification/hidden_frequency_source/experiments',
        auxiliary_root='verification/hidden_frequency_source/auxiliary')
    config=source/'study.json';binding=source/'binding.json';run.write(config,source_control)
    command('staged_run.py','prepare','--config',config,'--binding',binding)
    previous=None
    for stage in ('architecture','frequency','lr','final'):
        path=source/f'{stage}.json';args=['staged_run.py','plan','--binding',binding,'--stage',stage,'--plan',path]
        if previous:args+=['--winner',previous]
        command(*args)
        for i in range(len(run.read(path)['tasks'])):
            command('staged_run.py','run','--plan',path,'--index',i,'--device','cpu','--cpu-threads',1)
        if stage!='final':
            previous=source/f'{stage}.winner.json'
            command('staged_run.py','select','--plan',path,'--winner',previous)
    before_source=snapshots(source)
    base=ROOT/'verification/hidden_frequency';control=run.read(ROOT/'hidden_frequency_study.json')
    control.update(source_tuning_plan=str(source/'lr.json'),source_winner=str(source/'lr.winner.json'),
        source_final_plan=str(source/'final.json'),plan_root=str(base/'plans'),output_root=str(base/'results'),
        neurons=8,latent_dim=8,allocation_seconds=3600.,reserve_seconds=10.)
    config=base/'study.json';bound=base/'plans/binding.json';tune=base/'plans/tune.json'
    winner=base/'plans/winner.json';final=base/'plans/final.json';run.write(config,control)
    command('hidden_frequency_run.py','prepare','--config',config,'--binding',bound)
    command('hidden_frequency_run.py','plan','--binding',bound,'--stage','tune','--plan',tune)
    plan=study.load_plan(tune);assert len(plan['tasks'])==5
    cfg=Settings(**plan['tasks'][0]);marker=Path(cfg.outdir)/'run_status.json'
    state=run.read(marker)['state'] if marker.exists() else None
    if state!='complete':
        if state!='paused':command('hidden_frequency_run.py','run','--plan',tune,'--index',0,
            '--device','cpu','--cpu-threads',1,'--epoch-limit',1,expected=75)
        try:study.select(tune,base/'plans/rejected.winner.json')
        except ValueError:pass
        else:raise AssertionError('Paused candidate entered selection.')
    for i in range(5):command('hidden_frequency_run.py','run','--plan',tune,'--index',i,'--device','cpu','--cpu-threads',1)
    command('hidden_frequency_run.py','status','--plan',tune)
    command('hidden_frequency_run.py','select','--plan',tune,'--winner',winner)
    chosen=run.read(winner);assert len(chosen['candidates'])==6
    assert sum(r['reused'] for r in chosen['candidates'])==1
    assert not chosen['test_used_for_selection']
    for row in plan['tasks']:
        assert not (Path(Settings(**row).outdir)/'all_test_cases_grid_summary.json').exists()
    command('hidden_frequency_run.py','plan','--binding',bound,'--stage','final','--plan',final,'--winner',winner)
    for i in range(2):command('hidden_frequency_run.py','run','--plan',final,'--index',i,'--device','cpu','--cpu-threads',1)
    command('hidden_frequency_run.py','run','--plan',final,'--index',0,'--device','cpu','--cpu-threads',1)
    command('hidden_frequency_run.py','compare','--plan',final,'--out',base/'results/outputs/comparison','--all-cases')
    out=base/'results/outputs/comparison'
    with (out/'accuracy_by_seed.csv').open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==4 and {r['model'] for r in rows}=={'GELU-SIREN DeepONet','FNO'}
    assert (base/'results/outputs/tuning/hidden_frequency_validation.pdf').exists()
    assert list((out/'fields').glob('*_contours.png')) and list((out/'fields').glob('*_probes.png'))
    assert run.read(out/'hidden_frequency_study.json')['winning_hidden_omega']==chosen['hidden_omega']
    # A second tiny fixture deliberately offers only the worse h=1 candidate
    # against the real completed h=30 run, exercising actual final-result reuse.
    reuse=ROOT/'verification/hidden_frequency_reuse';reuse_control={**control,
        'hidden_omegas':[1.,30.],'plan_root':str(reuse/'plans'),'output_root':str(reuse/'results')}
    reuse_config=reuse/'study.json';reuse_binding=reuse/'plans/binding.json'
    reuse_tune=reuse/'plans/tune.json';reuse_winner=reuse/'plans/winner.json';reuse_final=reuse/'plans/final.json'
    run.write(reuse_config,reuse_control)
    command('hidden_frequency_run.py','prepare','--config',reuse_config,'--binding',reuse_binding)
    command('hidden_frequency_run.py','plan','--binding',reuse_binding,'--stage','tune','--plan',reuse_tune)
    command('hidden_frequency_run.py','run','--plan',reuse_tune,'--index',0,'--device','cpu','--cpu-threads',1)
    command('hidden_frequency_run.py','select','--plan',reuse_tune,'--winner',reuse_winner)
    assert run.read(reuse_winner)['hidden_omega']==30.
    command('hidden_frequency_run.py','plan','--binding',reuse_binding,'--stage','final','--plan',reuse_final,'--winner',reuse_winner)
    assert run.read(reuse_final)['reuse_final']
    before_reuse_outputs=snapshots(reuse/'results/experiments')
    for i in range(2):
        command('hidden_frequency_run.py','run','--plan',reuse_final,'--index',i,'--device','cpu','--cpu-threads',1)
    assert snapshots(reuse/'results/experiments')==before_reuse_outputs
    command('hidden_frequency_run.py','compare','--plan',reuse_final,'--out',reuse/'results/outputs/comparison','--all-cases')
    assert run.read(reuse/'results/outputs/comparison/hidden_frequency_study.json')['reused_final_runs']
    if snapshots(source)!=before_source or snapshots(frozen_fno)!=before_fno:
        raise AssertionError('Read-only source training, final results or FNO/FEM files changed.')
    print('PASSED: five new trials + frozen sixth candidate, pause/resume, new and reused final/FNO reports and unchanged sources.',flush=True)


if __name__=='__main__':main()
