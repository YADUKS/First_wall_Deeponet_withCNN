"""Check validation-only tuning, five-dimensional provenance and final report artifacts."""
import argparse
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run
from src.config import Settings


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);parser.add_argument('--final',required=True);args=parser.parse_args()
    tuning=run.load_plan(args.plan)
    for i,row in enumerate(tuning['tasks']):
        cfg=Settings(**row)
        assert run.task_complete(cfg,tuning,args.plan,i)
        assert not (Path(cfg.outdir)/'all_test_cases_grid_summary.json').exists()
        assert not run.read(Path(cfg.log_outdir)/'training_summary.json')['test_used_for_selection']
    final=run.load_plan(args.final)
    for i,row in enumerate(final['tasks']):
        cfg=Settings(**row)
        assert run.task_complete(cfg,final,args.final,i)
        assert len(list((Path(cfg.outdir)/'predictions/test').glob('case_*.npz')))==2*cfg.test_cases_per_family
        assert len(list((Path(cfg.outdir)/'probes/test').glob('case_*.npz')))==2*cfg.test_cases_per_family
    with (ROOT/'verification/comparison/accuracy_by_seed.csv').open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    assert {r['model'] for r in rows}=={'GELU-SIREN DeepONet','FNO'}
    assert len(rows)==2*len(final['tasks'])
    assert list((ROOT/'verification/comparison/fields').glob('*_contours.png'))
    assert list((ROOT/'verification/comparison/fields').glob('*_probes.png'))
    assert (ROOT/'verification/joint_relative_l2.pdf').exists()
    assert not run.read(ROOT/'verification/comparison/comparison.json')['test_used_for_selection']
    print('PASSED: complete trials only, validation-only tuning, final caches and two-model report.')


if __name__=='__main__':main()
