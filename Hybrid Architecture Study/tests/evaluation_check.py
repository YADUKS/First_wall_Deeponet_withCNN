"""Force a pause after one physical case and verify only the remaining case runs."""
from dataclasses import replace
import argparse
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run
from src.config import Settings
from src.continuation import Allocation,Paused
from src.analysis import physical_evaluation as physical

class OneCase:
    def __init__(self):self.calls=0
    def check(self,**kwargs):
        self.calls+=1
        if self.calls>1:raise Paused('evaluation case boundary')

parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);args=parser.parse_args()
cfg=Settings(**run.read(args.plan)['tasks'][0]);cfg=replace(cfg,device='cpu',cpu_threads=1)
with tempfile.TemporaryDirectory(dir=ROOT/'verification') as temporary:
    assert Path(temporary).resolve().is_relative_to(ROOT)
    target=replace(cfg,results_root=str(Path(temporary)/'outputs'),run_name='evaluation_recovery')
    target.ensure_directories()
    shutil.copy2(cfg.model_path,target.model_path)
    try:physical.evaluate(target,split='val',pairs=True,allocation=OneCase())
    except Paused:pass
    else:raise AssertionError('Physical evaluation did not pause.')
    journal=run.read(Path(target.outdir)/'val_physical_progress.json')
    assert len(journal['rows'])==1
    with patch.object(physical,'physical_metrics',wraps=physical.physical_metrics) as measure:
        with Allocation(3600.,10.) as budget:physical.evaluate(target,split='val',pairs=True,allocation=budget)
    assert measure.call_count==2,measure.call_count
    assert len(run.read(Path(target.outdir)/'val_physical_progress.json')['rows'])==2
print('PASSED: evaluation resumes from completed case journals.')
