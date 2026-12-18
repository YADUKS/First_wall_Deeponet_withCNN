"""A graceful allocation stop preserves progress but is not eligible for selection."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import run
from src.config import Settings

parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);args=parser.parse_args()
plan=run.load_plan(args.plan);cfg=Settings(**plan['tasks'][0])
checkpoint=torch.load(Path(cfg.checkpoint_outdir)/'last_checkpoint.pt',weights_only=True,map_location='cpu')
assert checkpoint['epoch']==1 and not checkpoint['training_complete']
assert not (Path(cfg.log_outdir)/'training_summary.json').exists()
assert run.read(Path(cfg.outdir)/'run_status.json')['state']=='paused'
assert not run.task_complete(cfg,plan,args.plan,0)
try:run.select(args.plan,ROOT/'verification/invalid.winner.json')
except ValueError as exc:assert 'Incomplete' in str(exc)
else:raise AssertionError('Paused candidate entered selection.')
bad=run.read(args.plan);bad['tasks'][0]['branch_hidden']=[999]
run.write(ROOT/'verification/tampered_plan.json',bad)
try:run.load_plan(ROOT/'verification/tampered_plan.json')
except ValueError:pass
else:raise AssertionError('Tampered joint grid was accepted.')
print('PASSED: paused epoch checkpoint, no completed summary, selector rejection and immutable grid.')
