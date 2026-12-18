"""Exact four-epoch equivalence after cooperative, signal and best-only recovery."""
from dataclasses import replace
import argparse
from pathlib import Path
import signal
import sys
import tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import run
from src.config import Settings
from src.continuation import Allocation,Paused
from src.training import trainer


def equal(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);args=parser.parse_args()
    torch.set_num_threads(1)
    original=Settings(**run.read(args.plan)['tasks'][0])
    with tempfile.TemporaryDirectory(dir=ROOT/'verification') as temporary:
        assert Path(temporary).resolve().is_relative_to(ROOT)
        cfg=replace(original,results_root=str(Path(temporary)/'outputs'),run_name='whole',
                    device='cpu',cpu_threads=1,epochs=4,resume=False)
        trainer.train_model(cfg,score_validation=False)
        whole=torch.load(Path(cfg.checkpoint_outdir)/'last_checkpoint.pt',weights_only=True,map_location='cpu')
        for mode in ('cooperative','signal','best_only','stale_best'):
            partial=replace(cfg,run_name=mode)
            budget=Allocation(3600.,10.,epoch_limit=1 if mode!='signal' else 0)
            native=trainer.train_epoch
            def notified(*a,**k):
                result=native(*a,**k)
                budget._signal(signal.SIGTERM,None)
                return result
            with budget:
                context=patch.object(trainer,'train_epoch',side_effect=notified) if mode=='signal' else patch.object(trainer,'train_epoch',wraps=native)
                with context:
                    try:trainer.train_model(partial,score_validation=False,allocation=budget)
                    except Paused:pass
                    else:raise AssertionError('Training did not pause.')
            recovery=Path(partial.checkpoint_outdir)/'last_checkpoint.pt'
            saved=torch.load(recovery,weights_only=True,map_location='cpu')
            assert saved['epoch']==1 and not saved['training_complete']
            assert not (Path(partial.log_outdir)/'training_summary.json').exists()
            if mode=='best_only':
                run.local_path(recovery).unlink()
            expected_best=torch.load(partial.model_path,weights_only=True,map_location='cpu')['model_state']
            if mode=='stale_best':
                dirty=torch.load(partial.model_path,weights_only=True,map_location='cpu')
                key=next(iter(dirty['model_state']))
                dirty['model_state'][key]=dirty['model_state'][key]+1000
                torch.save(dirty,partial.model_path)
            native_resume=trainer.resume_state
            def checked_resume(*a,**k):
                result=native_resume(*a,**k)
                equal(torch.load(partial.model_path,weights_only=True,map_location='cpu')['model_state'],expected_best)
                return result
            with patch.object(trainer,'resume_state',side_effect=checked_resume):
                trainer.train_model(replace(partial,resume=True),score_validation=False)
            final=torch.load(recovery,weights_only=True,map_location='cpu')
            for key in ('model_state','optimizer_state','scheduler_state','history','diagnostics',
                        'torch_rng','loader_rng','best_epoch','best_val_loss'):
                equal(whole[key],final[key])
            assert final['epoch']==4 and final['training_complete']
            assert [r[0] for r in final['epoch_timing']]==[1,2,3,4]
            print('PASSED: exact resumed weights, optimizer, scheduler, RNG and histories:',mode,flush=True)


if __name__=='__main__':main()
