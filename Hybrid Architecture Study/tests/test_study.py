"""Focused scientific and scheduler regressions; submits no real Slurm jobs."""
import copy
from dataclasses import asdict,replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import run
from src.config import Settings
from src.models.build import build_model,model_from_checkpoint
from src.models.siren_deeponet import SineLayer
from src.continuation import Allocation,Paused,FileLock,Busy,CaseJournal
from src import controller


class StudyChecks(unittest.TestCase):
    def test_joint_grid_and_frozen_protocol(self):
        control=run.read(ROOT/'study.json')
        self.assertEqual(control['layers'],[2,4,6,8,10])
        self.assertEqual(control['neurons'],[10,20,40,80,160])
        self.assertEqual(control['trunk_first_omegas'],[5.,10.,20.,30.])
        self.assertEqual(control['learning_rates'],[1e-5,3e-5,1e-4,3e-4])
        cfg=Settings()
        rows=run.tasks(dict(template=asdict(cfg),control=control),'tune')
        self.assertEqual(len(rows),400)
        self.assertEqual(len({r['run_name'] for r in rows}),400)
        for row in rows:
            self.assertEqual(row['branch_hidden'],row['trunk_hidden'])
            self.assertEqual(len(set(row['branch_hidden'])),1)
            self.assertEqual(row['siren_trunk_hidden_omega'],30.)
            self.assertEqual(row['train_size'],200)
            self.assertEqual(row['training_seed'],123)
            self.assertEqual(row['epochs'],5000)
        self.assertEqual(cfg.case_tag,'first_wall_631869f3694f')
        selected=dict(layers=6,neurons=80,lr=1e-5,trunk_first_omega=10.)
        final=run.tasks(dict(template=asdict(cfg),control=control),'final',selected)
        self.assertEqual(len(final),5)
        self.assertTrue(all(r['branch_hidden']==[80]*6 and r['train_size']==400 for r in final))
        self.assertEqual([r['training_seed'] for r in final],[321,777,2026,31415,27182])

    def test_hybrid_architecture_and_checkpoint(self):
        cfg=Settings(branch_hidden=(8,8),trunk_hidden=(8,8),latent_dim=5,siren_trunk_first_omega=10.)
        torch.manual_seed(123)
        model=build_model(cfg,12,16)
        self.assertIsInstance(model.branch[1],torch.nn.GELU)
        self.assertIsInstance(model.trunk[0],SineLayer)
        self.assertIsInstance(model.trunk[-1],torch.nn.Linear)
        restored=model_from_checkpoint(dict(model_kind='deeponet',architecture=model.architecture))
        restored.load_state_dict(model.state_dict())
        branch,trunk=torch.randn(2,198),torch.randn(2,37,3)
        self.assertTrue(torch.equal(model(branch,trunk),restored(branch,trunk)))
        target=torch.rand(2,37)
        model(branch,trunk).sub(target).square().mean().backward()
        features=restored.branch(branch)
        for first in range(0,37,11):
            last=min(first+11,37)
            delta=restored.forward_from_branch(features,trunk[:,first:last])-target[:,first:last]
            (delta.square().sum()/target.numel()).backward(retain_graph=last<37)
        for a,b in zip(model.parameters(),restored.parameters()):
            torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-7)

    def test_diagnostics_leave_updates_unchanged(self):
        from src.training.runtime import train_epoch
        cfg=Settings(Nx=8,Ny=8,branch_hidden=(4,),trunk_hidden=(4,),latent_dim=5,point_chunk=17,device='cpu')
        torch.manual_seed(123);left=build_model(cfg,8,8);right=copy.deepcopy(left)
        batch=[(torch.randn(2,64),torch.ones(2,64),torch.rand(2,64),torch.randn(2,6))]
        xy=torch.rand(64,2)
        norm=dict(sdf_mean=0.,sdf_std=1.,operating_mean=[0.]*6,operating_std=[1.]*6)
        optimizers=[torch.optim.Adam(m.parameters(),lr=3e-5) for m in (left,right)]
        one=train_epoch(left,batch,xy,optimizers[0],cfg,norm,torch.device('cpu'))
        diag={};two=train_epoch(right,batch,xy,optimizers[1],cfg,norm,torch.device('cpu'),diag)
        self.assertEqual(one,two)
        self.assertTrue(all(torch.equal(v,right.state_dict()[k]) for k,v in left.state_dict().items()))
        self.assertIn('gradient_norm_before_clip',diag)

    def test_unchanged_data_physics_and_fno(self):
        source=ROOT.parent/'Hybrid DeepONet Study/src'
        for folder in ('data','fem'):
            for p in (source/folder).glob('*.py'):
                self.assertEqual(p.read_bytes(),(ROOT/'src'/folder/p.name).read_bytes())
        for relative in ('models/hybrid_deeponet.py','models/fno.py','models/siren_deeponet.py'):
            self.assertEqual((source/relative).read_bytes(),(ROOT/'src'/relative).read_bytes())

    def test_deadline_signal_and_epoch_limit(self):
        with patch('src.continuation.time.monotonic',return_value=0.):budget=Allocation(100.,10.)
        with patch('src.continuation.time.monotonic',return_value=89.):budget.check()
        with patch('src.continuation.time.monotonic',return_value=91.):
            with self.assertRaises(Paused):budget.check()
        budget=Allocation(100.,10.,epoch_limit=1)
        budget.completed_epoch(.1)
        with self.assertRaises(Paused):budget.check(before_epoch=True)
        old=signal.getsignal(signal.SIGTERM)
        with Allocation(100.,10.) as budget:
            budget._signal(signal.SIGTERM,None)
            with self.assertRaises(Paused):budget.check()
        self.assertEqual(signal.getsignal(signal.SIGTERM),old)

    def test_write_guard_locks_and_case_identity(self):
        with self.assertRaises(ValueError):run.local_path(ROOT.parent/'Siren Study/data/never_write.json')
        base=ROOT/'verification';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temporary:
            location=Path(temporary);self.assertTrue(location.resolve().is_relative_to(ROOT))
            with FileLock(location/'trial.lock'):
                with self.assertRaises(Busy):
                    with FileLock(location/'trial.lock'):pass
            with FileLock(location/'trial.lock'):pass
            cfg=Settings(results_root=str(location),run_name='case_test')
            journal=CaseJournal(cfg,'test',dict(checkpoint='abc'))
            journal.put(1,dict(value=5))
            self.assertEqual(CaseJournal(cfg,'test',dict(checkpoint='abc')).get(1),dict(value=5))
            with self.assertRaises(ValueError):CaseJournal(cfg,'test',dict(checkpoint='changed'))

    def test_scheduler_policy(self):
        for state in ('TIMEOUT','NODE_FAIL','BOOT_FAIL','PREEMPTED'):
            self.assertEqual(controller.classify({'state':'running'},(state,'0:0')),'resume')
        self.assertEqual(controller.classify({'state':'paused'},('FAILED','75:0')),'resume')
        for state in ('OUT_OF_MEMORY','CANCELLED','FAILED','UNKNOWN','COMPLETED'):
            self.assertEqual(controller.classify({'state':'running'},(state,'1:0')),'fatal')
        self.assertEqual(controller.classify({'state':'failed'},('TIMEOUT','0:0')),'resume')
        self.assertEqual(controller.classify({'state':'failed'},('FAILED','1:0')),'fatal')
        self.assertEqual(controller.classify({'state':'paused'},('CANCELLED','0:0')),'fatal')
        self.assertEqual(controller.classify({},('RUNNING','0:0')),'active')

    def test_controller_resumes_only_unfinished_and_waits_to_select(self):
        base=ROOT/'verification';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temporary:
            location=Path(temporary);self.assertTrue(location.resolve().is_relative_to(ROOT))
            binding=location/'binding.json';run.write(binding,dict(control=dict(max_allocations=3)))
            rows=[asdict(Settings(results_root=str(location/'outputs'),run_name=f'trial{i}')) for i in range(2)]
            plan=dict(protocol=run.PROTOCOL,stage='tune',binding_path=str(binding),tasks=rows)
            path=location/'hybrid_tune.json';run.write(path,plan)
            with patch.dict(os.environ,{'SBATCH_ACCOUNT':'test','MAX_PARALLEL':'2'}), \
                    patch.object(run,'load_plan',return_value=plan),patch.object(controller,'active',return_value=False), \
                    patch.object(run,'task_complete',return_value=False), \
                    patch.object(controller,'submit_job',side_effect=['101','102']) as submit:
                controller.dispatch(path)
            self.assertIn('--dependency=afterany:101',submit.call_args_list[1].args[0])
            self.assertIn('--array=0,1%2',submit.call_args_list[0].args[0])
            complete=lambda cfg,p,source,i:i==0
            with patch.dict(os.environ,{'SBATCH_ACCOUNT':'test','MAX_PARALLEL':'2'}), \
                    patch.object(run,'load_plan',return_value=plan),patch.object(controller,'active',return_value=False), \
                    patch.object(run,'task_complete',side_effect=complete), \
                    patch.object(controller,'accounting',return_value={'101_1':('TIMEOUT','0:0')}), \
                    patch.object(controller,'submit_job',side_effect=['201','202']) as submit,patch.object(run,'select') as select:
                controller.dispatch(path)
            self.assertIn('--array=1%2',submit.call_args_list[0].args[0]);select.assert_not_called()
            def selected(source,target):run.write(target,dict(winner='verified'))
            with patch.object(run,'load_plan',return_value=plan),patch.object(controller,'active',return_value=False), \
                    patch.object(controller,'accounting',return_value={}),patch.object(run,'task_complete',return_value=True), \
                    patch.object(run,'select',side_effect=selected) as select,patch.object(controller,'submit_job') as submit:
                controller.dispatch(path)
            select.assert_called_once();submit.assert_not_called()

    def test_controller_batches_and_prioritises_recovery(self):
        base=ROOT/'verification';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temporary:
            location=Path(temporary);self.assertTrue(location.resolve().is_relative_to(ROOT))
            binding=location/'binding.json';run.write(binding,dict(control=dict(max_allocations=3)))
            rows=[asdict(Settings(results_root=str(location/'out'),run_name=f'trial{i}')) for i in range(5)]
            plan=dict(stage='tune',binding_path=str(binding),tasks=rows)
            path=location/'hybrid_tune.json';run.write(path,plan)
            env={'SBATCH_ACCOUNT':'test','MAX_PARALLEL':'2','SUBMISSION_BATCH_SIZE':'2'}
            with patch.dict(os.environ,env),patch.object(run,'load_plan',return_value=plan), \
                    patch.object(run,'task_complete',return_value=False), \
                    patch.object(controller,'submit_job',side_effect=['401','402']) as submit:
                controller.dispatch(path)
            self.assertIn('--array=0,1%2',submit.call_args_list[0].args[0])
            with patch.dict(os.environ,env),patch.object(run,'load_plan',return_value=plan), \
                    patch.object(controller,'active',return_value=False), \
                    patch.object(run,'task_complete',side_effect=lambda c,p,s,i:i==0), \
                    patch.object(controller,'accounting',return_value={'401_1':('TIMEOUT','0:0')}), \
                    patch.object(controller,'submit_job',side_effect=['501','502']) as submit:
                controller.dispatch(path)
            self.assertIn('--array=1,2%2',submit.call_args_list[0].args[0])

    def test_completed_batch_advances_without_accounting_access(self):
        base=ROOT/'verification';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temporary:
            location=Path(temporary);self.assertTrue(location.resolve().is_relative_to(ROOT))
            binding=location/'binding.json';run.write(binding,dict(control=dict(max_allocations=20)))
            rows=[asdict(Settings(results_root=str(location/'out'),run_name=f'trial{i}')) for i in range(400)]
            plan=dict(stage='tune',binding_path=str(binding),tasks=rows)
            path=location/'hybrid_tune.json';run.write(path,plan)
            folder=location/'submissions'
            record=folder/'hybrid_tune_round_000.json'
            run.write(record,dict(plan_sha256=run.file_digest(path),array='101856',controller='101857',
                                  automatic=True,indices=list(range(10)),round=0))
            run.write(folder/'hybrid_tune.current.json',dict(record=str(record)))
            denied=subprocess.CalledProcessError(1,'sacct',stderr='Network is unreachable')
            with patch.dict(os.environ,{'SBATCH_ACCOUNT':'test','MAX_PARALLEL':'10','SUBMISSION_BATCH_SIZE':'10'}), \
                    patch.object(run,'load_plan',return_value=plan), \
                    patch.object(run,'task_complete',side_effect=lambda c,p,s,i:i<10), \
                    patch.object(controller,'active',return_value=False), \
                    patch.object(controller,'accounting',side_effect=denied) as accounting, \
                    patch.object(controller,'controller_state',side_effect=AssertionError('Unexpected query')) as control, \
                    patch.object(controller,'submit_job',side_effect=['101900','101901']) as submit:
                controller.dispatch(path)
            accounting.assert_not_called();control.assert_not_called()
            self.assertIn('--array='+','.join(map(str,range(10,20)))+'%10',submit.call_args_list[0].args[0])
            saved=run.read(folder/'hybrid_tune_round_001.json')
            self.assertEqual(saved['indices'],list(range(10,20)))

    def test_accounting_failure_uses_controller_and_is_cached(self):
        denied=subprocess.CalledProcessError(1,'sacct',stderr='Network is unreachable')
        cache={}
        with patch.object(controller,'accounting',side_effect=denied) as accounting, \
                patch.object(controller,'controller_state',side_effect=[('TIMEOUT','0:0'),('FAILED','75:0')]) as control:
            first=controller.terminal_state('101','101_0',cache)
            second=controller.terminal_state('101','101_1',cache)
        accounting.assert_called_once_with('101')
        self.assertEqual(control.call_count,2)
        self.assertEqual(controller.classify({'state':'running'},first),'resume')
        self.assertEqual(controller.classify({'state':'paused'},second),'resume')

    def test_controller_state_parses_array_identity(self):
        output='JobId=20002 ArrayJobId=101856 ArrayTaskId=3%10 JobState=TIMEOUT ExitCode=0:0\n'
        completed=subprocess.CompletedProcess(['scontrol'],0,output,'')
        with patch.object(controller.subprocess,'run',return_value=completed) as query:
            self.assertEqual(controller.controller_state('101856_3'),('TIMEOUT','0:0'))
            with self.assertRaises(RuntimeError):controller.controller_state('101856_4')
        self.assertEqual(query.call_args.args[0],['scontrol','--oneliner','show','job','101856_4'])

    def test_unknown_state_is_not_inferred_when_both_services_fail(self):
        denied=subprocess.CalledProcessError(1,'sacct',stderr='Network is unreachable')
        with patch.object(controller,'accounting',side_effect=denied), \
                patch.object(controller,'controller_state',side_effect=RuntimeError('Invalid job id')), \
                patch.object(controller.time,'sleep') as sleep:
            with self.assertRaisesRegex(RuntimeError,'login node'):
                controller.terminal_state('101','101_0',{})
        sleep.assert_not_called()

    def test_delayed_accounting_retains_cancellation_policy(self):
        with patch.object(controller,'accounting',side_effect=[{}, {'101_0':('CANCELLED','0:15')}]), \
                patch.object(controller,'controller_state',side_effect=RuntimeError('Invalid job id')), \
                patch.object(controller.time,'sleep'):
            state=controller.terminal_state('101','101_0',{})
        self.assertEqual(controller.classify({'state':'paused'},state),'fatal')

    def test_controller_stops_for_fatal_errors_and_limits(self):
        base=ROOT/'verification';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temporary:
            location=Path(temporary);self.assertTrue(location.resolve().is_relative_to(ROOT))
            binding=location/'binding.json';run.write(binding,dict(control=dict(max_allocations=1)))
            plan=dict(stage='tune',binding_path=str(binding),tasks=[asdict(Settings(results_root=str(location/'out'),run_name='trial'))])
            path=location/'hybrid_tune.json';run.write(path,plan)
            with patch.dict(os.environ,{'SBATCH_ACCOUNT':'test'}),patch.object(run,'load_plan',return_value=plan), \
                    patch.object(run,'task_complete',return_value=False),patch.object(controller,'submit_job',side_effect=['301','302']):
                controller.dispatch(path)
            for state,expected in (('OUT_OF_MEMORY','failed/cancelled'),('TIMEOUT','Allocation limit')):
                with patch.dict(os.environ,{'SBATCH_ACCOUNT':'test'}),patch.object(run,'load_plan',return_value=plan), \
                        patch.object(run,'task_complete',return_value=False),patch.object(controller,'active',return_value=False), \
                        patch.object(controller,'accounting',return_value={'301_0':(state,'0:0')}), \
                        patch.object(controller,'submit_job') as submit:
                    with self.assertRaisesRegex(RuntimeError,expected):controller.dispatch(path)
                submit.assert_not_called()


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
