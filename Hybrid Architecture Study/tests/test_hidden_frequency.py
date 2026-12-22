"""Hidden-frequency protocol, six-way ranking, immutable inputs and final reuse."""
import copy
import json
from dataclasses import asdict,replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import hidden_frequency_run as study
import run
import staged_run as staged
from src.config import Settings
from src.data.design import file_digest


def binding(folder=None):
    control=run.read(ROOT/'hidden_frequency_study.json')
    if folder:
        control.update(plan_root=str(folder/'plans'),output_root=str(folder/'outputs'))
    cfg=Settings(branch_hidden=(40,40),trunk_hidden=(40,40),lr=3e-5,
        siren_trunk_first_omega=10.,siren_trunk_hidden_omega=30.,
        results_root=str(Path(control['output_root'])/'experiments/Hybrid_DeepONet/outputs'))
    final=[asdict(replace(cfg,train_size=400,training_seed=seed,run_name=f'source_final_{seed}',
                        results_root=str(ROOT/'staged/experiments/Hybrid_DeepONet/outputs')))
           for seed in cfg.study_seeds]
    return json.loads(json.dumps(dict(protocol=run.PROTOCOL,search_mode=study.MODE,template=asdict(cfg),control=control,
        dataset_sha256='fixture',source_final_tasks=final,baseline_task=asdict(cfg),reused_files_sha256={})))


def candidates(bound,win=30.):
    return [dict(run_name=f'candidate_{v:g}',seed=123,hidden_omega=v,first_omega=10.,lr=3e-5,
        layers=2,neurons=40,latent_dim=128,reused=v==30.,val_relative_l2=.01 if v==win else .02,
        val_rmse_K=8.,val_response_alignment=.8,parameters=505737,best_epoch=100)
        for v in bound['control']['hidden_omegas']]


class HiddenFrequencyChecks(unittest.TestCase):
    def test_exactly_five_new_candidates_and_frozen_protocol(self):
        bound=binding();study.validate_control(bound['control']);rows=study.tasks(bound,'tune')
        self.assertEqual(len(rows),5)
        self.assertEqual({r['siren_trunk_hidden_omega'] for r in rows},{1.,5.,10.,20.,50.})
        self.assertEqual(len({r['run_name'] for r in rows}),5)
        for row in rows:
            self.assertEqual(row['branch_hidden'],[40,40]);self.assertEqual(row['trunk_hidden'],[40,40])
            self.assertEqual(row['siren_trunk_first_omega'],10.);self.assertEqual(row['lr'],3e-5)
            self.assertEqual(row['latent_dim'],128);self.assertEqual(row['training_seed'],123)
            self.assertEqual(row['train_size'],200);self.assertEqual(row['epochs'],5000)
        final=study.tasks(bound,'final',dict(hidden_omega=20.))
        self.assertEqual([r['training_seed'] for r in final],[321,777,2026,31415,27182])
        self.assertTrue(all(r['train_size']==400 and r['siren_trunk_hidden_omega']==20. for r in final))
        self.assertEqual(study.tasks(bound,'final',dict(hidden_omega=30.)),bound['source_final_tasks'])

    def test_sine_layers_checkpoint_and_initialization_follow_frequency(self):
        import torch
        from src.models.build import build_model,model_from_checkpoint
        from src.models.siren_deeponet import SineLayer
        counts=set()
        for row in study.tasks(binding(),'tune'):
            cfg=Settings(**row);torch.manual_seed(123);model=build_model(cfg,cfg.Ny,cfg.Nx)
            counts.add(sum(p.numel() for p in model.parameters()))
            self.assertIsInstance(model.branch[1],torch.nn.GELU)
            sine=[layer for layer in model.trunk if isinstance(layer,SineLayer)]
            self.assertEqual([layer.omega for layer in sine],[10.,cfg.siren_trunk_hidden_omega])
            bound=(6/40)**.5/cfg.siren_trunk_hidden_omega
            self.assertLessEqual(float(sine[1].linear.weight.detach().abs().max()),bound+1e-7)
            self.assertLessEqual(float(model.trunk[-1].weight.detach().abs().max()),bound+1e-7)
            restored=model_from_checkpoint(dict(model_kind='deeponet',architecture=model.architecture))
            restored.load_state_dict(model.state_dict())
            x=torch.randn(1,12294);coordinates=torch.randn(1,7,3)
            self.assertTrue(torch.equal(model(x,coordinates),restored(x,coordinates)))
        self.assertEqual(counts,{505737})

    def test_invalid_grid_fixed_settings_and_incomplete_candidate_rejected(self):
        bound=binding()
        for values in ([1.,5.],[1.,30.,30.],[0.,30.],[float('nan'),30.]):
            invalid=copy.deepcopy(bound['control']);invalid['hidden_omegas']=values
            with self.assertRaises(ValueError):study.validate_control(invalid)
        cfg=Settings(**bound['template']);study.validate_fixed(cfg,bound['control'])
        for changed in (replace(cfg,lr=1e-4),replace(cfg,siren_trunk_first_omega=20.),
                        replace(cfg,siren_trunk_hidden_omega=20.)):
            with self.assertRaises(ValueError):study.validate_fixed(changed,bound['control'])
        with patch.object(study,'validation_row',return_value=candidates(bound)[4]),patch.object(study,'task_complete',return_value=False):
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                study.candidate_rows(dict(stage='tune',tasks=study.tasks(bound,'tune')),'fixture',bound)

    def test_reused_artifact_changes_rejected(self):
        base=ROOT/'verification';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temp:
            folder=Path(temp);self.assertTrue(folder.resolve().is_relative_to(ROOT))
            source=folder/'source.json';run.write(source,dict(metric=.01))
            bound=binding(folder);bound['reused_files_sha256']={str(source):file_digest(source)}
            path=folder/'binding.json';run.write(path,bound)
            with patch('src.baselines.verify'):
                study.load_binding(path)
                run.write(source,dict(metric=.02))
                with self.assertRaisesRegex(ValueError,'Reused source changed'):study.load_binding(path)

    def test_six_way_selection_new_and_reused_final_paths(self):
        base=ROOT/'verification';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temp:
            folder=Path(temp);self.assertTrue(folder.resolve().is_relative_to(ROOT));bound=binding(folder)
            bound_path=folder/'plans/binding.json';run.write(bound_path,bound)
            tune_path=folder/'plans/tune.json'
            with patch.object(study,'load_binding',return_value=bound):
                study.make_plan(bound_path,'tune',tune_path)
                for omega in (30.,20.):
                    rows=candidates(bound,omega);winner_path=folder/f'plans/winner_{omega:g}.json'
                    final_path=folder/f'plans/final_{omega:g}.json'
                    with patch.object(study,'candidate_rows',return_value=rows),patch('src.analysis.hidden_frequency_plot.plot'):
                        winner=study.select(tune_path,winner_path)
                        self.assertEqual(len(winner['candidates']),6)
                        self.assertEqual(winner['hidden_omega'],omega)
                        plan=study.make_plan(bound_path,'final',final_path,winner_path)
                        self.assertEqual(study.load_plan(final_path),plan)
                        self.assertEqual(plan['reuse_final'],omega==30.)
                        if omega==30.:
                            self.assertEqual(plan['tasks'],bound['source_final_tasks'])
                            with patch.object(study,'task_complete',return_value=True),patch.object(staged,'worker',side_effect=AssertionError('Source retrained')):
                                self.assertEqual(study.worker(final_path,index=0),'complete')
                        else:
                            self.assertTrue(all(r['siren_trunk_hidden_omega']==20. for r in plan['tasks']))
                            with patch.object(staged,'worker',return_value='complete') as delegated:
                                study.worker(final_path,index=0)
                                self.assertIs(delegated.call_args.kwargs['runtime'],study)
                        changed=copy.deepcopy(plan);changed['tasks'][0]['siren_trunk_first_omega']=5.;run.write(final_path,changed)
                        with self.assertRaises(ValueError):study.load_plan(final_path)
                        run.write(final_path,plan)
                # An exact tie retains the existing model to avoid needless final retraining.
                rows=candidates(bound);rows[0]['val_relative_l2']=rows[4]['val_relative_l2']
                with patch.object(study,'candidate_rows',return_value=rows),patch('src.analysis.hidden_frequency_plot.plot'):
                    winner=study.select(tune_path,folder/'plans/tie.winner.json')
                    self.assertEqual(winner['hidden_omega'],30.)


if __name__=='__main__':unittest.main()
