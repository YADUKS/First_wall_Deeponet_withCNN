"""Scientific regressions for fixed geometry, load identity and two-model tuning."""
from dataclasses import replace
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import run
from src.config import Settings, ORIGINAL_DATA_FIELDS
from src.data.fixed_geometry import fixed_case
from src.data.operating_design import manifest, replay, case_digest
from src.data.spatial_design import plan, evaluate_flux
from src.fem.geometry import case_boundaries, geometry_key
from src.models.build import build_model, model_from_checkpoint
from src.models.deeponet import DeepONet
from src.models.fno import FNO2d


class StudyChecks(unittest.TestCase):
    def tiny(self, **changes):
        values = dict(training_cases_per_family=2, validation_cases_per_family=1,
                      test_cases_per_family=1, source_training_cases_per_family=3,
                      source_validation_cases_per_family=1, source_test_cases_per_family=1,
                      source_dataset='')
        values.update(changes)
        return Settings(**values)

    def test_geometry_dimensions_and_top_clearance(self):
        cfg = Settings()
        for family, low, high in (('circle', [12.,6.], [24.,18.]),
                                  ('rectangle', [10.5,6.], [25.5,18.])):
            hole = fixed_case(cfg,family)['holes'][0]
            np.testing.assert_allclose((hole['cx'],hole['cy'],hole['rotation']),
                                       (.018,.012,0.),rtol=0,atol=1e-16)
            boundary = case_boundaries(cfg,fixed_case(cfg,family))[0]
            np.testing.assert_allclose(boundary.min(axis=0)*1000,low,atol=1e-12)
            np.testing.assert_allclose(boundary.max(axis=0)*1000,high,atol=1e-12)
            self.assertAlmostEqual(cfg.Ly-boundary[:,1].max(),.003)
        self.assertEqual(fixed_case(cfg,'rectangle')['holes'][0]['corner_radius'],.001)
        self.assertNotEqual(cfg.data_id, replace(cfg,fixed_top_clearance=.004).data_id)
        with self.assertRaises(ValueError):
            replace(cfg,fixed_top_clearance=.0001)

    def test_search_budgets_and_group_protocol(self):
        cfg = run.settings(ROOT/'study.json','deeponet')
        self.assertEqual(cfg.training_cases_per_family,400)
        self.assertEqual(cfg.tuning_size,200)
        self.assertEqual(cfg.scaling_sizes,(400,))
        self.assertEqual(cfg.study_seeds,(321,777,2026,31415,27182))
        self.assertEqual(cfg.tuning_seeds,(123,))
        self.assertEqual(cfg.tuning_layers,(2,4,6,8,10))
        self.assertEqual(cfg.tuning_neurons,(10,20,40,80,160))
        total = 0
        for model in ('deeponet','fno'):
            self.assertEqual(len(run.candidates(cfg,model,'architecture')),25)
            self.assertEqual(len(run.candidates(cfg,model,'lr')),3)
            total += 28
        modes = run.candidates(cfg,'fno','modes')
        self.assertEqual([(v['fno_modes_y'],v['fno_modes_x']) for _,v in modes],
                         [(8,11),(12,16),(16,21),(20,27)])
        self.assertEqual(total+len(modes)+2*len(cfg.study_seeds),70)
        preview = run.make_plan(ROOT/'study.json','deeponet','architecture','unused.json',preview=True)
        self.assertEqual(len(preview['tasks']),25)
        self.assertTrue(all(r['train_size']==200 and r['training_seed']==123 for r in preview['tasks']))

    def test_gelu_models_match_original_constructors_and_checkpoint(self):
        cfg = self.tiny(branch_hidden=(8,8),trunk_hidden=(8,8),latent_dim=5,
                        fno_width=4,fno_blocks=2,fno_modes_y=2,fno_modes_x=3,fno_padding=2)
        for operator in ('deeponet','fno'):
            current = replace(cfg,operator=operator)
            torch.manual_seed(123)
            actual = build_model(current,12,16)
            torch.manual_seed(123)
            expected = (DeepONet(198,[8,8],[8,8],5,'gelu') if operator=='deeponet'
                        else FNO2d(9,2,3,4,2,2,'gelu',grid_ny=12,grid_nx=16))
            self.assertEqual(actual.architecture,expected.architecture)
            for name,value in actual.state_dict().items():
                self.assertTrue(torch.equal(value,expected.state_dict()[name]),name)
            args = (torch.randn(2,198),torch.randn(2,13,3)) if operator=='deeponet' else (torch.randn(2,9,12,16),)
            restored = model_from_checkpoint(dict(model_kind=operator,architecture=actual.architecture))
            restored.load_state_dict(actual.state_dict())
            self.assertTrue(torch.equal(actual(*args),restored(*args)))
            if operator=='deeponet':
                self.assertIsInstance(actual.branch[1],torch.nn.GELU)
                self.assertIsInstance(actual.trunk[1],torch.nn.GELU)
                self.assertIsInstance(actual.branch[-1],torch.nn.Linear)

    def test_chunked_gradients(self):
        cfg = self.tiny(branch_hidden=(8,8),trunk_hidden=(8,8),latent_dim=5)
        torch.manual_seed(123)
        model = build_model(cfg,12,16)
        clone = model_from_checkpoint(dict(model_kind='deeponet',architecture=model.architecture))
        clone.load_state_dict(model.state_dict())
        branch,trunk,target = torch.randn(2,198),torch.randn(2,37,3),torch.rand(2,37)
        model(branch,trunk).sub(target).square().mean().backward()
        features = clone.branch(branch)
        for start in range(0,37,11):
            stop=min(start+11,37)
            delta=clone.forward_from_branch(features,trunk[:,start:stop])-target[:,start:stop]
            (delta.square().sum()/target.numel()).backward(retain_graph=stop<37)
        for a,b in zip(model.parameters(),clone.parameters()):
            torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-7)

    def test_replay_preserves_original_operating_values_and_prefixes(self):
        cfg = self.tiny()
        rows=list(replay(cfg))
        larger=list(replay(replace(cfg,training_cases_per_family=3)))
        self.assertEqual(rows,[r for r in larger if r['role']!='train' or r['rank']<2])
        self.assertEqual(len({geometry_key(r['case']) for r in rows}),2)
        self.assertEqual(len({case_digest(r['case']) for r in rows}),len(rows))
        for family in ('circle','rectangle'):
            for role in ('val','test','train'):
                originals=list(islice(plan(cfg,family,role),3))
                for row in [r for r in rows if r['family']==family and r['role']==role]:
                    original=next(value[3] for value in originals if value[0]==row['candidate_id'])
                    self.assertEqual(row['source_case_key'],case_digest(original))
                    self.assertEqual(row['case']['mass_flow_rate'],original['mass_flow_rate'])
                    self.assertEqual(row['case']['heat_flux_coefficients'],original['heat_flux_coefficients'])
                    q=evaluate_flux(np.linspace(0,cfg.Lx,1001),cfg.Lx,row['case']['heat_flux_coefficients'])
                    self.assertGreaterEqual(q.min(),cfg.heat_flux_min)
                    self.assertLessEqual(q.max(),cfg.heat_flux_max)

    def test_available_source_is_read_only_and_mismatch_is_rejected(self):
        cfg = self.tiny(training_cases_per_family=3)
        rows=list(replay(cfg))
        source_root=ROOT/'verification'
        source_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=source_root) as temporary:
            path=Path(temporary)/'original.npz'
            values=dict(protocol=np.array(['first_wall_spatial_v2']),
                physics_json=np.array([json.dumps({key:getattr(cfg,key) for key in ORIGINAL_DATA_FIELDS})]),
                case_keys=np.array([r['source_case_key'] for r in rows]),
                geometry_keys=np.array([r['source_geometry_key'] for r in rows]),
                roles=np.array([r['role'] for r in rows]),
                geometry_family=np.array([r['family'] for r in rows]),
                operating=np.array([[r['case']['mass_flow_rate'],*r['case']['heat_flux_coefficients']] for r in rows]))
            np.savez_compressed(path,**values)
            before=hashlib.sha256(path.read_bytes()).hexdigest()
            _,provenance=manifest(replace(cfg,source_dataset=str(path)))
            self.assertEqual(provenance['mode'],'verified_original_dataset')
            self.assertEqual(before,hashlib.sha256(path.read_bytes()).hexdigest())
            values['operating'][0,0] *= 1.01
            np.savez_compressed(path,**values)
            with self.assertRaisesRegex(ValueError,'replay'):
                manifest(replace(cfg,source_dataset=str(path)))

    def test_original_solver_and_model_sources_unchanged(self):
        original=ROOT.parent/'spatial_study/src'
        for relative in ('models/deeponet.py','models/fno.py','fem/solver.py','fem/geometry.py',
                         'fem/convection.py','data/spatial_design.py','analysis/response.py',
                         'analysis/metrics.py','analysis/reconstruction.py'):
            self.assertEqual((ROOT/'src'/relative).read_bytes(),(original/relative).read_bytes(),relative)

    def test_write_guard_and_slurm_barriers(self):
        with self.assertRaises(ValueError):
            run.local_path(ROOT.parent/'Siren Study/data/never_write.npz')
        with patch.dict('os.environ',{'SBATCH_ACCOUNT':'test','MAX_PARALLEL':'2'}), \
                patch.object(run,'make_plan',return_value={'tasks':[None]*25}), \
                patch.object(run,'submit_job',side_effect=['101','102','103','104','105']) as submit, \
                patch.object(run,'write'):
            run.pipeline(ROOT/'study.json',0)
        arguments=[call.args[0] for call in submit.call_args_list]
        self.assertIn('--array=0-24%2',arguments[0])
        self.assertIn('--job-name=fixed_deeponet_architecture',arguments[0])
        self.assertIn('--dependency=afterok:101',arguments[1])
        self.assertIn('--dependency=afterok:103',arguments[3])
        self.assertIn('--dependency=afterok:102:104',arguments[4])


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
