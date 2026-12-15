"""Scientific regression checks for the isolated study; no production training."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import run
from src.config import Settings
from src.models.build import build_model, model_from_checkpoint
from src.models.siren_deeponet import SineLayer


class StudyChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = run.settings(ROOT/'study.json', 'siren')

    def test_original_data_and_fno_sources_unchanged(self):
        original = ROOT.parent/'spatial_study'
        for folder in ('data', 'fem'):
            for path in (original/'src'/folder).glob('*.py'):
                self.assertEqual(path.read_bytes(), (ROOT/'src'/folder/path.name).read_bytes(), path.name)
        for relative in ('models/fno.py', 'models/deeponet.py', 'analysis/metrics.py',
                         'analysis/reconstruction.py', 'analysis/response.py'):
            self.assertEqual((ROOT/'src'/relative).read_bytes(), (original/'src'/relative).read_bytes(), relative)
        expected = (original/'src/analysis/physical_evaluation.py').read_text().replace(
            'from src.fem.solver import solve_case', 'from src.fem.process_solver import solve_case')
        self.assertEqual((ROOT/'src/analysis/physical_evaluation.py').read_text(), expected)

    def test_original_design_and_fixed_final_size(self):
        self.assertEqual(self.cfg.case_tag, 'first_wall_631869f3694f')
        self.assertEqual(self.cfg.training_cases_per_family, 800)
        self.assertEqual(self.cfg.tuning_size, 200)
        self.assertEqual(self.cfg.scaling_sizes, (400,))
        self.assertEqual(self.cfg.tuning_seeds, (123,))
        self.assertEqual(self.cfg.study_seeds, (321, 777, 2026, 31415, 27182))
        for model in ('siren', 'fno'):
            self.assertEqual(len(run.candidates(self.cfg, model, 'architecture')), 25)
            self.assertEqual(len(run.candidates(self.cfg, model, 'lr')), 3)
        modes = run.candidates(self.cfg, 'fno', 'modes')
        self.assertEqual([(v['fno_modes_y'], v['fno_modes_x']) for _, v in modes],
                         [(8, 11), (12, 16), (16, 21), (20, 27)])

    def test_siren_initialisation_and_checkpoint_roundtrip(self):
        from dataclasses import replace
        cfg = replace(self.cfg, branch_hidden=(8, 8), trunk_hidden=(8, 8), latent_dim=5,
                      siren_branch_first_omega=7., siren_branch_hidden_omega=11.,
                      siren_trunk_first_omega=13., siren_trunk_hidden_omega=17.)
        torch.manual_seed(123)
        model = build_model(cfg, 12, 16)
        for network, first, hidden in ((model.branch, 7., 11.), (model.trunk, 13., 17.)):
            self.assertIsInstance(network[0], SineLayer)
            self.assertEqual(network[0].omega, first)
            self.assertEqual(network[1].omega, hidden)
            self.assertLessEqual(float(network[0].linear.weight.detach().abs().max()),
                                 1/network[0].linear.in_features)
            self.assertLessEqual(float(network[1].linear.weight.detach().abs().max()),
                                 math.sqrt(6/network[1].linear.in_features)/hidden)
            self.assertIsInstance(network[-1], torch.nn.Linear)
        branch, trunk = torch.randn(2, 198), torch.randn(2, 7, 3)
        output = model(branch, trunk)
        self.assertEqual(tuple(output.shape), (2, 7))
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        checkpoint = dict(model_kind='deeponet', architecture=model.architecture)
        restored = model_from_checkpoint(checkpoint)
        restored.load_state_dict(model.state_dict())
        self.assertTrue(torch.equal(model(branch, trunk), restored(branch, trunk)))

    def test_fno_matches_original_initialisation_and_forward(self):
        from dataclasses import replace
        path = ROOT.parent/'spatial_study/src/models/fno.py'
        spec = importlib.util.spec_from_file_location('src.models.reference_fno', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cfg = replace(self.cfg, operator='fno', fno_width=4, fno_blocks=2,
                      fno_modes_y=2, fno_modes_x=3, fno_padding=2)
        torch.manual_seed(123)
        actual = build_model(cfg, 12, 16)
        torch.manual_seed(123)
        expected = module.FNO2d(9, 2, 3, 4, 2, 2, 'gelu', grid_ny=12, grid_nx=16)
        self.assertEqual(actual.architecture, expected.architecture)
        for name, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, expected.state_dict()[name]), name)
        field = torch.randn(2, 9, 12, 16)
        self.assertTrue(torch.equal(actual(field), expected(field)))

    def test_sampling_bounds_and_prefix(self):
        from itertools import islice
        from src.data.spatial_design import plan, evaluate_flux
        for family in ('circle', 'rectangle'):
            small = list(islice(plan(self.cfg, family, 'train'), 2))
            larger = list(islice(plan(self.cfg, family, 'train'), 3))
            self.assertEqual(small, larger[:2])
            self.assertNotEqual(small[0][1], next(plan(self.cfg, family, 'test'))[1])
            for _, _, _, case in larger:
                flux = evaluate_flux(np.linspace(0, self.cfg.Lx, 1001), self.cfg.Lx,
                                     case['heat_flux_coefficients'])
                self.assertGreaterEqual(flux.min(), self.cfg.heat_flux_min)
                self.assertLessEqual(flux.max(), self.cfg.heat_flux_max)

    def test_plans_and_write_isolation(self):
        plan = run.make_plan(ROOT/'study.json', 'fno', 'architecture', 'unused.json', preview=True)
        self.assertEqual(len(plan['tasks']), 25)
        self.assertEqual(plan, json.loads(json.dumps(plan)))
        self.assertTrue(all(row['train_size'] == 200 and row['training_seed'] == 123 for row in plan['tasks']))
        with self.assertRaises(ValueError):
            run.local_path(ROOT.parent/'outputs/cannot_write.json')
        with self.assertRaises(ValueError):
            run.make_plan(ROOT/'study.json', 'fno', 'lr', 'unused.json', preview=True)

    def test_slurm_dependency_graph(self):
        # No jobs are submitted: check both array/selector chains and their barrier.
        with patch.dict('os.environ', {'SBATCH_ACCOUNT': 'test', 'MAX_PARALLEL': '2'}), \
                patch.object(run, 'make_plan', return_value={'tasks': [None]*25}), \
                patch.object(run, 'submit_job', side_effect=['101', '102', '103', '104', '105']) as submit, \
                patch.object(run, 'write'):
            run.pipeline(ROOT/'study.json', 0)
        arguments = [call.args[0] for call in submit.call_args_list]
        self.assertIn('--array=0-24%2', arguments[0])
        self.assertIn('--dependency=afterok:101', arguments[1])
        self.assertIn('--dependency=afterok:103', arguments[3])
        self.assertIn('--dependency=afterok:102:104', arguments[4])
        self.assertEqual(arguments[4][-2:], ['--step', '1'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
