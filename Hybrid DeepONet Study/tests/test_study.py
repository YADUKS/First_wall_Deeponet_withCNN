"""Focused hybrid architecture, gradient, source and submission regressions."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import run
from src.config import Settings
from src.models.build import build_model, model_from_checkpoint
from src.models.deeponet import dense_network
from src.models.siren_deeponet import SineLayer


class HybridChecks(unittest.TestCase):
    def test_hybrid_structure_and_initialisation(self):
        cfg = Settings()
        torch.manual_seed(123)
        model = build_model(cfg, 96, 128)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 253877)
        self.assertIsInstance(model.branch[1], torch.nn.GELU)
        self.assertFalse(any(isinstance(m, SineLayer) for m in model.branch.modules()))
        self.assertIsInstance(model.trunk[0], SineLayer)
        self.assertIsInstance(model.branch[-1], torch.nn.Linear)
        self.assertIsInstance(model.trunk[-1], torch.nn.Linear)
        torch.manual_seed(123)
        expected = dense_network([12294, 20, 20, 20, 20, 128], 'gelu')
        for name, parameter in expected.state_dict().items():
            self.assertTrue(torch.equal(parameter, model.branch.state_dict()[name]))

    def test_checkpoint_and_chunk_gradients(self):
        cfg = Settings(branch_hidden=(8, 8), trunk_hidden=(8, 8), latent_dim=5,
                       siren_trunk_first_omega=10.)
        torch.manual_seed(123)
        model = build_model(cfg, 12, 16)
        clone = model_from_checkpoint(dict(model_kind='deeponet', architecture=model.architecture))
        clone.load_state_dict(model.state_dict())
        branch, trunk, target = torch.randn(2, 198), torch.randn(2, 37, 3), torch.rand(2, 37)
        self.assertTrue(torch.equal(model(branch, trunk), clone(branch, trunk)))
        model(branch, trunk).sub(target).square().mean().backward()
        features = clone.branch(branch)
        for start in range(0, 37, 11):
            stop = min(start+11, 37)
            delta = clone.forward_from_branch(features, trunk[:, start:stop])-target[:, start:stop]
            (delta.square().sum()/target.numel()).backward(retain_graph=stop < 37)
        for original, chunked in zip(model.parameters(), clone.parameters()):
            torch.testing.assert_close(original.grad, chunked.grad, rtol=2e-5, atol=2e-7)

    def test_production_grid(self):
        config = run.read(ROOT/'study.json')
        self.assertEqual(config['trunk_first_omegas'], [5., 10., 20., 30.])
        self.assertEqual(config['learning_rates'], [3e-5, 1e-4, 3e-4])
        self.assertEqual(len(config['trunk_first_omegas'])*len(config['learning_rates']), 12)
        self.assertEqual(Settings().scaling_sizes, (400,))
        self.assertEqual(Settings().tuning_size, 200)
        self.assertEqual(Settings().study_seeds, (321, 777, 2026, 31415, 27182))
        self.assertEqual(Settings().case_tag, 'first_wall_631869f3694f')

    def test_diagnostics_do_not_change_training(self):
        from src.training.runtime import train_epoch
        cfg = Settings(Nx=8, Ny=8, branch_hidden=(4,), trunk_hidden=(4,), latent_dim=5,
                       point_chunk=17, device='cpu', cpu_threads=1)
        torch.manual_seed(123)
        left = build_model(cfg, 8, 8)
        right = copy.deepcopy(left)
        batch = [(torch.randn(2,64), torch.ones(2,64), torch.rand(2,64), torch.randn(2,6))]
        xy = torch.rand(64,2)
        norm = dict(sdf_mean=0., sdf_std=1., operating_mean=[0.]*6, operating_std=[1.]*6)
        optimizers = [torch.optim.Adam(m.parameters(),lr=1e-4) for m in (left,right)]
        loss_left = train_epoch(left,batch,xy,optimizers[0],cfg,norm,torch.device('cpu'))
        diagnostics = {}
        loss_right = train_epoch(right,batch,xy,optimizers[1],cfg,norm,torch.device('cpu'),diagnostics)
        self.assertEqual(loss_left,loss_right)
        for name, value in left.state_dict().items():
            self.assertTrue(torch.equal(value,right.state_dict()[name]))
        self.assertIn('branch_gradient_rms',diagnostics)
        self.assertIn('trunk_feature_rms',diagnostics)

    def test_original_data_and_physics_sources(self):
        source = ROOT.parent/'Siren Study'
        for folder in ('data', 'fem'):
            for file in (source/'src'/folder).glob('*.py'):
                if file.name != 'process_solver.py':
                    self.assertEqual(file.read_bytes(), (ROOT/'src'/folder/file.name).read_bytes())

    def test_write_guard_and_dependency_chain(self):
        with self.assertRaises(ValueError):
            run.local_path(ROOT.parent/'Siren Study/outputs/never_write.json')
        with patch.dict('os.environ', {'SBATCH_ACCOUNT': 'test', 'MAX_PARALLEL': '3'}), \
                patch('src.baselines.prepare'), patch.object(run, 'make_plan', return_value={'tasks':[None]*12}), \
                patch.object(run, 'submit_job', side_effect=['101','102','103']) as submit, patch.object(run, 'write'):
            run.pipeline(ROOT/'study.json', 0)
        arguments = [call.args[0] for call in submit.call_args_list]
        self.assertIn('--array=0-11%3', arguments[0])
        self.assertIn('--dependency=afterok:101', arguments[1])
        self.assertIn('--dependency=afterok:102', arguments[2])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
