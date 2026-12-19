"""Sequential grid, frozen winners and independent-plan regressions."""
import copy
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run
import staged_run as staged
from src.config import Settings
from src.data.design import file_digest


class StagedChecks(unittest.TestCase):
    def binding(self):
        return dict(template=asdict(Settings(results_root=str(ROOT/'staged/experiments/Hybrid_DeepONet/outputs'))),
                    control=run.read(ROOT/'staged_study.json'),dataset_sha256='fixture')

    def test_production_counts_and_frozen_settings(self):
        binding=self.binding();architecture=staged.tasks(binding,'architecture')
        self.assertEqual(len(architecture),25)
        self.assertEqual({len(r['branch_hidden']) for r in architecture},{2,4,6,8,10})
        self.assertEqual({r['branch_hidden'][0] for r in architecture},{10,20,40,80,160})
        for row in architecture:
            self.assertEqual(row['branch_hidden'],row['trunk_hidden'])
            self.assertEqual(row['lr'],3e-5)
            self.assertEqual(row['siren_trunk_first_omega'],30.)
            self.assertEqual(row['siren_trunk_hidden_omega'],30.)
            self.assertEqual(row['latent_dim'],128)
            self.assertEqual(row['training_seed'],123)
            self.assertEqual(row['train_size'],200)
            self.assertEqual(row['epochs'],5000)
        selected=dict(layers=6,neurons=80,trunk_first_omega=30.,lr=3e-5)
        frequency=staged.tasks(binding,'frequency',selected)
        self.assertEqual(len(frequency),4)
        self.assertEqual({r['siren_trunk_first_omega'] for r in frequency},{5.,10.,20.,30.})
        self.assertTrue(all(r['branch_hidden']==[80]*6 and r['lr']==3e-5 for r in frequency))
        selected['trunk_first_omega']=10.
        learning=staged.tasks(binding,'lr',selected)
        self.assertEqual({r['lr'] for r in learning},{1e-5,3e-5,1e-4,3e-4})
        self.assertTrue(all(r['branch_hidden']==[80]*6 and r['siren_trunk_first_omega']==10. for r in learning))
        selected['lr']=1e-5
        final=staged.tasks(binding,'final',selected)
        self.assertEqual([r['training_seed'] for r in final],[321,777,2026,31415,27182])
        self.assertTrue(all(r['train_size']==400 and r['lr']==1e-5 and r['siren_trunk_first_omega']==10. for r in final))
        rows=architecture+frequency+learning+final
        self.assertEqual(len(rows),38)
        self.assertEqual(len({r['run_name'] for r in rows}),38)
        joint_names={r['run_name'] for r in run.tasks(binding,'tune')}
        self.assertFalse(joint_names.intersection(r['run_name'] for r in rows))
        self.assertTrue(all(Path(r['results_root']).is_relative_to(ROOT/'staged') for r in rows))

    def test_wrong_mode_and_initial_constants_rejected(self):
        binding=self.binding()
        with patch.object(run,'load_binding',return_value=binding):
            self.assertEqual(staged.load_binding('fixture'),binding)
            for key,value in (('search_mode','joint'),('architecture_lr',2.),('architecture_omega',40.)):
                invalid=copy.deepcopy(binding);invalid['control'][key]=value
                with patch.object(run,'load_binding',return_value=invalid):
                    with self.assertRaises(ValueError):staged.load_binding('fixture')

    def test_missing_preceding_winner_rejected(self):
        for stage in ('frequency','lr','final'):
            with self.assertRaises(ValueError):staged.tasks(self.binding(),stage)

    def test_plan_parent_hash_namespace_and_immutability(self):
        base=ROOT/'verification';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temp:
            folder=Path(temp);self.assertTrue(folder.resolve().is_relative_to(ROOT))
            binding=self.binding();bound=folder/'binding.json';run.write(bound,binding)
            architecture=folder/'architecture.json';frequency=folder/'frequency.json'
            winner=folder/'architecture.winner.json'
            with patch.object(staged,'load_binding',return_value=binding):
                plan=staged.make_plan(bound,'architecture',architecture)
                self.assertEqual(staged.load_plan(architecture),plan)
                with self.assertRaises(ValueError):staged.make_plan(bound,'frequency',frequency)
                selected=dict(protocol=staged.PROTOCOL,search_mode='staged',stage='architecture',
                    binding_sha256=file_digest(bound),dataset_sha256='fixture',test_used_for_selection=False,
                    plan_sha256=file_digest(architecture),layers=4,neurons=20,trunk_first_omega=30.,lr=3e-5)
                run.write(winner,selected)
                staged.make_plan(bound,'frequency',frequency,winner)
                staged.load_plan(frequency)
                with self.assertRaises(ValueError):staged.make_plan(bound,'lr',folder/'lr.json',winner)
                selected['lr']=1e-5;run.write(winner,selected)
                with self.assertRaisesRegex(ValueError,'winner changed'):staged.load_plan(frequency)
                with self.assertRaises(FileExistsError):staged.make_plan(bound,'frequency',frequency,winner)
                edited=copy.deepcopy(plan);edited['tasks'][0]['lr']=1e-4;run.write(architecture,edited)
                with self.assertRaisesRegex(ValueError,'task changed'):staged.load_plan(architecture)
                run.write(architecture,plan)
                with self.assertRaises(ValueError):staged.select(architecture,folder/'rejected.winner.json')
            with self.assertRaises(ValueError):run.load_plan(architecture)
            joint=folder/'joint.json';run.write(joint,dict(protocol=run.PROTOCOL,stage='tune'))
            with self.assertRaises(ValueError):staged.load_plan(joint)


if __name__=='__main__':unittest.main()
