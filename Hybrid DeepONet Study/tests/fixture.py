"""Generate tiny software reference fixtures, only inside verification/.

These are not production baselines. Reference training is available only in
this test helper; the production CLI trains the hybrid exclusively.
"""
from dataclasses import asdict
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run
from src.config import Settings
BASE = ROOT/'verification/reference'


def config():
    return Settings(data_root=str(BASE/'data'), baseline_root=str(BASE),
        auxiliary_root=str(BASE/'auxiliary'), device='cpu', cpu_threads=1,
        Nx=24, Ny=16, maxh=.002, order=1, curved_boundary_segments=24,
        training_cases_per_family=3, validation_cases_per_family=1, test_cases_per_family=1,
        tuning_size=1, train_size=2, scaling_sizes=(2,), study_seeds=(321,777),
        tuning_epochs=2, epochs=2, branch_hidden=(4,), trunk_hidden=(4,), latent_dim=8,
        fno_width=4, fno_blocks=1, fno_modes_y=2, fno_modes_x=3, fno_padding=2,
        batch_size=2, point_chunk=64, checkpoint_every=1, early_stop_patience=8,
        scheduler_patience=3, diagnostics_every=1)


def reference(model, seed):
    from unittest.mock import patch
    from src.training import trainer
    from src.analysis.metrics import evaluate
    from src.analysis.physical_evaluation import evaluate as physical
    from src.analysis.probes import export_run
    from src.analysis.benchmark import benchmark_model
    from src.models.build import build_model
    from src.models.siren_deeponet import SirenDeepONet
    from src.data.design import file_digest
    cfg = config()
    cfg.operator = 'fno' if model == 'fno' else 'deeponet'
    cfg.results_root = str(BASE/'experiments'/('FNO' if model == 'fno' else 'SIREN_DeepONet')/'outputs')
    cfg.run_name = f'scale_{model}_N0002_seed{seed}'
    cfg.training_seed = seed
    plan_path = BASE/f'{model}_final.json'
    if (Path(cfg.outdir)/'benchmarks/benchmark_summary.json').is_file() and plan_path.is_file():
        if any(row['training_seed'] == seed for row in run.read(plan_path)['tasks']):
            print(f'Reusing complete test reference: {model}, seed {seed}', flush=True)
            return
    def factory(c, ny, nx):
        if model == 'fno': return build_model(c, ny, nx)
        return SirenDeepONet(ny*nx+6, c.branch_hidden, c.trunk_hidden, c.latent_dim)
    if not Path(cfg.model_path).is_file():
        with patch.object(trainer, 'build_model', side_effect=factory): trainer.train_model(cfg)
    evaluate(cfg, split='test', cache_fields=True)
    physical(cfg, split='test', pairs=True)
    identity = dict(dataset_sha256=file_digest(cfg.dataset_path), checkpoint_sha256=file_digest(cfg.model_path))
    run.write(Path(cfg.outdir)/'physical_complete.json', identity)
    export_run(cfg, expected_count=2)
    benchmark_model(cfg, repeats=2, epoch_repeats=1)
    plan = run.read(plan_path) if plan_path.exists() else dict(protocol='siren_first_wall_v1',
        model=model, stage='final', dataset_sha256=identity['dataset_sha256'], tasks=[])
    plan['tasks'] = [r for r in plan['tasks'] if r['training_seed'] != seed]+[asdict(cfg)]
    run.write(plan_path, plan)


def main():
    mode = sys.argv[1]
    if mode == 'generate':
        from src.data.generate import generate
        generate(config())
    elif mode == 'reference': reference(sys.argv[2], int(sys.argv[3]))
    else:
        first = run.read(BASE/'siren_final.json')['tasks'][0]
        run.write(BASE/'siren_lr.winner.json', dict(protocol='siren_first_wall_v1', model='siren', stage='lr',
            dataset_sha256=run.read(BASE/'siren_final.json')['dataset_sha256'],
            test_used_for_selection=False, settings=first))
        run.write(ROOT/'verification/study.json', dict(baseline_root=str(BASE),
            fno_plan='fno_final.json', siren_plan='siren_final.json', siren_winner='siren_lr.winner.json',
            experiment_root='verification/experiments', auxiliary_root='verification/auxiliary',
            device='cpu', cpu_threads=1, trunk_first_omegas=[5.,10.], trunk_hidden_omega=30.,
            learning_rates=[3e-5,1e-4], diagnostics_every=1, expected_final_cases=4,
            expected_tuning_cases=2, expected_seeds=[321,777]))


if __name__ == '__main__':
    main()
