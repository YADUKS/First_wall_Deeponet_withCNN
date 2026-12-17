"""Bind completed SIREN/FNO runs and their shared dataset as read-only inputs."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np
from src.config import Settings
from src.data.design import file_digest
from src.data.dataset import load_bundle

SOURCE_PROTOCOL = 'siren_first_wall_v1'


def source_file(root, relative):
    path = (Path(root)/relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f'Baseline input escapes its declared root: {path}')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def reference_settings(row, root, model):
    """Relocate saved cluster paths; this object only locates reference artifacts."""
    root = Path(root).resolve()
    output = Path(row['results_root']).resolve()
    if not output.is_relative_to(root) or not output.exists():
        output = root/'experiments'/('FNO' if model == 'fno' else 'SIREN_DeepONet')/'outputs'
    data = Path(row['data_root']).resolve()
    if not data.is_relative_to(root) or not data.exists():
        data = root/'data'
    # The original activation remains recorded in its untouched training summary.
    return Settings(**{**row, 'data_root': str(data), 'results_root': str(output),
        'baseline_root': str(root), 'deeponet_activation': 'gelu', 'tuning_activations': ['gelu']})


def normalization(data, cfg):
    sdf = data['sdf'][data['train_idx']]
    return dict(T_min=float(data['T_min'][0]), T_max=float(data['T_max'][0]),
        sdf_mean=float(sdf.mean()), sdf_std=max(float(sdf.std()), 1e-8),
        operating_mean=data['operating_mean'].tolist(), operating_std=data['operating_std'].tolist(),
        T_inf=float(cfg.T_inf), q_ref=float(cfg.reference_heat_flux or data['operating_mean'][1]))


def validate_reference(plan, model, root, digest, snapshots):
    from run import read
    if plan.get('protocol') != SOURCE_PROTOCOL or plan['model'] != model or plan['stage'] != 'final':
        raise ValueError(f'Expected the completed {model} final plan from Siren Study.')
    if plan['dataset_sha256'] != digest:
        raise ValueError('Baseline plans use different datasets.')
    records = []
    for row in plan['tasks']:
        cfg = reference_settings(row, root, model)
        folder = Path(cfg.outdir)
        paths = [Path(cfg.log_outdir)/'training_summary.json',
            folder/'all_test_cases_grid_summary.json', folder/'all_test_cases_grid_metrics.csv',
            folder/'test_physical_metrics.csv', folder/'test_response_metrics.csv',
            folder/'physical_complete.json', folder/'probes/test/complete.json',
            folder/'benchmarks/benchmark_summary.json', Path(cfg.log_outdir)/'loss_history.csv',
            Path(cfg.log_outdir)/'epoch_timing.csv']
        for path in paths:
            if not path.is_relative_to(root) or not path.is_file():
                raise FileNotFoundError(f'Incomplete read-only baseline: {path}')
            snapshots[str(path.relative_to(root))] = file_digest(path)
        summary, grid, marker, probes, bench = (read(paths[i]) for i in (0, 1, 5, 6, 7))
        if any(item['dataset_sha256'] != digest for item in (summary, grid, marker, probes)):
            raise ValueError('Baseline dataset provenance mismatch.')
        if any(item['checkpoint_sha256'] != grid['checkpoint_sha256'] for item in (marker, probes, bench)):
            raise ValueError('Baseline prediction/physical/probe/benchmark checkpoints differ.')
        if summary['test_used_for_selection'] or grid['test_used_for_selection']:
            raise ValueError('A baseline reports using test data for selection.')
        if summary['seed'] != cfg.training_seed or summary['train_cases'] != 2*cfg.train_size:
            raise ValueError('Baseline seed/training size does not match its plan.')
        architecture = summary['architecture']
        if model == 'siren' and architecture.get('branch_type') != 'siren':
            raise ValueError('Expected the original all-SIREN reference.')
        if model == 'fno' and (architecture['input_channels'] != 9 or architecture['activation'] != 'gelu'):
            raise ValueError('Expected the completed coefficient-input GELU FNO.')
        for cid in grid['case_ids']:
            for path in (folder/'predictions/test'/f'case_{cid:06d}.npz',
                         folder/'probes/test'/f'case_{cid:06d}.npz'):
                if not path.is_file():
                    raise FileNotFoundError(f'Missing baseline field/probe: {path}')
        records.append((cfg, summary, grid))
    return records


def prepare(config, target):
    from run import ROOT, PROTOCOL, read, write, local_path
    control = read(config)
    root = Path(control['baseline_root']).resolve()
    if root == ROOT or root.is_relative_to(ROOT/'experiments'):
        raise ValueError('Declare a separate read-only baseline root.')
    paths = {model: source_file(root, control[f'{model}_plan']) for model in ('siren', 'fno')}
    winner_path = source_file(root, control['siren_winner'])
    plans = {model: read(path) for model, path in paths.items()}
    winner = read(winner_path)
    digest = plans['fno']['dataset_sha256']
    if (winner.get('protocol') != SOURCE_PROTOCOL or winner['model'] != 'siren'
            or winner['stage'] != 'lr' or winner['dataset_sha256'] != digest
            or winner['test_used_for_selection']):
        raise ValueError('The architecture source must be the validated SIREN LR winner.')
    snapshots = {str(p.relative_to(root)): file_digest(p) for p in [*paths.values(), winner_path]}
    references = {m: validate_reference(plans[m], m, root, digest, snapshots) for m in plans}
    first = references['fno'][0][0]
    expected_cases = int(control.get('expected_final_cases', 800))
    expected_tuning = int(control.get('expected_tuning_cases', 400))
    expected_seeds = set(control.get('expected_seeds', [321, 777, 2026, 31415, 27182]))
    for model, records in references.items():
        if {cfg.training_seed for cfg, _, _ in records} != expected_seeds or len(records) != len(expected_seeds):
            raise ValueError(f'{model} does not have the expected distinct final seeds.')
        if any(2*cfg.train_size != expected_cases or 2*cfg.tuning_size != expected_tuning for cfg, _, _ in records):
            raise ValueError('Reference training/tuning sizes differ from this controlled study.')
    if file_digest(first.dataset_path) != digest:
        raise ValueError('The source dataset has changed or the wrong dataset was relocated.')
    values = asdict(first)
    values.update(operator='deeponet', deeponet_activation='gelu', tuning_activations=['gelu'],
        baseline_root=str(root), auxiliary_root=str(local_path(control.get('auxiliary_root', 'data'))),
        results_root=str(local_path(control.get('experiment_root', 'experiments'))/'Hybrid_DeepONet/outputs'),
        device=control.get('device', 'cuda'), cpu_threads=control.get('cpu_threads', 4),
        diagnostics_every=control.get('diagnostics_every', 20), run_name='', train_size=0, resume=False,
        branch_hidden=winner['settings']['branch_hidden'], trunk_hidden=winner['settings']['trunk_hidden'],
        latent_dim=winner['settings']['latent_dim'], study_seeds=sorted(expected_seeds),
        siren_trunk_hidden_omega=float(control.get('trunk_hidden_omega', 30.)))
    # Preserve the original group's seed order, not numeric sorting.
    values['study_seeds'] = [row['training_seed'] for row in plans['fno']['tasks']]
    cfg = Settings(**values)
    if any(Path(getattr(cfg, field)).resolve().is_relative_to(root) for field in ('results_root', 'auxiliary_root')):
        raise ValueError('New outputs/caches must not be placed inside the read-only baseline root.')
    data = load_bundle(replace(cfg, train_size=expected_cases//2))
    norm = normalization(data, cfg)
    for model, records in references.items():
        for ref_cfg, summary, grid in records:
            if ref_cfg.physics != cfg.physics or grid['case_ids'] != data['test_idx'].tolist():
                raise ValueError('Reference physics or held-out cases differ.')
            for key, value in norm.items():
                if not np.allclose(summary['normalization'][key], value, rtol=1e-12, atol=1e-12):
                    raise ValueError(f'Reference normalisation differs: {key}')
            if model == 'siren':
                for key in ('branch_hidden', 'trunk_hidden', 'latent_dim'):
                    if json.dumps(summary['settings'][key]) != json.dumps(values[key]):
                        raise ValueError('SIREN final architecture differs from its saved tuning winner.')
    for name in ('trunk_first_omegas', 'learning_rates'):
        candidates = control[name]
        if not candidates or len(set(candidates)) != len(candidates) or any(not np.isfinite(v) or v <= 0 for v in candidates):
            raise ValueError(f'{name} needs distinct finite positive candidates.')
    binding = dict(protocol=PROTOCOL, baseline_root=str(root), source_plans={m: str(paths[m].relative_to(root)) for m in paths},
        source_winner=str(winner_path.relative_to(root)), dataset_sha256=digest,
        source_files_sha256=snapshots, template=asdict(cfg), final_normalization=norm,
        final_train_indices=data['train_idx'].tolist(), val_indices=data['val_idx'].tolist(),
        test_indices=data['test_idx'].tolist(), control=control)
    binding = json.loads(json.dumps(binding))
    target = local_path(target)
    if target.exists() and read(target) != binding:
        raise FileExistsError('Binding differs; use a new study/output namespace.')
    if not target.exists():
        write(target, binding)
    print(f'Bound unchanged dataset and baselines: {digest}', flush=True)
    return binding


def verify(binding, include_dataset=True):
    from run import PROTOCOL
    if binding.get('protocol') != PROTOCOL:
        raise ValueError('Not a hybrid-study binding.')
    root = Path(binding['baseline_root']).resolve()
    for relative, digest in binding['source_files_sha256'].items():
        if file_digest(source_file(root, relative)) != digest:
            raise ValueError(f'Read-only baseline changed: {relative}')
    if include_dataset and file_digest(Settings(**binding['template']).dataset_path) != binding['dataset_sha256']:
        raise ValueError('Read-only source dataset changed.')
