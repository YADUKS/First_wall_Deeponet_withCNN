"""Activation grids -> (FNO: Fourier modes) -> learning-rate selection, validation only.

DeepONet cells: hidden depth x width of branch and trunk (tuning_layers x tuning_neurons).
FNO cells:      Fourier blocks x channel width (fno_tuning_blocks x fno_tuning_widths),
                then retained modes (fno_tuning_modes), then the same LR candidates.
Tuning always uses output_mode='temperature'; the flux_factored ablation reuses the
selected architecture and LR so that only the output parametrisation changes.
"""
from dataclasses import asdict, replace
import json
from pathlib import Path
import numpy as np
from src.data.design import file_digest
from src.analysis.metrics import write_rows
from src.activation_spec import GRID_ACTIVATIONS, grid_stage

STAGES = (*GRID_ACTIVATIONS, 'modes', 'lr')
FNO_FIELDS = ('fno_width', 'fno_blocks', 'fno_modes_y', 'fno_modes_x', 'fno_padding', 'fno_activation', 'fno_load_encoding')
DEEPONET_FIELDS = ('deeponet_activation', 'latent_dim')
FAIR_SETTINGS = ('epochs', 'batch_size', 'precision', 'point_chunk', 'grad_clip',
                 'early_stop_patience', 'scheduler_patience', 'scheduler_factor', 'train_size')


def tuning_dir(cfg):
    return cfg.study_dir / 'tuning' / f'N{cfg.tuning_size:04d}_per_family'


def winner_path(cfg, stage):
    return tuning_dir(cfg) / f'{cfg.operator}_{stage}_selected.json'


def selection(cfg, stage):
    path = winner_path(cfg, stage)
    if not path.exists():
        path = cfg.existing_output_path('study_results', 'tuning', f'N{cfg.tuning_size:04d}_per_family', path.name)
    if not path.exists():
        raise FileNotFoundError(f'Select tuning stage {stage} first: {path}')
    record = json.loads(path.read_text(encoding='utf-8'))
    if cfg.operator == 'fno' and record['fields'].get('fno_load_encoding', 'profile') != cfg.fno_load_encoding:
        raise ValueError('Tuning winner uses a different FNO input representation.')
    if record['dataset_sha256'] != file_digest(cfg.dataset_path):
        raise ValueError('Tuning winner belongs to a different dataset.')
    if stage in ('modes', 'lr') and tuple(record.get('tuning_activations', ())) != tuple(cfg.active_tuning_activations):
        raise ValueError('LR selection used a different activation list. Run the LR study and tune-select again.')
    return record


def best_grid(cfg):
    grids = [selection(cfg, grid_stage(name)) for name in cfg.active_tuning_activations]
    if any(g['training_settings'] != grids[0]['training_settings'] or g['seeds'] != grids[0]['seeds'] for g in grids):
        raise ValueError('Activation grids must use identical training budgets/settings and seeds.')
    if any(g['fields']['lr'] != grids[0]['fields']['lr'] for g in grids):
        raise ValueError('Activation grids must use the same initial learning rate.')
    return min(grids, key=lambda result: result['val_relative_l2'])


def cells(cfg, stage):
    if stage not in STAGES:
        raise ValueError(f'Tuning stage must be one of {STAGES}.')
    fno = cfg.operator == 'fno'
    if stage in GRID_ACTIVATIONS:
        activation = GRID_ACTIVATIONS[stage]
        if fno:
            return [{'label': f'B{blocks}_W{width}', 'layers': blocks, 'width': width,
                     'fields': {'fno_blocks': blocks, 'fno_width': width, 'fno_activation': activation,
                                'fno_load_encoding': cfg.fno_load_encoding,
                                'fno_modes_y': cfg.fno_modes_y, 'fno_modes_x': cfg.fno_modes_x,
                                'fno_padding': cfg.fno_padding, 'lr': cfg.lr}}
                    for blocks in cfg.fno_tuning_blocks for width in cfg.fno_tuning_widths]
        return [{'label': f'L{layers}_N{width}', 'layers': layers, 'width': width,
                 'fields': {'branch_hidden': [width]*layers, 'trunk_hidden': [width]*layers,
                            'latent_dim': 128, 'deeponet_activation': activation, 'lr': cfg.lr}}
                for layers in cfg.tuning_layers for width in cfg.tuning_neurons]
    if stage == 'modes':
        if not fno:
            raise ValueError('The modes stage exists for the FNO only.')
        from src.models.build import fno_modes_x
        best = best_grid(cfg)
        return [{'label': f'modes{m}x{fno_modes_x(m, cfg.Ny, cfg.Nx)}',
                 'fields': {**best['fields'], 'fno_modes_y': m, 'fno_modes_x': fno_modes_x(m, cfg.Ny, cfg.Nx)}}
                for m in cfg.fno_tuning_modes]
    best = selection(cfg, 'modes') if fno else best_grid(cfg)
    return [{'label': f'lr{rate:.0e}', 'fields': {**best['fields'], 'lr': rate}}
            for rate in cfg.tuning_learning_rates]


def cell_settings(cfg, stage, cell, seed):
    fields = dict(cell['fields'])
    for key in ('branch_hidden', 'trunk_hidden'):
        if key in fields:
            fields[key] = tuple(fields[key])
    namespace = stage if stage not in ('modes', 'lr') else stage+'_'+'_'.join(cfg.active_tuning_activations)
    return replace(cfg, **fields, train_size=cfg.tuning_size, training_seed=int(seed), output_mode='temperature',
                   run_name=f'tune_{cfg.operator}_N{cfg.tuning_size:04d}_{namespace}_{cell["label"]}_seed{seed}',
                   resume=False)


def check_existing(cfg, *, dataset_sha256=None):
    """A finished run can be skipped only when its data/settings still match."""
    path = Path(cfg.log_outdir) / 'training_summary.json'
    if not path.exists():
        return False
    summary = json.loads(path.read_text(encoding='utf-8'))
    if summary['dataset_sha256'] != (dataset_sha256 or file_digest(cfg.dataset_path)):
        raise ValueError('Existing run uses different data; choose a new run name.')
    saved = {'output_mode': 'temperature', 'fno_load_encoding': 'profile', **summary['settings']}
    architecture = FNO_FIELDS if cfg.operator == 'fno' else DEEPONET_FIELDS
    for name in (*FAIR_SETTINGS, 'operator', 'output_mode', 'lr', 'training_seed', *architecture):
        if saved[name] != getattr(cfg, name):
            raise ValueError(f'Existing run setting differs: {name}. Choose a new run name.')
    if cfg.operator == 'deeponet':
        for name in ('branch_hidden', 'trunk_hidden'):
            if list(saved[name]) != list(getattr(cfg, name)):
                raise ValueError(f'Existing run architecture differs: {name}.')
    if cfg.operator == 'fno':
        expected_channels = {'profile': 5, 'coefficients': 9}[cfg.fno_load_encoding]
        if summary['architecture']['input_channels'] != expected_channels:
            raise ValueError('Existing checkpoint used a different FNO input representation.')
    if not Path(cfg.model_path).is_file():
        raise FileNotFoundError('Finished run has no saved model.')
    return True


def run_cell(cfg):
    from .trainer import train_model
    from src.analysis.metrics import evaluate
    from src.analysis.benchmark import hardware_report
    finished = check_existing(cfg)
    if not finished:
        cfg.resume = (Path(cfg.checkpoint_outdir) / 'last_checkpoint.pt').exists() or Path(cfg.model_path).exists()
        train_model(cfg)
        (Path(cfg.log_outdir) / 'hardware.json').write_text(json.dumps(hardware_report(), indent=2))
    elif not (Path(cfg.outdir) / 'all_val_cases_grid_summary.json').exists():
        evaluate(cfg, split='val')
    else:
        print(f'Skipping completed run: {cfg.run_name}')


def run_stage(cfg, stage, seeds, index=None):
    if cfg.output_mode != 'temperature':
        raise ValueError('Tune with output_mode=temperature; the ablation reuses the selected model.')
    if stage in GRID_ACTIVATIONS and GRID_ACTIVATIONS[stage] not in cfg.active_tuning_activations:
        raise ValueError(f'{stage} ({GRID_ACTIVATIONS[stage]}) is not among the {cfg.operator} tuning activations '
                         f'{cfg.active_tuning_activations}.')
    stage_cells = cells(cfg, stage)
    if index is not None:
        if index < 0 or index >= len(stage_cells):
            raise ValueError(f'Cell index must lie in 0..{len(stage_cells)-1}.')
        stage_cells = [stage_cells[index]]
    for cell in stage_cells:
        for seed in seeds:
            run_cell(cell_settings(cfg, stage, cell, seed))


def select_stage(cfg, stage, seeds, *, make_plots=False):
    stage_cells, rows, means = cells(cfg, stage), [], []
    dataset_hash = file_digest(cfg.dataset_path)
    shared = None
    for index, cell in enumerate(stage_cells):
        values = []
        for seed in seeds:
            run = cell_settings(cfg, stage, cell, seed)
            summary_path = Path(run.log_outdir) / 'training_summary.json'
            metrics_path = Path(run.outdir) / 'all_val_cases_grid_summary.json'
            if not summary_path.exists() or not metrics_path.exists():
                raise FileNotFoundError(f'Cell not finished: {run.run_name}')
            summary = json.loads(summary_path.read_text())
            metrics = json.loads(metrics_path.read_text())
            check_existing(run, dataset_sha256=dataset_hash)
            if summary['dataset_sha256'] != dataset_hash or metrics['dataset_sha256'] != summary['dataset_sha256']:
                raise ValueError('Tuning cells use different data.')
            if metrics['checkpoint_sha256'] != file_digest(run.model_path):
                raise ValueError('Validation metrics are stale for a tuning checkpoint.')
            settings = {name: summary['settings'][name] for name in FAIR_SETTINGS}
            if shared is not None and settings != shared:
                raise ValueError('Tuning cells have different budgets/training settings.')
            shared = settings
            expected = cell['fields']
            for name, value in expected.items():
                actual = summary['settings'][name]
                if actual != value and not (isinstance(value, (list, tuple)) and list(actual) == list(value)):
                    raise ValueError(f'Tuning cell field mismatch: {name}')
            row = {'cell': index, 'label': cell['label'], 'seed': seed,
                   'parameters': summary['parameters'], 'best_epoch': summary['best_epoch'],
                   'val_relative_l2': metrics['mean_case_relative_l2'],
                   'val_rmse_K': metrics['global_point_weighted_rmse_K'], 'val_r2': metrics['global_r2']}
            rows.append(row)
            values.append(row)
        means.append({'cell': index, 'label': cell['label'], 'fields': cell['fields'],
                      **{key: float(np.mean([r[key] for r in values])) for key in ('val_relative_l2', 'val_rmse_K', 'val_r2')},
                      'val_relative_l2_sd': float(np.std([r['val_relative_l2'] for r in values], ddof=1)) if len(values)>1 else None})
    best = min(means, key=lambda row: row['val_relative_l2'])
    record = {**best, 'stage': stage, 'seeds': list(seeds), 'train_size_per_family': cfg.tuning_size,
              'dataset_sha256': dataset_hash, 'training_settings': shared,
              'criterion': 'lowest mean validation mean-case relative L2 (kelvin)',
              'test_used_for_selection': False, 'cells': means}
    if stage in ('modes', 'lr'):
        record['tuning_activations'] = list(cfg.active_tuning_activations)
    folder = tuning_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    write_rows(folder / f'{cfg.operator}_{stage}_cells.csv', rows)
    winner_path(cfg, stage).write_text(json.dumps(record, indent=2), encoding='utf-8')
    if make_plots:
        from src.analysis.report import plot_tuning
        plot_tuning(cfg, stage, record)
    print(json.dumps({k: v for k,v in record.items() if k != 'cells'}, indent=2))
    return record


def final_settings(cfg, seed, size=None, scaling=False, *, selected=None):
    if selected is None:
        selected = selection(cfg, 'lr')
    fields = dict(selected['fields'])
    for name in ('branch_hidden', 'trunk_hidden'):
        if name in fields:
            fields[name] = tuple(fields[name])
    size = int(size or cfg.train_size or max(cfg.scaling_sizes))
    kind = 'scale' if scaling else 'final'
    name = f'{kind}_{cfg.model_tag}_N{size:04d}_seed{seed}'
    return replace(cfg, **fields, train_size=size, training_seed=int(seed), run_name=name)
