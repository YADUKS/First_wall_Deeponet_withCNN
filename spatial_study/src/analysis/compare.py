"""DeepONet vs FNO (and their flux-factored ablations) on identical data, splits and seeds.

Reads only finished scaling runs (train-scaling) and their saved evaluations; no
training, no model selection. Outputs under reports/<case-tag>/operator_comparison/:

  accuracy.csv            per model, size, seed and split (test / ood): relative L2, RMSE,
                          peak-temperature error, best epoch, wall time
  accuracy_summary.csv    seed mean and sample SD of the above
  convergence.csv         epochs and synchronized training seconds until the validation
                          RMSE first reaches each threshold (Kelvin), per run
  paired_cases.csv        per held-out case: seed-averaged RMSE of each model, and the
                          paired difference against DeepONet (when its runs are present)
                          and of each q-factored ablation against its base model, with
                          bootstrap 95% CIs

Works for any subset of the four models (e.g. FNO only). DeepONet runs trained
elsewhere are used when their checkpoints/, logs/, study_results/ folders (same
case-tag) are copied into this outputs/ tree and were trained on the identical
dataset.npz; a different dataset file is refused.
  scaling_<split>.png/pdf, convergence_N<size>.png/pdf
"""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .metrics import write_rows, save_figure
from .report import report_dir, read_rows

MODELS = (('deeponet', 'temperature'), ('fno', 'temperature'),
          ('deeponet', 'flux_factored'), ('fno', 'flux_factored'))
LABELS = {'deeponet': 'DeepONet', 'fno': 'FNO', 'deeponet_qf': 'DeepONet (q-factored)',
          'fno_qf': 'FNO (q-factored)'}


def _model_cfg(cfg, operator, mode):
    return replace(cfg, operator=operator, output_mode=mode)


def _available(cfg, sizes, seeds):
    """Models whose every size/seed run has saved test and OOD evaluations."""
    from src.training.tuning import final_settings, selection
    found = []
    for operator, mode in MODELS:
        model = _model_cfg(cfg, operator, mode)
        try:
            selected = selection(model, 'lr')
        except FileNotFoundError:
            continue
        runs = [final_settings(model, seed, size, scaling=True, selected=selected)
                for size in sizes for seed in seeds]
        if all((Path(r.outdir)/f'all_{split}_cases_grid_summary.json').exists()
               for r in runs for split in model.held_out_splits):
            found.append((model, runs))
        elif mode == 'temperature':
            print(f'Skipping {model.model_tag}: unfinished scaling runs.', flush=True)
    if not found:
        raise FileNotFoundError('No model has a finished scaling study (tune-select lr + train-scaling).')
    hashes = {}
    for model, runs in found:
        for run in runs:
            summary = json.loads((Path(run.log_outdir)/'training_summary.json').read_text())
            hashes.setdefault(summary['dataset_sha256'], set()).add(model.model_tag)
    if len(hashes) > 1:
        raise ValueError('Models were trained on different dataset.npz files '
                         f'({ {k[:12]: sorted(v) for k, v in hashes.items()} }). '
                         'Imported DeepONet runs must use the identical dataset file.')
    return found


def _thresholds_reached(run, thresholds):
    summary = json.loads((Path(run.log_outdir)/'training_summary.json').read_text())
    span = summary['normalization']['T_max']-summary['normalization']['T_min']
    timing = np.atleast_1d(np.genfromtxt(Path(run.log_outdir)/'epoch_timing.csv', delimiter=',', names=True))
    rmse = np.sqrt(timing['val_point_weighted_mse'])*span
    row = {'best_epoch': summary['best_epoch'], 'epochs_completed': summary['epochs_completed'],
           'best_val_rmse_K': summary['best_val_rmse_K'], 'training_s': float(timing['elapsed_training_s'][-1]),
           'training_s_to_best': float(timing['elapsed_training_s'][summary['best_epoch']-1]),
           'seconds_per_epoch': float(timing['elapsed_training_s'][-1]/len(timing)),
           'parameters': summary['parameters']}
    for threshold in thresholds:
        hit = np.flatnonzero(rmse <= threshold)
        row[f'epochs_to_{threshold:g}K'] = int(timing['epoch'][hit[0]]) if hit.size else None
        row[f'seconds_to_{threshold:g}K'] = float(timing['elapsed_training_s'][hit[0]]) if hit.size else None
    return row, timing['epoch'], timing['elapsed_training_s'], rmse


def _bootstrap_ci(values, rng, draws=10000):
    means = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def compare_operators(cfg, sizes, seeds, thresholds=(5., 2., 1., .5), curve_size=None):
    import matplotlib.pyplot as plt
    folder = report_dir(cfg)/'operator_comparison'
    available = _available(cfg, sizes, seeds)
    rows, convergence, curves = [], [], {}
    curve_size = curve_size or max(sizes)
    for model, runs in available:
        for run in runs:
            reached, epochs, seconds, rmse = _thresholds_reached(run, thresholds)
            convergence.append({'model': model.model_tag, 'size_per_family': run.train_size,
                                'seed': run.training_seed, **reached})
            if run.train_size == curve_size:
                curves.setdefault(model.model_tag, []).append((epochs, seconds, rmse))
            for split in cfg.held_out_splits:
                summary = json.loads((Path(run.outdir)/f'all_{split}_cases_grid_summary.json').read_text())
                rows.append({'model': model.model_tag, 'split': split, 'size_per_family': run.train_size,
                             'seed': run.training_seed,
                             'mean_case_relative_l2': summary['mean_case_relative_l2'],
                             'mean_case_temperature_rise_relative_l2': summary['mean_case_temperature_rise_relative_l2'],
                             'mean_case_rmse_K': summary['mean_case_rmse_K'],
                             'mean_max_temperature_error_K': summary['mean_max_temperature_error_K'],
                             'global_r2': summary['global_r2']})
    write_rows(folder/'accuracy.csv', rows)
    write_rows(folder/'convergence.csv', convergence)

    # SEED MEAN AND SAMPLE SD
    summary_rows = []
    metrics = ('mean_case_relative_l2', 'mean_case_rmse_K', 'mean_max_temperature_error_K')
    for model, _ in available:
        for split in cfg.held_out_splits:
            for size in sizes:
                group = [r for r in rows if r['model'] == model.model_tag and r['split'] == split
                         and r['size_per_family'] == size]
                conv = [r for r in convergence if r['model'] == model.model_tag and r['size_per_family'] == size]
                entry = {'model': model.model_tag, 'split': split, 'size_per_family': size, 'seeds': len(group)}
                for key in metrics:
                    values = [r[key] for r in group]
                    entry[key+'_mean'] = float(np.mean(values))
                    entry[key+'_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                for key in ('best_epoch', 'training_s', 'seconds_per_epoch'):
                    entry[key+'_mean'] = float(np.mean([r[key] for r in conv]))
                summary_rows.append(entry)
    write_rows(folder/'accuracy_summary.csv', summary_rows)

    # PAIRED PER-CASE COMPARISON AGAINST DEEPONET (seed-averaged case RMSE)
    rng = np.random.default_rng(2026)
    paired = []
    for split in cfg.held_out_splits:
        for size in sizes:
            per_model = {}
            for model, runs in available:
                tables = [read_rows(Path(r.outdir)/f'all_{split}_cases_grid_metrics.csv')
                          for r in runs if r.train_size == size]
                ids = [row['case_id'] for row in tables[0]]
                if any([row['case_id'] for row in t] != ids for t in tables):
                    raise ValueError('Runs were evaluated on different held-out cases.')
                per_model[model.model_tag] = (ids, np.mean([[float(row['rmse_K']) for row in t] for t in tables], axis=0))
            # PAIRS: every model against DeepONet when present; each ablation against its base model
            pairs = [(tag, 'deeponet') for tag in per_model if tag != 'deeponet' and 'deeponet' in per_model]
            pairs += [(tag+'_qf', tag) for tag in ('deeponet', 'fno')
                      if tag in per_model and tag+'_qf' in per_model and (tag+'_qf', tag) not in pairs]
            for tag, reference_tag in pairs:
                ids, reference = per_model[reference_tag]
                other_ids, values = per_model[tag]
                if other_ids != ids:
                    raise ValueError('Models were evaluated on different held-out cases.')
                difference = values-reference
                low, high = _bootstrap_ci(difference, rng)
                paired.append({'split': split, 'size_per_family': size, 'model': tag, 'reference': reference_tag,
                               'cases': len(ids), 'mean_rmse_K': float(values.mean()),
                               'reference_mean_rmse_K': float(reference.mean()),
                               'mean_difference_K': float(difference.mean()), 'ci95_low_K': low, 'ci95_high_K': high,
                               'cases_better_than_reference': int(np.sum(difference < 0))})
    if paired:
        write_rows(folder/'paired_cases.csv', paired)

    # FIGURES: SCALING (TEST AND OOD) AND VALIDATION CONVERGENCE
    for split in cfg.held_out_splits:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
        for ax, key, label in zip(axes, ('mean_case_relative_l2', 'mean_case_rmse_K'),
                                  ('Mean-case relative L2 (Kelvin)', 'Mean-case RMSE [K]')):
            for model, _ in available:
                group = [r for r in summary_rows if r['model'] == model.model_tag and r['split'] == split]
                ax.errorbar(sizes, [r[key+'_mean'] for r in group], yerr=[r[key+'_sd'] or 0 for r in group],
                            fmt='o-', capsize=3, label=LABELS[model.model_tag])
            ax.set(xscale='log', yscale='log', xlabel='Training cases per family', ylabel=label,
                   title='ID test' if split == 'test' else 'Two-hole OOD')
            ax.legend(fontsize=8)
        save_figure(cfg, fig, folder/f'scaling_{split}')
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for index, (tag, runs) in enumerate(curves.items()):
        for run_index, (epochs, seconds, rmse) in enumerate(runs):
            label = LABELS[tag] if run_index == 0 else None
            axes[0].semilogy(epochs, rmse, color=f'C{index}', alpha=.7, lw=1, label=label)
            axes[1].semilogy(seconds, rmse, color=f'C{index}', alpha=.7, lw=1, label=label)
    axes[0].set(xlabel='Epoch', ylabel='Validation RMSE [K]')
    axes[1].set(xlabel='Training wall time [s]', ylabel='Validation RMSE [K]')
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle(f'{curve_size} training cases per family, all seeds')
    save_figure(cfg, fig, folder/f'convergence_N{curve_size:04d}')
    plt.close(fig)
    print(f'Operator comparison written to {folder}', flush=True)
    return folder


def collect_figures(cfg, models=('fno', 'fno_qf'), name=None):
    """Copy every report table and figure of the given models into ONE folder:
    outputs/<name or results_<models>>/<case-tag>/ (sub-paths kept), plus index.txt."""
    import shutil
    root = cfg.output_root
    dest = root/(name or f"results_{'_'.join(models)}")/cfg.case_tag
    sources = []
    reports = root/'reports'/cfg.case_tag
    for tag in models:
        if tag == 'deeponet':   # DeepONet reports live in the report root itself
            sources += [reports/n for n in ('dataset_size_study', 'seed_variability_study',
                                            'activation_comparison', 'test_extremes')]
        else:
            sources.append(reports/tag)                   # scaling, seeds, activations, extremes
    sources.append(reports/'operator_comparison')
    tuning = reports/'tuning'
    operators = {tag.split('_')[0] for tag in models}
    if tuning.is_dir():
        sources += [p for p in tuning.iterdir() if p.name.split('_')[0] in operators]
    results = root/'study_results'/cfg.case_tag
    if results.is_dir():
        for tag in models:
            sources += sorted(results.glob(f'scale_{tag}_N*'))
        sources += [p for p in (results/'tuning').rglob('*') if p.name.split('_')[0] in operators] \
            if (results/'tuning').is_dir() else []
    copied = []
    for source in sources:
        files = [source] if source.is_file() else (sorted(source.rglob('*')) if source.is_dir() else [])
        for file in files:
            if file.is_file() and file.suffix in ('.png', '.pdf', '.csv', '.json'):
                target = dest/file.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file, target)
                copied.append(target.relative_to(dest).as_posix())
    if not copied:
        raise FileNotFoundError('No reports found to collect; run the report stages first.')
    (dest/'index.txt').write_text('\n'.join(sorted(copied))+'\n')
    print(f'Collected {len(copied)} files into {dest}', flush=True)
    return dest
