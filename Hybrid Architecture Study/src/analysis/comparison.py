"""Two-model, one-size, matched-seed comparison; plotting needs no Torch/FEM/weights."""
import csv
import json
from pathlib import Path
import numpy as np

from src.config import Settings
from src.analysis.metrics import write_rows
from src.fem.geometry import case_boundaries

LABEL = {'hybrid': 'GELU-SIREN DeepONet', 'fno': 'FNO'}
COLOR = {'hybrid': '#229954', 'fno': '#d35400'}


def table(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def mean(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) not in (None, '', 'None')]
    return float(np.mean(values)) if values else None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(figure, path):
    import matplotlib.pyplot as plt
    figure.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight')
    figure.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(figure)


def load_results(hybrid_plan, binding, results_prefix=None):
    from run import ROOT, PROTOCOL, read
    from src.baselines import SOURCE_PROTOCOL, reference_settings
    root = Path(binding['baseline_root']).resolve()
    plans = {'hybrid': read(hybrid_plan), **{m: read(root/p) for m,p in binding['source_plans'].items()}}
    require(len({p['dataset_sha256'] for p in plans.values()}) == 1, 'Models use different datasets.')
    sizes, seeds, results, accuracy, cases = {}, {}, {}, [], []
    for model, plan in plans.items():
        require(plan.get('protocol') == (PROTOCOL if model == 'hybrid' else SOURCE_PROTOCOL) and plan['stage'] == 'final'
                and (model == 'hybrid' or plan['model'] == model), 'Expected matching completed final plans.')
        sizes[model] = {row['train_size'] for row in plan['tasks']}
        seeds[model] = [row['training_seed'] for row in plan['tasks']]
        require(len(set(seeds[model])) == len(seeds[model]), 'Duplicate final seeds.')
        for row in plan['tasks']:
            if model == 'hybrid':
                saved_root = Path(row['results_root']).resolve()
                output = saved_root if saved_root.is_relative_to(ROOT) and saved_root.exists() else ROOT/(results_prefix or 'experiments/Hybrid_DeepONet/outputs')
                cfg = Settings(**{**row, 'results_root':str(output)})
            else:
                cfg = reference_settings(row, root, model)
            folder, logs = Path(cfg.outdir), Path(cfg.log_outdir)
            summary = read(logs/'training_summary.json')
            grid = read(folder/'all_test_cases_grid_summary.json')
            physical = table(folder/'test_physical_metrics.csv')
            response = table(folder/'test_response_metrics.csv')
            marker = read(folder/'physical_complete.json')
            probes = read(folder/'probes/test/complete.json')
            checkpoint = grid['checkpoint_sha256']
            require(all(item['dataset_sha256'] == plan['dataset_sha256']
                        for item in (summary, grid, marker, probes)), 'Dataset provenance mismatch.')
            require(all(item['checkpoint_sha256'] == checkpoint for item in (marker, probes)), 'Stale physical/probe results.')
            require(not summary['test_used_for_selection'] and not grid['test_used_for_selection'], 'Test leakage.')
            require(summary['train_cases'] == 2*cfg.train_size and summary['seed'] == cfg.training_seed,
                    'Run size/seed differs from the final plan.')
            require(summary['architecture'] == grid['architecture'], 'Architecture provenance mismatch.')
            if model in ('hybrid','siren'):
                require(summary['architecture'].get('branch_type') == model, 'Unexpected DeepONet architecture.')
            else:
                require(summary['architecture']['input_channels'] == 9 and
                        summary['architecture']['activation'] == 'gelu', 'Expected coefficient-input GELU FNO.')
            per_case = table(folder/'all_test_cases_grid_metrics.csv')
            identifiers = [int(case['case_id']) for case in per_case]
            require(identifiers == grid['case_ids'] and len(set(identifiers)) == len(identifiers), 'Grid case identity mismatch.')
            physical_map = {int(item['case_id']): item for item in physical}
            response_map = {int(item['case_id']): item for item in response}
            require(set(identifiers) == set(physical_map) == set(response_map), 'Physical/response cases differ.')
            history, timing = table(logs/'loss_history.csv'), table(logs/'epoch_timing.csv')
            require(summary['timing_covers_full_history'], 'Incomplete timing history; do not compare costs.')
            best_time = next(float(item['elapsed_training_s']) for item in timing if int(item['epoch']) == summary['best_epoch'])
            benchmark = read(folder/'benchmarks/benchmark_summary.json')
            require(benchmark['checkpoint_sha256'] == checkpoint, 'Stale inference benchmark.')
            acc = dict(model=LABEL[model], seed=cfg.training_seed, training_cases=2*cfg.train_size,
                parameters=summary['parameters'], best_epoch=summary['best_epoch'],
                epochs_completed=summary['epochs_completed'],
                global_test_rmse_K=grid['global_point_weighted_rmse_K'],
                mean_case_rmse_K=grid['mean_case_rmse_K'],
                relative_L2_pct=100*grid['mean_case_relative_l2'],
                temperature_rise_relative_L2_pct=100*grid['mean_case_temperature_rise_relative_l2'],
                peak_temperature_error_K=grid['mean_max_temperature_error_K'],
                solid_rmse_K=mean(physical, 'solid_rmse_K'),
                interface_rmse_K=mean(physical, 'interface_rmse_K'),
                near_interface_1mm_rmse_K=mean(physical, 'near_interface_1mm_rmse_K'),
                response_relative_L2_pct=100*mean(response, 'response_relative_l2')
                    if mean(response, 'response_relative_l2') is not None else None,
                response_gain_relative_error=mean(response, 'gain_relative_error'),
                response_alignment=mean(response, 'alignment'),
                training_validation_s=float(timing[-1]['elapsed_training_s']),
                time_to_best_s=best_time,
                inference_median_s=float(np.median([item['median_s'] for item in benchmark['inference_cases']])),
                dataset_sha256=plan['dataset_sha256'], checkpoint_sha256=checkpoint)
            accuracy.append(acc)
            for case in per_case:
                key = int(case['case_id'])
                cases.append(dict(model=LABEL[model], seed=cfg.training_seed, **case,
                    **{k: v for k, v in physical_map[key].items() if k not in ('case_id', 'family')},
                    **{k: v for k, v in response_map[key].items() if k not in ('case_id', 'family')}))
            results[model, cfg.training_seed] = dict(cfg=cfg, folder=folder, summary=summary,
                grid=grid, cases=per_case, history=history, timing=timing, checkpoint=checkpoint)
    require(all(v == sizes['hybrid'] for v in sizes.values()) and len(sizes['hybrid']) == 1, 'Final training sizes differ.')
    require(all(set(v) == set(seeds['hybrid']) for v in seeds.values()), 'Final seed sets differ.')
    reference = results['hybrid', seeds['hybrid'][0]]
    identities = [(r['case_id'], r['geometry_key'], r['family']) for r in reference['cases']]
    for result in results.values():
        require([(r['case_id'], r['geometry_key'], r['family']) for r in result['cases']] == identities,
                'Test cases are not paired.')
        require(result['summary']['normalization'] == reference['summary']['normalization'],
                'Models must use the same original normalisation.')
        for left, right in zip(reference['cases'], result['cases']):
            for key in ('mass_flow_per_hole_kg_s', 'q0_W_m2', 'a1_W_m2', 'b1_W_m2',
                        'a2_W_m2', 'b2_W_m2', 'reference_max_K'):
                require(left[key] == right[key], f'Case reference differs: {key}.')
    return results, accuracy, cases


def aggregate(accuracy):
    excluded = {'model', 'seed', 'dataset_sha256', 'checkpoint_sha256'}
    summary = []
    for model in LABEL.values():
        rows = [row for row in accuracy if row['model'] == model]
        record = dict(model=model, seeds=len(rows))
        for key in accuracy[0]:
            if key in excluded:
                continue
            values = [row[key] for row in rows if row[key] is not None]
            record[key+'_mean'] = float(np.mean(values)) if values else None
            record[key+'_sample_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary.append(record)
    return summary


def aggregate_figures(results, accuracy, summary, cases, out):
    import matplotlib.pyplot as plt
    metrics = [('global_test_rmse_K', 'Global test RMSE (K)'),
               ('relative_L2_pct', 'Mean case relative L2 (%)'),
               ('peak_temperature_error_K', 'Peak-temperature error (K)'),
               ('solid_rmse_K', 'Solid RMSE (K)'), ('interface_rmse_K', 'Interface RMSE (K)'),
               ('near_interface_1mm_rmse_K', 'Near-interface RMSE (K)')]
    for filename, entries in (('accuracy', metrics), ('response_and_cost', [
            ('response_relative_L2_pct', 'Response relative L2 (%)'),
            ('response_alignment', 'Response alignment'), ('parameters', 'Real trainable scalars'),
            ('training_validation_s', 'Training + validation time (s)'),
            ('time_to_best_s', 'Time to best checkpoint (s)'),
            ('inference_median_s', 'Single-case inference latency (s)')])):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained')
        for ax, (key, label) in zip(axes.flat, entries):
            for index, (model, record) in enumerate(zip(LABEL, summary)):
                value = record[key+'_mean']
                if value is None:
                    continue
                ax.bar(index, value, color=COLOR[model], alpha=.75)
                sd = record[key+'_sample_sd']
                if sd is not None:
                    ax.errorbar(index, value, yerr=sd, color='black', capsize=5)
                observed = [r[key] for r in accuracy if r['model'] == LABEL[model] and r[key] is not None]
                ax.scatter(np.full(len(observed), index), observed, s=12, color='black', zorder=4)
            ax.set(xticks=list(range(len(LABEL))), xticklabels=list(LABEL.values()), ylabel=label)
            ax.tick_params(axis='x', labelsize=8)
        fig.suptitle('Matched seeds; bars show means, error bars show sample standard deviations')
        save(fig, out/filename)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
    for (model, seed), result in results.items():
        span = result['summary']['normalization']['T_max']-result['summary']['normalization']['T_min']
        h, t = result['history'], result['timing']
        label = f'{LABEL[model]}, seed {seed}'
        epochs = [int(row['epoch']) for row in h]
        axes[0].semilogy(epochs, [np.sqrt(float(r['train_point_weighted_mse']))*span for r in h],
                         color=COLOR[model], alpha=.55, label=label)
        axes[1].semilogy(epochs, [np.sqrt(float(r['val_point_weighted_mse']))*span for r in h],
                         color=COLOR[model], alpha=.55)
        axes[2].semilogy([float(r['elapsed_training_s']) for r in t],
                         [np.sqrt(float(r['val_point_weighted_mse']))*span for r in t],
                         color=COLOR[model], alpha=.55)
    for ax, title in zip(axes, ('Training', 'Validation', 'Validation against time')):
        ax.set(title=title, xlabel='Elapsed training + validation time (s)' if ax is axes[2] else 'Epoch', ylabel='RMSE (K)')
    axes[0].legend(fontsize=6)
    save(fig, out/'convergence')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for model in LABEL:
        rows = [row for row in cases if row['model'] == LABEL[model]]
        for family, marker in (('circle', 'o'), ('rectangle', '^')):
            selected = [r for r in rows if r['family'] == family]
            axes[0].scatter([float(r['reference_max_K']) for r in selected],
                            [float(r['predicted_max_K']) for r in selected],
                            s=12, alpha=.4, marker=marker, color=COLOR[model], label=f'{LABEL[model]}: {family}')
        error = np.sort([float(r['rmse_K']) for r in rows])
        axes[1].plot(error, np.arange(1, len(error)+1)/len(error), color=COLOR[model], label=LABEL[model])
        axes[2].scatter([float(r['mass_flow_per_hole_kg_s']) for r in rows],
                        [float(r['rmse_K']) for r in rows], s=10, alpha=.4, color=COLOR[model])
    limits = axes[0].get_xlim()
    axes[0].plot(limits, limits, '--', color='grey')
    axes[0].set(xlabel='FEM peak temperature (K)', ylabel='Predicted peak temperature (K)')
    axes[0].legend(fontsize=6)
    axes[1].set(xlabel='Per-case RMSE (K)', ylabel='Empirical cumulative probability')
    axes[2].set(xlabel='Mass flow per channel (kg/s)', ylabel='Per-case RMSE (K)')
    save(fig, out/'case_comparison')


def field_figures(results, cases, out, all_cases):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    seeds = sorted({seed for _, seed in results})
    seed = 321 if 321 in seeds else seeds[0]
    reference = results['hybrid', seed]
    ids = []
    if all_cases:
        ids = [int(row['case_id']) for row in reference['cases']]
    else:
        for family in ('circle', 'rectangle'):
            ranked = sorted((row for row in reference['cases'] if row['family'] == family),
                            key=lambda row: float(row['rmse_K']))
            ids.extend(int(ranked[i]['case_id']) for i in sorted({0, len(ranked)//2, len(ranked)-1}))
    folder = out/'fields'
    folder.mkdir(exist_ok=True)
    selection = []
    for case_id in ids:
        fields, probes = {}, {}
        for model in LABEL:
            result = results[model, seed]
            with np.load(result['folder']/'predictions/test'/f'case_{case_id:06d}.npz', allow_pickle=False) as cache:
                fields[model] = dict(cache)
            require(str(fields[model]['checkpoint_sha256'].item()) == result['checkpoint'], 'Stale prediction cache.')
            with np.load(result['folder']/'probes/test'/f'case_{case_id:06d}.npz', allow_pickle=False) as cache:
                probes[model] = dict(cache)
            require(str(probes[model]['checkpoint_sha256'].item()) == result['checkpoint'], 'Stale probe cache.')
        original = fields['hybrid']
        for model in LABEL:
            require(np.array_equal(fields[model]['truth'], original['truth']) and
                    np.array_equal(fields[model]['mask'], original['mask']) and
                    str(fields[model]['metadata_json'].item()) == str(original['metadata_json'].item()),
                    'Contour reference fields differ.')
            np.testing.assert_array_equal(probes[model]['truth_K'], probes['hybrid']['truth_K'])
            np.testing.assert_array_equal(probes[model]['s_m'], probes['hybrid']['s_m'])
        cfg = reference['cfg']
        case = json.loads(str(original['metadata_json'].item()))
        polygon = case_boundaries(cfg, case)[0]*1000
        shape = (cfg.Ny, cfg.Nx)
        mask = original['mask'].reshape(shape)
        truth = original['truth'].reshape(shape)
        predictions = {model: fields[model]['prediction'].reshape(shape) for model in LABEL}
        visible = np.r_[truth[mask], *(value[mask] for value in predictions.values())]
        norm = Normalize(float(visible.min()), float(visible.max()))
        errors = {model: np.abs(pred-truth) for model, pred in predictions.items()}
        error_norm = Normalize(0, max(float(value[mask].max()) for value in errors.values()) or 1e-12)
        x, y = np.linspace(0, cfg.Lx*1000, cfg.Nx), np.linspace(0, cfg.Ly*1000, cfg.Ny)
        fig, axes = plt.subplots(2, len(LABEL)+1, figsize=(17, 6), layout='constrained')
        panels = [(axes[0, 0], truth, 'FEM', norm, 'viridis')]
        panels += [(axes[0, i+1], predictions[m], LABEL[m], norm, 'viridis') for i, m in enumerate(LABEL)]
        panels += [(axes[1, i+1], errors[m], LABEL[m]+'\nAbsolute error', error_norm, 'inferno') for i, m in enumerate(LABEL)]
        for ax, values, title, scale, cmap in panels:
            colors = plt.get_cmap(cmap).copy(); colors.set_bad('white')
            im = ax.pcolormesh(x, y, np.ma.array(values, mask=~mask), cmap=colors, norm=scale, shading='nearest')
            ax.fill(polygon[:, 0], polygon[:, 1], facecolor='white', edgecolor='black', linewidth=.6)
            ax.set(title=title, xlabel='x (mm)', ylabel='y (mm)', aspect='equal')
            fig.colorbar(im, ax=ax, label='K', shrink=.8)
        q0, a1, b1, a2, b2 = case['heat_flux_coefficients']
        phase = 2*np.pi*x/(cfg.Lx*1000)
        q = q0+a1*np.cos(phase)+b1*np.sin(phase)+a2*np.cos(2*phase)+b2*np.sin(2*phase)
        axes[1, 0].plot(x, q/1e6, color='black')
        axes[1, 0].set(xlabel='Top-wall x (mm)', ylabel='Heat flux (MW/m²)', title='Prescribed spatial load')
        title = f'Case {case_id}, {case["family"]}, seed {seed}; mass flow {case["mass_flow_rate"]:.4g} kg/s'
        fig.suptitle(title)
        save(fig, folder/f'case_{case_id:06d}_contours')
        # Six grid row/column probes plus exact FEM interface quadrature probes.
        definitions = [('Horizontal centre grid row', x, (cfg.Ny//2, slice(None))),
                       ('Vertical centre grid column', y, (slice(None), cfg.Nx//2)),
                       ('Heated top wall', x, (-1, slice(None))),
                       ('Bottom wall', x, (0, slice(None))),
                       ('Left wall', y, (slice(None), 0)),
                       ('Right wall', y, (slice(None), -1))]
        fig, axes = plt.subplots(7, 2, figsize=(12, 21), layout='constrained')
        for index, (name, distance, key) in enumerate(definitions):
            ref = np.where(mask[key], truth[key], np.nan)
            axes[index, 0].plot(distance, ref, color='black', label='FEM')
            for model in LABEL:
                pred = np.where(mask[key], predictions[model][key], np.nan)
                axes[index, 0].plot(distance, pred, color=COLOR[model], label=LABEL[model])
                axes[index, 1].plot(distance, pred-ref, color=COLOR[model])
            axes[index, 0].set(title=name, xlabel='Distance (mm)', ylabel='Temperature (K)')
            axes[index, 1].set(title=name+' signed error', xlabel='Distance (mm)', ylabel='Prediction − FEM (K)')
            axes[index, 1].axhline(0, color='grey', linewidth=.6)
        distance = probes['hybrid']['s_m']*1000
        ref = probes['hybrid']['truth_K']
        axes[6, 0].plot(distance, ref, color='black', label='FEM')
        for model in LABEL:
            pred = probes[model]['prediction_K']
            axes[6, 0].plot(distance, pred, color=COLOR[model], label=LABEL[model])
            axes[6, 1].plot(distance, pred-ref, color=COLOR[model])
        axes[6, 0].set(title='Exact channel-interface quadrature points', xlabel='Arc length (mm)', ylabel='Temperature (K)')
        axes[6, 1].set(title='Interface signed error', xlabel='Arc length (mm)', ylabel='Prediction − FEM (K)')
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(title)
        save(fig, folder/f'case_{case_id:06d}_probes')
        selection.append(dict(case_id=case_id, family=case['family'], seed=seed,
            selection='all test cases' if all_cases else 'low/median/high HYBRID test RMSE within family; descriptive only'))
    write_rows(out/'figure_cases.csv', selection)


def compare(hybrid_plan, output, all_cases=False, baseline_root=None, results_prefix=None):
    from run import ROOT, local_path, write, read
    from src.baselines import verify
    from src.data.design import file_digest
    plan = read(hybrid_plan)
    binding_path = Path(plan['binding_path'])
    if not binding_path.is_file():
        fallbacks = {'staged': 'plans/staged/binding.json',
                     'hidden_frequency': 'plans/hidden_frequency/binding.json'}
        binding_path = ROOT/fallbacks.get(plan.get('search_mode'), 'plans/binding.json')
    require(file_digest(binding_path) == plan['binding_sha256'], 'Binding provenance mismatch.')
    binding = read(binding_path)
    if baseline_root is not None: binding['baseline_root'] = str(Path(baseline_root).resolve())
    verify(binding, include_dataset=False)
    import matplotlib
    matplotlib.use('Agg')
    out = local_path(output)
    out.mkdir(parents=True, exist_ok=True)
    results, accuracy, cases = load_results(hybrid_plan, binding, results_prefix)
    summary = aggregate(accuracy)
    write_rows(out/'accuracy_by_seed.csv', accuracy)
    write_rows(out/'accuracy_summary.csv', summary)
    write_rows(out/'paired_cases.csv', cases)
    family = []
    for model in LABEL.values():
        for seed in sorted({int(row['seed']) for row in cases}):
            for name in ('circle', 'rectangle'):
                rows = [r for r in cases if r['model'] == model and int(r['seed']) == seed and r['family'] == name]
                family.append(dict(model=model, seed=seed, family=name,
                    rmse_K=mean(rows, 'rmse_K'), relative_L2_pct=100*mean(rows, 'relative_l2'),
                    interface_rmse_K=mean(rows, 'interface_rmse_K')))
    write_rows(out/'family_metrics.csv', family)
    aggregate_figures(results, accuracy, summary, cases, out)
    field_figures(results, cases, out, all_cases)
    write(out/'comparison.json', dict(models=list(LABEL.values()), summary=summary,
        test_used_for_selection=False, figures='seed 321 (or first configured seed); descriptive case selection',
        interface_methods={'hybrid': 'direct hybrid SIREN trunk queries', 'siren': 'direct SIREN trunk queries', 'fno': 'visible-grid reconstruction'},
        dataset_sha256=accuracy[0]['dataset_sha256']))
    print(f'Comparison complete: {out}', flush=True)
