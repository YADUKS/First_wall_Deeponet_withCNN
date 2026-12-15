"""Frozen selected model, nested training sizes PER FAMILY, independent seeds."""
from pathlib import Path
import json
from .tuning import final_settings, run_cell
from src.data.design import file_digest


def physical_complete(run):
    marker = Path(run.outdir)/"physical_complete.json"
    if not marker.is_file() or not Path(run.model_path).is_file():
        return False
    saved = json.loads(marker.read_text())
    return (saved["checkpoint_sha256"] == file_digest(run.model_path)
            and saved["dataset_sha256"] == file_digest(run.dataset_path)
            and all((Path(run.outdir)/name).is_file() for name in (
                "all_test_cases_grid_summary.json", "test_physical_metrics.csv", "test_response_metrics.csv")))


def train_scaling_run(cfg, size, seed):
    from src.analysis.metrics import evaluate
    run = final_settings(cfg, seed, size, scaling=True)
    run_cell(run)
    paths = {'test': cfg.dataset_path, 'ood': cfg.ood_dataset_path}
    for split, data_path in ((split, paths[split]) for split in cfg.held_out_splits):
        path = Path(run.outdir)/f'all_{split}_cases_grid_summary.json'
        if path.exists():
            saved = json.loads(path.read_text())
            if (saved['checkpoint_sha256'] == file_digest(run.model_path)
                    and saved['evaluation_dataset_sha256'] == file_digest(data_path)):
                print(f'Reusing completed {split} evaluation: {run.run_name}')
                continue
        evaluate(run, split=split, cache_fields=True)
    if not physical_complete(run):
        from src.analysis.physical_evaluation import evaluate as evaluate_physical
        evaluate_physical(run, "test", pairs=True)
        marker = Path(run.outdir)/"physical_complete.json"
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "checkpoint_sha256": file_digest(run.model_path),
            "dataset_sha256": file_digest(run.dataset_path),
        }, indent=2)+"\n")
        temporary.replace(marker)
