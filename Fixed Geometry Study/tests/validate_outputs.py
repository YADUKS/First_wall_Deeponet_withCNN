"""Check actual generated fields, case separation and held-out report scope."""
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import run
from src.config import Settings
from src.data.dataset import load_bundle
from src.data.operating_design import manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--base', required=True)
    args = parser.parse_args()
    cfg = run.settings(args.config, 'deeponet')
    data = load_bundle(cfg)
    rows, _ = manifest(cfg)
    assert len(set(data['geometry_keys'])) == 2
    assert len(set(data['case_keys'])) == len(data['case_keys'])
    assert list(data['source_case_keys']) == [r['source_case_key'] for r in rows]
    np.testing.assert_array_equal(data['operating'], [[r['case']['mass_flow_rate'],
        *r['case']['heat_flux_coefficients']] for r in rows])
    for family in ('circle', 'rectangle'):
        indices = np.flatnonzero(data['geometry_family'] == family)
        for index in indices:
            np.testing.assert_array_equal(data['sdf'][indices[0]], data['sdf'][index])
            np.testing.assert_array_equal(data['mask'][indices[0]], data['mask'][index])
    base = Path(args.base)
    for model in ('deeponet', 'fno'):
        for plan_path in base.glob(f'{model}_*.json'):
            if 'winner' in plan_path.name:
                continue
            plan = run.read(plan_path)
            if plan['stage'] == 'final':
                continue
            for row in plan['tasks']:
                candidate = Settings(**row)
                assert not (Path(candidate.outdir)/'all_test_cases_grid_summary.json').exists()
                assert not run.read(Path(candidate.log_outdir)/'training_summary.json')['test_used_for_selection']
    with (base/'comparison/accuracy_by_seed.csv').open(newline='', encoding='utf-8') as stream:
        results = list(csv.DictReader(stream))
    assert {r['model'] for r in results} == {'GELU-DeepONet', 'FNO'}
    assert len(results) == 2*len(cfg.study_seeds)
    assert not run.read(base/'comparison/comparison.json')['test_used_for_selection']
    assert list((base/'comparison/fields').glob('*_contours.png'))
    assert list((base/'comparison/fields').glob('*_probes.png'))
    print('PASSED: two exact fixed shapes, original operating cases, validation-only tuning and complete report.')


if __name__ == '__main__':
    main()
