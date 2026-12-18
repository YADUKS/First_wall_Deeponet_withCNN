"""Replay original load/flow values, then substitute the two fixed geometries.

The original sampler's dimensions, scrambles, geometry acceptance and
val/test/train traversal are retained. Removing geometry dimensions would
change the load samples. An available source dataset is checked read-only.
"""
import hashlib
from itertools import islice
import json
from pathlib import Path
import numpy as np
from src.data.design import file_digest
from src.data.fixed_geometry import fixed_case
from src.data.spatial_design import plan as original_plan
from src.fem.geometry import geometry_key

VERSION = 'fixed_geometry_original_operating_prefix_v1'


def case_digest(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()


def replay(cfg):
    """Exact original generation order; selected training cases are stable prefixes."""
    from src.config import FAMILIES
    seen = set()
    for family in FAMILIES:
        for role, stem in (('val', 'validation'), ('test', 'test'), ('train', 'training')):
            source_count = getattr(cfg, f'source_{stem}_cases_per_family')
            selected_count = getattr(cfg, f'{stem}_cases_per_family')
            accepted = 0
            for candidate_id, seed, unit, source in islice(original_plan(cfg, family, role), 100*source_count):
                key = geometry_key(source)
                if key in seen:
                    continue
                seen.add(key)
                if accepted < selected_count:
                    case = fixed_case(cfg, family)
                    case.update(mass_flow_rate=source['mass_flow_rate'], heat_flux=source['heat_flux'],
                                heat_flux_coefficients=source['heat_flux_coefficients'])
                    yield dict(family=family, role=role, rank=accepted,
                               candidate_id=candidate_id, halton_seed=seed,
                               unit_coordinates=json.dumps(unit), case=case,
                               source_case_key=case_digest(source), source_geometry_key=key)
                accepted += 1
                if accepted == source_count:
                    break
            if accepted != source_count:
                raise RuntimeError(f'Could not replay the original {family}/{role} source quota.')


def manifest(cfg):
    rows = list(replay(cfg))
    source = Path(cfg.source_dataset) if cfg.source_dataset else None
    provenance = dict(recipe=VERSION, source_protocol='first_wall_spatial_v2',
                      mode='deterministic_original_replay', source_dataset_sha256=None)
    if source is not None and source.exists():
        with np.load(source, allow_pickle=False) as saved:
            if str(saved['protocol'][0]) != 'first_wall_spatial_v2':
                raise ValueError('Operating source must be an original spatial-study dataset.')
            physics = json.loads(str(saved['physics_json'][0]))
            from src.config import ORIGINAL_DATA_FIELDS
            for name in ORIGINAL_DATA_FIELDS:
                if physics.get(name) != getattr(cfg, name):
                    raise ValueError(f'Original operating source differs in {name}.')
            for name in ('training', 'validation', 'test'):
                role = {'training': 'train', 'validation': 'val', 'test': 'test'}[name]
                for family in ('circle', 'rectangle'):
                    indices = np.flatnonzero((saved['roles'] == role) & (saved['geometry_family'] == family))
                    if len(indices) != getattr(cfg, f'source_{name}_cases_per_family'):
                        raise ValueError(f'Original source count differs for {family}/{role}.')
            indexed = {str(key): i for i, key in enumerate(saved['case_keys'])}
            for row in rows:
                index = indexed.get(row['source_case_key'])
                expected = [row['case']['mass_flow_rate'], *row['case']['heat_flux_coefficients']]
                if (index is None or str(saved['roles'][index]) != row['role']
                        or str(saved['geometry_keys'][index]) != row['source_geometry_key']
                        or not np.array_equal(saved['operating'][index], expected)):
                    raise ValueError('Original load/flow replay does not match the source dataset.')
        provenance.update(mode='verified_original_dataset', source_dataset_sha256=file_digest(source))
    provenance['operating_manifest_sha256'] = hashlib.sha256(json.dumps([
        dict(source_case_key=row['source_case_key'], role=row['role'], family=row['family'],
             operating=[row['case']['mass_flow_rate'], *row['case']['heat_flux_coefficients']])
        for row in rows], sort_keys=True).encode()).hexdigest()
    return rows, provenance
