"""Content identities and normalisation provenance for colleague comparisons."""
from dataclasses import replace
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import numpy as np

from src.data.dataset import load_bundle
from src.data.design import file_digest
from src.analysis.metrics import write_rows


def array_digest(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def audit(cfg):
    from run import ROOT, write
    data = load_bundle(replace(cfg, train_size=0))
    fields = ('geometry_keys', 'case_keys', 'roles', 'geometry_family', 'operating',
              'source_case_keys', 'source_geometry_keys', 'coords', 'sdf', 'mask', 'temp_physical', 'train_idx', 'val_idx', 'test_idx')
    identities = {key: array_digest(data[key]) for key in fields}
    versions = {}
    for name in ('numpy', 'scipy', 'ngsolve', 'torch', 'matplotlib'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    normalisations = {}
    for label, size in (('tuning', cfg.tuning_size), ('final', cfg.scaling_sizes[0])):
        subset = load_bundle(replace(cfg, train_size=size))
        sdf = subset['sdf'][subset['train_idx']]
        normalisations[label] = dict(train_cases=len(subset['train_idx']),
            train_indices=subset['train_idx'].tolist(), T_min=float(data['T_min'][0]),
            T_max=float(data['T_max'][0]), operating_mean=data['operating_mean'].tolist(),
            operating_std=data['operating_std'].tolist(), sdf_mean=float(sdf.mean()),
            sdf_std=max(float(sdf.std()), 1e-8))
    counts = {role: {family: int(np.sum((data['roles'] == role) &
                                      (data['geometry_family'] == family)))
                     for family in ('circle', 'rectangle')} for role in ('train', 'val', 'test')}
    provenance = dict(dataset_sha256=file_digest(cfg.dataset_path), case_tag=cfg.case_tag,
        content_sha256=hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest(),
        array_sha256=identities, counts=counts, physics=cfg.physics, geometry_count=len(set(data['geometry_keys'])),
        operating_source=json.loads(str(data['operating_source_json'][0])),
        normalisation_source='Temperature/operating: full training pool; SDF: selected prefix',
        normalisation=normalisations, python=platform.python_version(), versions=versions,
        source_sha256={str(path.relative_to(ROOT)): file_digest(path)
                      for path in sorted((ROOT/'src').rglob('*.py'))})
    rows = []
    for index, record in enumerate(data['metadata_json']):
        case = json.loads(str(record))
        rows.append(dict(case_id=index, family=str(data['geometry_family'][index]),
            role=str(data['roles'][index]), geometry_key=str(data['geometry_keys'][index]),
            case_key=str(data['case_keys'][index]), source_case_key=str(data['source_case_keys'][index]),
            source_geometry_key=str(data['source_geometry_keys'][index]), candidate_id=int(data['candidate_ids'][index]),
            halton_seed=int(data['halton_seed'][index]), mass_flow_kg_s=case['mass_flow_rate'],
            **dict(zip(('q0', 'a1', 'b1', 'a2', 'b2'), case['heat_flux_coefficients']))))
    folder = Path(cfg.results_root).parents[2]/'outputs/dataset_audit'/cfg.case_tag
    write(folder/'manifest.json', provenance)
    write_rows(folder/'cases.csv', rows)
    print(f'Dataset audit: {folder}', flush=True)
    return provenance
