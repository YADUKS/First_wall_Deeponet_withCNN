"""Fixed-geometry splits, training-only normalization and six operating inputs."""
import json
import numpy as np
from src.config import FAMILIES, PROTOCOL
from .design import file_digest
from src.fem.geometry import geometry_key


def training_prefix(data, per_family):
    groups = []
    for family in FAMILIES:
        ids = data['pool_train_idx'][data['geometry_family'][data['pool_train_idx']] == family]
        count = len(ids) if per_family == 0 else per_family
        if not 0 < count <= len(ids):
            raise ValueError(f'Training size exceeds the {family} pool.')
        groups.append(ids[:count])
    return np.array([ids[i] for i in range(max(map(len, groups))) for ids in groups if i < len(ids)], dtype=int)


def _read(cfg, path, ood):
    with np.load(path, allow_pickle=False) as saved:
        data = dict(saved)
    if str(data['protocol'][0]) != PROTOCOL or json.loads(str(data['physics_json'][0])) != cfg.physics:
        raise ValueError('Dataset physics/protocol differs from the configuration.')
    n, points = data['sdf'].shape
    if points != cfg.Nx*cfg.Ny or data['mask'].shape != (n, points) or data['operating'].shape != (n, 6):
        raise ValueError('Dataset field or operating-input shape mismatch.')
    for key in ('sdf', 'mask', 'temp_physical', 'operating', 'coords'):
        if not np.isfinite(data[key]).all():
            raise ValueError(f'Nonfinite dataset values: {key}.')
    if data['temp_physical'].shape != (n, points) or data['coords'].shape != (points, 2):
        raise ValueError('Temperature or coordinate shape mismatch.')
    if not np.array_equal(data['mask'], (data['sdf'] >= 0).astype(np.float32)):
        raise ValueError('SDF and solid mask disagree.')
    if np.any(data['mask'].sum(axis=1) == 0) or np.any(data['mask'].sum(axis=1) == points):
        raise ValueError('Every grid must resolve both the solid and the holes.')
    records = [json.loads(record) for record in data['metadata_json']]
    for index, record in enumerate(records):
        if (len(record['holes']) != data['hole_count'][index]
                or any(h['family'] != record['family'] for h in record['holes'])
                or record['family'] != data['geometry_family'][index]
                or not np.allclose(data['operating'][index], [record['mass_flow_rate'], *record['heat_flux_coefficients']], rtol=1e-7, atol=0)):
            raise ValueError('Operating inputs or hole descriptions disagree with case metadata.')
    keys = [geometry_key(record) for record in records]
    if not np.array_equal(keys, data['geometry_keys']):
        raise ValueError('Inconsistent geometry identities.')
    from src.data.fixed_geometry import fixed_case
    from src.data.operating_design import case_digest
    for family in FAMILIES:
        expected = geometry_key(fixed_case(cfg, family))
        found = {keys[i] for i in range(n) if records[i]['family'] == family}
        if found != {expected}:
            raise ValueError(f'Expected exactly the configured fixed {family} geometry.')
    cases = [case_digest(record) for record in records]
    if len(set(cases)) != n or not np.array_equal(cases, data['case_keys']):
        raise ValueError('Duplicate or inconsistent geometry/load/flow case across splits.')
    if len(set(map(str, data['source_case_keys']))) != n:
        raise ValueError('Original source cases overlap across splits.')
    for record in records:
        if not cfg.mass_flow_min <= record['mass_flow_rate'] <= cfg.mass_flow_max:
            raise ValueError('Mass flow outside the original range.')
        q0, a1, b1, a2, b2 = record['heat_flux_coefficients']
        radius = np.hypot(a1,b1)+np.hypot(a2,b2)
        if q0-radius < cfg.heat_flux_min-1e-6 or q0+radius > cfg.heat_flux_max+1e-6:
            raise ValueError('Spatial heat flux outside original pointwise bounds.')
    if not set(data['geometry_family']).issubset(FAMILIES):
        raise ValueError('Unknown geometry family.')
    if ood:
        if not np.all(data['roles'] == 'ood') or not np.all(data['hole_count'] == 2):
            raise ValueError('OOD dataset must contain test-only two-hole cases.')
    else:
        if not np.all(data['hole_count'] == 1) or not set(data['roles']).issubset(('train', 'val', 'test')):
            raise ValueError('Only single-hole train/validation/test cases may enter training.')
        for role in ('train', 'val', 'test'):
            expected = np.flatnonzero(data['roles'] == role)
            if not np.array_equal(data[role+'_idx'], expected):
                raise ValueError('Saved splits disagree with the case roles.')
            for family in FAMILIES:
                stem = {'train':'training','val':'validation','test':'test'}[role]
                if np.sum(data['geometry_family'][expected] == family) != getattr(cfg, f'{stem}_cases_per_family'):
                    raise ValueError('Saved per-family split counts differ from the configuration.')
    return data


def load_bundle(cfg, ood=False):
    data = _read(cfg, cfg.dataset_path, False)
    data['pool_train_idx'] = data['train_idx'].copy()
    solid = data['temp_physical'][data['pool_train_idx']][data['mask'][data['pool_train_idx']] > .5]
    lo, hi = float(solid.min()), float(solid.max())
    if hi <= lo or not np.allclose([lo, hi], [data['T_min'][0], data['T_max'][0]], rtol=0, atol=1e-6):
        raise ValueError('Temperature normalization must come from the maximum training pool only.')
    operating = data['operating'][data['pool_train_idx']]
    mean, std = operating.mean(axis=0), np.maximum(operating.std(axis=0), 1e-8)
    data['train_idx'] = training_prefix(data, cfg.train_size)
    data['family_counts'] = {family: int(np.sum(data['geometry_family'][data['train_idx']] == family)) for family in FAMILIES}
    if ood:
        data = _read(cfg, cfg.ood_dataset_path, True)
        if str(data['source_training_sha256'][0]) != file_digest(cfg.dataset_path):
            raise ValueError('OOD data references a different training dataset; regenerate OOD.')
    data['T_min'], data['T_max'] = np.array([lo]), np.array([hi])
    data['operating_mean'], data['operating_std'] = mean, std
    data['temp'] = ((data['temp_physical']-lo)/(hi-lo)*data['mask']).astype(np.float32)
    data['dataset_file'] = str(cfg.ood_dataset_path if ood else cfg.dataset_path)
    return data


class FieldDataset:
    def __init__(self, data, ids):
        import torch
        self.arrays = [torch.as_tensor(data[key][ids], dtype=torch.float32)
                       for key in ('sdf', 'mask', 'temp', 'operating')]

    def __len__(self):
        return len(self.arrays[0])

    def __getitem__(self, index):
        return tuple(array[index] for array in self.arrays)


def make_loaders(data, cfg):
    import torch
    from torch.utils.data import DataLoader
    generator = torch.Generator().manual_seed(cfg.training_seed)
    return tuple(DataLoader(FieldDataset(data, data[split+'_idx']), batch_size=cfg.batch_size,
                            shuffle=split == 'train', generator=generator if split == 'train' else None,
                            pin_memory=cfg.device == 'cuda') for split in ('train', 'val', 'test'))
