"""Fixed geometry FEM generation; original make_case retained for exact load replay."""
import hashlib
import json
import os
import uuid
from pathlib import Path
import numpy as np
from src.config import FAMILIES, PROTOCOL
from src.data.design import halton_sequence, latin_hypercube_sampling, file_digest
from src.fem.geometry import hole_boundary, case_boundaries, geometry_key


def coordinates(cfg):
    x, y = np.meshgrid(np.linspace(0, cfg.Lx, cfg.Nx), np.linspace(0, cfg.Ly, cfg.Ny))
    return np.column_stack((x.ravel(), y.ravel())).astype(np.float32)


def _linear(value, lo, hi):
    return float(lo+value*(hi-lo))


def make_case(cfg, family, values, hole_count=1):
    """Place each hole from unit-cube parameters, then check wall and hole gaps."""
    width = 3 if family == 'circle' else 5
    holes = []
    for i in range(hole_count):
        u = values[i*width:(i+1)*width]
        hole = {'family': family, 'cx': 0., 'cy': 0., 'rotation': 0.}
        if family == 'circle':
            hole['diameter'] = _linear(u[0], cfg.D_min, cfg.D_max)
            ux, uy = u[1:3]
        else:
            hole.update(width=_linear(u[0], cfg.W_min, cfg.W_max),
                        height=_linear(u[1], cfg.H_min, cfg.H_max),
                        corner_radius=cfg.corner_radius, rotation=float(2*np.pi*u[2]))
            ux, uy = u[3:5]
        outline = hole_boundary(hole, cfg.curved_boundary_segments)
        low, high = outline.min(axis=0), outline.max(axis=0)
        centre_lo = cfg.minimum_clearance-low
        centre_hi = np.array([cfg.Lx, cfg.Ly])-cfg.minimum_clearance-high
        if (centre_hi < centre_lo).any():
            raise ValueError('Rotated hole cannot fit inside the plate.')
        hole['cx'], hole['cy'] = map(float, centre_lo+np.array([ux, uy])*(centre_hi-centre_lo))
        holes.append(hole)
    case = {'family': family, 'holes': holes,
            'mass_flow_rate': _linear(values[-2], cfg.mass_flow_min, cfg.mass_flow_max),
            'heat_flux': _linear(values[-1], cfg.heat_flux_min, cfg.heat_flux_max)}
    case_boundaries(cfg, case)
    return case


def case_plan(cfg, family, count, role, hole_count=1):
    dimension = hole_count*(3 if family == 'circle' else 5)+2
    offset = {'train': 0, 'val': 1000000, 'test': 2000000, 'ood': 3000000}[role]
    seed = cfg.seed+offset+20000*FAMILIES.index(family)
    reserve = max(100, count*(100 if hole_count == 2 else 10))
    if role == 'train':
        samples = halton_sequence(count+reserve, dimension)
    else:
        samples = np.vstack((latin_hypercube_sampling(count, dimension, seed),
                             latin_hypercube_sampling(reserve, dimension, seed+5000000)))
    for index, row in enumerate(samples):
        try:
            yield index, make_case(cfg, family, row, hole_count)
        except ValueError:
            continue


def _atomic_npz(path, **arrays):
    from run import local_path
    path = local_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A per-process temporary name: concurrent jobs writing the same cache or
    # dataset (identical content) must not rename each other's partial file.
    temporary = path.with_name(f'{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz')
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def has_quadrature(path):
    with np.load(path, allow_pickle=False) as fields:
        return "solid_xy" in fields and "interface_xy" in fields


def generate(cfg, *, ood=False, force=False):
    """Solve new temperatures for original load/flow cases on two fixed shapes."""
    from src.fem.solver import solve_case
    from src.data.operating_design import manifest, VERSION
    from run import local_path
    if ood:
        raise ValueError('Fixed Geometry Study has no geometry OOD split.')
    path = local_path(cfg.dataset_path)
    design, source = manifest(cfg)
    identity = json.dumps(dict(physics=cfg.physics, data_id=cfg.data_id,
        scope='two_fixed_single_hole_geometries',
        operating_manifest_sha256=source['operating_manifest_sha256']), sort_keys=True)
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as saved:
            if str(saved['generation_identity'][0]) != identity:
                raise ValueError('Existing fixed-geometry data differ; use a new data_root.')
            if any(not (path.parent/str(p)).is_file() for p in saved['fe_paths']):
                raise FileNotFoundError('A new-study FEM cache is missing; regenerate explicitly.')
            if any(not has_quadrature(path.parent/str(p)) for p, role in zip(saved['fe_paths'], saved['roles']) if role != 'train'):
                raise ValueError('Held-out FEM quadrature is missing.')
        print(f'Reusing fixed-geometry dataset: {path}', flush=True)
        return str(path)
    physics_hash = hashlib.sha256(json.dumps(cfg.physics, sort_keys=True).encode()).hexdigest()[:16]
    cache_root = local_path(Path(cfg.data_root)/'case_cache'/physics_hash)
    rows, seen = [], set()
    quotas = dict(train=cfg.training_cases_per_family,
                  val=cfg.validation_cases_per_family, test=cfg.test_cases_per_family)
    for item in design:
        case, family, role = item['case'], item['family'], item['role']
        key = geometry_key(case)
        record = json.dumps(case, sort_keys=True)
        case_id = hashlib.sha256(record.encode()).hexdigest()
        if case_id in seen:
            raise ValueError('Duplicate geometry/load/flow case across fixed-geometry splits.')
        seen.add(case_id)
        cache = cache_root/(case_id+'.npz')
        if not cache.exists() or force or (role != 'train' and not has_quadrature(cache)):
            result = solve_case(cfg, case, quadrature=role != 'train')
            _atomic_npz(cache, **result, case_json=np.array([record]))
        with np.load(cache, allow_pickle=False) as fields:
            if str(fields['case_json'][0]) != record:
                raise ValueError('FEM cache identity mismatch.')
            row = {k: fields[k].copy() for k in ('sdf', 'mask', 'temp_physical')}
            row.update(cooling_json=str(fields['cooling_json'][0]),
                       heat_balance_relative=float(fields['heat_balance_relative'][0]))
        row.update(metadata_json=record, geometry_keys=key, case_keys=case_id,
            roles=role, geometry_family=family, candidate_ids=item['candidate_id'],
            hole_count=1, operating=[case['mass_flow_rate'], *case['heat_flux_coefficients']],
            halton_seed=item['halton_seed'], unit_coordinates=item['unit_coordinates'],
            source_case_keys=item['source_case_key'], source_geometry_keys=item['source_geometry_key'],
            fe_paths=Path(os.path.relpath(cache, path.parent)).as_posix())
        rows.append(row)
        print(f'{family}/{role}: {item["rank"]+1}/{quotas[role]}', flush=True)
    arrays = {name: np.asarray([row[name] for row in rows]) for name in rows[0]}
    arrays.update(protocol=np.array([PROTOCOL]), generation_identity=np.array([identity]),
                  physics_json=np.array([json.dumps(cfg.physics, sort_keys=True)]),
                  source_training_sha256=np.array(['']), coords=coordinates(cfg),
                  operating_source_json=np.array([json.dumps(source, sort_keys=True)]))
    for name in ('Nx', 'Ny', 'Lx', 'Ly', 'T_inf'):
        arrays[name] = np.array([getattr(cfg, name)])
    for role in ('train', 'val', 'test'):
        arrays[role+'_idx'] = np.flatnonzero(arrays['roles'] == role)
    ids = arrays['train_idx']
    solid = arrays['temp_physical'][ids][arrays['mask'][ids] > .5]
    arrays.update(T_min=np.array([solid.min()], dtype=float), T_max=np.array([solid.max()], dtype=float))
    _atomic_npz(path, **arrays)
    from run import write
    write(path.with_suffix('.json'), dict(protocol=PROTOCOL, physics=cfg.physics,
        counts_per_family=quotas, cases=len(rows), geometry_count=2,
        sampling=VERSION, operating_source=source, dataset_sha256=file_digest(path),
        max_heat_balance_relative=float(arrays['heat_balance_relative'].max())))
    print(f'Saved fixed-geometry dataset: {path}', flush=True)
    return str(path)
