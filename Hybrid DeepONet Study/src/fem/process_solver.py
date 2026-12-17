"""Cache auxiliary FEM solves in fresh processes, isolated from Torch's OpenMP.

The solver is identical to spatial_study. This wrapper also shares the same
paired-response references between final seeds/models, without changing labels.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def solve_case(cfg, case, *, quadrature=False, grid_sizes=()):
    from run import ROOT, local_path
    identity = dict(physics=cfg.physics, case=case, quadrature=quadrature,
                    grid_sizes=list(grid_sizes))
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = local_path(Path(cfg.auxiliary_root)/'response_cache'/f'{digest}.npz')
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.json',
                prefix='request_', dir=cache.parent, delete=False) as request:
            json.dump(dict(settings=asdict(cfg), case=case, quadrature=quadrature,
                           grid_sizes=list(grid_sizes)), request)
            request_path = Path(request.name)
        try:
            completed = subprocess.run([sys.executable, '-m', 'src.fem.process_solver',
                str(request_path), str(cache)], cwd=ROOT, capture_output=True, text=True)
            if completed.returncode:
                raise RuntimeError('Isolated FEM solve failed:\n'+completed.stdout[-2000:]+completed.stderr[-2000:])
        finally:
            request_path.unlink(missing_ok=True)
    with np.load(cache, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def main():
    from run import local_path
    from src.config import Settings
    from src.fem.solver import solve_case as native_solve
    from src.data.generate import _atomic_npz
    request, target = (local_path(path) for path in sys.argv[1:])
    values = json.loads(request.read_text(encoding='utf-8'))
    result = native_solve(Settings(**values['settings']), values['case'],
                          quadrature=values['quadrature'], grid_sizes=values['grid_sizes'])
    _atomic_npz(target, **result)


if __name__ == '__main__':
    main()
