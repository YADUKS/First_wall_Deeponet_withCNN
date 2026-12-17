"""Check diagnostics and baseline-protection failures after the real smoke run."""
import csv
import copy
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run
from src.baselines import verify

binding = run.read(ROOT/'verification/binding.json')
wrong = copy.deepcopy(binding)
wrong['source_files_sha256'][next(iter(wrong['source_files_sha256']))] = 'bad'
try: verify(wrong)
except ValueError: pass
else: raise AssertionError('Changed reference fingerprint was accepted.')
plan = run.read(ROOT/'verification/tune.json')
for task in plan['tasks']:
    from src.config import Settings
    cfg = Settings(**task)
    with (Path(cfg.log_outdir)/'training_diagnostics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not all(float(r['branch_gradient_rms']) >= 0 and float(r['trunk_gradient_rms']) >= 0 for r in rows):
        raise AssertionError('Missing branch/trunk diagnostics.')
    if list(Path(cfg.outdir).glob('*test*')):
        raise AssertionError('A tuning candidate accessed test evaluation.')
summary = run.read(ROOT/'verification/comparison/comparison.json')
if len(summary['models']) != 3: raise AssertionError('Three-way comparison is incomplete.')
print('PASSED: diagnostic exports, validation-only tuning and reference tamper rejection.')
