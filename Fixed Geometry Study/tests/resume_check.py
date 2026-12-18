"""Check that an interrupted GELU-DeepONet run resumes to identical final weights."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from src.config import Settings
    from src.training.trainer import train_model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    args = parser.parse_args()
    row = json.loads(Path(args.plan).read_text())['tasks'][0]
    row.update(device='cpu', cpu_threads=1, run_name='resume_equivalence', epochs=1, resume=False)
    cfg = Settings(**row)
    recovery = Path(cfg.checkpoint_outdir)/'last_checkpoint.pt'
    if not recovery.exists():
        train_model(cfg)
    cfg.epochs, cfg.resume = 2, True
    train_model(cfg)
    resumed = torch.load(Path(cfg.checkpoint_outdir)/'last_checkpoint.pt', weights_only=True)
    cfg.run_name = 'uninterrupted_equivalence'
    cfg.resume = False
    if not (Path(cfg.checkpoint_outdir)/'last_checkpoint.pt').exists():
        train_model(cfg)
    whole = torch.load(Path(cfg.checkpoint_outdir)/'last_checkpoint.pt', weights_only=True)
    for key in whole['model_state']:
        if not torch.equal(whole['model_state'][key], resumed['model_state'][key]):
            raise AssertionError(f'Resume changed {key}')
    if whole['history'] != resumed['history']:
        raise AssertionError('Resume changed loss history.')
    print('PASSED: interrupted and uninterrupted GELU-DeepONet training are identical.')


if __name__ == '__main__':
    main()
