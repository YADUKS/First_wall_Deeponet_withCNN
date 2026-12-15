"""SIREN-DeepONet and unchanged coefficient-input FNO construction."""
from .siren_deeponet import SirenDeepONet
from .fno import FNO2d


def apply_variant(cfg):
    if cfg.operator not in ('deeponet', 'fno') or cfg.variant != 'custom':
        raise ValueError('Use the two-model custom Siren Study configuration.')


def build_model(cfg, ny, nx):
    if cfg.operator == 'deeponet':
        return SirenDeepONet(
            ny * nx + 6, cfg.branch_hidden, cfg.trunk_hidden, cfg.latent_dim,
            cfg.siren_branch_first_omega, cfg.siren_branch_hidden_omega,
            cfg.siren_trunk_first_omega, cfg.siren_trunk_hidden_omega,
            output_mode=cfg.output_mode)
    # Identical constructor and mode limits to spatial_study/src/models/build.py.
    modes_y = min(cfg.fno_modes_y, (ny + cfg.fno_padding) // 2)
    modes_x = min(cfg.fno_modes_x, (nx + cfg.fno_padding) // 2 + 1)
    return FNO2d(9, modes_y, modes_x, cfg.fno_width, cfg.fno_padding, cfg.fno_blocks,
                 cfg.fno_activation, grid_ny=ny, grid_nx=nx, output_mode=cfg.output_mode)


def model_from_checkpoint(checkpoint):
    architecture = dict(checkpoint['architecture'])
    if checkpoint['model_kind'] == 'fno':
        return FNO2d(**architecture)
    if checkpoint['model_kind'] == 'deeponet' and architecture.pop('branch_type', None) == 'siren':
        return SirenDeepONet(**architecture)
    raise ValueError('Expected a SIREN-DeepONet or FNO checkpoint.')


def parameter_count(model):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
