"""Original MLP GELU DeepONet and coefficient-input GELU FNO."""
from .deeponet import DeepONet
from .fno import FNO2d


def apply_variant(cfg):
    if cfg.operator not in ('deeponet', 'fno') or cfg.variant != 'custom':
        raise ValueError('Use the two-model custom Fixed Geometry Study configuration.')


def build_model(cfg, ny, nx):
    apply_variant(cfg)
    if cfg.operator == 'deeponet':
        return DeepONet(ny*nx+6, cfg.branch_hidden, cfg.trunk_hidden,
                        cfg.latent_dim, 'gelu', output_mode=cfg.output_mode)
    modes_y = min(cfg.fno_modes_y, (ny+cfg.fno_padding)//2)
    modes_x = min(cfg.fno_modes_x, (nx+cfg.fno_padding)//2+1)
    return FNO2d(9, modes_y, modes_x, cfg.fno_width, cfg.fno_padding,
                 cfg.fno_blocks, 'gelu', grid_ny=ny, grid_nx=nx,
                 output_mode=cfg.output_mode)


def model_from_checkpoint(checkpoint):
    architecture = dict(checkpoint['architecture'])
    if checkpoint['model_kind'] == 'fno' and architecture.get('activation') == 'gelu':
        return FNO2d(**architecture)
    if checkpoint['model_kind'] == 'deeponet' and architecture.get('activation') == 'gelu':
        if architecture.pop('branch_type', None) not in (None, 'mlp'):
            raise ValueError('Expected an MLP DeepONet checkpoint.')
        return DeepONet(**architecture)
    raise ValueError('Expected GELU-DeepONet or GELU FNO.')


def parameter_count(model):
    return sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters())
