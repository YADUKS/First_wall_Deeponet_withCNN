"""DeepONet or FNO construction from the settings, and exact checkpoint reconstruction."""
from .deeponet import DeepONet
from .cnn_deeponet import CNNDeepONet
from .fno import FNO2d
from src.activation_spec import ACTIVATIONS


def operating_channels(output_mode):
    """Operating inputs seen by the network: (mass flow, heat flux) or mass flow only."""
    return 1 if output_mode == 'flux_factored' else 6


def fno_modes_x(modes_y, ny, nx):
    """Isotropic resolution in physical index space: modes_x follows the grid aspect ratio."""
    return max(1, int(round(modes_y * nx / ny)))


def apply_variant(cfg):
    if cfg.operator not in ('deeponet', 'fno') or cfg.variant not in ('baseline', 'custom'):
        raise ValueError('Operator must be deeponet or fno; variant baseline or custom.')
    if cfg.deeponet_activation not in ACTIVATIONS or cfg.fno_activation not in ACTIVATIONS:
        raise ValueError('Activation must be tanh, gelu, silu or relu.')
    for widths in (cfg.branch_hidden, cfg.trunk_hidden):
        if not widths or any(int(w) != w or w < 1 for w in widths):
            raise ValueError('Hidden widths must be positive integers.')


def build_model(cfg, ny, nx):
    extra = operating_channels(cfg.output_mode)
    if cfg.operator == 'deeponet':
        if cfg.deeponet_branch != 'mlp':
            return CNNDeepONet(ny, nx, 5 if cfg.deeponet_branch == 'cnn_profile' else 9,
                               cfg.trunk_hidden, cfg.latent_dim, cfg.deeponet_activation,
                               output_mode=cfg.output_mode)
        return DeepONet(ny * nx + extra, cfg.branch_hidden, cfg.trunk_hidden,
                        cfg.latent_dim, cfg.deeponet_activation, output_mode=cfg.output_mode)
    # MODES CANNOT EXCEED WHAT THE PADDED GRID HOLDS (matters on tiny test grids only)
    modes_y = min(cfg.fno_modes_y, (ny + cfg.fno_padding) // 2)
    modes_x = min(cfg.fno_modes_x, (nx + cfg.fno_padding) // 2 + 1)
    input_channels = {'profile': 5, 'coefficients': 9}[cfg.fno_load_encoding]
    return FNO2d(input_channels, modes_y, modes_x, cfg.fno_width, cfg.fno_padding, cfg.fno_blocks,
                 cfg.fno_activation, grid_ny=ny, grid_nx=nx, output_mode=cfg.output_mode)


def model_from_checkpoint(checkpoint):
    if checkpoint['model_kind'] == 'deeponet':
        arch = dict(checkpoint['architecture'])
        if arch.pop('branch_type', None) == 'cnn':
            return CNNDeepONet(**arch)
        return DeepONet(**arch)
    if checkpoint['model_kind'] == 'fno':
        return FNO2d(**checkpoint['architecture'])
    raise ValueError('Checkpoint holds an unsupported model: %s' % checkpoint['model_kind'])


def parameter_count(model):
    """Real trainable scalars; a complex weight counts as two."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
