"""The four activation grids share the same architecture and training budget."""
GRID_ACTIVATIONS = {'grid_siren': 'siren', 'grid_gelu': 'gelu'}
ACTIVATIONS = tuple(GRID_ACTIVATIONS.values())
ACTIVATION_LABELS = {'siren': 'SIREN', 'gelu': 'GELU'}


def grid_stage(activation):
    return next(stage for stage, name in GRID_ACTIVATIONS.items() if name == activation)
