"""One configuration for data generation, training, reporting and Sunbird."""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import math

PROTOCOL = 'first_wall_fixed_geometry_v1'
FAMILIES = ('circle', 'rectangle')  # rectangle always has rounded corners
ORIGINAL_DATA_FIELDS = ('Lx', 'Ly', 'Nx', 'Ny', 'maxh', 'order', 'kappa', 'T_inf',
               'helium_rho', 'helium_mu', 'helium_cp', 'helium_k',
               'mass_flow_min', 'mass_flow_max', 'heat_flux_min', 'heat_flux_max',
               'D_min', 'D_max', 'W_min', 'W_max', 'H_min', 'H_max', 'corner_radius',
               'minimum_clearance', 'curved_boundary_segments', 'seed')
DATA_FIELDS = ('Lx', 'Ly', 'Nx', 'Ny', 'maxh', 'order', 'kappa', 'T_inf',
               'helium_rho', 'helium_mu', 'helium_cp', 'helium_k',
               'mass_flow_min', 'mass_flow_max', 'heat_flux_min', 'heat_flux_max',
               'D_min', 'D_max', 'W_min', 'W_max', 'H_min', 'H_max', 'corner_radius',
               'minimum_clearance', 'curved_boundary_segments', 'seed',
               'fixed_circle_diameter', 'fixed_rectangle_width', 'fixed_rectangle_height',
               'fixed_center_x', 'fixed_top_clearance')


@dataclass
class Settings:
    data_root: str = 'data'
    results_root: str = 'outputs'
    study_name: str = 'fixed_geometry'
    run_name: str = ''
    device: str = 'auto'
    cpu_threads: int = 4
    Lx: float = 0.036
    Ly: float = 0.021
    Nx: int = 128
    Ny: int = 96
    maxh: float = 0.0008
    order: int = 2
    kappa: float = 28.3
    T_inf: float = 300.0
    helium_rho: float = 6.6026
    helium_mu: float = 3.13e-5
    helium_cp: float = 5188.8
    helium_k: float = 0.24867
    mass_flow_min: float = 0.01  # kg/s PER HOLE; equal flow in every hole
    mass_flow_max: float = 0.1
    heat_flux_min: float = 0.2e6  # W/m²; pointwise bounds on spatial Fourier profiles
    heat_flux_max: float = 0.5e6
    # Original variable-geometry ranges are replay controls only. New FEM
    # channels always use the fixed_* dimensions and clearance below.
    D_min: float = 0.008
    D_max: float = 0.014
    W_min: float = 0.008
    W_max: float = 0.014
    H_min: float = 0.006
    H_max: float = 0.012
    corner_radius: float = 0.001
    minimum_clearance: float = 0.0016  # outer walls and between holes
    curved_boundary_segments: int = 96
    seed: int = 42
    fixed_circle_diameter: float = 0.012
    fixed_rectangle_width: float = 0.015
    fixed_rectangle_height: float = 0.012
    fixed_center_x: float = 0.018
    fixed_top_clearance: float = 0.003
    # Replay the original variable-geometry design before replacing geometry.
    source_dataset: str = '../Siren Study/data/study_631869f3694f/dataset.npz'
    source_training_cases_per_family: int = 800
    source_validation_cases_per_family: int = 50
    source_test_cases_per_family: int = 50
    training_cases_per_family: int = 400
    validation_cases_per_family: int = 50
    test_cases_per_family: int = 50
    ood_cases_per_family: int = 50
    train_size: int = 0  # per family; zero selects the complete training pool
    tuning_size: int = 200
    scaling_sizes: tuple = (400,)
    study_seeds: tuple = (321, 777, 2026, 31415, 27182)
    tuning_seeds: tuple = (123,)
    tuning_activations: tuple = ('gelu',)
    tuning_layers: tuple = (2, 4, 6, 8, 10)
    tuning_neurons: tuple = (10, 20, 40, 80, 160)
    tuning_learning_rates: tuple = (3e-4, 1e-3, 3e-3)
    tuning_epochs: int = 5000
    epochs: int = 5000
    batch_size: int = 8
    lr: float = 1e-3
    latent_dim: int = 128
    branch_hidden: tuple = (256, 256)
    trunk_hidden: tuple = (128, 128)
    deeponet_activation: str = 'gelu'
    deeponet_branch: str = 'mlp'  # mlp, cnn_profile, cnn_coefficients
    operator: str = 'deeponet'  # 'deeponet' or 'fno'
    # OUTPUT MODE (applies to both operators; main comparison uses 'temperature')
    #   temperature   : network predicts the scaled temperature directly
    #   flux_factored : network sees SDF and mass flow only and predicts g, with
    #                   T = T_inf + (q / q_ref) * g  (exact linearity in heat flux)
    output_mode: str = 'temperature'
    # FNO (2D Fourier neural operator on the same 128 x 96 grid)
    fno_width: int = 32
    fno_blocks: int = 4
    fno_modes_y: int = 12
    fno_modes_x: int = 16
    fno_padding: int = 8
    fno_activation: str = 'gelu'
    fno_load_encoding: str = 'coefficients'  # 'profile' (5 channels) or 'coefficients' (9 channels)
    fno_tuning_blocks: tuple = (2, 3, 4, 5, 6)
    fno_tuning_widths: tuple = (16, 24, 32, 48, 64)
    fno_tuning_modes: tuple = (8, 12, 16, 20)  # modes_y; modes_x follows the grid aspect ratio
    fno_tuning_activations: tuple = ('gelu',)  # FNO grids: GELU only (decided 2026-12-08)
    # Held-out evaluation: the ID test split always; the two-hole OOD split only if use_ood
    use_ood: bool = False
    # flux_factored ablation: q_ref in W/m2 (0 = mean training heat flux)
    reference_heat_flux: float = 0.0
    variant: str = 'custom'
    precision: str = 'fp32'
    point_chunk: int = 2048
    grad_clip: float = 1.0
    checkpoint_every: int = 50
    resume: bool = False
    training_seed: int = 123
    early_stop_patience: int = 800
    scheduler_patience: int = 200
    scheduler_factor: float = 0.5
    save_pdf_figures: bool = True
    test_case_number: int = 0

    def __post_init__(self):
        from src.activation_spec import ACTIVATIONS
        for name in ('Lx', 'Ly', 'maxh', 'kappa', 'T_inf', 'helium_rho', 'helium_mu',
                     'helium_cp', 'helium_k', 'lr', 'corner_radius', 'minimum_clearance'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        for stem in ('mass_flow', 'heat_flux', 'D', 'W', 'H'):
            lo, hi = getattr(self, stem+'_min'), getattr(self, stem+'_max')
            if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo < hi):
                raise ValueError(f'{stem} needs finite positive minimum < maximum.')
        if 2*self.corner_radius >= min(self.W_min, self.H_min):
            raise ValueError('Corner radius must be smaller than half the minimum side.')
        for name in ('Nx', 'Ny', 'order', 'cpu_threads', 'training_cases_per_family',
                     'validation_cases_per_family', 'test_cases_per_family', 'ood_cases_per_family',
                     'epochs', 'tuning_epochs', 'batch_size', 'latent_dim', 'point_chunk',
                     'checkpoint_every', 'early_stop_patience', 'scheduler_patience', 'curved_boundary_segments',
                     'fno_width', 'fno_blocks', 'fno_modes_y', 'fno_modes_x'):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f'{name} must be a positive integer.')
            setattr(self, name, int(value))
        if min(self.Nx, self.Ny) < 8 or self.curved_boundary_segments < 24:
            raise ValueError('Use a grid of at least 8x8 and at least 24 curved-boundary segments.')
        for name in ('branch_hidden', 'trunk_hidden', 'scaling_sizes', 'tuning_layers', 'tuning_neurons',
                     'fno_tuning_blocks', 'fno_tuning_widths', 'fno_tuning_modes'):
            values = tuple(getattr(self, name))
            if not values or any(isinstance(v, bool) or int(v) != v or v < 1 for v in values):
                raise ValueError(f'{name} must contain positive integers.')
            setattr(self, name, values)
        for name in ('study_seeds', 'tuning_seeds'):
            values = tuple(getattr(self, name))
            if not values or len(set(values)) != len(values) or any(int(v) != v or v < 0 for v in values):
                raise ValueError(f'{name} must contain distinct nonnegative integer seeds.')
            setattr(self, name, values)
        if self.scaling_sizes != tuple(sorted(set(self.scaling_sizes))):
            raise ValueError('scaling_sizes must be increasing and distinct.')
        if self.deeponet_branch not in ('mlp', 'cnn_profile', 'cnn_coefficients'):
            raise ValueError('Unsupported DeepONet branch.')
        if self.operator not in ('deeponet', 'fno'):
            raise ValueError("operator must be 'deeponet' or 'fno'.")
        if self.output_mode != 'temperature':
            raise ValueError("Spatial loading requires temperature mode; scalar flux factoring is invalid.")
        self.fno_tuning_activations = tuple(self.fno_tuning_activations)
        if (not self.fno_tuning_activations or len(set(self.fno_tuning_activations)) != len(self.fno_tuning_activations)
                or any(v not in ACTIVATIONS for v in self.fno_tuning_activations)):
            raise ValueError('fno_tuning_activations: distinct choices from tanh, gelu, silu and relu.')
        if not isinstance(self.use_ood, bool):
            raise ValueError('use_ood must be true or false.')
        if not math.isfinite(self.reference_heat_flux) or self.reference_heat_flux < 0:
            raise ValueError('reference_heat_flux must be zero (training mean) or a positive flux in W/m2.')
        if self.fno_load_encoding not in ('profile', 'coefficients'):
            raise ValueError('fno_load_encoding must be profile or coefficients.')
        if self.fno_activation not in ACTIVATIONS:
            raise ValueError('fno_activation must be tanh, gelu, silu or relu.')
        if isinstance(self.fno_padding, bool) or int(self.fno_padding) != self.fno_padding or self.fno_padding < 0:
            raise ValueError('fno_padding must be a nonnegative integer.')
        self.fno_padding = int(self.fno_padding)
        for name in ('tuning_layers', 'tuning_neurons', 'fno_tuning_blocks', 'fno_tuning_widths', 'fno_tuning_modes'):
            if len(set(getattr(self, name))) != len(getattr(self, name)):
                raise ValueError(f'{name} must contain distinct choices.')
        if not self.tuning_learning_rates or any(not math.isfinite(v) or v <= 0 for v in self.tuning_learning_rates):
            raise ValueError('tuning_learning_rates must contain positive finite values.')
        self.tuning_activations = tuple(self.tuning_activations)
        if (not self.tuning_activations or len(set(self.tuning_activations)) != len(self.tuning_activations)
                or any(v not in ACTIVATIONS for v in self.tuning_activations)
                or self.deeponet_activation not in ACTIVATIONS):
            raise ValueError('Choose distinct activations from tanh, gelu, silu and relu.')
        if self.train_size < 0 or self.train_size > self.training_cases_per_family:
            raise ValueError('train_size must lie within the per-family training pool.')
        if not 0 < self.scheduler_factor < 1 or self.precision != 'fp32':
            raise ValueError('Use FP32 and a scheduler factor between zero and one.')
        for name in ('seed', 'training_seed'):
            if isinstance(getattr(self, name), bool) or int(getattr(self, name)) != getattr(self, name) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a nonnegative integer.')
            setattr(self, name, int(getattr(self, name)))
        if not math.isfinite(self.grad_clip) or self.grad_clip < 0:
            raise ValueError('grad_clip must be finite and nonnegative.')
        for value in (self.study_name, self.run_name):
            if value in ('.', '..') or '/' in value or '\\' in value:
                raise ValueError('Study and run names must be simple directory names.')
        if not self.study_name:
            raise ValueError('study_name must not be empty.')

        if self.deeponet_activation != 'gelu' or self.tuning_activations != ('gelu',):
            raise ValueError('Fixed Geometry Study uses GELU in both DeepONet networks.')
        if self.fno_activation != 'gelu' or self.fno_tuning_activations != ('gelu',):
            raise ValueError('Fixed Geometry Study retains GELU FNO.')
        if self.use_ood:
            raise ValueError('This study evaluates operating conditions on two fixed geometries only.')
        for name in ('fixed_circle_diameter', 'fixed_rectangle_width', 'fixed_rectangle_height',
                     'fixed_center_x', 'fixed_top_clearance'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        for role in ('training', 'validation', 'test'):
            source = getattr(self, f'source_{role}_cases_per_family')
            count = getattr(self, f'{role}_cases_per_family')
            if isinstance(source, bool) or int(source) != source or source < count:
                raise ValueError(f'{role} count must fit the original source design.')
        from src.data.fixed_geometry import fixed_case
        from src.fem.geometry import case_boundaries
        for family in FAMILIES:
            case_boundaries(self, fixed_case(self, family))

    @property
    def active_tuning_activations(self):
        """Activation grids tuned for this operator."""
        return self.fno_tuning_activations if self.operator == 'fno' else self.tuning_activations

    @property
    def held_out_splits(self):
        return ('test', 'ood') if self.use_ood else ('test',)

    def held_out_hashes(self):
        from src.data.design import file_digest
        hashes = {'id': file_digest(self.dataset_path)}
        if self.use_ood:
            hashes['ood'] = file_digest(self.ood_dataset_path)
        return hashes

    @property
    def active_activation(self):
        return self.fno_activation if self.operator == 'fno' else self.deeponet_activation

    @property
    def model_tag(self):
        """Run-name prefix: operator plus '_qf' for the heat-flux-factored ablation."""
        return self.operator + ('_qf' if self.output_mode == 'flux_factored' else '')

    @property
    def physics(self):
        return {'protocol': PROTOCOL, **{name: getattr(self, name) for name in DATA_FIELDS},
                'roughness_m': 0.0, 'flow_definition': 'equal_mass_flow_per_hole',
                'correlation': 'smooth_colebrook_darcy_gnielinski_Re_gt_3000',
                'fixed_rectangle_rotation': 0.0, 'operating_source': 'original_spatial_replay_v1',
                'source_counts': [self.source_training_cases_per_family,
                                  self.source_validation_cases_per_family,
                                  self.source_test_cases_per_family]}

    @property
    def data_id(self):
        spec = {**self.physics, 'training_cases_per_family': self.training_cases_per_family,
                'validation_cases_per_family': self.validation_cases_per_family,
                'test_cases_per_family': self.test_cases_per_family,
                'design': 'fixed_geometry_original_operating_prefix_v1'}
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]

    @property
    def case_tag(self):
        return f'{self.study_name}_{self.data_id}'

    @property
    def dataset_path(self):
        return str(Path(self.data_root)/f'study_{self.data_id}'/'dataset.npz')

    @property
    def ood_dataset_path(self):
        return str(Path(self.dataset_path).parent/f'ood_two_holes_N{self.ood_cases_per_family:04d}.npz')

    @property
    def output_root(self):
        return Path(self.results_root)

    @property
    def study_dir(self):
        return self.output_root/'study_results'/self.case_tag

    @property
    def outdir(self):
        return str(self.study_dir/self.run_name)

    @property
    def log_outdir(self):
        return str(self.output_root/'logs'/self.case_tag/self.run_name)

    @property
    def checkpoint_outdir(self):
        return str(self.output_root/'checkpoints'/self.case_tag/self.run_name)

    @property
    def model_path(self):
        return str(Path(self.checkpoint_outdir)/'best_model.pt')

    @property
    def training_geometry_counts(self):
        return {family: self.training_cases_per_family for family in FAMILIES}

    def existing_output_path(self, kind, *parts):
        return self.output_root/kind/self.case_tag/Path(*parts)

    def ensure_directories(self):
        for path in (self.outdir, self.log_outdir, self.checkpoint_outdir):
            Path(path).mkdir(parents=True, exist_ok=True)

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2)+'\n', encoding='utf-8')
