# Adapted from prajwal1798/Feature_Extraction, commit 6c0d0e1 (GPL-3.0).
# =============================================================================
# RUNTIME: DEVICE, SEEDS, OPERATOR INPUTS, ONE EPOCH, INFERENCE, CHECKPOINTS
#
# Everything here is shared by training (trainer.py), evaluation
# (analysis/metrics.py) and timing (analysis/benchmark.py), so the three
# always feed the networks in exactly the same way.
#
# INPUT SCALING (fixed from the TRAINING cases, stored in the checkpoint):
#     phi_hat = (phi - sdf_mean) / sdf_std          one mean / std for all points
#
# OPERATOR INPUTS built from phi_hat (shape (B, Ny*Nx)):
#     DeepONet branch : [phi_hat, normalized mass flow, heat flux] (B, Ny*Nx+2)
#     DeepONet trunk  : [x/Lx, y/Ly, phi_hat(x, y)] per point    (B, Q, 3)
#
# LOSS: masked mean squared error of the scaled temperature over the solid
# points of the whole batch,
#     L = sum_i sum_j m_ij (T^pred_ij - T_ij)^2  /  sum_i sum_j m_ij
# =============================================================================

# =============================================================================
# VARIABLES (listed once)
#
#   coordinates   : grid points scaled to [0,1]^2, tensor (Ny*Nx, 2)
#   normalization : temperature, SDF and two operating-input scales
#   point_chunk   : DeepONet trunk points evaluated per forward/backward piece
#   valid_points  : number of solid points in the batch (sum of the mask)
# =============================================================================

import os
import random
from pathlib import Path

import numpy as np
import torch

from ..data.protocol import sha256_file
from ..models.build import model_from_checkpoint


# =============================================================================
# DEVICE AND REPRODUCIBILITY
#
# FP32 everywhere, TF32 disabled, deterministic algorithms required, so a
# run repeated with the same seed on the same machine gives the same numbers.
# CUDA is required unless the CPU is asked for explicitly (no silent fallback).
# =============================================================================
def configure_device(cfg):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install CUDA-enabled PyTorch; no CPU fallback.")
    if cfg.precision != "fp32":
        raise ValueError("This study uses FP32.")

    requested = cfg.device
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    torch.set_num_threads(cfg.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    if device.type == "cuda":
        test = torch.ones((16, 16), device=device)
        (test @ test).sum().item()
        print("Using CUDA:", torch.cuda.get_device_name(0), flush=True)
    else:
        print("Using CPU (explicit request)", flush=True)

    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# OPERATOR INPUTS
# =============================================================================
def normalize_trunk_coordinates(coords, Lx, Ly):
    coordinates = np.array(coords, dtype=np.float32, copy=True)
    coordinates[:, 0] = coordinates[:, 0] / Lx
    coordinates[:, 1] = coordinates[:, 1] / Ly
    return coordinates


def build_case_dependent_trunk_input(coordinates, sdf):
    # (Q, 2) coordinates and (B, Q) SDF  ->  (B, Q, 3) = [x/Lx, y/Ly, phi_hat]
    batch_size = sdf.shape[0]
    coordinates = coordinates.unsqueeze(0).expand(batch_size, -1, -1)
    return torch.cat((coordinates, sdf.unsqueeze(-1)), dim=-1)


def scale_sdf(sdf, normalization):
    return (sdf - normalization["sdf_mean"]) / normalization["sdf_std"]


def _mode(model_or_mode):
    return getattr(model_or_mode, 'output_mode', model_or_mode) or 'temperature'


def normalized_operating(operating, normalization, like, output_mode='temperature'):
    """(B,2) raw [mass flow per hole, heat flux] -> z-scored (B,2), or (B,1) mass flow only
    in the flux_factored ablation (the network must not see q there)."""
    if operating is None or operating.ndim != 2 or operating.shape != (len(like), 6):
        raise ValueError('Expected operating inputs (B,6): mass flow and five Fourier coefficients.')
    mean = torch.as_tensor(normalization['operating_mean'], device=like.device, dtype=like.dtype)
    std = torch.as_tensor(normalization['operating_std'], device=like.device, dtype=like.dtype)
    scaled = (operating.to(device=like.device, dtype=like.dtype)-mean)/std
    return scaled[:, :1] if _mode(output_mode) == 'flux_factored' else scaled


def conditioned_branch_input(scaled_sdf, operating, normalization, output_mode='temperature', coordinates=None):
    """DeepONet branch: SDF plus normalized per-case scalars; trunk remains (x,y,local SDF)."""
    if getattr(output_mode, 'architecture', {}).get('branch_type') == 'cnn':
        model = output_mode
        if coordinates is None:
            ny, nx = model.grid_shape
            xs = torch.linspace(0, 1, nx, device=scaled_sdf.device, dtype=scaled_sdf.dtype)
            ys = torch.linspace(0, 1, ny, device=scaled_sdf.device, dtype=scaled_sdf.dtype)
            coordinates = torch.stack(torch.meshgrid(xs, ys, indexing='xy'), -1).reshape(-1, 2)
        if model.architecture['input_channels'] == 5:
            return fno_input(scaled_sdf, coordinates, operating, normalization, model)
        ny, nx = model.grid_shape
        xy = coordinates.T.reshape(1, 2, ny, nx).expand(len(scaled_sdf), -1, -1, -1)
        fields = normalized_operating(operating, normalization, scaled_sdf, model)
        fields = fields[:, :, None, None].expand(-1, -1, ny, nx)
        return torch.cat((scaled_sdf.reshape(-1,1,ny,nx), xy, fields), dim=1)
    return torch.cat((scaled_sdf, normalized_operating(operating, normalization, scaled_sdf, output_mode)), dim=1)


def fno_input(scaled_sdf, coordinates, operating, normalization, model):
    """FNO channels (B, C, Ny, Nx): [phi_hat, x/Lx, y/Ly, operating scalars as constant fields].
    Grid points are ordered row-major in y (index = iy*Nx + ix), as in generate.coordinates."""
    ny, nx = model.grid_shape
    batch = scaled_sdf.shape[0]
    if scaled_sdf.shape[1] != ny*nx:
        raise ValueError('SDF does not match the FNO grid.')
    sdf = scaled_sdf.reshape(batch, 1, ny, nx)
    xy = coordinates.T.reshape(1, 2, ny, nx).expand(batch, -1, -1, -1).to(sdf.dtype)
    # Encoding is inferred from serialized architecture, so checkpoint inference
    # cannot silently use a different conditioning representation.
    n_channels = model.architecture['input_channels']
    op = normalized_operating(operating, normalization, scaled_sdf, model)
    if n_channels == 9:
        # [SDF, x/Lx, y/Ly, m, q0, a1, b1, a2, b2].
        # Six independent scalars use the SAME training-pool statistics as DeepONet.
        # Replication supplies no extra independent information; no q(x) reconstruction.
        fields = op[:, :, None, None].expand(-1, -1, ny, nx)
        return torch.cat((sdf, xy, fields), dim=1)
    if n_channels != 5:
        raise ValueError(f'Unsupported FNO input channel count: {n_channels}')
    mass = op[:, :1]
    mass = mass[:, :, None, None].expand(-1, -1, ny, nx)
    q0, a1, b1, a2, b2 = operating[:, 1:].to(sdf.dtype).unbind(dim=1)
    t = 2*torch.pi*xy[:, 0]
    q = (q0[:, None, None]+a1[:, None, None]*torch.cos(t)
         +b1[:, None, None]*torch.sin(t)+a2[:, None, None]*torch.cos(2*t)
         +b2[:, None, None]*torch.sin(2*t))
    q = (q-normalization['operating_mean'][1])/normalization['operating_std'][1]
    return torch.cat((sdf, xy, mass, q[:, None]), dim=1)


def apply_output_mode(raw, operating, normalization, output_mode):
    """Scaled temperature from the network output.
    temperature   : identity.
    flux_factored : T_hat = (T_inf - T_min)/(T_max - T_min) + (q/q_ref) * g, exactly
                    linear in the heat flux q; q_ref is the training-pool mean flux."""
    if _mode(output_mode) == 'temperature':
        return raw
    span = normalization['T_max']-normalization['T_min']
    offset = (normalization['T_inf']-normalization['T_min'])/span
    ratio = operating[:, 1].to(device=raw.device, dtype=raw.dtype)/normalization['q_ref']
    return offset + ratio.reshape(-1, *([1]*(raw.ndim-1)))*raw


def fno_forward(model, scaled_sdf, coordinates, operating, normalization):
    """Full-grid FNO prediction of the scaled temperature, shape (B, Ny*Nx)."""
    raw = model(fno_input(scaled_sdf, coordinates, operating, normalization, model)).flatten(1)
    return apply_output_mode(raw, operating, normalization, model)


# =============================================================================
# ONE TRAINING EPOCH
#
# DeepONet: the branch is evaluated once per batch; the trunk and the loss
# are evaluated on chunks of point_chunk points, and backward() is called
# per chunk. Each chunk's loss is divided by the number of solid points of
# the WHOLE batch, so the gradients of all chunks add up to exactly the
# gradient of the full-batch loss L. One optimizer step per batch.
# FNO: one full-grid forward/backward per batch with the same loss L.
# Returns the point-weighted training MSE of the epoch.
# =============================================================================
def train_epoch(model, loader, coordinates, optimizer, cfg, normalization, device, diagnostics=None):
    model.train()
    total_squared_error = torch.zeros((), device=device)
    total_valid_points = torch.zeros((), device=device)
    for batch_index, (sdf, mask, temperature, operating) in enumerate(loader):
        sdf = sdf.to(device, non_blocking=True)
        sdf = scale_sdf(sdf, normalization)
        mask = mask.to(device, non_blocking=True)
        temperature = temperature.to(device, non_blocking=True)
        operating = operating.to(device, non_blocking=True)
        valid_points = mask.sum().clamp_min(1)
        optimizer.zero_grad(set_to_none=True)
        if model.model_kind == 'fno':
            prediction = fno_forward(model, sdf, coordinates, operating, normalization)
            squared_error = ((prediction-temperature)**2*mask).sum()
            (squared_error/valid_points).backward()
            total_squared_error += squared_error.detach()
        else:
            branch_features = model.branch(conditioned_branch_input(sdf, operating, normalization, model, coordinates))
            if diagnostics is not None and batch_index == 0:
                diagnostics['branch_feature_rms'] = float(branch_features.detach().square().mean().sqrt())
                with torch.no_grad():
                    query = build_case_dependent_trunk_input(coordinates[:cfg.point_chunk], sdf[:, :cfg.point_chunk])
                    diagnostics['trunk_feature_rms'] = float(model.trunk(query).square().mean().sqrt())
            cnn = model.architecture.get('branch_type') == 'cnn'
            branch_graph = branch_features
            if cnn:
                branch_features = branch_graph.detach().requires_grad_(True)
            n_points = sdf.shape[1]
            for first in range(0, n_points, cfg.point_chunk):
                last = min(first + cfg.point_chunk, n_points)
                trunk_input = build_case_dependent_trunk_input(coordinates[first:last],
                                                               sdf[:, first:last])
                prediction = apply_output_mode(model.forward_from_branch(branch_features, trunk_input),
                                               operating, normalization, model)
                error = prediction - temperature[:, first:last]
                squared_error = (error ** 2 * mask[:, first:last]).sum()
                loss = squared_error / valid_points
                # KEEP THE BRANCH GRAPH UNTIL THE LAST CHUNK
                loss.backward(retain_graph=(not cnn and last < n_points))
                total_squared_error += squared_error.detach()
            if cnn:
                branch_graph.backward(branch_features.grad)
        if diagnostics is not None and batch_index == 0:
            networks = (('branch', model.branch), ('trunk', model.trunk)) if model.model_kind == 'deeponet' else ()
            for name, network in networks:
                gradients = [p.grad.detach() for p in network.parameters() if p.grad is not None]
                diagnostics[name+'_gradient_rms'] = float((sum(g.square().sum() for g in gradients)/sum(g.numel() for g in gradients)).sqrt())
            diagnostics['gradient_norm_before_clip'] = float(torch.stack([
                p.grad.detach().norm() for p in model.parameters() if p.grad is not None]).norm())
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip,
                                           error_if_nonfinite=True)
        optimizer.step()
        total_valid_points += valid_points
    loss_value = float((total_squared_error / total_valid_points).item())
    if not np.isfinite(loss_value):
        raise FloatingPointError("Nonfinite training loss")
    return loss_value


# =============================================================================
# PREDICTION OF THE SCALED TEMPERATURE FOR A BATCH OF RAW SDF FIELDS
# Returns a tensor of shape (B, Ny*Nx).
# =============================================================================
@torch.inference_mode()
def predict_tensor(model, raw_sdf, coordinates, normalization, chunk=2048, operating=None):
    model.eval()
    sdf = scale_sdf(raw_sdf, normalization)
    if operating is not None:
        operating = operating.to(sdf.device)
    if model.model_kind == 'fno':
        return fno_forward(model, sdf, coordinates, operating, normalization)
    branch_features = model.branch(conditioned_branch_input(sdf, operating, normalization, model, coordinates))
    pieces = []
    for first in range(0, sdf.shape[1], chunk):
        last = min(first + chunk, sdf.shape[1])
        trunk_input = build_case_dependent_trunk_input(coordinates[first:last], sdf[:, first:last])
        pieces.append(model.forward_from_branch(branch_features, trunk_input))
    return apply_output_mode(torch.cat(pieces, dim=1), operating, normalization, model)


# =============================================================================
# ARBITRARY QUERY LOCATIONS (branch sensors / FNO grid remain fixed)
#
# DeepONet evaluates its trunk at the query points. FNO predicts on its grid
# and is bilinearly interpolated to the queries (grid spans [0,1]^2 inclusive).
# =============================================================================
@torch.inference_mode()
def predict_query_points(model, raw_branch_sdf, coordinates, raw_query_sdf, normalization, chunk=2048, operating=None):
    """Both SDFs use the saved length scale.

    coordinates: (Q, 2), already normalized as during training.
    raw_branch_sdf: (B, Ny*Nx); raw_query_sdf: (B, Q), before SDF z-scoring.
    """
    if (raw_branch_sdf.ndim != 2 or coordinates.ndim != 2 or coordinates.shape[1] != 2
            or raw_query_sdf.ndim != 2 or raw_query_sdf.shape != (raw_branch_sdf.shape[0], len(coordinates))
            or len(coordinates) == 0 or chunk < 1):
        raise ValueError('Expected branch (B,N), query coordinates (Q,2), local SDF (B,Q), Q>0 and chunk>0.')
    model.eval()
    if operating is not None:
        operating = operating.to(raw_branch_sdf.device)
    if model.model_kind == 'fno':
        ny, nx = model.grid_shape
        xs = torch.linspace(0, 1, nx, device=raw_branch_sdf.device, dtype=raw_branch_sdf.dtype)
        ys = torch.linspace(0, 1, ny, device=raw_branch_sdf.device, dtype=raw_branch_sdf.dtype)
        grid_xy = torch.stack(torch.meshgrid(xs, ys, indexing='xy'), -1).reshape(-1, 2)
        field = fno_forward(model, scale_sdf(raw_branch_sdf, normalization), grid_xy, operating, normalization)
        field = field.reshape(-1, 1, ny, nx)
        query = (coordinates*2-1).to(field.dtype)[None, None].expand(len(field), -1, -1, -1)
        return torch.nn.functional.grid_sample(field, query, mode='bilinear', align_corners=True).reshape(len(field), -1)
    branch = model.branch(conditioned_branch_input(scale_sdf(raw_branch_sdf, normalization), operating, normalization, model))
    local_sdf = scale_sdf(raw_query_sdf, normalization)
    pieces = []
    for first in range(0, len(coordinates), chunk):
        last = min(first+chunk, len(coordinates))
        trunk = build_case_dependent_trunk_input(coordinates[first:last], local_sdf[:, first:last])
        pieces.append(model.forward_from_branch(branch, trunk))
    return apply_output_mode(torch.cat(pieces, dim=1), operating, normalization, model)


# =============================================================================
# VALIDATION LOSS (same masked MSE as training, no gradients)
# =============================================================================
@torch.inference_mode()
def validate(model, loader, coordinates, cfg, normalization, device):
    model.eval()
    total_squared_error = torch.zeros((), device=device)
    total_valid_points = torch.zeros((), device=device)

    for sdf, mask, temperature, operating in loader:
        sdf = sdf.to(device, non_blocking=True)
        prediction = predict_tensor(model, sdf, coordinates, normalization, cfg.point_chunk, operating=operating)
        mask = mask.to(device, non_blocking=True)
        temperature = temperature.to(device, non_blocking=True)

        total_squared_error += ((prediction - temperature) ** 2 * mask).sum()
        total_valid_points += mask.sum()

    loss_value = float((total_squared_error / total_valid_points).item())
    if not np.isfinite(loss_value):
        raise FloatingPointError("Nonfinite validation loss")
    return loss_value


# =============================================================================
# CHECKPOINTS
# =============================================================================
def atomic_torch_save(payload, path):
    path = Path(path)
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.partial.pt")
    try:
        torch.save(payload, temporary)
        from src.continuation import atomic_replace
        atomic_replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


# =============================================================================
# LOAD THE BEST CHECKPOINT OF cfg.run_name AND CHECK IT AGAINST THE DATA
#
# The checkpoint must belong to this dataset (SHA-256), grid, temperature
# scale and split; otherwise the comparison would be meaningless.
# external = True : two-hole OOD set, checked against the training
#                   dataset it was scaled with.
# Returns: model (eval mode), checkpoint dictionary, coordinates tensor
# =============================================================================
def load_checkpoint(cfg, data, device, external=False):
    checkpoint = torch.load(cfg.model_path, map_location=device, weights_only=True)

    if checkpoint.get("code_protocol") != "hybrid_architecture_v1":
        raise ValueError("Use a checkpoint produced by this package; preserve old runs separately.")
    if checkpoint["model_kind"] != cfg.operator:
        raise ValueError("Checkpoint operator differs from requested operator")

    if external:
        dataset_hash = str(data["source_training_sha256"][0])
    else:
        dataset_hash = sha256_file(cfg.dataset_path)
    if checkpoint["dataset_sha256"] != dataset_hash:
        raise ValueError("Checkpoint and dataset do not match")

    for key in ("Nx", "Ny", "Lx", "Ly"):
        if not np.isclose(data[key][0], checkpoint["grid"][key], rtol=0, atol=1e-10):
            raise ValueError("Grid mismatch: " + key)
    for key in ("T_min", "T_max"):
        if not np.isclose(data[key][0], checkpoint["normalization"][key], rtol=0, atol=1e-6):
            raise ValueError("Temperature scaling mismatch: " + key)
    if not external:
        for key in ("val_idx", "test_idx"):
            if not np.array_equal(data[key], checkpoint["splits"][key]):
                raise ValueError("Split mismatch: " + key)

        # THE RUN MAY HAVE USED ONLY THE FIRST N TRAINING CASES (train_size)
        trained_on = np.asarray(checkpoint["splits"]["train_idx"])
        from ..data.dataset import training_prefix
        expected = training_prefix(data, checkpoint["settings"]["train_size"])
        if not np.array_equal(expected, trained_on):
            raise ValueError("Split mismatch: train_idx")

    model = model_from_checkpoint(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    coordinates = normalize_trunk_coordinates(data["coords"], checkpoint["grid"]["Lx"],
                                              checkpoint["grid"]["Ly"])
    coordinates = torch.as_tensor(coordinates, device=device)

    return model, checkpoint, coordinates


def get_device(cfg):
    return str(configure_device(cfg))
