"""Spatially weighted response metrics for first-wall thermal surrogates.

Zienkiewicz Institute for Modelling, Data and AI, Swansea University.
All temperatures are in K; all wall fluxes in W/m².
"""
from dataclasses import dataclass
import numpy as np


def _vector(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return array


def _weights(values, size):
    weights = _vector(values, "quadrature weights")
    if weights.size != size or np.any(weights <= 0):
        raise ValueError("Expected one positive physical quadrature weight per point")
    return weights / weights.sum()


def rms(values, weights):
    """Measure-normalized quadrature approximation to the spatial L² norm."""
    values = _vector(values, "field")
    weights = _weights(weights, values.size)
    return float(np.sqrt(np.dot(weights, values**2)))


@dataclass(frozen=True)
class ResponseMetrics:
    input_rms_W_m2: float
    reference_response_rms_K: float
    prediction_response_rms_K: float
    reference_gain_m2K_W: float
    prediction_gain_m2K_W: float
    gain_relative_error: float | None
    alignment: float | None
    response_relative_l2: float | None
    response_rmse_K: float


def compare_response(delta_q, delta_reference, delta_prediction,
                     wall_weights, solid_weights):
    """Compare paired perturbations on identical geometry and mass flow.

    Both temperature responses MUST be evaluated at identical solid points.
    Zero input is invalid; zero reference/prediction norms make the relevant
    ratios or alignment undefined (None), not zero or an epsilon-regularized
    numerical artifact.
    """
    reference = _vector(delta_reference, "reference response")
    prediction = _vector(delta_prediction, "predicted response")
    if reference.shape != prediction.shape:
        raise ValueError("Reference and prediction must share quadrature points")
    weights = _weights(solid_weights, reference.size)
    qnorm = rms(delta_q, wall_weights)
    if qnorm == 0:
        raise ValueError("Response gain requires a nonzero loading perturbation")
    norm_ref = rms(reference, weights)
    norm_pred = rms(prediction, weights)
    error = rms(prediction - reference, weights)
    alignment = None
    if norm_ref > 0 and norm_pred > 0:
        alignment = float(np.clip(np.dot(weights, (reference/norm_ref) *
                                        (prediction/norm_pred)), -1, 1))
    return ResponseMetrics(
        qnorm, norm_ref, norm_pred, norm_ref/qnorm, norm_pred/qnorm,
        abs(norm_pred-norm_ref)/norm_ref if norm_ref else None,
        alignment, error/norm_ref if norm_ref else None, error)
