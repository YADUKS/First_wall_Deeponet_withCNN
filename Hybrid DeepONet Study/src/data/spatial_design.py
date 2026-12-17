"""Reproducible spatial first-wall load design (SI units).

Two Fourier harmonics; pointwise admissibility is guaranteed analytically.
Geometry construction delegates to the unchanged original make_case function.
"""
from itertools import islice
import numpy as np
from scipy.stats import qmc
from src.data.generate import make_case
from src.fem.geometry import geometry_key

VERSION = "spatial_fourier2_halton_v1"
ROLES = ("train", "val", "test")
FAMILIES = ("circle", "rectangle")


def coefficients(u, lower, upper):
    """Map five unit coordinates to [mean, cos1, sin1, cos2, sin2].

    The conservative envelope |q-mean| <= hypot(a1,b1)+hypot(a2,b2)
    ensures admissibility everywhere, not just at sampled wall points.
    """
    u = np.asarray(u, dtype=np.float64)
    if u.shape != (5,) or not np.isfinite(u).all() or np.any((u < 0) | (u > 1)):
        raise ValueError("Expected five unit coordinates")
    if not 0 < lower < upper:
        raise ValueError("Invalid positive flux limits")
    mean = lower + (upper-lower)*u[0]
    slack = min(mean-lower, upper-mean)
    raw = 2*u[1:]-1
    radius = np.hypot(*raw[:2])+np.hypot(*raw[2:])
    # Preserve radial position in the original cube; avoid collapse to boundary.
    scale = slack*np.max(np.abs(raw))/radius if radius else 0.
    return np.r_[mean, scale*raw]


def evaluate_flux(x, length, c):
    """Physical wall heat flux in W/m² at positions x in metres."""
    q0, a1, b1, a2, b2 = np.asarray(c, dtype=np.float64)
    t = 2*np.pi*np.asarray(x)/length
    return q0+a1*np.cos(t)+b1*np.sin(t)+a2*np.cos(2*t)+b2*np.sin(2*t)


def plan(cfg, family, role):
    """Infinite candidate stream; stable prefixes, independent seeded scrambles."""
    if family not in FAMILIES or role not in ROLES:
        raise ValueError("Unknown family or role")
    ng = 3 if family == "circle" else 5
    seed = int(cfg.seed)+1000*FAMILIES.index(family)+100*ROLES.index(role)
    engine = qmc.Halton(d=ng+6, scramble=True, rng=np.random.default_rng(seed))
    index = 0
    while True:
        for u in engine.random(256):
            index += 1
            try:
                # Original geometry/flow mapping; scalar flux slot is the mean.
                case = make_case(cfg, family, u[:ng+2], hole_count=1)
            except ValueError:
                continue
            c = coefficients(u[ng+1:], cfg.heat_flux_min, cfg.heat_flux_max)
            case["heat_flux"] = float(c[0])
            case["heat_flux_coefficients"] = c.tolist()
            yield index, seed, u.tolist(), case


def manifest(cfg):
    """Exactly the approved split sizes, rejecting geometry duplicates."""
    seen = set()
    quotas = dict(train=cfg.training_cases_per_family,
                  val=cfg.validation_cases_per_family, test=cfg.test_cases_per_family)
    for family in FAMILIES:
        for role in ROLES:
            accepted = 0
            for index, seed, u, case in islice(plan(cfg, family, role), 100*quotas[role]):
                key = geometry_key(case)
                if key in seen:
                    continue
                seen.add(key)
                yield dict(protocol=VERSION, family=family, role=role,
                           rank=accepted, halton_index=index, seed=seed,
                           unit_coordinates=u, geometry_key=key, case=case)
                accepted += 1
                if accepted == quotas[role]:
                    break
            if accepted != quotas[role]:
                raise RuntimeError(f"Insufficient admissible cases: {family}/{role}")
