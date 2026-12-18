"""Physical quadrature for the straight-sided triangular first-wall mesh.

Weights use SI area (m²) or boundary length (m); no cavity samples.
"""
import numpy as np


def solid_rule(points, triangles, order=4):
    """Tensor Gauss-Legendre rule mapped by Duffy transform to triangles.

    order=4 integrates polynomial total degree <=6 exactly on affine elements.
    Higher orders are useful to check convergence of reconstructed fields.
    """
    if order < 2:
        raise ValueError("Quadrature order must be at least two")
    t, w = np.polynomial.legendre.leggauss(order)
    t, w = (t+1)/2, w/2
    u, v = np.meshgrid(t, t, indexing="ij")
    xi, eta = u.ravel(), ((1-u)*v).ravel()
    ref_w = (w[:, None]*w[None, :]*(1-u)).ravel()
    vertices = np.asarray(points, float)[np.asarray(triangles)]
    a, b = vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0]
    det = np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])
    if np.any(det <= 0):
        raise ValueError("Degenerate FE element")
    xy = vertices[:, :1]+a[:, None]*xi[None,:,None]+b[:, None]*eta[None,:,None]
    return xy.reshape(-1,2), (det[:,None]*ref_w).ravel()


def boundary_rule(outline, order=4):
    """Gauss-Legendre integration along the exact polygonal cavity edges."""
    t, w = np.polynomial.legendre.leggauss(order)
    t, w = (t+1)/2, w/2
    start = np.asarray(outline, float)
    edge = np.roll(start,-1,axis=0)-start
    xy = start[:,None]+edge[:,None]*t[None,:,None]
    return xy.reshape(-1,2), (np.linalg.norm(edge,axis=1)[:,None]*w).ravel()
