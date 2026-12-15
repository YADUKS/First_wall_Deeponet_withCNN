"""Steady Eurofer conduction, top heat flux and per-hole helium convection."""
import json
import numpy as np
from .geometry import case_boundaries, case_sdf, area_perimeter, build_mesh
from .convection import convection


def solve_case(cfg, case, *, quadrature=False, grid_sizes=()):
    from ngsolve import H1, BilinearForm, LinearForm, GridFunction, grad, dx, ds, TaskManager, SetNumThreads, Integrate
    SetNumThreads(cfg.cpu_threads)
    boundaries = case_boundaries(cfg, case)
    cooling = [convection(cfg, case['mass_flow_rate'], *area_perimeter(p)) for p in boundaries]
    mesh = build_mesh(cfg, boundaries)
    fes = H1(mesh, order=cfg.order)
    u, v = fes.TnT()
    a, b = BilinearForm(fes, symmetric=True), LinearForm(fes)
    a += cfg.kappa*grad(u)*grad(v)*dx
    from ngsolve import x as x_cf, sin, cos
    q0, a1, b1, a2, b2 = case['heat_flux_coefficients']
    phase = 2*np.pi*x_cf/cfg.Lx
    wall_flux = q0+a1*cos(phase)+b1*sin(phase)+a2*cos(2*phase)+b2*sin(2*phase)
    b += wall_flux*v*ds('top', bonus_intorder=12)
    for index, flow in enumerate(cooling):
        a += flow['h_W_m2K']*u*v*ds(f'hole_{index}')
        b += flow['h_W_m2K']*cfg.T_inf*v*ds(f'hole_{index}')
    temperature = GridFunction(fes)
    with TaskManager():
        a.Assemble()
        b.Assemble()
        temperature.vec.data = a.mat.Inverse(freedofs=fes.FreeDofs())*b.vec
    x, y = np.meshgrid(np.linspace(0, cfg.Lx, cfg.Nx), np.linspace(0, cfg.Ly, cfg.Ny))
    sdf = case_sdf(x, y, boundaries)
    # A few grid points can fall exactly on a polygon edge; FE accepts them.
    mask = sdf >= 0
    grid_temperature = np.zeros_like(sdf)
    for row, col in zip(*np.where(mask)):
        grid_temperature[row, col] = float(temperature(mesh(x[row, col], y[row, col])))
    if not np.isfinite(grid_temperature).all() or not mask.any() or mask.all():
        raise ValueError('Invalid FE grid samples or unresolved holes.')
    incoming = case['heat_flux']*cfg.Lx  # W per metre of axial depth
    outgoing = sum(Integrate(flow['h_W_m2K']*(temperature-cfg.T_inf), mesh,
                            definedon=mesh.Boundaries(f'hole_{i}')) for i, flow in enumerate(cooling))
    balance = abs(incoming-outgoing)/incoming
    if balance > 1e-7:
        raise ValueError(f'FE heat balance failed: relative residual {balance:g}.')
    points = np.array([[vtx.point[0], vtx.point[1]] for vtx in mesh.vertices])
    triangles = np.array([[vtx.nr for vtx in element.vertices] for element in mesh.Elements()])
    vertex_temperature = np.array([float(temperature(mesh(*p))) for p in points])
    result = {'sdf': (sdf/max(cfg.Lx, cfg.Ly)).ravel().astype(np.float32),
            'mask': mask.ravel().astype(np.float32), 'temp_physical': grid_temperature.ravel().astype(np.float32),
            'points': points, 'triangles': triangles, 'temperature': vertex_temperature,
            'cooling_json': np.array([json.dumps(cooling)]),
            'heat_balance_relative': np.array([float(balance)]),
            'incoming_W_per_m': np.array([float(incoming)]), 'outgoing_W_per_m': np.array([float(outgoing)])}

    if quadrature:
        from .quadrature import solid_rule, boundary_rule
        from .geometry import signed_distance
        for label, (query, weights) in (
            ("solid", solid_rule(points, triangles)),
            ("interface", boundary_rule(boundaries[0])),
        ):
            result[label+"_xy"] = query
            result[label+"_weights"] = weights
            result[label+"_temperature"] = np.array(
                [float(temperature(mesh(*p))) for p in query])
            result[label+"_sdf"] = signed_distance(*query.T,boundaries[0])
        for nx, ny in grid_sizes:
            gx, gy = np.meshgrid(np.linspace(0,cfg.Lx,nx),np.linspace(0,cfg.Ly,ny))
            valid = case_sdf(gx,gy,boundaries)>=0
            field = np.zeros_like(gx)
            for row,col in zip(*np.where(valid)):
                field[row,col] = float(temperature(mesh(gx[row,col],gy[row,col])))
            result[f"grid_{nx}_{ny}"] = field.ravel()
            result[f"mask_{nx}_{ny}"] = valid.ravel()
    return result
