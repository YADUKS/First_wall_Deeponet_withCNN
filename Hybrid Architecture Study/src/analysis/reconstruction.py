"""Reconstruct a Cartesian field using only solid, geometrically visible samples."""
import numpy as np
from scipy.spatial import cKDTree


def visible(query, points, polygon):
    """Reject segments crossing the interior of a convex cavity polygon."""
    p = np.asarray(polygon)
    e = np.roll(p,-1,axis=0)-p
    orient = np.sign(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))
    normals = orient*np.column_stack((-e[:,1],e[:,0]))
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    start = ((query-p)*normals).sum(axis=1)
    slope = (points-query)@normals.T
    # Clip each segment against the strict interior half spaces.
    eps = 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = (eps-start)/slope
    lo = np.maximum(0,np.max(np.where(slope>0,crossing,-np.inf),axis=1))
    hi = np.minimum(1,np.min(np.where(slope<0,crossing,np.inf),axis=1))
    parallel_outside = np.any((slope==0)&(start<=eps),axis=1)
    return parallel_outside | (hi<=lo)


def stencil(xy, mask, queries, polygon, nx, ny):
    """Bilinear in fully visible cells; local affine extrapolation otherwise.

    Returns reusable sparse index/weight arrays. No cavity values are used.
    Affine fallback reproduces constants and linear fields, but may overshoot;
    round-trip validation quantifies this rather than silently clipping.
    """
    xy, queries = np.asarray(xy,float), np.asarray(queries,float)
    mask = np.asarray(mask,bool)
    dx,dy = xy[1,0]-xy[0,0],xy[nx,1]-xy[0,1]
    local = (queries-xy[0])/np.array([dx,dy])
    ix=np.clip(np.floor(local[:,0]).astype(int),0,nx-2)
    iy=np.clip(np.floor(local[:,1]).astype(int),0,ny-2)
    a,b=local[:,0]-ix,local[:,1]-iy
    base=iy*nx+ix
    corners=np.column_stack((base,base+1,base+nx,base+nx+1))
    weights=np.column_stack(((1-a)*(1-b),a*(1-b),(1-a)*b,a*b))
    ids=np.flatnonzero(mask)
    tree=cKDTree(xy[ids])
    out_i=np.zeros((len(queries),12),dtype=np.int32)
    out_w=np.zeros((len(queries),12))
    good=mask[corners].all(axis=1)
    # Only cells close enough to the cavity can cross its polygon.
    from src.fem.geometry import signed_distance
    near=signed_distance(*queries.T,polygon)<=np.hypot(dx,dy)+1e-12
    for j in np.flatnonzero(good & near):
        good[j]=visible(queries[j],xy[corners[j]],polygon).all()
    out_i[good,:4]=corners[good]
    out_w[good,:4]=weights[good]
    for j in np.flatnonzero(~good):
        _, nn=tree.query(queries[j],k=min(64,len(ids)))
        candidates=ids[np.atleast_1d(nn)]
        candidates=candidates[visible(queries[j],xy[candidates],polygon)][:12]
        delta=(xy[candidates]-queries[j])/np.array([dx,dy])
        A=np.column_stack((np.ones(len(delta)),delta))
        if len(candidates)<3 or np.linalg.matrix_rank(A)<3:
            raise ValueError("No full-rank visible solid reconstruction stencil")
        w=1/(1+np.sum(delta**2,axis=1))
        # Weighted least-squares intercept evaluated at the query.
        coeff=np.linalg.pinv(A*np.sqrt(w[:,None]))[0]*np.sqrt(w)
        out_i[j,:len(candidates)]=candidates
        out_w[j,:len(candidates)]=coeff
    return out_i,out_w


def reconstruct(field, indices, weights):
    return np.sum(np.asarray(field)[indices]*weights,axis=1)


def rmse(reference, prediction, weights):
    weights=np.asarray(weights,float)
    if not len(weights) or np.any(weights<=0):
        raise ValueError("Nonempty positive quadrature weights required")
    return float(np.sqrt(np.average((np.asarray(reference)-prediction)**2,weights=weights)))
