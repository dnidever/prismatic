"""Weighted least-squares solve of the linear extraction model, in tiles.

The unknowns of all components are solved together, but the problem is cut
into overlapping tiles so memory and time stay bounded:

- apertures are first split into groups that share no pixels (with
  joint=False every aperture is its own group, as in Horne/Marsh optimal
  extraction, and light from neighbours is ignored);
- inside a group, tiles cover a range of positions along the apertures
  (fractions of their length) and, for large groups, a range of apertures;
- each tile also fits a margin of unknowns on every side but keeps only the
  core results;
- a pixel is used in a tile only if every unknown that contributes to it is
  in the tile, so no pixel is fitted with part of its model missing.

Inside a tile the normal equations are solved densely (Cholesky), which
gives the exact variances of the tile's unknowns.  Outlier pixels are
rejected iteratively (|residual| > nsigma sigma).
"""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

__all__ = ['solve', 'aperture_groups']


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def aperture_groups(components, joint=True):
    """Groups of apertures that must be solved together, and neighbour sets.

    Returns (groups, neighbours): groups is a list of sorted lists of
    aperture positions; neighbours[a] is the set of apertures sharing pixels
    with aperture a.
    """
    aps = sorted({c.aperture for c in components})
    rows = np.concatenate([c.rows for c in components])
    who = np.concatenate([np.full(c.rows.size, c.aperture) for c in components])
    pairs = np.unique(np.column_stack([rows, who]), axis=0)
    neighbours = {a: set() for a in aps}
    if pairs.shape[0]:
        r = pairs[:, 0]
        a = pairs[:, 1]
        # consecutive entries with the same row are different apertures
        same = np.nonzero(r[1:] == r[:-1])[0]
        if same.size:
            edges = np.unique(np.column_stack([a[same], a[same+1]]), axis=0)
            # rows shared by 3+ apertures give non-adjacent pairs too
            for i, j in edges:
                neighbours[int(i)].add(int(j))
                neighbours[int(j)].add(int(i))
            multi = np.unique(r[same])
            if multi.size:
                for row in multi:
                    lo, hi = np.searchsorted(r, [row, row+1])
                    m = a[lo:hi]
                    for i in m:
                        neighbours[int(i)].update(int(j) for j in m if j != i)
    if not joint:
        return [[a] for a in aps], neighbours
    parent = {a: a for a in aps}
    for a in aps:
        for b in neighbours[a]:
            ra, rb = _find(parent, a), _find(parent, b)
            if ra != rb:
                parent[rb] = ra
    groups = {}
    for a in aps:
        groups.setdefault(_find(parent, a), []).append(a)
    return [sorted(g) for g in groups.values()], neighbours


def solve(data, ivar, components, lengths, joint=True, weighting='ivar',
          tile=128, margin=16, maxap=12, apmargin=2, reject=True, nsigma=5.0,
          niter=3, ridge=1e-10):
    """Solve for all unknowns.

    Parameters
    ----------
    data, ivar : arrays
       Image and inverse variance (any shape; flattened).  ivar=0 masks a pixel.
    components : list of Component
    lengths : dict
       Aperture position -> aperture length in pixels (sets the tile size).
    joint : bool
       Solve overlapping apertures together (True) or each on its own.
    weighting : str
       'ivar' (inverse-variance weights) or 'uniform' (every good pixel
       weighted equally, as in boxcar extraction; variances then use the
       full sandwich formula).
    tile, margin : float
       Tile core length and margin along the apertures, in pixels.
    maxap, apmargin : int
       Apertures per tile core, and the number of layers of overlapping
       neighbours fitted around them (and then discarded).
    reject, nsigma, niter : outlier rejection.

    Returns
    -------
    dict with x, var (per component, lists of arrays), model (flat array),
    rejected (flat bool array), coverage (per component), ntiles.
    """
    d = np.asarray(data, float).ravel()
    iv = np.asarray(ivar, float).ravel()
    iv = np.where(np.isfinite(iv) & np.isfinite(d) & (iv > 0), iv, 0.0)
    d = np.where(iv > 0, d, 0.0)
    rejected = np.zeros(d.size, bool)
    offsets = np.cumsum([0] + [c.n for c in components])
    ntot = offsets[-1]
    x = np.zeros(ntot)
    var = np.full(ntot, np.inf)
    done = np.zeros(ntot, bool)
    bycomp = {}
    for i, c in enumerate(components):
        bycomp.setdefault(c.aperture, []).append(i)

    groups, neighbours = aperture_groups(components, joint=joint)
    ntiles = 0
    for group in groups:
        Ltyp = float(np.median([lengths[a] for a in group]))
        # half-width (pixels along the trace) of the widest basis function
        hs = max([components[i].info.get('halfsupport', 1.0)
                  for a in group for i in bycomp.get(a, [])] + [1.0])
        tf = min(tile/Ltyp, 1.0)
        mf = max(margin, 3*hs)/Ltyp
        wf = (max(margin, 3*hs) + 2*hs + 4.0)/Ltyp
        nt = int(np.ceil(1.0/tf - 1e-9))
        for i0 in range(0, len(group), maxap):
            core_aps = group[i0:i0+maxap]
            # add `apmargin` layers of overlapping neighbours around the core
            ext = set(core_aps)
            if joint:
                for layer in range(apmargin):
                    ext |= set().union(*[neighbours[a] for a in ext])
            ext_aps = sorted(ext)
            # apertures whose pixels could touch the tile
            near = set(ext_aps)
            if joint:
                for a in ext_aps:
                    near |= neighbours[a]
            for it in range(nt):
                t0 = it*tf
                t1 = (it+1)*tf if it < nt-1 else 1.0+1e-12
                _solve_tile(d, iv, rejected, components, offsets, bycomp,
                            core_aps, ext_aps, near, t0, t1, mf, wf, x, var, done,
                            weighting, reject, nsigma, niter, ridge)
                ntiles += 1

    model = np.zeros(d.size)
    good = (iv > 0) & ~rejected
    coverage = []
    for i, c in enumerate(components):
        xc = x[offsets[i]:offsets[i+1]]
        model += np.bincount(c.rows, weights=c.vals*xc[c.cols], minlength=d.size)
        coverage.append(np.bincount(c.cols, weights=c.vals*good[c.rows], minlength=c.n))
    xs = [x[offsets[i]:offsets[i+1]] for i in range(len(components))]
    vs = [var[offsets[i]:offsets[i+1]] for i in range(len(components))]
    return {'x': xs, 'var': vs, 'model': model, 'rejected': rejected,
            'coverage': coverage, 'ntiles': ntiles}


def _solve_tile(d, iv, rejected, components, offsets, bycomp, core_aps, ext_aps,
                near, t0, t1, mf, wf, x, var, done, weighting, reject, nsigma,
                niter, ridge):
    lo, hi = t0-mf, t1+mf
    sel_rows, sel_cols, sel_vals, out_rows = [], [], [], []
    keep_cols = []
    for a in near:
        for ci in bycomp.get(a, []):
            c = components[ci]
            ep = c.entry_pos
            w0, w1 = np.searchsorted(ep, [t0-wf, t1+wf])
            if a in ext_aps:
                s0, s1 = np.searchsorted(ep, [lo, hi])
                sel_rows.append(c.rows[s0:s1])
                sel_cols.append(c.cols[s0:s1] + offsets[ci])
                sel_vals.append(c.vals[s0:s1])
                out_rows.append(c.rows[w0:s0])
                out_rows.append(c.rows[s1:w1])
                if a in core_aps:
                    k0, k1 = np.searchsorted(c.pos, [t0, t1])
                    keep_cols.append(np.arange(k0, k1) + offsets[ci])
            else:
                out_rows.append(c.rows[w0:w1])
    if not sel_rows:
        return
    rows = np.concatenate(sel_rows)
    cols = np.concatenate(sel_cols)
    vals = np.concatenate(sel_vals)
    if rows.size == 0:
        return
    bad = np.concatenate(out_rows) if out_rows else np.zeros(0, np.int64)
    ok = ~np.isin(rows, bad)
    rows, cols, vals = rows[ok], cols[ok], vals[ok]
    if rows.size == 0:
        return
    urows, rloc = np.unique(rows, return_inverse=True)
    ucols, cloc = np.unique(cols, return_inverse=True)
    A = sparse.csr_matrix((vals, (rloc.ravel(), cloc.ravel())), shape=(urows.size, ucols.size))
    dd = d[urows]
    ivr = iv[urows]
    sig2 = np.where(ivr > 0, 1.0/np.where(ivr > 0, ivr, 1.0), 0.0)
    for iteration in range(niter+1):
        good = (ivr > 0) & ~rejected[urows]
        if weighting == 'uniform':
            w = good.astype(float)
        else:
            w = np.where(good, ivr, 0.0)
        AtW = A.T.multiply(w).tocsr()
        N = (AtW @ A).toarray()
        b = AtW @ dd
        diag = np.diag(N).copy()
        empty = diag <= 0
        scale = np.mean(diag[~empty]) if np.any(~empty) else 1.0
        N[empty, empty] = 1.0
        b[empty] = 0.0
        N[np.diag_indices_from(N)] += ridge*scale
        cho = cho_factor(N, lower=True, check_finite=False)
        xt = cho_solve(cho, b, check_finite=False)
        if not reject or iteration == niter:
            break
        model = A @ xt
        chi = np.abs(dd-model)*np.sqrt(ivr)
        new = good & (chi > nsigma)
        if not np.any(new):
            break
        rejected[urows[new]] = True
    Ninv = cho_solve(cho, np.eye(N.shape[0]), check_finite=False)
    if weighting == 'uniform':
        M = (A.T.multiply(w*w*sig2).tocsr() @ A).toarray()
        vt = np.einsum('ij,jk,ki->i', Ninv, M, Ninv)
    else:
        vt = np.diag(Ninv).copy()
    vt[empty] = np.inf
    if keep_cols:
        keep = np.concatenate(keep_cols)
        idx = np.searchsorted(ucols, keep)
        idx = np.clip(idx, 0, ucols.size-1)
        found = ucols[idx] == keep
        x[keep[found]] = xt[idx[found]]
        var[keep[found]] = vt[idx[found]]
        done[keep[found]] = True
