"""Weighted least-squares solve of the linear extraction model, in tiles.

The unknowns of all components are solved together, but the problem is cut
into overlapping tiles so memory and time stay bounded:

- apertures are first split into groups that share no pixels (with
  joint=False every aperture is its own group, as in Horne/Marsh optimal
  extraction, and light from neighbors is ignored);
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
from scipy.sparse.linalg import splu

__all__ = ['solve', 'aperture_groups']


def _find(parent, i):
    """Root of element i in a union-find forest, with path halving.

    Parameters
    ----------
    parent : dict
        Parent of each element; updated in place.
    i : hashable
        Element.

    Returns
    -------
    root : hashable
        Root of the set containing `i`.
    """
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def aperture_groups(components, joint=True):
    """Groups of apertures that must be solved together, and neighbor sets.

    Two apertures are neighbors if any pixel has design-matrix entries from
    both.  With ``joint=True`` the groups are the connected sets of neighbors.

    Parameters
    ----------
    components : list of Component
        All components of the model.
    joint : bool, optional
        If False, every aperture is its own group.  Default is True.

    Returns
    -------
    groups : list of list of int
        Sorted lists of aperture positions.
    neighbors : dict
        ``neighbors[a]`` is the set of apertures sharing pixels with
        aperture a.
    """
    aps = sorted({c.aperture for c in components})
    rows = np.concatenate([c.rows for c in components])
    who = np.concatenate([np.full(c.rows.size, c.aperture) for c in components])
    neighbors = {a: set() for a in aps}
    if rows.size:
        # unique (row, aperture) pairs sorted by row then aperture, through
        # one integer key (much faster than np.unique(..., axis=0))
        rows = rows.astype(np.int64)
        who = who.astype(np.int64)
        base = int(who.max()) + 1
        key = np.unique(rows*base + who)
        r = key // base
        a = key % base
        # consecutive entries with the same row are different apertures
        same = np.nonzero(r[1:] == r[:-1])[0]
        if same.size:
            ek = np.unique(a[same]*base + a[same+1])
            edges = np.column_stack([ek // base, ek % base])
            # rows shared by 3+ apertures give non-adjacent pairs too
            for i, j in edges:
                neighbors[int(i)].add(int(j))
                neighbors[int(j)].add(int(i))
            multi = np.unique(r[same])
            if multi.size:
                for row in multi:
                    lo, hi = np.searchsorted(r, [row, row+1])
                    m = a[lo:hi]
                    for i in m:
                        neighbors[int(i)].update(int(j) for j in m if j != i)
    if not joint:
        return [[a] for a in aps], neighbors
    parent = {a: a for a in aps}
    for a in aps:
        for b in neighbors[a]:
            ra, rb = _find(parent, a), _find(parent, b)
            if ra != rb:
                parent[rb] = ra
    groups = {}
    for a in aps:
        groups.setdefault(_find(parent, a), []).append(a)
    return [sorted(g) for g in groups.values()], neighbors


def solve(data, ivar, components, lengths, joint=True, weighting='ivar',
          tile=128, margin=16, maxap=12, apmargin=2, reject=True, nsigma=5.0,
          niter=3, ridge=1e-10, model_error=0.0):
    """Solve for all unknowns.

    Parameters
    ----------
    data : array_like
        Image (any shape; flattened).
    ivar : array_like
        Inverse variance, same shape as `data`.  ivar=0 masks a pixel.
    components : list of Component
        Components of the model.
    lengths : dict
        Aperture position -> aperture length in pixels (sets the tile size).
    joint : bool, optional
        Solve overlapping apertures together (True, default) or each on its
        own.
    weighting : {'ivar', 'uniform'}, optional
        'ivar' (inverse-variance weights, default) or 'uniform' (every good
        pixel weighted equally, as in boxcar extraction; variances then use
        the full sandwich formula).
    tile : float, optional
        Tile core length along the apertures, in pixels.  Default is 128.
    margin : float, optional
        Tile margin along the apertures, in pixels (at least 3 times the
        widest basis-function half-support).  Default is 16.
    maxap : int, optional
        Apertures per tile core.  Default is 12.
    apmargin : int, optional
        Number of layers of overlapping neighbors fitted around the core
        apertures (and then discarded).  Default is 2.
    reject : bool, optional
        Reject outlier pixels iteratively.  Default is True.
    nsigma : float, optional
        Rejection threshold, in sigma.  Default is 5.0.
    niter : int, optional
        Maximum number of rejection iterations.  Default is 3.
    model_error : float, optional
        Fractional error of the model itself, added in quadrature to each
        pixel's noise when testing for outliers: a pixel is rejected if
        ``|data - model| > nsigma*sqrt(1/ivar + (model_error*model)**2)``.
        A profile that is close but not exact (a Gaussian for a real star)
        leaves residuals of a few percent, which at high S/N are many times
        the noise and would reject the star's core.  Default 0.0.
    ridge : float, optional
        Ridge term added to the diagonal of the normal matrix, relative to
        its mean diagonal.  Default is 1e-10.

    Returns
    -------
    result : dict
        ``'x'``: list of arrays, the fitted unknowns of each component;
        ``'var'``: list of arrays, their variances (inf where undetermined);
        ``'model'``: flat model image;
        ``'rejected'``: flat bool array of rejected pixels;
        ``'coverage'``: list of arrays, the sum of each unknown's design
        values on good, unrejected pixels;
        ``'ntiles'``: number of tiles solved.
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

    groups, neighbors = aperture_groups(components, joint=joint)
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
            # add `apmargin` layers of overlapping neighbors around the core
            ext = set(core_aps)
            if joint:
                for layer in range(apmargin):
                    ext |= set().union(*[neighbors[a] for a in ext])
            ext_aps = sorted(ext)
            # apertures whose pixels could touch the tile
            near = set(ext_aps)
            if joint:
                for a in ext_aps:
                    near |= neighbors[a]
            for it in range(nt):
                t0 = it*tf
                t1 = (it+1)*tf if it < nt-1 else 1.0+1e-12
                _solve_tile(d, iv, rejected, components, offsets, bycomp,
                            core_aps, ext_aps, near, t0, t1, mf, wf, x, var, done,
                            weighting, reject, nsigma, niter, ridge,
                            model_error=model_error)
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
                niter, ridge, dense_max=400, model_error=0.0):
    """Solve one tile and store the results of its core unknowns.

    Selects the entries of the extended apertures within the tile plus its
    margin, drops every pixel that also gets entries from unknowns outside
    the tile, solves the weighted normal equations with iterative outlier
    rejection (dense Cholesky for small systems, sparse LU for large ones),
    and writes the solution and variances of the core unknowns into `x`,
    `var` and `done`.  Variances come from the columns of the inverse normal
    matrix for the core unknowns only.

    Parameters
    ----------
    d, iv : ndarray
        Flat image and inverse variance (0 for bad pixels).
    rejected : ndarray of bool
        Flat rejection mask; updated in place.
    components : list of Component
        All components.
    offsets : ndarray of int
        Start of each component's unknowns in the global vector.
    bycomp : dict
        Aperture position -> indices of its components.
    core_aps : list of int
        Apertures whose results are kept.
    ext_aps : list of int
        Core apertures plus neighbor layers, all fitted.
    near : set of int
        Apertures whose pixels could touch the tile.
    t0, t1 : float
        Core range of the tile, as fractions of the aperture length.
    mf : float
        Margin fitted around the core, as a fraction.
    wf : float
        Range around the core searched for pixels that must be excluded,
        as a fraction.
    x, var : ndarray
        Global solution and variance vectors; updated in place.
    done : ndarray of bool
        Marks unknowns already solved; updated in place.
    weighting : {'ivar', 'uniform'}
        Pixel weighting.
    reject : bool
        Reject outliers.
    nsigma : float
        Rejection threshold, in sigma.
    niter : int
        Maximum number of rejection iterations.
    ridge : float
        Relative ridge term.
    dense_max : int, optional
        Systems with more unknowns than this are solved with a sparse LU
        factorization instead of a dense Cholesky.  Default 400.
    model_error : float, optional
        Fractional model error in the outlier test (see :func:`solve`).
        Default 0.0.

    Returns
    -------
    None
        The results are written into `x`, `var`, `done` and `rejected`.
    """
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
    # local indices of the core unknowns: only their variances are kept
    if keep_cols:
        keep = np.concatenate(keep_cols)
        kidx = np.clip(np.searchsorted(ucols, keep), 0, ucols.size-1)
        kfound = ucols[kidx] == keep
    else:
        keep = kidx = kfound = None
    nloc = ucols.size
    # small systems: dense Cholesky; large ones: sparse LU with a
    # fill-reducing ordering (N is sparse: each sample overlaps only its
    # neighbors along the trace and in the next apertures)
    use_sparse = nloc > dense_max
    for iteration in range(niter+1):
        good = (ivr > 0) & ~rejected[urows]
        if weighting == 'uniform':
            w = good.astype(float)
        else:
            w = np.where(good, ivr, 0.0)
        AtW = A.T.multiply(w).tocsr()
        Ns = (AtW @ A).tocsc()
        b = AtW @ dd
        diag = Ns.diagonal().copy()
        empty = diag <= 0
        scale = np.mean(diag[~empty]) if np.any(~empty) else 1.0
        b[empty] = 0.0
        add = np.where(empty, 1.0, 0.0) + ridge*scale
        if use_sparse:
            lu = splu((Ns + sparse.diags(add)).tocsc(), permc_spec='MMD_AT_PLUS_A')
            solve = lu.solve
        else:
            N = Ns.toarray()
            N[np.diag_indices_from(N)] += add
            cho = cho_factor(N, lower=True, check_finite=False)

            def solve(rhs, cho=cho):
                """Solve N x = rhs with the dense Cholesky factor."""
                return cho_solve(cho, rhs, check_finite=False)
        xt = solve(b)
        if not reject or iteration == niter:
            break
        model = A @ xt
        if model_error > 0:
            with np.errstate(divide='ignore'):
                vtot = np.where(ivr > 0, 1.0/ivr, np.inf) + (model_error*model)**2
            chi = np.abs(dd-model)/np.sqrt(vtot)
        else:
            chi = np.abs(dd-model)*np.sqrt(ivr)
        new = good & (chi > nsigma)
        if not np.any(new):
            break
        rejected[urows[new]] = True
    vt = np.full(nloc, np.inf)
    if keep is not None and np.any(kfound):
        # columns of N^-1 for the core unknowns only (not the full inverse)
        kc = np.unique(kidx[kfound])
        E = np.zeros((nloc, kc.size))
        E[kc, np.arange(kc.size)] = 1.0
        X = solve(E)
        if X.ndim == 1:
            X = X[:, None]
        if weighting == 'uniform':
            M = A.T.multiply(w*w*sig2).tocsr() @ A
            vk = np.sum(X*(M @ X), axis=0)
        else:
            vk = X[kc, np.arange(kc.size)]
        vt[kc] = vk
    vt[empty] = np.inf
    if keep is not None:
        x[keep[kfound]] = xt[kidx[kfound]]
        var[keep[kfound]] = vt[kidx[kfound]]
        done[keep[kfound]] = True
