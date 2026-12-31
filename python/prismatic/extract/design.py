"""Columns of the linear extraction model.

The image is modeled as::

    D(pixel) = sum_c  sum_j  x[c, j] * A[c, j](pixel)

where each *component* c is a block of unknowns that belongs to one
aperture: either its spectrum (flux samples along the trace) or its sky
(a B-spline in s times Legendre polynomials in u, as in Kelson 2003).

A component stores its design-matrix entries as sparse triplets
(row = flat pixel index, col = local unknown index, val) and a position
`pos` in [0, 1] (the fraction of the way along the aperture) for each
unknown, which the solver uses to cut the problem into tiles.
"""

import numpy as np
from scipy.interpolate import BSpline
from numpy.polynomial import legendre

__all__ = ['Component', 'flux_component', 'sky_component']


class Component:
    """A block of unknowns of the linear model.

    Parameters
    ----------
    aperture : int
        Position of the aperture in its ApertureSet.
    kind : str
        'flux' or 'sky'.
    n : int
        Number of unknowns.
    rows, cols, vals : array_like
        Design-matrix entries (flat pixel index, local unknown index, value).
        They are sorted by col here.
    pos : array_like, shape (n,)
        Fractional position of each unknown along the aperture.
    info : dict, optional
        Whatever is needed to interpret the unknowns.

    Attributes
    ----------
    aperture : int
        Position of the aperture in its ApertureSet.
    kind : str
        'flux' or 'sky'.
    n : int
        Number of unknowns.
    rows, cols, vals : ndarray
        Design-matrix entries, sorted by col.
    pos : ndarray, shape (n,)
        Fractional position of each unknown along the aperture (non-decreasing).
    entry_pos : ndarray
        Position of every entry (``pos[cols]``), for selecting the entries of
        a tile.
    info : dict
        Whatever is needed to interpret the unknowns (sample centers, knots...).
    """

    def __init__(self, aperture, kind, n, rows, cols, vals, pos, info=None):
        """Store the entries sorted by column; see the class docstring.

        Parameters
        ----------
        aperture, kind, n, rows, cols, vals, pos, info
            See the class docstring.
        """
        order = np.argsort(cols, kind='stable')
        self.aperture = int(aperture)
        self.kind = kind
        self.n = int(n)
        self.rows = np.asarray(rows, np.int64)[order]
        self.cols = np.asarray(cols, np.int64)[order]
        self.vals = np.asarray(vals, float)[order]
        self.pos = np.asarray(pos, float)
        self.info = {} if info is None else info
        # position of every entry, for selecting the entries of a tile
        self.entry_pos = self.pos[self.cols] if self.cols.size else np.zeros(0)

    def __repr__(self):
        """Short description with the aperture, kind and sizes.

        Returns
        -------
        text : str
            Representation string.
        """
        return 'Component(aperture={:d}, kind={!r}, n={:d}, entries={:d})'.format(
            self.aperture, self.kind, self.n, self.vals.size)


def _sum_duplicates(rows, cols, vals, ncol):
    """Combine entries with the same (row, col).

    Parameters
    ----------
    rows, cols : ndarray of int
        Entry indices.
    vals : ndarray
        Entry values.
    ncol : int
        Number of columns (used to build a combined key).

    Returns
    -------
    rows, cols, vals : ndarray
        Unique entries, sorted by row then col, with summed values.
    """
    if rows.size == 0:
        return rows, cols, vals
    rows, cols, vals = rows.ravel(), cols.ravel(), vals.ravel()
    # each row's entries usually span only a few columns: sum them with a
    # bincount over (row, column - the row's first column), in linear time
    nrow = int(rows.max()) + 1
    cmin = np.full(nrow, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(cmin, rows, cols)
    rel = cols - cmin[rows]
    span = int(rel.max()) + 1
    if nrow*span <= 4*rows.size + 1024:
        key = rows*span + rel
        nslot = nrow*span
        v = np.bincount(key, weights=vals, minlength=nslot)
        used = np.bincount(key, minlength=nslot) > 0
        slot = np.nonzero(used)[0]
        r = slot // span
        return r, cmin[r] + slot % span, v[slot]
    key = rows*ncol + cols
    uniq, inv = np.unique(key, return_inverse=True)
    v = np.bincount(inv.ravel(), weights=vals, minlength=uniq.size)
    return uniq//ncol, uniq % ncol, v


def flux_component(ap, shape, index=0, ds=None, order=0, oversample=5, profile=None,
                   area=False):
    """Spectrum unknowns of one aperture.

    The spectrum along the trace is expanded in basis functions of s:
    order=0 boxes of width ds (the unknown is the counts in each box);
    order=1 hat functions on nodes spaced by about ds.  Each basis function
    is spread across the aperture by the profile P(u; s), mapped to the
    detector by the aperture's coordinate map, and integrated over each
    pixel by sampling oversample x oversample sub-pixels.  Every basis
    function integrates to 1 over the image (when fully on the detector), so
    the fitted value is the number of counts in that sample.

    Parameters
    ----------
    ap : Aperture
        The aperture.
    shape : tuple of int
        Image shape.
    index : int, optional
        Position of the aperture in its set.  Default is 0.
    ds : float, optional
        Sample spacing along the trace, in pixels.  None (default) with
        order 0: native sampling, one sample per pixel row or column the
        centerline crosses (see :func:`native_edges`); this keeps the samples
        in step with the pixels.  Boxes of a fixed ds that are out of step
        with the pixels (e.g. edges on pixel centers) make the fit nearly
        singular.  With order 1 the default spacing is 1.
    order : int, optional
        0 (boxes, default) or 1 (hats).
    oversample : int, optional
        Sub-pixels per pixel side.  Default is 5.
    profile : Profile, optional
        Profile to use instead of ``ap.profile`` (e.g. a boxcar window).
    area : bool, optional
        Instead of the model, return the fraction of each pixel's area that
        lies inside the profile's nonzero region and in each sample (order 0
        only).  Summing pixels with these weights is a boxcar extraction.
        Default is False.

    Returns
    -------
    comp : Component
        A 'flux' component; ``info`` holds ``s`` (sample centers), ``width``,
        ``ds``, ``order`` and ``halfsupport``.

    Raises
    ------
    ValueError
        If `order` is not 0 or 1, the aperture is not on the image, the
        samples are smaller than a sub-pixel, or `area` is used with order 1.
    """
    prof = ap.profile if profile is None else profile
    L = ap.length
    if order == 0:
        if ds is None:
            edges = native_edges(ap)
        else:
            # equal boxes as close to ds as fit in L (a short last box would
            # be smaller than a sub-pixel)
            nsamp = max(int(round(L/ds)), 1)
            edges = np.linspace(0.0, L, nsamp+1)
        nsamp = edges.size-1
        width = np.diff(edges)
        centers = 0.5*(edges[1:]+edges[:-1])
        ds = float(np.median(width))
    elif order == 1:
        if ds is None:
            ds = 1.0
        nsamp = max(int(round(L/ds)), 1) + 1
        centers = np.linspace(0, L, nsamp)
        h = centers[1]-centers[0]
        width = np.full(nsamp, h)
        width[[0, -1]] = h/2
    else:
        raise ValueError('order must be 0 or 1')

    # pixels: allow pixels only partly inside the aperture or past the ends
    if prof is ap.profile:
        fp = ap.footprint(shape, pad=1.0, endpad=1.0)
    else:
        fp = _profile_footprint(ap, shape, prof)
    if len(fp) == 0:
        raise ValueError('aperture {} is not on the image'.format(ap.id))
    n = int(oversample)
    off = (np.arange(n)+0.5)/n - 0.5
    ox, oy = np.meshgrid(off, off)
    s, u, gs, gu, jac = _subpixel_trace(ap, fp, ox.ravel(), oy.ravel())
    sc = np.clip(s, 0, L)
    # extent of each sub-pixel (side 1/n) projected on s and on u
    sa, sb = np.abs(gs[0])/n, np.abs(gs[1])/n
    ua, ub = np.abs(gu[0])/n, np.abs(gu[1])/n
    if area:
        if order != 0:
            raise ValueError('area weights need order=0')
        lo, hi = prof.extent(sc)
        w = (_trap_cdf(hi-u, ua, ub) - _trap_cdf(lo-u, ua, ub))/float(n**2)
        norm = np.ones(nsamp)
    else:
        # profile averaged over the sub-pixel's extent in u
        eu = 0.5*(ua+ub)
        pav = np.where(eu > 1e-6,
                       prof.integrate(u-eu, u+eu, sc)/np.maximum(2*eu, 1e-12),
                       prof(u, sc))
        w = pav/jac/n**2
        if ap.illumination is not None:
            w = w*ap.illumination(u)
        norm = width
    rowloc = np.broadcast_to(np.arange(len(fp))[:, None], s.shape)
    if order == 0:
        # exact share of each sub-pixel in each box, for s linear over the
        # sub-pixel: the projection of a square is a trapezoid in s
        if np.max(0.5*(sa+sb)) > np.min(width):
            raise ValueError('ds is smaller than a sub-pixel; raise oversample')
        k0 = np.searchsorted(edges, s, side='right')-1
        fprev, fmid, fnext = _box_shares(edges, k0, s, sa, sb)
        rl, cl, vl = [], [], []
        for dk, frac in ((-1, fprev), (0, fmid), (1, fnext)):
            k = k0+dk
            ok = (k >= 0) & (k < nsamp) & (w > 0) & (frac > 0)
            kk = np.clip(k, 0, nsamp-1)
            rl.append(rowloc[ok])
            cl.append(kk[ok])
            vl.append((w[ok]*frac[ok]/norm[kk[ok]]))
        rows, cols, vals = np.concatenate(rl), np.concatenate(cl), np.concatenate(vl)
    else:
        inside = (s >= 0) & (s <= L) & (w > 0)
        t = np.clip(s/h, 0, nsamp-1)
        k0 = np.clip(np.floor(t).astype(np.int64), 0, nsamp-2)
        f = t-k0
        rows = np.concatenate([rowloc[inside], rowloc[inside]])
        cols = np.concatenate([k0[inside], k0[inside]+1])
        vals = np.concatenate([((1-f)*w)[inside]/width[k0[inside]],
                               (f*w)[inside]/width[k0[inside]+1]])
    rows, cols, vals = _sum_duplicates(rows.astype(np.int64), cols.astype(np.int64),
                                       vals, nsamp)
    rows = fp.index[rows]
    return Component(index, 'flux', nsamp, rows, cols, vals, centers/L,
                     info={'s': centers, 'width': width, 'ds': ds, 'order': order,
                           'halfsupport': (1.0 if order == 0 else 1.5)*ds + 1.0})


def native_edges(ap, minfrac=0.3):
    """Sample edges in s at the pixel boundaries the centerline crosses.

    Along each stretch of the centerline the dominant axis is the one the
    tangent is closer to; an edge is placed wherever the centerline crosses
    a pixel boundary (half-integer coordinate) of that axis.  For a trace
    along x this is one sample per column.  Samples shorter than `minfrac`
    of the median (where the dominant axis switches) are merged with a
    neighbor.

    Parameters
    ----------
    ap : Aperture
        The aperture.
    minfrac : float, optional
        Shortest allowed sample, as a fraction of the median.  Default is 0.3.

    Returns
    -------
    edges : ndarray
        Increasing sample edges from 0 to ``ap.length``.
    """
    L = ap.length
    s = np.linspace(0, L, max(int(np.ceil(L*20)), 2)+1)
    x, y = ap.centerline(s)
    tx, ty = ap.centerline.tangent(s)
    alongx = np.abs(tx) >= np.abs(ty)
    q = np.where(alongx, x, y)
    cell = np.floor(q+0.5).astype(np.int64)
    key = cell*2 + alongx
    change = np.nonzero(key[1:] != key[:-1])[0]
    edges = []
    for i in change:
        # refine the crossing by linear interpolation of q
        if alongx[i] == alongx[i+1]:
            b = 0.5*(cell[i]+cell[i+1])
            q0, q1 = q[i], q[i+1]
            f = (b-q0)/(q1-q0) if q1 != q0 else 0.5
            edges.append(s[i] + np.clip(f, 0, 1)*(s[i+1]-s[i]))
        else:
            edges.append(0.5*(s[i]+s[i+1]))
    edges = np.concatenate([[0.0], np.array(edges, float), [L]])
    edges = np.unique(edges)
    if edges.size > 2:
        w = np.diff(edges)
        med = np.median(w[1:-1]) if w.size > 2 else np.median(w)
        # merge short interior samples into the shorter neighbor
        keep = np.ones(edges.size, bool)
        for i in np.argsort(w):
            if w[i] >= minfrac*med:
                break
            if i == 0:
                keep[1] = False
            elif i == w.size-1:
                keep[-2] = False
            else:
                keep[i if w[i-1] < w[i+1] else i+1] = False
        keep[[0, -1]] = True
        edges = edges[keep]
        # end samples shorter than minfrac are merged too
        if edges.size > 3 and edges[1]-edges[0] < minfrac*med:
            edges = np.delete(edges, 1)
        if edges.size > 3 and edges[-1]-edges[-2] < minfrac*med:
            edges = np.delete(edges, -2)
    return edges


def _box_shares(edges, k0, s, sa, sb):
    """Shares of each sub-pixel in its own sample box and the two beside it.

    A sub-pixel centered at `s`, whose sides project to lengths `sa` and
    `sb` along s, covers a trapezoid of half-width ``p = (sa+sb)/2``.  Boxes
    are at least ``p`` wide (:func:`flux_component` checks this), so a
    sub-pixel overlaps at most its own box ``k0`` and one neighbor, and the
    trapezoid CDF is needed only where it reaches past an edge of its box.
    Elsewhere the shares are exactly 1 (own box) and 0, as the CDF gives.

    Parameters
    ----------
    edges : ndarray
        Box edges in s (pixels), increasing, length ``nsamp + 1``.
    k0 : ndarray of int
        Box of each sub-pixel center, ``searchsorted(edges, s, 'right') - 1``
        (-1 before the first box, ``nsamp`` past the last).
    s : ndarray
        Sub-pixel centers along the trace, in pixels.
    sa, sb : ndarray
        Projected side lengths of the sub-pixels along s, in pixels.

    Returns
    -------
    fprev, fmid, fnext : ndarray
        Shares in boxes ``k0-1``, ``k0`` and ``k0+1``.  They sum to 1;
        shares in boxes off the ends are dropped by the caller.
    """
    nsamp = edges.size-1
    s, sa, sb = np.broadcast_arrays(s, sa, sb)
    # left and right edge of the sub-pixel's own box (none off the ends)
    left = np.where(k0 >= 0, edges[np.clip(k0, 0, nsamp)], -np.inf)
    right = np.where(k0 < nsamp, edges[np.clip(k0+1, 0, nsamp)], np.inf)
    p = 0.5*(sa+sb)
    fl = np.zeros(s.shape)           # CDF at the left edge
    fr = np.ones(s.shape)            # CDF at the right edge
    m = (s-left) < p
    if m.any():
        fl[m] = _trap_cdf(left[m]-s[m], sa[m], sb[m])
    m = (right-s) < p
    if m.any():
        fr[m] = _trap_cdf(right[m]-s[m], sa[m], sb[m])
    return fl, fr-fl, 1.0-fr


def _trap_cdf(t, a, b):
    """CDF at t of U(-a/2, a/2) + U(-b/2, b/2) (a, b >= 0).

    This is the distribution of s over a small square whose sides project to
    lengths a and b along s: a trapezoid.

    Parameters
    ----------
    t : array_like
        Offsets at which to evaluate the CDF.
    a, b : array_like
        Projected side lengths (broadcast with `t`).

    Returns
    -------
    F : ndarray
        CDF values in [0, 1]; a uniform CDF if one length is 0, a step if
        both are.
    """
    t, a, b = np.broadcast_arrays(np.asarray(t, float), np.asarray(a, float),
                                  np.asarray(b, float))
    A = np.maximum(a, b)
    B = np.minimum(a, b)
    p = 0.5*(A+B)
    q = 0.5*(A-B)
    Asafe = np.where(A > 0, A, 1.0)
    ABsafe = np.where(A*B > 0, A*B, 1.0)
    rise = (t+p)**2/(2*ABsafe)
    mid = B/(2*Asafe) + (t+q)/Asafe
    fall = 1 - (p-t)**2/(2*ABsafe)
    F = np.where(t <= -p, 0.0, np.where(t <= -q, rise, np.where(t <= q, mid,
                 np.where(t < p, fall, 1.0))))
    # degenerate cases: B = 0 (uniform of width A) and A = 0 (step)
    uni = np.clip((t+0.5*A)/Asafe, 0, 1)
    F = np.where(B > 0, F, uni)
    F = np.where(A > 0, F, (t >= 0).astype(float))
    return F


def _gradients(ap, s, u, h=1e-3):
    """Gradients of s and u with respect to (x, y), and |d(x,y)/d(s,u)|.

    Parameters
    ----------
    ap : Aperture
        The aperture.
    s, u : ndarray
        Trace coordinates.
    h : float, optional
        Step in s of the numerical derivative.  Default is 1e-3.

    Returns
    -------
    gs : tuple of ndarray
        (ds/dx, ds/dy).
    gu : tuple of ndarray
        (du/dx, du/dy).
    jac : ndarray
        Absolute Jacobian determinant of the map (s, u) -> (x, y).
    """
    x1, y1 = ap.to_pixel(s+h, u)
    x0, y0 = ap.to_pixel(s-h, u)
    pxs, pys = (x1-x0)/(2*h), (y1-y0)/(2*h)
    dx, dy = ap.direction(s)
    det = pxs*dy - pys*dx
    dsafe = np.where(np.abs(det) > 1e-12, det, 1e-12)
    gs = (dy/dsafe, -dx/dsafe)
    gu = (-pys/dsafe, pxs/dsafe)
    return gs, gu, np.abs(det)


def _subpixel_trace(ap, fp, ox, oy, tol=1e-3, ncheck=256):
    """Trace coordinates and map gradients of the sub-pixels of a footprint.

    The pixel-to-trace map is solved exactly (Newton iteration, in
    :meth:`Aperture.to_trace`) only at the pixel centers, which the
    footprint already holds; each sub-pixel is then placed by the
    first-order expansion ``s = s0 + (ds/dx) dx + (ds/dy) dy`` (and the
    same for u) about its pixel center.  For sub-pixel offsets of at most
    half a pixel the error is of order ``offset**2 * curvature``, far below
    1e-3 pixels for real traces, and it is ``oversample**2`` times cheaper
    than solving every sub-pixel.  As a safeguard, `ncheck` sub-pixels
    spread over the footprint are also solved exactly, and if any differs
    by more than `tol` the exact solution is used for all of them.

    Parameters
    ----------
    ap : Aperture
        The aperture.
    fp : Footprint
        Its pixels, with their exact trace coordinates ``fp.s`` and ``fp.u``.
    ox, oy : ndarray
        Sub-pixel offsets from the pixel center, in pixels (one per
        sub-pixel, the same for every pixel).
    tol : float, optional
        Largest allowed error of the expansion, in pixels.  Default 1e-3.
    ncheck : int, optional
        Number of sub-pixels checked against the exact map.  Default 256.

    Returns
    -------
    s, u : ndarray
        Trace coordinates, shape ``(npix, nsub)``.
    gs, gu : tuple of ndarray
        (ds/dx, ds/dy) and (du/dx, du/dy), each broadcastable to that shape.
    jac : ndarray
        Absolute Jacobian determinant of (s, u) -> (x, y), broadcastable
        to that shape.
    """
    L = ap.length
    s0 = np.asarray(fp.s, float)
    u0 = np.asarray(fp.u, float)
    g_s, g_u, jac0 = _gradients(ap, np.clip(s0, 0, L), u0)
    s = s0[:, None] + g_s[0][:, None]*ox[None, :] + g_s[1][:, None]*oy[None, :]
    u = u0[:, None] + g_u[0][:, None]*ox[None, :] + g_u[1][:, None]*oy[None, :]
    # check a spread of sub-pixels against the exact map
    npix, nsub = s.shape
    k = np.linspace(0, npix*nsub - 1, min(ncheck, npix*nsub)).astype(np.int64)
    ip, isub = np.divmod(k, nsub)
    se, ue = ap.to_trace(fp.ix[ip] + ox[isub], fp.iy[ip] + oy[isub])
    inside = (se > 0) & (se < L)       # the ends are extrapolated: not compared
    err = np.max(np.hypot(se - s[ip, isub], ue - u[ip, isub])[inside], initial=0.0)
    if err > tol:
        # strongly bent map: solve every sub-pixel exactly
        xs = fp.ix[:, None] + ox[None, :]
        ys = fp.iy[:, None] + oy[None, :]
        s, u = ap.to_trace(xs, ys)
        return (s, u) + _gradients(ap, np.clip(s, 0, L), u)
    gs = (g_s[0][:, None], g_s[1][:, None])
    gu = (g_u[0][:, None], g_u[1][:, None])
    return s, u, gs, gu, jac0[:, None]


def _profile_footprint(ap, shape, prof):
    """Footprint of an aperture using the extent of another profile.

    Parameters
    ----------
    ap : Aperture
        The aperture (not changed; a shallow copy is used without edges).
    shape : tuple of int
        Image shape.
    prof : Profile
        Profile whose extent sets the footprint.

    Returns
    -------
    fp : Footprint
        Pixels of the footprint, padded by 1 pixel at the sides and ends.
    """
    import copy
    tmp = copy.copy(ap)
    tmp.profile = prof
    tmp.lower = tmp.upper = None
    return tmp.footprint(shape, pad=1.0, endpad=1.0)


def sky_component(ap, shape, index=0, bkspace=1.0, udeg=0, pad=0.0, region=None):
    """Sky (or local background) unknowns of one aperture.

    The sky is modeled as::

        sky(pixel) = sum_j sum_m  c[j, m] B_j(s) P_m(u/umax)

    with B_j cubic B-splines in s with knots spaced by about `bkspace` pixels
    (equal intervals, no closer than `bkspace`) and P_m Legendre polynomials
    of degree m <= udeg.  Because s is the coordinate along lines of constant
    wavelength, a tilted slit gives sky lines that are sharp in s even though
    they are slanted on the detector, and the B-spline (with bkspace below a
    pixel if wanted) is sampled at many different s by different pixels.
    Each pixel's entries are scaled by the fraction of its area inside the
    sky region.

    Parameters
    ----------
    ap : Aperture
        The aperture.
    shape : tuple of int
        Image shape.
    index : int, optional
        Position of the aperture in its set.  Default is 0.
    bkspace : float, optional
        Knot spacing in s (pixels).  Default is 1.0.
    udeg : int, optional
        Highest Legendre degree in u.  Default is 0.
    pad : float, optional
        Pixels added on each side of the aperture's extent (use this for a
        local background around a fiber trace).  Default is 0.0.
    region : Footprint, optional
        Pixels to use instead of the aperture's padded footprint.

    Returns
    -------
    comp : Component
        A 'sky' component with ``nb*(udeg+1)`` unknowns; ``info`` holds
        ``knots``, ``k``, ``udeg``, ``umax`` and ``halfsupport``.

    Raises
    ------
    ValueError
        If the aperture is not on the image.
    """
    fp = ap.footprint(shape, pad=pad+1.0, endpad=1.0) if region is None else region
    if len(fp) == 0:
        raise ValueError('aperture {} is not on the image'.format(ap.id))
    L = ap.length
    # fraction of each pixel inside the sky region (edges +- pad, 0 <= s <= L),
    # for s and u linear over the pixel
    sc0 = np.clip(fp.s, 0, L)
    gs, gu, _ = _gradients(ap, sc0, fp.u)
    elo, ehi = ap.extent(sc0)
    elo, ehi = elo-pad, ehi+pad
    ua, ub = np.abs(gu[0]), np.abs(gu[1])
    sa, sb = np.abs(gs[0]), np.abs(gs[1])
    pfrac = ((_trap_cdf(ehi-fp.u, ua, ub) - _trap_cdf(elo-fp.u, ua, ub)) *
             (_trap_cdf(L-fp.s, sa, sb) - _trap_cdf(-fp.s, sa, sb)))
    use = pfrac > 1e-6
    from .. aperture.core import Footprint
    fp = Footprint(fp.iy[use], fp.ix[use], fp.s[use], fp.u[use], fp.shape)
    pfrac = pfrac[use]
    k = 3
    nint = max(int(np.floor(L/bkspace)), 1)
    interior = np.linspace(0, L, nint+1)[1:-1]
    knots = np.concatenate([[0.0]*(k+1), interior, [L]*(k+1)])
    nb = knots.size - k - 1
    s = np.clip(fp.s, 0, L)
    B = BSpline.design_matrix(s, knots, k).tocoo()
    lo, hi = ap.extent(np.linspace(0, L, 50))
    umax = max(np.max(np.abs(lo)), np.max(np.abs(hi))) + pad
    un = np.clip(fp.u/umax, -1, 1)
    nm = int(udeg)+1
    rows, cols, vals = [], [], []
    for m in range(nm):
        pm = legendre.legval(un, np.eye(nm)[m])
        rows.append(B.row)
        cols.append(B.col*nm + m)
        vals.append(B.data*pm[B.row]*pfrac[B.row])
    rows = fp.index[np.concatenate(rows)]
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    greville = np.array([knots[j+1:j+k+1].mean() for j in range(nb)])
    pos = np.repeat(greville/L, nm)
    return Component(index, 'sky', nb*nm, rows, cols, vals, pos,
                     info={'knots': knots, 'k': k, 'udeg': int(udeg), 'umax': umax,
                           'halfsupport': 2.0*L/nint + 1.0})


def sky_spectrum(comp, coef, s):
    """Sky surface brightness on the centerline (u=0) at positions s.

    Parameters
    ----------
    comp : Component
        A 'sky' component from :func:`sky_component`.
    coef : array_like
        Its fitted coefficients.
    s : array_like
        Positions along the trace; clipped to the knot range.

    Returns
    -------
    sky : ndarray
        Sky in counts per pixel.
    """
    nm = comp.info['udeg']+1
    c = np.asarray(coef).reshape(-1, nm)
    p0 = legendre.legval(0.0, np.eye(nm).T)  # P_m(0) for each m
    spl = BSpline(comp.info['knots'], c @ p0, comp.info['k'])
    return spl(np.clip(s, comp.info['knots'][0], comp.info['knots'][-1]))
