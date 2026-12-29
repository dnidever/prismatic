"""Overscan, bias, read noise and gain, found from the pixels.

None of these need header keywords.

- **Overscan**: a strip at a detector edge that stays at the bias level even
  in the brightest frame, with the scatter of read noise, next to a region
  that is lit. It is found on the frame with the most light.
- **Read noise**: the scatter of the difference of two bias frames, divided
  by sqrt(2).
- **Gain**: from pairs of flats (photon transfer). In boxes over the lit
  area, the variance of the difference of the two flats is
  2 (mean/g + rn^2), so g follows from a straight-line fit.
"""

import numpy as np
from scipy.ndimage import median_filter, uniform_filter, percentile_filter

__all__ = ['find_overscan', 'subtract_overscan', 'read_noise', 'measure_gain', 'combine',
           'cosmic_ray_mask']


def _robust_std(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan
    return 1.4826*np.median(np.abs(a - np.median(a)))


def find_overscan(image, maxfrac=0.2, nsig=8.0, others=None):
    """Find overscan/prescan strips at the edges of a bright frame.

    Parameters
    ----------
    image : 2D array
       Preferably the frame with the most light (a flat).
    maxfrac : float
       Largest fraction of the detector a strip may take.
    others : list of 2D arrays, optional
       Other frames, ideally long exposures.  An unlit part of the detector
       also stays at the bias level in a flat, but it collects cosmic rays
       and hot pixels in long exposures, which an overscan never does.  With
       `others`, a candidate strip is kept only if its rate of such hits is
       far below that of the light-sensitive area.

    Returns
    -------
    dict with
       'data'      (slice_y, slice_x) of the light-sensitive area
       'overscan'  list of (axis, slice) strips: axis 1 = columns at the left
                   or right edge, axis 0 = rows at the bottom or top
       'level', 'noise'  bias level and read noise (ADU) in the strips
    """
    im = np.asarray(image, float)
    ny, nx = im.shape
    strips = []
    ys, xs = slice(0, ny), slice(0, nx)
    found = {}
    for axis in (1, 0):
        # profile along this axis: a high percentile across the other one
        prof = np.percentile(im, 95, axis=0) if axis == 1 else np.percentile(im, 95, axis=1)
        n = prof.size
        kmax = int(maxfrac*n)
        for side in ('low', 'high'):
            p = prof if side == 'low' else prof[::-1]
            sub = im if axis == 1 else im.T
            sub = sub if side == 'low' else sub[:, ::-1]
            edge = sub[:, :3]
            lev = np.median(edge)
            sig = _robust_std(edge - np.median(edge, axis=0)[None, :])
            if not np.isfinite(sig) or sig <= 0:
                continue
            # 95th percentile of pure noise is ~ lev + 1.64 sig
            thr = lev + nsig*sig
            k = 0
            while k < kmax and p[k] < thr:
                k += 1
            if k < 4 or k >= kmax:
                continue
            # the region next to it must be lit
            inner = p[k:k+10]
            if np.median(inner) < thr:
                continue
            # skip a few transition pixels
            k_data = k + 2
            k_os = max(k - 2, 1)
            if others is not None:
                w = _overscan_width(others, axis, side, k, sig)
                if w is None:
                    # cannot tell: treat the strip as detector (keeping unlit
                    # pixels is harmless; cropping real data is not)
                    continue
                elif w < 4:
                    continue
                elif w < k - 2:
                    # overscan next to unlit detector: keep only the overscan
                    k_os, k_data = max(w - 1, 1), w + 1
            found[(axis, side)] = (k_os, k_data, float(lev), float(sig))
    for (axis, side), (k_os, k_data, lev, sig) in found.items():
        n = nx if axis == 1 else ny
        if side == 'low':
            os_sl = slice(0, k_os)
            if axis == 1:
                xs = slice(max(xs.start, k_data), xs.stop)
            else:
                ys = slice(max(ys.start, k_data), ys.stop)
        else:
            os_sl = slice(n - k_os, n)
            if axis == 1:
                xs = slice(xs.start, min(xs.stop, n - k_data))
            else:
                ys = slice(ys.start, min(ys.stop, n - k_data))
        strips.append((axis, os_sl))
    levels = [v[2] for v in found.values()]
    noises = [v[3] for v in found.values()]
    return {'data': (ys, xs), 'overscan': strips,
            'level': float(np.median(levels)) if levels else None,
            'noise': float(np.median(noises)) if noises else None}


def _overscan_width(others, axis, side, k, sig, thresh=15.0):
    """Width of the part of an edge strip that never collects cosmic rays.

    Cosmic rays are found in each frame with `cosmic_ray_mask`, so lit
    structure (traces, lines) does not count.
    Unlit detector pixels collect them at the rate of the lit area next to
    the strip; overscan pixels never do.  Returns the width of the outer
    run of columns with no hits, None if there are too few cosmic rays to
    tell, or 0 if the strip is all detector.
    """
    st = np.array([np.asarray(o, float) for o in others])
    if st.shape[0] < 3:
        return None
    st = st if axis == 1 else np.transpose(st, (0, 2, 1))
    st = st if side == 'low' else st[:, :, ::-1]
    # cosmic rays in each frame (sharp hits only: lit structure that differs
    # between frames, like arc lines, does not count)
    hits = np.zeros(st.shape, bool)
    for i, im in enumerate(st):
        sub = im[:, :k+4+max(4*k, 40)]
        lev = np.median(sub[:, :max(k, 1)])
        e = np.sqrt(sig**2 + np.maximum(sub - lev, 0))
        hits[i, :, :sub.shape[1]] = cosmic_ray_mask(sub, e, nsigma=thresh)
    inner = hits[:, :, k+4:k+4+max(4*k, 40)]
    per_col = inner.sum()/max(inner.shape[2], 1)      # expected hits per column
    c = hits[:, :, :k].sum(axis=(0, 1))
    # a clean run of w columns would happen by chance on the detector with
    # probability exp(-per_col w): require that to be below 1e-3
    need = 6.9
    if per_col*k < need:
        return None
    cum = np.cumsum(c)
    j0 = int(np.searchsorted(cum, 0.5))     # first column with a hit
    if per_col*j0 < need:
        return 0
    return j0


def subtract_overscan(image, sections, smooth=15):
    """Subtract the overscan level (per row or column) and crop to the data area.

    Column strips (axis 1) give a level for every row, smoothed with a
    running median over `smooth` rows; row strips (axis 0) a level per
    column.  With no strips the image is only cropped.
    """
    im = np.asarray(image, float)
    out = im.copy()
    col = [sl for ax, sl in sections['overscan'] if ax == 1]
    row = [sl for ax, sl in sections['overscan'] if ax == 0]
    if col:
        v = np.median(np.hstack([im[:, sl] for sl in col]), axis=1)
        if smooth and v.size > smooth:
            v = median_filter(v, smooth, mode='nearest')
        out = out - v[:, None]
    elif row:
        v = np.median(np.vstack([im[sl, :] for sl in row]), axis=0)
        if smooth and v.size > smooth:
            v = median_filter(v, smooth, mode='nearest')
        out = out - v[None, :]
    ys, xs = sections['data']
    return out[ys, xs]


def combine(images, method='median', nsigma=4.0, scale=False):
    """Combine images with outlier rejection (cosmic rays).

    method 'median' or 'mean' (a sigma-clipped mean around the median).
    With scale=True, images are first scaled to a common median (flats).
    """
    st = np.array([np.asarray(i, float) for i in images])
    if scale:
        med = np.array([np.median(i) for i in st])
        ref = np.median(med)
        with np.errstate(divide='ignore', invalid='ignore'):
            f = np.where(med != 0, ref/med, 1.0)
        st = st*f[:, None, None]
    if st.shape[0] == 1:
        return st[0]
    m = np.median(st, axis=0)
    if method == 'median' and st.shape[0] < 3:
        method = 'mean'
    if method == 'median':
        return m
    s = 1.4826*np.median(np.abs(st - m), axis=0)
    s = np.maximum(s, np.sqrt(np.abs(m)) + 1e-3) if st.shape[0] < 4 else np.maximum(s, 1e-3)
    ok = np.abs(st - m) < nsigma*s
    n = ok.sum(0)
    return np.where(n > 0, np.sum(st*ok, 0)/np.maximum(n, 1), m)


def read_noise(bias1, bias2):
    """Read noise (ADU) from two bias frames."""
    d = np.asarray(bias1, float) - np.asarray(bias2, float)
    d = d[np.isfinite(d)]
    # clipped standard deviation (the MAD is biased for integer data)
    s = _robust_std(d)
    m = np.median(d)
    for it in range(5):
        ok = np.abs(d - m) < 4*s
        m = np.mean(d[ok])
        s_new = np.std(d[ok])
        if abs(s_new - s) < 1e-4*s:
            break
        s = s_new
    # a 4-sigma clip removes 0.006% of a Gaussian: std is 0.9993 sigma
    return float(s/0.99926/np.sqrt(2))


def measure_gain(flat1, flat2, rn=0.0, nbins=20, minlevel=50.0):
    """Gain (e-/ADU) from two bias-subtracted flats taken the same way.

    The lit pixels are binned by level m = (f1+f2)/2.  In each bin the
    clipped variance of d = f1 - f2 is 2 (m/g + rn^2), so a straight-line
    fit of var(d)/2 against m gives 1/g.  Structure in the flat cancels in
    the difference, so fibre and slit flats work as well as uniform ones.

    Returns (gain, number of pixels used).
    """
    f1 = np.asarray(flat1, float)
    f2 = np.asarray(flat2, float)
    r = np.median(f1[f1 > np.percentile(f1, 90)])/np.median(f2[f2 > np.percentile(f2, 90)])
    f2 = f2*r
    m = 0.5*(f1 + f2)
    d = f1 - f2
    lit = m > minlevel
    if lit.sum() < 200:
        return None, int(lit.sum())
    mm, dd = m[lit], d[lit]
    edges = np.unique(np.percentile(mm, np.linspace(0, 99, nbins+1)))
    xs, vs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (mm >= lo) & (mm < hi)
        if sel.sum() < 50:
            continue
        v = dd[sel]
        s = _robust_std(v)
        c = np.median(v)
        for it in range(3):
            ok = np.abs(v - c) < 4*s
            c, s = np.mean(v[ok]), np.std(v[ok])/0.99926
        xs.append(np.mean(mm[sel]))
        vs.append(s**2/2)
    xs, vs = np.array(xs), np.array(vs)
    if xs.size < 3:
        return None, int(lit.sum())
    A = np.vstack([xs, np.ones_like(xs)]).T
    c = np.linalg.lstsq(A, vs, rcond=None)[0]
    if c[0] <= 0:
        return None, int(lit.sum())
    return float(1/c[0]), int(lit.sum())


def cosmic_ray_mask(image, err, nsigma=6.0, contrast=2.0):
    """Mark sharp positive outliers (cosmic rays) in a single frame.

    A pixel is flagged if it is nsigma errors above its 5x5 median and, in
    at least one of the four directions (along rows, columns, diagonals),
    more than `contrast` times as bright (above the local background) as the
    brighter of its two neighbours.  A resolved line, trace or slit edge has
    a neighbour above half its peak in every direction, so it is kept; a
    cosmic ray, even a track, has a direction across it where both
    neighbours are dark.
    """
    im = np.asarray(image, float)
    med = median_filter(im, 5, mode='nearest')
    e = np.where(err > 0, err, np.inf)
    cand = (im - med) > nsigma*e
    p = np.pad(im, 1, mode='edge')
    c = p[1:-1, 1:-1]
    pairs = [(p[1:-1, :-2], p[1:-1, 2:]), (p[:-2, 1:-1], p[2:, 1:-1]),
             (p[:-2, :-2], p[2:, 2:]), (p[:-2, 2:], p[2:, :-2])]
    # second-darkest direction: a cosmic ray (dot or short track) is dark in
    # at least two directions, the corner of a line and a slit edge in one
    nbmin = np.sort([np.maximum(a, b) for a, b in pairs], axis=0)[1]
    # brightness is measured above a local background (a low percentile), not
    # the median, which sits high on the flanks of a trace
    bg = percentile_filter(im, 10, size=7, mode='nearest')
    cand &= (c - bg) > contrast*np.maximum(nbmin - bg, 0)
    return cand
