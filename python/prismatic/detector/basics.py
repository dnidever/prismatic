"""Overscan, bias, read noise and gain, found from the pixels.

None of these need header keywords.

- **Overscan**: a strip at a detector edge that stays at the bias level even
  in the brightest frame, with the scatter of read noise, next to a region
  that is lit.  It is found on the frame with the most light.
- **Read noise**: the scatter of the difference of two bias frames, divided
  by sqrt(2).
- **Gain**: from pairs of flats (photon transfer).  In bins of level over
  the lit area, the variance of the difference of the two flats is
  2 (mean/g + rn^2), so g follows from a straight-line fit.
"""

import numpy as np
from scipy.ndimage import median_filter, uniform_filter, percentile_filter

__all__ = ['find_overscan', 'subtract_overscan', 'read_noise', 'measure_gain', 'combine',
           'cosmic_ray_mask']


def _robust_std(a):
    """Robust standard deviation from the median absolute deviation.

    Parameters
    ----------
    a : array_like
        Values; non-finite ones are ignored.

    Returns
    -------
    float
        ``1.4826*median(|a - median(a)|)``, or NaN if there are no finite
        values.
    """
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan
    return 1.4826*np.median(np.abs(a - np.median(a)))


def find_overscan(image, maxfrac=0.2, nsig=8.0, others=None, header_bias=None):
    """Find overscan/prescan strips at the edges of a bright frame.

    Each of the four edges is checked: the 95th-percentile profile must
    stay below ``level + nsig*sigma`` (from the outermost 3 columns or
    rows) for at least 4 pixels and less than `maxfrac` of the detector,
    and the region next to it must be lit.

    Parameters
    ----------
    image : array_like
        2D image, preferably the frame with the most light (a flat).
    maxfrac : float, optional
        Largest fraction of the detector a strip may take.  Default 0.2.
    nsig : float, optional
        Threshold above the edge level, in units of its scatter, that
        separates the strip from lit pixels.  Default 8.0.
    others : list of array_like, optional
        Other frames, ideally long exposures.  An unlit part of the detector
        also stays at the bias level in a flat, but it collects cosmic rays
        and hot pixels in long exposures, which an overscan never does.  With
        `others`, a candidate strip is kept only if its rate of such hits is
        far below that of the light-sensitive area.  Default None.
    header_bias : tuple of slice, optional
        ``(slice_y, slice_x)`` of the overscan the header declares (e.g.
        BIASSEC, see :func:`header_bias_section`).  Used only when the
        cosmic-ray test with `others` cannot tell (a small detector or short
        exposures collect too few hits): the strip is then kept if the
        header's section lies inside it.  Default None.

    Returns
    -------
    dict
        ``'data'``: ``(slice_y, slice_x)`` of the light-sensitive area;
        ``'overscan'``: list of ``(axis, slice)`` strips (axis 1 = columns at
        the left or right edge, axis 0 = rows at the bottom or top);
        ``'level'``, ``'noise'``: median bias level and read noise (ADU) of
        the strips, or None if no strip was found.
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
                    # cannot tell from the pixels: trust the header's
                    # overscan section if it lies inside the strip, else
                    # treat the strip as detector (keeping unlit pixels is
                    # harmless; cropping real data is not)
                    if not _header_confirms(header_bias, axis, side, k, ny, nx):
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


def header_bias_section(header):
    """Parse the header's overscan section (BIASSEC) into Python slices.

    Parameters
    ----------
    header : astropy.io.fits.Header or dict or None
        A raw frame's header.

    Returns
    -------
    tuple or None
        ``(slice_y, slice_x)`` (0-based, end exclusive), or None if BIASSEC
        is missing or not of the form ``[x0:x1,y0:y1]`` (1-based, inclusive).
    """
    import re
    v = header.get('BIASSEC') if header is not None else None
    m = re.match(r'\[\s*(\d+):(\d+)\s*,\s*(\d+):(\d+)\s*\]', str(v)) if v else None
    if m is None:
        return None
    x0, x1, y0, y1 = (int(g) for g in m.groups())
    if x1 < x0 or y1 < y0:
        return None
    return slice(y0 - 1, y1), slice(x0 - 1, x1)


def _header_confirms(header_bias, axis, side, k, ny, nx):
    """Whether a header overscan section lies inside a candidate edge strip.

    Parameters
    ----------
    header_bias : tuple of slice or None
        ``(slice_y, slice_x)`` from :func:`header_bias_section`.
    axis : int
        1 for a strip of columns, 0 for a strip of rows.
    side : {'low', 'high'}
        Which edge.
    k : int
        Width of the candidate strip in pixels.
    ny, nx : int
        Image shape.

    Returns
    -------
    bool
        True if the section spans (nearly) the whole edge and lies within the
        outer `k` pixels (plus 2 pixels of slack for transition columns).
    """
    if header_bias is None:
        return False
    sy, sx = header_bias
    along, across, n, nother = (sx, sy, nx, ny) if axis == 1 else (sy, sx, ny, nx)
    if (across.stop - across.start) < 0.9*nother:
        return False
    if side == 'low':
        return along.start >= 0 and along.stop <= k + 2
    return along.start >= n - k - 2 and along.stop <= n


def _overscan_width(others, axis, side, k, sig, thresh=15.0):
    """Width of the part of an edge strip that never collects cosmic rays.

    Cosmic rays are found in each frame with :func:`cosmic_ray_mask`, so
    lit structure (traces, lines) does not count.  Unlit detector pixels
    collect them at the rate of the lit area next to the strip; overscan
    pixels collect few or none (parallel overscan can catch charge trails
    and hits in the serial register).

    Parameters
    ----------
    others : list of array_like
        The other frames (at least 3 are needed).
    axis : int
        1 for a strip of columns, 0 for a strip of rows.
    side : {'low', 'high'}
        Which edge of the detector.
    k : int
        Width of the candidate strip in pixels.
    sig : float
        Read noise (ADU) in the strip.
    thresh : float, optional
        Detection threshold of :func:`cosmic_ray_mask`, in sigma.  Default
        15.0.

    Returns
    -------
    int or None
        The width of the overscan part of the strip: the outer run with no
        hits (if detector pixels would show such a run with probability below
        1e-3), or, if longer, the outer part with a few hits found as the
        change point of a two-rate Poisson model (kept only if its rate is
        under 10% of the detector's and so few hits would have probability
        below 1e-3/k for detector pixels).  0 if the strip is all detector,
        or None if there are too few frames or cosmic rays to tell.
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
    # (1) The classic case: an outer run of columns with no hits at all,
    # ending at the first hit.  The run is not chosen, so no correction for
    # trials is needed: a clean run of w columns would happen on the
    # detector with probability exp(-per_col*w).
    from scipy.stats import poisson
    cum = np.concatenate([[0], np.cumsum(c)])
    first = int(np.argmax(c > 0)) if np.any(c > 0) else k
    clean = first if per_col*first >= need else 0
    # (2) Overscan is not always free of hits: parallel overscan rows pick up
    # charge trails and hits in the serial register.  The boundary is then
    # the change point that best splits the strip into an outer part with a
    # low hit rate and an inner part at the detector rate (Poisson
    # likelihood).  The outer part must collect hits at under 10% of the
    # detector rate, and so few hits must be unlikely for detector pixels
    # even after trying k boundaries (an unlit detector edge also sees fewer
    # hits, by chance or because less light scatters there).
    tot = cum[-1]
    R = per_col
    best_w, best_ll = 0, -np.inf
    for w in range(0, k + 1):
        n_in, n_out = cum[w], tot - cum[w]
        ll = n_out*np.log(R) - R*(k - w)
        if w > 0:
            ro = max(n_in/w, 1e-3*R)
            ll += n_in*np.log(ro) - ro*w
        if ll > best_ll:
            best_w, best_ll = w, ll
    j0 = best_w
    sparse = j0 if (j0 > 0 and cum[j0] <= 0.1*R*j0
                    and poisson.cdf(cum[j0], R*j0) < 1e-3/k) else 0
    return max(clean, sparse)


def subtract_overscan(image, sections, smooth=15):
    """Subtract the overscan level (per row or column) and crop to the data area.

    Column strips (axis 1) give a level for every row, smoothed with a
    running median over `smooth` rows; row strips (axis 0) a level per
    column (used only when there are no column strips).  With no strips
    the image is only cropped.

    Parameters
    ----------
    image : array_like
        2D raw image.
    sections : dict
        Result of :func:`find_overscan`.
    smooth : int, optional
        Width of the running median.  Default 15; 0 or None for no
        smoothing.

    Returns
    -------
    numpy.ndarray
        The overscan-subtracted light-sensitive area.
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

    Parameters
    ----------
    images : sequence of array_like
        Images of the same shape.
    method : {'median', 'mean'}, optional
        The median, or a sigma-clipped mean around the median.  With fewer
        than 3 images the mean is used.  Default 'median'.
    nsigma : float, optional
        Clipping threshold of the mean, in robust sigma.  Default 4.0.
    scale : bool, optional
        If True, images are first scaled to a common median (flats).
        Default False.

    Returns
    -------
    numpy.ndarray
        The combined image (the single image if only one is given).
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


def combine_exposures(images, exptimes, rn=0.0, gain=1.0, nsigma=5.0, slack=0.2):
    """Add frames of different exposure times, rejecting cosmic rays.

    For frames of one source (an arc lamp) taken with different
    exposures, the sum of the counts uses all the light, where a median
    would follow the middle exposure.  Cosmic rays are found against the
    median count rate scaled to each frame's exposure and replaced by
    that prediction.  Only upward outliers are rejected, by more than
    ``nsigma`` errors plus ``slack`` of the prediction, so lamp
    brightness changes and saturated lines are kept.

    Parameters
    ----------
    images : sequence of array_like
        Images of the same shape (ADU).
    exptimes : sequence of float
        Exposure time of each image (s); all > 0.
    rn : float, optional
        Read noise of one frame (ADU).  Default 0.
    gain : float, optional
        Gain (electrons per ADU).  Default 1.
    nsigma : float, optional
        Rejection threshold in errors.  Default 5.
    slack : float, optional
        Allowed fractional excess over the prediction.  Default 0.2.

    Returns
    -------
    total : numpy.ndarray
        The summed image (ADU in the total exposure ``sum(exptimes)``).
    nrej : int
        Number of pixels replaced.

    Raises
    ------
    ValueError
        If the numbers of images and exposure times differ, or an
        exposure time is not positive.
    """
    st = np.array([np.asarray(i, float) for i in images])
    t = np.asarray(exptimes, float)
    if t.size != st.shape[0] or np.any(~(t > 0)):
        raise ValueError('need one positive exposure time per image')
    if st.shape[0] == 1:
        return st[0].copy(), 0
    rate = np.median(st/t[:, None, None], axis=0)
    total = np.zeros(st.shape[1:])
    nrej = 0
    for im, ti in zip(st, t):
        pred = rate*ti
        sig = np.sqrt(rn**2 + np.maximum(pred, 0)/gain)
        bad = (im - pred) > nsigma*sig + slack*np.abs(pred)
        nrej += int(bad.sum())
        total += np.where(bad, pred, im)
    return total, nrej


def read_noise(bias1, bias2):
    """Measure the read noise (ADU) from two bias frames.

    A 4-sigma clipped standard deviation of the difference, corrected for
    the clipping and divided by sqrt(2).

    Parameters
    ----------
    bias1, bias2 : array_like
        Two bias frames of the same shape.

    Returns
    -------
    float
        The read noise in ADU.
    """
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
    """Measure the gain (e-/ADU) from two bias-subtracted flats taken the same way.

    The second flat is first scaled to the first.  The lit pixels are
    binned by level m = (f1+f2)/2.  In each bin the clipped variance of
    d = f1 - f2 is 2 (m/g + rn^2), so a straight-line fit of var(d)/2
    against m gives 1/g.  Structure in the flat cancels in the difference,
    so fiber and slit flats work as well as uniform ones.

    Parameters
    ----------
    flat1, flat2 : array_like
        The two flats.
    rn : float, optional
        Read noise in ADU.  Not used by the fit (the intercept absorbs it).
        Default 0.0.
    nbins : int, optional
        Number of level bins.  Default 20.
    minlevel : float, optional
        Lowest mean level (ADU) of a lit pixel.  Default 50.0.

    Returns
    -------
    gain : float or None
        The gain, or None if there are fewer than 200 lit pixels, fewer
        than 3 usable bins, or the slope is not positive.
    npix : int
        Number of lit pixels.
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


def local_median_at(image, iy, ix, size=5, chunk=200000):
    """The ``size`` x ``size`` median of an image at chosen pixels only.

    Gives the same values as ``scipy.ndimage.median_filter(image, size,
    mode='nearest')`` at those pixels.

    Parameters
    ----------
    image : numpy.ndarray
        2D image.
    iy, ix : ndarray of int
        Row and column indices of the pixels.
    size : int, optional
        Odd window size.  Default 5.
    chunk : int, optional
        Pixels handled at a time, to bound the memory.  Default 200000.

    Returns
    -------
    numpy.ndarray
        Median at each pixel (float).
    """
    h = size // 2
    pad = np.pad(np.asarray(image, float), h, mode='edge')
    win = np.lib.stride_tricks.sliding_window_view(pad, (size, size))
    n = size*size
    out = np.empty(len(iy))
    for i0 in range(0, len(iy), chunk):
        w = win[iy[i0:i0+chunk], ix[i0:i0+chunk]].reshape(-1, n)
        out[i0:i0+chunk] = np.partition(w, n//2, axis=1)[:, n//2]
    return out


def _median_candidates(im, thresh, frac=0.15):
    """Pixels more than `thresh` above their 5x5 median.

    The 5x5 median is never below the smallest of the five column medians
    in its window: if it were, each column would hold at least 3 values
    above it, 15 in all, but a median of 25 has only 12 values above it.
    The bound costs two cheap 1D filters, and only the pixels it cannot
    rule out need the full median.

    Parameters
    ----------
    im : numpy.ndarray
        2D image (float).
    thresh : numpy.ndarray
        Threshold per pixel (``inf`` where a pixel must not be flagged).
    frac : float, optional
        If more than this fraction of pixels survive the bound, the full
        median filter is used instead.  Default 0.15.

    Returns
    -------
    numpy.ndarray of bool
        True where ``im - median_filter(im, 5, mode='nearest') > thresh``.
    """
    from scipy.ndimage import median_filter as mf, minimum_filter1d
    low = minimum_filter1d(mf(im, size=(5, 1), mode='nearest'), 5, axis=1, mode='nearest')
    maybe = (im - low) > thresh
    if maybe.mean() > frac:
        return (im - mf(im, 5, mode='nearest')) > thresh
    iy, ix = np.nonzero(maybe)
    cand = np.zeros(im.shape, bool)
    if iy.size:
        med = local_median_at(im, iy, ix, 5)
        cand[iy, ix] = (im[iy, ix] - med) > thresh[iy, ix]
    return cand


def cosmic_ray_mask(image, err, nsigma=6.0, contrast=2.0, median=None):
    """Mark sharp positive outliers (cosmic rays) in a single frame.

    A pixel is flagged if it is `nsigma` errors above its 5x5 median and,
    in at least two of the four directions (along rows, columns,
    diagonals), more than `contrast` times as bright (above the local
    background, a 10th percentile over 7x7) as the brighter of its two
    neighbors.  A resolved line, trace or slit edge has a neighbor above
    half its peak in all but at most one direction, so it is kept; a cosmic
    ray, even a short track, is dark across it in at least two directions.

    Parameters
    ----------
    image : array_like
        2D image.
    err : numpy.ndarray
        Per-pixel error; pixels with ``err <= 0`` are never flagged.
    nsigma : float, optional
        Detection threshold above the local median, in errors.  Default 6.0.
    contrast : float, optional
        Required brightness ratio to the neighbors.  Default 2.0.
    median : numpy.ndarray, optional
        The 5x5 median filter of `image` (``mode='nearest'``), if the
        caller has it already.  Default None (computed here).

    Returns
    -------
    numpy.ndarray of bool
        True at cosmic-ray pixels.

    Notes
    -----
    Without `median`, the 5x5 median is computed only where a cheap lower
    bound on it (see :func:`_median_candidates`) cannot rule a pixel out;
    the mask is the same.

    The local background is needed only at the candidates (pixels
    `nsigma` above the median), which are few, so it is computed there
    alone unless more than 2% of the pixels are candidates.
    """
    im = np.asarray(image, float)
    e = np.where(err > 0, err, np.inf)
    if median is not None:
        cand = (im - median) > nsigma*e
    else:
        cand = _median_candidates(im, nsigma*e)
    p = np.pad(im, 1, mode='edge')
    c = p[1:-1, 1:-1]
    pairs = [(p[1:-1, :-2], p[1:-1, 2:]), (p[:-2, 1:-1], p[2:, 1:-1]),
             (p[:-2, :-2], p[2:, 2:]), (p[:-2, 2:], p[2:, :-2])]
    # second-darkest direction: a cosmic ray (dot or short track) is dark in
    # at least two directions, the corner of a line and a slit edge in one
    nbmin = np.sort([np.maximum(a, b) for a, b in pairs], axis=0)[1]
    # brightness is measured above a local background (a low percentile), not
    # the median, which sits high on the flanks of a trace
    if cand.sum() > 0.02*cand.size:
        bg = percentile_filter(im, 10, size=7, mode='nearest')
        cand &= (c - bg) > contrast*np.maximum(nbmin - bg, 0)
        return cand
    iy, ix = np.nonzero(cand)
    if iy.size:
        # the same 10th percentile over 7x7 (edges repeated, as mode='nearest'),
        # at the candidates only
        p7 = np.pad(im, 3, mode='edge')
        win = np.lib.stride_tricks.sliding_window_view(p7, (7, 7))[iy, ix].reshape(iy.size, 49)
        # scipy's percentile_filter takes the element of rank int(size*pct/100)
        r = int(49*10/100.0)
        bg = np.partition(win, r, axis=1)[:, r]
        keep = (c[iy, ix] - bg) > contrast*np.maximum(nbmin[iy, ix] - bg, 0)
        cand[iy[~keep], ix[~keep]] = False
    return cand
