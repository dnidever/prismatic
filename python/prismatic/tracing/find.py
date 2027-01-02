"""Find apertures in flat-field images, with no instrument information.

::

    aps = find_apertures(flat)

1. :func:`dispersion_axis` decides whether the spectra run along x or
   along y.
2. :func:`classify_profile` decides whether the flat shows narrow peaks
   (fibers, echelle orders of point-like width) or wide flat-topped regions
   (slits, slitlets, long slits).
3. The image is cut into bins along the dispersion axis.  In each bin the
   cross-dispersion profile is searched for peaks (fibers) or for rising and
   falling edges (slits), and these are linked from bin to bin into chains.
4. Fiber chains become ``Trace`` objects (centerline + Gaussian width); slit
   chains are paired into ``Aperture`` objects with lower and upper edges.
5. :func:`refine_traces` then measures the center and width of each trace
   again from the pixels themselves, with a pixel-integrated Gaussian, in
   short stretches along the trace.

Everything is done in a working frame where the dispersion runs along the
second image axis (axis 1; "columns" below are positions along it);
positions are converted back to (x, y) before the apertures are built, so
curved and steep traces are fine as long as they are closer to the
dispersion axis than to the other one.
"""

import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from scipy.optimize import least_squares

from ..aperture import Centerline, Trace, Aperture, ApertureSet, SmoothFunction

__all__ = ['find_apertures', 'dispersion_axis', 'classify_profile', 'find_traces',
           'find_slits', 'refine_traces', 'binned_profiles', 'link_peaks']


# --- basic decisions -------------------------------------------------------

def _contrast(profile, trim=0.05):
    """Sharpness of a profile: its steepest step over its range.

    Parameters
    ----------
    profile : array_like
        1D profile.
    trim : float, optional
        Fraction cut off at each end (at least 2 pixels).  Default 0.05.

    Returns
    -------
    float
        The 99.5th percentile of the absolute pixel-to-pixel step, divided
        by the larger of the 1st-to-99th percentile range and the 99th
        percentile level; 0.0 for a flat or too short profile.

    Notes
    -----
    The level guards a profile that is nearly constant (a flat evenly lit
    along the dispersion): divided by its own tiny range, its noise would
    look as sharp as real edges.
    """
    p = np.asarray(profile, float)
    k = max(2, int(trim*p.size))
    p = p[k:p.size-k]
    if p.size < 5:
        return 0.0
    level = max(np.percentile(p, 99) - np.percentile(p, 1), abs(np.percentile(p, 99)))
    if level <= 0:
        return 0.0
    return np.percentile(np.abs(np.diff(p)), 99.5)/level


def dispersion_axis(im):
    """Decide whether the spectra run along x or along y.

    The flat is smooth along the dispersion and sharp across it, so the
    profile made by averaging the image along the dispersion axis has sharp
    features (fiber peaks, slit edges) and the profile made by averaging
    across it does not.

    Parameters
    ----------
    im : array_like
        2D image, ideally a flat (NaNs are set to zero).

    Returns
    -------
    axis : {'x', 'y'}
        The dispersion axis.
    confidence : float
        The ratio of the two sharpnesses (at least 1).
    """
    im = np.nan_to_num(np.asarray(im, float))
    cy = _contrast(np.mean(im, axis=1))   # profile in y: sharp if spectra run along x
    cx = _contrast(np.mean(im, axis=0))
    if cy >= cx:
        return 'x', cy/max(cx, 1e-12)
    return 'y', cx/max(cy, 1e-12)


def binned_profiles(work, nbin):
    """Median cross-dispersion profiles in bins of `nbin` columns.

    Parameters
    ----------
    work : numpy.ndarray
        2D image with the dispersion along axis 1.
    nbin : int
        Columns per bin.  Leftover columns at the end are not used.

    Returns
    -------
    centers : numpy.ndarray
        Center column of each bin.
    profiles : numpy.ndarray
        Profiles, of shape ``(nbins, ny)``.
    """
    ny, nx = work.shape
    nb = max(nx//nbin, 1)
    centers = (np.arange(nb)+0.5)*nbin - 0.5
    prof = np.array([np.median(work[:, i*nbin:(i+1)*nbin], axis=1) for i in range(nb)])
    return centers, prof


def _regions(mask):
    """Find the runs of True in a boolean array.

    Parameters
    ----------
    mask : array_like of bool
        1D mask.

    Returns
    -------
    starts : numpy.ndarray
        First index of each run.
    ends : numpy.ndarray
        Last index (inclusive) of each run.
    """
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]-1


def _bump_shapes(profile, minprom=0.25, return_fill=False):
    """Widths and flatness of the bumps of a profile, each on its own base.

    Each prominent local maximum is measured relative to its own local
    base (the higher of the two minima that separate it from taller
    neighbors), so faint and bright bumps count alike, whatever the
    brightness gradient and scattered light across the profile.

    Parameters
    ----------
    profile : array_like
        1D cross-dispersion profile.
    minprom : float, optional
        Smallest prominence kept, as a fraction of the bump's height above
        zero; noise maxima on a flat top have almost none.  Default 0.25.
        Bumps must also stand out by 5 times the noise and by 1% of the
        profile's range.

    Returns
    -------
    fwhm : numpy.ndarray
        Width of each bump at half its prominence (pixels).
    flatness : numpy.ndarray
        Width at 80% of its prominence over the width at 20%: about 0.37
        for a Gaussian, 0.7 or more for a flat-topped (slit) profile.
    fill : numpy.ndarray
        Only with `return_fill`: each bump's base (peak minus prominence)
        over its peak, i.e. how far the light drops between it and its
        neighbors: near 0 for separated apertures, 0.5 or more for a flat
        through a diffuser.
    """
    from scipy.signal import find_peaks, peak_widths
    p = median_filter(np.asarray(profile, float), 3, mode='nearest')
    noise = _noise(p)
    # at least 1% of the profile's range: noise in empty regions has a
    # large prominence relative to its (near-zero) height
    span = np.percentile(p, 99) - np.percentile(p, 1)
    empty = (np.zeros(0),)*(3 if return_fill else 2)
    pk, props = find_peaks(p, prominence=max(5*noise, 0.01*span, 1e-12))
    if pk.size == 0:
        return empty
    prom = props['prominences']
    if return_fill:
        # bumps that stand out at all: a diffuser flat's bumps rise only
        # ~25% above the light between them, so no minprom cut here
        okf = p[pk] > 0
        fill = (p[pk][okf] - prom[okf])/p[pk][okf]
    keep = prom > minprom*np.abs(p[pk])
    pk = pk[keep]
    if pk.size == 0:
        return (np.zeros(0), np.zeros(0), fill) if return_fill else empty
    w50 = peak_widths(p, pk, rel_height=0.5)[0]
    w20 = peak_widths(p, pk, rel_height=0.2)[0]
    w80 = peak_widths(p, pk, rel_height=0.8)[0]
    if return_fill:
        return w50, w20/np.maximum(w80, 1e-12), fill
    return w50, w20/np.maximum(w80, 1e-12)


def classify_profile(profile, wide=10.0, flat=0.6, minwidth=4.0):
    """Decide 'fiber' or 'slit' from a cross-dispersion profile of a flat.

    The bumps of the profile are measured each on its own base
    (:func:`_bump_shapes`).  The apertures are slits if their median width
    is more than `wide` pixels, or if they are flat-topped (median
    flatness above `flat`) and at least `minwidth` pixels wide: packed
    echelle orders in a binned frame can be only ~10 pixels wide, but
    their tops are flat where fiber profiles are peaked.  With fewer than
    three bumps the regions above half the signal level (between the 5th
    and 99th percentiles) are measured instead, with the width rule only.

    Parameters
    ----------
    profile : array_like
        1D cross-dispersion profile.
    wide : float, optional
        Median width (pixels) above which the apertures are slits.
        Default 10.0.
    flat : float, optional
        Median flatness above which narrower apertures are slits.
        Default 0.6.
    minwidth : float, optional
        Narrowest median width (pixels) for the flatness rule.  Default 4.0.

    Returns
    -------
    kind : {'fiber', 'slit'}
        The aperture kind ('fiber' if the profile has no signal).
    width : float
        Median width of the bumps (or regions) in pixels.
    """
    p = np.asarray(profile, float)
    w50, fl = _bump_shapes(p)
    if w50.size >= 3:
        w = float(np.median(w50))
        f = float(np.median(fl))
        slit = w > wide or (f > flat and w >= minwidth)
        return ('slit' if slit else 'fiber'), w
    bg = np.percentile(p, 5)
    top = np.percentile(p, 99)
    if top <= bg:
        return 'fiber', 0.0
    st, en = _regions(p > bg + 0.5*(top-bg))
    if st.size == 0:
        return 'fiber', 0.0
    widths = en - st + 1
    w = float(np.median(widths))
    return ('slit' if w > wide else 'fiber'), w


# --- peaks and linking -------------------------------------------------------

def _noise(p):
    """Robust noise of a profile from its smallest-gradient part.

    Parameters
    ----------
    p : numpy.ndarray
        1D profile.

    Returns
    -------
    float
        Noise estimate per pixel from the MAD of the 30% smallest
        pixel-to-pixel steps (with an empirical factor 1.8 for that
        selection); 0.0 if there are too few steps.
    """
    d = np.diff(p)
    d = d[np.abs(d) <= np.percentile(np.abs(d), 30)]
    if d.size < 3:
        return 0.0
    return 1.4826*np.median(np.abs(d - np.median(d)))/np.sqrt(2)*1.8


def find_peaks1d(p, nsigma=5.0, rel=0.02, bgsize=None):
    """Find the peaks of a 1D profile.

    A smooth background (running low percentile, then median) is removed;
    local maxima above ``max(nsigma*noise, rel*highest peak)`` are kept,
    and their subpixel position and width come from a parabola through the
    log of the three highest pixels.

    Parameters
    ----------
    p : array_like
        1D profile.
    nsigma : float, optional
        Detection threshold in noise units.  Default 5.0.
    rel : float, optional
        Detection threshold relative to the highest peak.  Default 0.02.
    bgsize : int, optional
        Background filter size in pixels.  Default None
        (``max(15, n//20)``).

    Returns
    -------
    pos : numpy.ndarray
        Subpixel peak positions.
    heights : numpy.ndarray
        Peak heights above the background.
    sigmas : numpy.ndarray
        Gaussian sigmas (NaN where they cannot be measured).
    """
    p = np.asarray(p, float)
    n = p.size
    if bgsize is None:
        bgsize = max(15, n//20)
    bg = median_filter(percentile_filter(p, 5, size=bgsize, mode='nearest'), bgsize, mode='nearest')
    q = p - bg
    noise = _noise(p)
    peakmax = np.max(q) if n else 0
    thresh = max(nsigma*noise, rel*peakmax)
    i = np.arange(1, n-1)
    cand = i[(q[i] > q[i-1]) & (q[i] >= q[i+1]) & (q[i] > thresh)]
    pos, hts, sig = [], [], []
    for c in cand:
        a, b, d = q[c-1], q[c], q[c+1]
        if a > 0 and d > 0:
            la, lb, ld = np.log(a), np.log(b), np.log(d)
            den = la - 2*lb + ld
            if den < 0:
                off = 0.5*(la-ld)/den
                s2 = -1.0/den
            else:
                off, s2 = 0.0, np.nan
        else:
            den = a - 2*b + d
            off = 0.5*(a-d)/den if den < 0 else 0.0
            s2 = np.nan
        off = float(np.clip(off, -0.5, 0.5))
        pos.append(c+off)
        hts.append(b)
        sig.append(np.sqrt(s2) if np.isfinite(s2) and s2 > 0 else np.nan)
    return np.array(pos), np.array(hts), np.array(sig)


def find_edges1d(p, nsigma=5.0, rel=0.1, minjump=None, plateau=5, mindist=3):
    """Find the rising and falling edges of a flat-topped profile.

    Edges are local extremes of the gradient above
    ``max(nsigma*local noise, rel*steepest gradient)``.  With `minjump`,
    an edge must also be a step of at least that fraction of the level on
    its bright side, measured over `plateau` pixels on each side.

    Parameters
    ----------
    p : array_like
        1D profile.
    nsigma : float, optional
        Detection threshold in units of the local gradient noise.
        Default 5.0.
    rel : float, optional
        Detection threshold relative to the steepest gradient.  Default 0.1.
    minjump : float, optional
        Smallest step, as a fraction of the brighter side's level, for an
        edge to count.  Default None (no such test).  A test relative to the
        local level, unlike `rel`, keeps the edges of faint slits or
        orders in a flat whose brightness varies a lot across the profile
        (e.g. an echelle's blue orders), while dust, fringes and ripples
        on a slit's top (steps of a few percent) are still ignored.
    plateau : int, optional
        Pixels on each side of an edge, beyond its blur, used for the
        `minjump` levels.  Default 5.
    mindist : int, optional
        Of edges of the same sign closer than this (pixels), only the
        steepest is kept.  Default 3.

    Returns
    -------
    rising : numpy.ndarray
        Subpixel positions of the rising edges.
    falling : numpy.ndarray
        Subpixel positions of the falling edges.

    Notes
    -----
    Positions are at the steepest point of each edge (half maximum for a
    symmetric blur).
    """
    p = np.asarray(p, float)
    g = np.diff(p)                      # g[i] is between pixels i and i+1
    if g.size < 3:
        return np.zeros(0), np.zeros(0)
    # local noise of the gradient (Poisson noise is larger on bright slit tops)
    r = g - median_filter(g, 7, mode='nearest')
    # the 25th percentile of |r| (0.319 sigma for Gaussian noise), not the
    # median: between packed echelle orders a third of the pixels can be
    # edges, which lift the median to the size of the edges themselves
    local = percentile_filter(np.abs(r), 25, size=31, mode='nearest')/0.319
    local = np.maximum(local, _noise(p)*np.sqrt(2))
    gmax = np.max(np.abs(g))
    thresh = np.maximum(nsigma*local, rel*gmax)
    n = p.size
    out = []
    for sign in (1, -1):
        h = sign*g
        i = np.arange(1, h.size-1)
        cand = i[(h[i] > h[i-1]) & (h[i] >= h[i+1]) & (h[i] > thresh[i])]
        # one edge can give two gradient peaks a pixel or two apart (noise
        # on a blurred edge): keep the strongest within `mindist`, or the
        # edge is linked into two competing chains that break each other
        if cand.size > 1:
            keep = []
            for c in cand[np.argsort(-h[cand])]:
                if all(abs(c - k) >= mindist for k in keep):
                    keep.append(c)
            cand = np.sort(np.array(keep))
        pos = []
        for c in cand:
            if minjump is not None:
                # levels just beyond the blur on each side of the edge
                lo_side = p[max(c-1-plateau, 0):max(c-1, 1)]
                hi_side = p[min(c+2, n-1):min(c+2+plateau, n)]
                if lo_side.size and hi_side.size:
                    # bright side: its median beyond the blur; dark side:
                    # the lowest of the 3 pixels at the edge.  A gap between
                    # packed echelle orders can be a single pixel wide, so a
                    # median, or a window that skips the blur, would measure
                    # the neighboring order; a wider minimum would reach
                    # across a real edge into its gap and pass noise steps
                    # on the top of a slit next to it
                    if sign > 0:   # rising: p[c] dark, p[c+1] bright
                        top = np.median(hi_side)
                        dark = np.min(p[max(c-2, 0):c+1])
                    else:          # falling: p[c] bright, p[c+1] dark
                        top = np.median(lo_side)
                        dark = np.min(p[c+1:min(c+4, n)])
                    if top <= 0 or top - dark < minjump*top:
                        continue
            a, b, d = h[c-1], h[c], h[c+1]
            den = a - 2*b + d
            off = 0.5*(a-d)/den if den < 0 else 0.0
            pos.append(c + 0.5 + float(np.clip(off, -0.5, 0.5)))
        out.append(np.array(pos))
    return out[0], out[1]


def link_peaks(cols, peaks, tol, maxgap=3, minpts=5, extra=None):
    """Link peaks found in successive columns into chains.

    Each active chain predicts its next position from a line through its
    last five points; predictions and peaks are matched one-to-one, closest
    pairs first.

    Parameters
    ----------
    cols : array_like
        Column positions (increasing).
    peaks : list of array_like
        Peak positions in each column.
    tol : float
        Largest allowed distance between a predicted and a found position.
    maxgap : int, optional
        Columns a chain may miss before it ends.  Default 3.
    minpts : int, optional
        Shortest chain kept.  Default 5.
    extra : list of array_like, optional
        Values carried along with each peak (e.g. widths).  Default None
        (NaN).

    Returns
    -------
    list of dict
        One per chain, sorted by median position, with ``'col'``,
        ``'pos'`` and ``'extra'`` arrays.
    """
    chains = []
    active = []
    for j, c in enumerate(cols):
        pk = np.asarray(peaks[j], float)
        ex = None if extra is None else np.asarray(extra[j], float)
        used = np.zeros(pk.size, bool)
        still = []
        if active and pk.size:
            preds = []
            for ch in active:
                cc, pp = np.array(ch['col'][-5:]), np.array(ch['pos'][-5:])
                if cc.size >= 3:
                    k = np.polyfit(cc, pp, 1)
                    preds.append(np.polyval(k, c))
                else:
                    preds.append(pp[-1])
            preds = np.array(preds)
            dist = np.abs(preds[:, None] - pk[None, :])
            # greedy one-to-one matching, closest pairs first
            order = np.argsort(dist, axis=None)
            taken = np.zeros(len(active), bool)
            for flat in order:
                a, b = np.unravel_index(flat, dist.shape)
                if dist[a, b] > tol:
                    break
                if taken[a] or used[b]:
                    continue
                taken[a] = used[b] = True
                ch = active[a]
                ch['col'].append(c)
                ch['pos'].append(pk[b])
                ch['extra'].append(np.nan if ex is None else ex[b])
                ch['gap'] = 0
        for ch in active:
            if ch['col'][-1] != c:
                ch['gap'] += 1
            if ch['gap'] <= maxgap:
                still.append(ch)
            else:
                chains.append(ch)
        for b in np.nonzero(~used)[0]:
            still.append({'col': [c], 'pos': [pk[b]],
                          'extra': [np.nan if ex is None else ex[b]], 'gap': 0})
        active = still
    chains.extend(active)
    out = []
    for ch in chains:
        if len(ch['col']) >= minpts:
            out.append({'col': np.array(ch['col']), 'pos': np.array(ch['pos']),
                        'extra': np.array(ch['extra'])})
    out.sort(key=lambda ch: np.median(ch['pos']))
    return out


def _to_xy(col, pos, axis):
    """Convert working-frame (column, position) to image (x, y).

    Parameters
    ----------
    col : array_like
        Positions along the dispersion.
    pos : array_like
        Positions across the dispersion.
    axis : {'x', 'y'}
        The dispersion axis.

    Returns
    -------
    tuple
        ``(x, y)``.
    """
    return (col, pos) if axis == 'x' else (pos, col)


def _fit_centerline(col, pos, axis, end0, end1):
    """Fit a smoothing centerline through chain points, extended to the ends.

    The chain is extended by a straight continuation (a line through its
    first or last five points) to `end0` and `end1`.

    Parameters
    ----------
    col : numpy.ndarray
        Working-frame columns of the points.
    pos : numpy.ndarray
        Working-frame positions of the points.
    axis : {'x', 'y'}
        The dispersion axis.
    end0, end1 : float
        Columns at which the centerline should start and end.

    Returns
    -------
    Centerline
        The centerline in image coordinates.
    """
    order = np.argsort(col)
    col, pos = col[order], pos[order]
    # extend by a straight continuation to the requested end columns
    k0 = np.polyfit(col[:min(5, col.size)], pos[:min(5, col.size)], 1) if col.size > 1 else [0, pos[0]]
    k1 = np.polyfit(col[-min(5, col.size):], pos[-min(5, col.size):], 1) if col.size > 1 else [0, pos[-1]]
    cc = np.concatenate([[end0], col, [end1]])
    pp = np.concatenate([[np.polyval(k0, end0)], pos, [np.polyval(k1, end1)]])
    keep = np.concatenate([[end0 < col[0]-0.5], np.ones(col.size, bool), [end1 > col[-1]+0.5]])
    cc, pp = cc[keep], pp[keep]
    x, y = _to_xy(cc, pp, axis)
    nk = int(np.clip(cc.size//6, 0, 40))
    return Centerline.from_points(x, y, nknots=nk if cc.size > 8 else None)


def _shift_function(f, s0, length, deg=3):
    """Refit ``f(s + s0)`` on ``[0, length]`` as a SmoothFunction.

    Parameters
    ----------
    f : SmoothFunction or None
        The function.
    s0 : float
        Shift in s.
    length : float
        Length of the new domain.
    deg : int, optional
        Polynomial degree of the refit.  Default 3.

    Returns
    -------
    SmoothFunction or None
        The shifted function; `f` itself if it is None or constant.
    """
    if f is None:
        return None
    if f.kind == 'constant':
        return f
    s = np.linspace(0, length, 200)
    return SmoothFunction.fit(s, f(s+s0), kind='poly', deg=deg, domain=[0.0, length])


def trim_ends(ap, image, err=None, nsigma=5.0, rel=0.02, step=1.0):
    """Cut an aperture back to where light is actually seen along it.

    The image is sampled along the centerline.  The aperture keeps the range
    between the first and last points above ``max(nsigma*noise, rel*median)``,
    and each end is then placed where the signal falls to half of the level
    just inside it.

    Parameters
    ----------
    ap : Aperture or Trace
        The aperture.
    image : numpy.ndarray
        The flat image.
    err : numpy.ndarray, optional
        Error image.  Default None (noise from the pixel-to-pixel scatter
        along x).
    nsigma : float, optional
        Detection threshold in noise units.  Default 5.0.
    rel : float, optional
        Detection threshold relative to the median signal.  Default 0.02.
    step : float, optional
        Sampling step along the centerline.  Default 1.0.

    Returns
    -------
    Aperture or Trace
        A new, trimmed aperture (with ``meta['trimmed']`` the lengths cut at
        each end), or `ap` itself if nothing is cut, no light is seen, or
        less than 5 pixels would remain.
    """
    from scipy.ndimage import map_coordinates
    L = ap.length
    s = np.arange(0, L+1e-9, step)
    if s.size < 10:
        return ap
    x, y = ap.centerline(s)
    val = map_coordinates(image, [y, x], order=1, mode='nearest')
    sm = median_filter(val, 7, mode='nearest')
    if err is not None:
        noise = map_coordinates(err, [y, x], order=1, mode='nearest')
    else:
        d = np.diff(image, axis=1).ravel()
        noise = np.full(s.size, 1.4826*np.median(np.abs(d - np.median(d)))/np.sqrt(2))
    med = np.median(sm[sm > 0]) if np.any(sm > 0) else 0.0
    good = sm > np.maximum(nsigma*noise, rel*med)
    if not np.any(good):
        return ap
    i0, i1 = np.nonzero(good)[0][[0, -1]]
    # half-level crossing just outside each end of the good range
    def crossing(i, direction):
        """Position in s where the signal falls to half the level inside end `i`."""
        inner = sm[i:i+direction*15:direction] if direction > 0 else sm[max(i-14, 0):i+1]
        level = np.median(inner)
        half = 0.5*level
        j = i
        # move inward to a point at or above half level ...
        while 0 <= j+direction < s.size and sm[j] < half:
            j += direction
        # ... then outward while the next point is still above it
        while 0 <= j-direction < s.size and sm[j-direction] >= half:
            j -= direction
        k = j - direction
        if 0 <= k < s.size and sm[j] != sm[k]:
            f = float(np.clip((sm[j] - half)/(sm[j] - sm[k]), 0, 1))
            return s[j] + f*(s[k]-s[j])
        return s[j]
    s0 = max(0.0, crossing(i0, 1))
    s1 = min(L, crossing(i1, -1))
    if s0 <= 0.5 and s1 >= L-0.5:
        return ap
    if s1 - s0 < 5:
        return ap
    cl = Centerline.from_function(lambda t: ap.centerline(t), s0, s1)
    new = ap.copy()
    new.centerline = cl
    Ln = cl.length
    if isinstance(ap, Trace) and hasattr(ap.profile, 'sigma'):
        new.profile.sigma = _shift_function(ap.profile.sigma, s0, Ln)
        new.profile.center = _shift_function(ap.profile.center, s0, Ln)
    if ap.lower is not None:
        new.lower = _shift_function(ap.lower, s0, Ln, deg=2)
        new.upper = _shift_function(ap.upper, s0, Ln, deg=2)
        if hasattr(new.profile, 'lower'):
            new.profile.lower, new.profile.upper = new.lower, new.upper
    new.meta = dict(ap.meta)
    new.meta['trimmed'] = [float(s0), float(L-s1)]
    return new


# --- fibers ---------------------------------------------------------------------

def find_traces(work, axis='x', nbin=None, nsigma=5.0, rel=0.02, minfrac=0.1,
                maxgap=3, refine=True, image=None, err=None):
    """Find fiber-like traces in a flat.

    Peaks are found in binned profiles and linked into chains, which become
    traces with a Gaussian width from the median peak width.  With `image`,
    the traces are refined, trimmed at their ends and refined again.

    Parameters
    ----------
    work : numpy.ndarray
        The flat in the working frame (dispersion along axis 1).
    axis : {'x', 'y'}, optional
        The dispersion axis of the original image.  Default 'x'.
    nbin : int, optional
        Columns per bin.  Default None (about 1% of the length, 3 to 25).
    nsigma : float, optional
        Peak detection threshold in noise units.  Default 5.0.
    rel : float, optional
        Peak detection threshold relative to the highest peak.  Default 0.02.
    minfrac : float, optional
        Shortest chain kept, as a fraction of the bins.  Default 0.1.
    maxgap : int, optional
        Bins a chain may miss before it ends.  Default 3.
    refine : bool, optional
        Refine the traces with :func:`refine_traces` (needs `image`).
        Default True.
    image : numpy.ndarray, optional
        The flat in the original frame, for trimming and refinement.
        Default None.
    err : numpy.ndarray, optional
        Its error image.  Default None.

    Returns
    -------
    ApertureSet
        The traces in the original image frame, sorted and numbered.
    """
    ny, nx = work.shape
    if nbin is None:
        nbin = int(np.clip(nx//100, 3, 25))
    cols, prof = binned_profiles(work, nbin)
    peaks, sigs = [], []
    for p in prof:
        pos, hts, sg = find_peaks1d(p, nsigma=nsigma, rel=rel)
        peaks.append(pos)
        sigs.append(sg)
    # spacing from the middle bins sets the linking tolerance
    mid = len(cols)//2
    sp = []
    for j in range(max(mid-2, 0), min(mid+3, len(cols))):
        if peaks[j].size > 1:
            sp.append(np.min(np.diff(np.sort(peaks[j]))))
    spacing = float(np.median(sp)) if sp else 10.0
    tol = float(np.clip(0.4*spacing, 0.75, 5.0))
    minpts = max(3, int(minfrac*len(cols)))
    chains = link_peaks(cols, peaks, tol, maxgap=maxgap, minpts=minpts, extra=sigs)
    traces = []
    for ch in chains:
        end0 = max(ch['col'][0] - nbin, 0.0)
        end1 = min(ch['col'][-1] + nbin, nx-1.0)
        cl = _fit_centerline(ch['col'], ch['pos'], axis, end0, end1)
        sg = ch['extra']
        good = np.isfinite(sg) & (sg > 0.3)
        if np.sum(good) >= 3:
            sig0 = float(np.median(sg[good]))
            sig0 = np.sqrt(max(sig0**2 - 1/12., 0.09))      # remove pixel smoothing
        else:
            sig0 = max(spacing/6, 0.8)
        traces.append(Trace(cl, sigma=sig0, kind='fiber',
                            meta={'npoints': int(ch['col'].size), 'nbin': int(nbin)}))
    shape = work.shape if axis == 'x' else work.shape[::-1]
    aps = ApertureSet(traces, shape=shape)
    aps.sort()
    for i, ap in enumerate(aps):
        ap.id = i
    if image is not None and len(aps):
        # trim on the best centerline available, then refine the trimmed traces
        if refine:
            aps = refine_traces(image, aps, err=err, niter=1)
        aps = ApertureSet([trim_ends(tr, image, err=err, nsigma=nsigma) for tr in aps],
                          shape=shape)
        if refine:
            aps = refine_traces(image, aps, err=err, niter=1)
    aps = _drop_duplicates(aps, spacing, shape)
    return aps


def _drop_duplicates(aps, spacing, shape, frac=0.3):
    """Remove traces that follow another trace (the same fiber found twice).

    A fiber whose peaks break into two chains (for example at a gap between
    detector amplifiers) gives two traces that the refinement pulls onto the
    same fiber.  A trace whose median distance to another trace, over the
    part where both exist, is below `frac` times the fiber spacing is
    dropped; of the two, the one built from more peaks is kept.

    Parameters
    ----------
    aps : ApertureSet
        The traces.
    spacing : float
        Typical distance between neighboring fibers, in pixels.
    shape : tuple of int
        Image shape, for the returned set.
    frac : float, optional
        Duplicate threshold as a fraction of `spacing`.  Default 0.3.

    Returns
    -------
    ApertureSet
        The traces without duplicates, sorted and renumbered.
    """
    from scipy.spatial import cKDTree
    n = len(aps)
    if n < 2:
        return aps
    pts = [np.column_stack(ap.centerline.sample(0.5)[1:]) for ap in aps]
    trees = [cKDTree(p) for p in pts]
    npts = [ap.meta.get('npoints', 0) if getattr(ap, 'meta', None) else 0 for ap in aps]
    drop = set()
    for i in range(n):
        for j in range(i+1, n):
            if i in drop or j in drop:
                continue
            # only neighbors can be duplicates: a quick test on the ends first
            d, _ = trees[j].query(pts[i][[0, len(pts[i])//2, -1]])
            if np.min(d) > 2*spacing:
                continue
            d, _ = trees[j].query(pts[i])
            # the part of trace i that runs alongside trace j
            near = d < spacing
            if near.sum() < 0.2*len(d):
                continue
            if np.median(d[near]) < frac*spacing:
                drop.add(j if npts[i] >= npts[j] else i)
    if not drop:
        return aps
    keep = [ap for k, ap in enumerate(aps) if k not in drop]
    out = ApertureSet(keep, shape=shape)
    out.sort()
    for k, ap in enumerate(out):
        ap.id = k
    return out


def _neighbor_distance(aps, i, s):
    """Distance along the normal from trace `i` to the nearest other trace.

    Parameters
    ----------
    aps : ApertureSet
        The traces.
    i : int
        Index of the trace.
    s : array_like
        Positions along trace `i`.

    Returns
    -------
    numpy.ndarray
        Distance at each `s` (inf where no other trace is beside it).
    """
    ap = aps[i]
    x, y = ap.centerline(s)
    d = np.full(np.shape(s), np.inf)
    for j, other in enumerate(aps):
        if j == i:
            continue
        so, uo = other.centerline.project(x, y)
        ok = (so >= 0) & (so <= other.length)
        d = np.where(ok, np.minimum(d, np.abs(uo)), d)
    return d


def refine_traces(image, aps, err=None, chunk=25.0, niter=2, maxdeg=3):
    r"""Re-measure the center and Gaussian width of each trace from the pixels.

    In stretches of `chunk` pixels along each trace, the pixels near the
    trace are fitted with

    .. math::

        (A_0 + A_1 (s - s_0)) N(u; c, \sqrt{\sigma^2 + w^2/12}) + B

    where N is a normal density and w the pixel's extent in u (so the fit
    gives the intrinsic, not the pixel-smoothed, width).  The fit window is
    narrowed where another trace is close.  The centers c(s) move the
    centerline and sigma(s) is fitted with a low-order polynomial, both with
    outlier clipping.

    Parameters
    ----------
    image : array_like
        The flat image.
    aps : ApertureSet
        The traces.
    err : array_like, optional
        Error image, for the fit weights.  Default None (equal weights).
    chunk : float, optional
        Length of the stretches along the trace.  Default 25.0.
    niter : int, optional
        Number of passes.  Default 2.
    maxdeg : int, optional
        Highest polynomial degree of sigma(s).  Default 3.

    Returns
    -------
    ApertureSet
        New, refined traces (``meta['refined'] = True``); a trace with
        fewer than 3 good stretches is kept as it was.
    """
    im = np.asarray(image, float)
    shape = im.shape
    ivar = None
    if err is not None:
        with np.errstate(divide='ignore'):
            ivar = np.where(err > 0, 1/np.asarray(err, float)**2, 0.0)
    new = []
    for it in range(niter):
        new = []
        for i, ap in enumerate(aps):
            L = ap.length
            nch = max(int(round(L/chunk)), 1)
            edges = np.linspace(0, L, nch+1)
            if nch >= 3:
                # half-length stretches at both ends, so the ends are measured
                h = 0.5*(edges[1]-edges[0])
                edges = np.concatenate([[0.0, h], edges[1:-1], [L-h, L]])
                nch = edges.size-1
            smid = 0.5*(edges[1:]+edges[:-1])
            sig_s = ap.sigma(smid) if ap.sigma is not None else np.full(smid.size, 1.5)
            dnear = _neighbor_distance(aps, i, smid)
            fp = ap.footprint(shape, pad=2.0)
            if len(fp) == 0:
                new.append(ap)
                continue
            vals = im[fp.iy, fp.ix]
            wts = np.ones_like(vals) if ivar is None else ivar[fp.iy, fp.ix]
            from ..extract.design import _gradients
            sc = np.clip(fp.s, 0, L)
            _, gu, _ = _gradients(ap, sc, fp.u)
            wpix2 = gu[0]**2 + gu[1]**2
            cs, ss, ws = [], [], []
            for k in range(nch):
                sel = (fp.s >= edges[k]) & (fp.s < edges[k+1])
                s0 = sig_s[k]
                hw = 4*s0 + 1.0
                if np.isfinite(dnear[k]):
                    hw = min(hw, max(2.5*s0, dnear[k] - 2.5*s0))
                sel &= np.abs(fp.u) <= hw
                sel &= np.isfinite(vals) & (wts > 0)
                if np.sum(sel) < 8:
                    continue
                u = fp.u[sel]
                ds_ = fp.s[sel] - smid[k]
                v = vals[sel]
                sw = np.sqrt(wts[sel])
                w2 = wpix2[sel]
                tot = max(np.sum(v), 1e-6)

                def resid(p):
                    """Weighted residuals of the Gaussian model of one stretch."""
                    a0, a1, c, sg, b = p
                    sig = np.sqrt(sg**2 + w2/12.0)
                    m = (a0 + a1*ds_)*np.exp(-0.5*((u-c)/sig)**2)/(np.sqrt(2*np.pi)*sig) + b
                    return (v - m)*sw

                def jac(p):
                    """Analytic Jacobian of `resid` (samples x 5 parameters)."""
                    a0, a1, c, sg, b = p
                    sig = np.sqrt(sg**2 + w2/12.0)
                    z = (u-c)/sig
                    g = np.exp(-0.5*z*z)/(np.sqrt(2*np.pi)*sig)
                    amp = a0 + a1*ds_
                    J = np.empty((u.size, 5))
                    J[:, 0] = g
                    J[:, 1] = ds_*g
                    J[:, 2] = amp*g*z/sig
                    # d(sigma_total)/d(sg) = sg/sigma_total
                    J[:, 3] = amp*g*(z*z - 1)/sig*(sg/sig)
                    J[:, 4] = 1.0
                    return -J*sw[:, None]

                p0 = [tot/max(np.ptp(fp.s[sel]), 1.0), 0.0, 0.0, s0, 0.0]
                try:
                    r = least_squares(resid, p0, jac=jac,
                                      bounds=([-np.inf, -np.inf, -hw/2, 0.2, -np.inf],
                                              [np.inf, np.inf, hw/2, 3*hw, np.inf]),
                                      x_scale='jac')
                except Exception:
                    continue
                if not r.success:
                    continue
                cs.append(r.x[2])
                ws.append(abs(r.x[3]))
                ss.append(smid[k])
            cs, ss, ws = np.array(cs), np.array(ss), np.array(ws)
            if ss.size < 3:
                new.append(ap)
                continue
            # robust clip of bad chunks
            good = np.ones(ss.size, bool)
            for rep in range(3):
                kc = np.polyfit(ss[good], cs[good], min(3, good.sum()-1))
                rc = cs - np.polyval(kc, ss)
                mad = 1.4826*np.median(np.abs(rc[good])) + 1e-3
                newgood = np.abs(rc) < 5*mad
                # stop if clipping would leave too few chunks or changes nothing
                if newgood.sum() < 3 or np.array_equal(newgood, good):
                    break
                good = newgood
            # final fit to exactly the chunks that are kept
            kc = np.polyfit(ss[good], cs[good], min(3, good.sum()-1))
            x0, y0 = ap.centerline(ss[good])
            nx_, ny_ = ap.centerline.normal(ss[good])
            px, py = x0 + cs[good]*nx_, y0 + cs[good]*ny_
            # keep the ends: shift them by the nearest chunk offsets
            xa, ya = ap.centerline(0.0)
            xb, yb = ap.centerline(L)
            na = ap.centerline.normal(0.0)
            nb = ap.centerline.normal(L)
            ca = np.polyval(kc, 0.0)
            cb = np.polyval(kc, L)
            px = np.concatenate([[float(xa)+ca*float(na[0])], px, [float(xb)+cb*float(nb[0])]])
            py = np.concatenate([[float(ya)+ca*float(na[1])], py, [float(yb)+cb*float(nb[1])]])
            nk = int(np.clip(px.size//4, 0, 40))
            # a failed refit (non-finite points, or a path that doubles back
            # on itself) keeps the trace as it was
            if not (np.all(np.isfinite(px)) and np.all(np.isfinite(py))):
                new.append(ap)
                continue
            try:
                cl = Centerline.from_points(px, py, nknots=nk if px.size > 8 else None)
            except (ValueError, FloatingPointError):
                new.append(ap)
                continue
            if not np.isfinite(cl.length) or cl.length <= 0:
                new.append(ap)
                continue
            # width as a function of the new s
            snew, _ = cl.project(px[1:-1], py[1:-1])
            wg = ws[good]
            deg = int(min(maxdeg, max(0, wg.size//6)))
            okw = np.ones(wg.size, bool)
            for rep in range(3):
                sf = SmoothFunction.fit(snew[okw], wg[okw], kind='poly', deg=deg,
                                        domain=[0.0, cl.length])
                rw = wg - sf(snew)
                mad = 1.4826*np.median(np.abs(rw[okw])) + 1e-3
                newok = np.abs(rw) < 5*mad
                if newok.sum() < deg + 2 or np.array_equal(newok, okw):
                    break
                okw = newok
            # final fit to exactly the widths that are kept
            sf = SmoothFunction.fit(snew[okw], wg[okw], kind='poly', deg=deg,
                                    domain=[0.0, cl.length])
            meta = dict(ap.meta)
            meta['refined'] = True
            t = Trace(cl, sigma=sf, kind=ap.kind, id=ap.id, meta=meta)
            new.append(t)
        aps = ApertureSet(new, shape=aps.shape, meta=aps.meta)
    return aps


# --- slits -------------------------------------------------------------------------

def find_slits(work, axis='x', nbin=None, nsigma=5.0, rel=0.01, minfrac=0.1, maxgap=3,
               edgedeg=2, image=None, err=None, minjump=0.3, pad=0):
    """Find slits (pairs of rising and falling edges) in a flat.

    Rising and falling edges are linked into chains; each rising chain,
    longest first, is paired with the nearest falling chain above it that
    has no other rising edge in between (only rising chains seen over at
    least half of the pair's columns count, so short spurious chains, such
    as steps from absorption lines in an echelle flat, cannot block a real
    slit).

    Parameters
    ----------
    work : numpy.ndarray
        The flat in the working frame (dispersion along axis 1).
    axis : {'x', 'y'}, optional
        The dispersion axis of the original image.  Default 'x'.
    nbin : int, optional
        Columns per bin.  Default None (0.4% of the length, 3 to 25).
    nsigma : float, optional
        Edge detection threshold in noise units.  Default 5.0.
    rel : float, optional
        Edge detection threshold relative to the steepest edge.  Default
        0.01 (a guard against noise only: the brightness of flats can vary
        by 100x between slits or echelle orders).
    minjump : float, optional
        An edge must be a step of at least this fraction of the level on
        its bright side (see :func:`find_edges1d`).  Default 0.3.
    minfrac : float, optional
        Shortest chain kept, as a fraction of the bins.  Default 0.1.
    maxgap : int, optional
        Bins a chain may miss before it ends.  Default 3.
    edgedeg : int, optional
        Polynomial degree of the edges.  Default 2.
    pad : int, optional
        Rows of zeros added on both sides across the dispersion before the
        edges are searched, so that the detector boundary counts as an edge.
        Default 0.  When no slit is found with 0, the search is repeated
        with 5: a long slit that fills the whole readout window (as when the
        window is shorter than the slit) then becomes one slit bounded by
        the detector, and ``meta['detector_edges']`` is set.
    image : numpy.ndarray, optional
        The flat in the original frame, for trimming the ends.  Default
        None.
    err : numpy.ndarray, optional
        Its error image.  Default None.

    Returns
    -------
    ApertureSet
        The slits in the original image frame, sorted and numbered.
    """
    ny, nx = work.shape
    if nbin is None:
        # narrow bins: a curved edge is smeared by its slope times the bin
        # width (echelle orders slope by ~0.3 near the detector edges)
        nbin = int(np.clip(nx//250, 3, 25))
    cols, prof = binned_profiles(np.pad(work, ((pad, pad), (0, 0))) if pad else work, nbin)
    rise, fall = [], []
    for p in prof:
        r, f = find_edges1d(p, nsigma=nsigma, rel=rel, minjump=minjump)
        # back to detector rows, kept on the detector (an edge found at the
        # padding is the detector boundary)
        rise.append(np.clip(np.asarray(r, float) - pad, 0.0, ny - 1.0) if pad else r)
        fall.append(np.clip(np.asarray(f, float) - pad, 0.0, ny - 1.0) if pad else f)
    minpts = max(3, int(minfrac*len(cols)))
    rch = link_peaks(cols, rise, 1.5, maxgap=maxgap, minpts=minpts)
    fch = link_peaks(cols, fall, 1.5, maxgap=maxgap, minpts=minpts)
    slits = []
    usedf = set()
    # long chains first: a short spurious chain (a step inside a slit, an
    # edge split in two by curvature within a bin) must not take the place
    # of a real edge
    for ri in sorted(range(len(rch)), key=lambda i: -len(rch[i]['col'])):
        r = rch[ri]
        best, bestd = None, np.inf
        for fi, f in enumerate(fch):
            if fi in usedf:
                continue
            common, ia, ib = np.intersect1d(r['col'], f['col'], return_indices=True)
            if common.size < minpts:
                continue
            d = np.median(f['pos'][ib] - r['pos'][ia])
            if d <= 1.0 or d >= bestd:
                continue
            # no other rising edge between them, counting only edges seen
            # over at least half of the columns the pair shares
            between = False
            for rj, r2 in enumerate(rch):
                if rj == ri:
                    continue
                c2, ja, jb = np.intersect1d(common, r2['col'], return_indices=True)
                if c2.size < 0.5*common.size:
                    continue
                ka = np.searchsorted(r['col'], c2)
                if 0 < np.median(r2['pos'][jb] - r['pos'][ka]) < d:
                    between = True
                    break
            if not between:
                best, bestd = fi, d
        if best is None:
            continue
        usedf.add(best)
        f = fch[best]
        common, ia, ib = np.intersect1d(r['col'], f['col'], return_indices=True)
        mid = 0.5*(r['pos'][ia] + f['pos'][ib])
        end0 = max(common[0] - nbin, 0.0)
        end1 = min(common[-1] + nbin, nx-1.0)
        cl = _fit_centerline(common, mid, axis, end0, end1)
        # edges relative to the centerline
        xr, yr = _to_xy(r['col'], r['pos'], axis)
        xf, yf = _to_xy(f['col'], f['pos'], axis)
        sr, ur = cl.project(xr, yr)
        sf, uf = cl.project(xf, yf)
        er = SmoothFunction.fit(sr, ur, kind='poly', deg=edgedeg, domain=[0.0, cl.length])
        ef = SmoothFunction.fit(sf, uf, kind='poly', deg=edgedeg, domain=[0.0, cl.length])
        # which is the lower (more negative u) edge
        if np.median(ur) < np.median(uf):
            lower, upper = er, ef
        else:
            lower, upper = ef, er
        slits.append(Aperture(cl, lower=lower, upper=upper, kind='slit',
                              meta={'width': float(bestd), 'nbin': int(nbin)}))
    shape = work.shape if axis == 'x' else work.shape[::-1]
    if image is not None:
        slits = [trim_ends(sl, image, err=err, nsigma=nsigma) for sl in slits]
    if not slits and pad == 0:
        # nothing bounded on both sides: a slit longer than the readout
        # window is lit from one edge of the detector to the other
        aps = find_slits(work, axis=axis, nbin=nbin, nsigma=nsigma, rel=rel, minfrac=minfrac,
                         maxgap=maxgap, edgedeg=edgedeg, image=image, err=err, minjump=minjump,
                         pad=5)
        if len(aps):
            aps.meta['detector_edges'] = True
        return aps
    aps = ApertureSet(slits, shape=shape)
    aps.sort()
    for i, ap in enumerate(aps):
        ap.id = i
    return aps


# --- driver -----------------------------------------------------------------------

def find_apertures(flat, err=None, kind='auto', axis='auto', nbin=None, refine=True,
                   nsigma=5.0, wide=10.0):
    """Find the apertures in a flat-field image.

    Parameters
    ----------
    flat : array_like
        2D flat-field image (NaNs are set to zero).
    err : array_like, optional
        Errors, used to weight the trace refinement and the trimming.
        Default None.
    kind : {'auto', 'fiber', 'slit'}, optional
        Aperture kind; 'auto' decides from the middle 10% of the columns
        with :func:`classify_profile`.  Default 'auto'.
    axis : {'auto', 'x', 'y'}, optional
        Direction the spectra run along.  Default 'auto'.
    nbin : int, optional
        Columns per bin along the dispersion.  Default None (~1% of the
        length).
    refine : bool, optional
        Re-measure trace centers and widths from the pixels (fibers).
        Default True.
    nsigma : float, optional
        Detection threshold in noise units.  Default 5.0.
    wide : float, optional
        Width (pixels) above which apertures are slits.  Default 10.0.

    Returns
    -------
    ApertureSet
        The apertures, with ``meta`` recording what was decided (axis, kind
        and their evidence) and the number of apertures.

    Raises
    ------
    ValueError
        If `kind` is not 'auto', 'fiber' or 'slit'.
    """
    im = np.nan_to_num(np.asarray(flat, float))
    decisions = {}
    if axis == 'auto':
        axis, conf = dispersion_axis(im)
        decisions['axis'] = axis
        decisions['axis_confidence'] = float(conf)
    else:
        decisions['axis'] = axis
    work = im if axis == 'x' else im.T
    if kind == 'auto':
        nb = max(work.shape[1]//20, 1)
        mid = work.shape[1]//2
        prof = np.median(work[:, max(mid-nb, 0):mid+nb], axis=1)
        kind, width = classify_profile(prof, wide=wide)
        decisions['kind'] = kind
        decisions['median_width'] = width
    else:
        decisions['kind'] = kind
    if kind == 'fiber':
        aps = find_traces(work, axis=axis, nbin=nbin, nsigma=nsigma, refine=refine,
                          image=im, err=err)
    elif kind == 'slit':
        aps = find_slits(work, axis=axis, nbin=nbin, nsigma=nsigma, image=im, err=err)
    else:
        raise ValueError("kind must be 'auto', 'fiber' or 'slit'")
    aps.meta.update(decisions)
    aps.meta['napertures'] = len(aps)
    return aps
