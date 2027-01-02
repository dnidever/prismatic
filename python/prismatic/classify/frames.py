"""Frame classification from the pixels: bias, dark, flat, arc, science, standard, image.

This is stage 1 of the plan in DESIGN.md section 6: features plus rules.
It needs no training data, and every decision comes with its evidence.

Features of each frame, after overscan subtraction:

- **lit**: fraction of pixels far above the bias, after removing cosmic rays.
- **crs**: cosmic rays per million pixels. They grow with exposure time, so
  they tell a dark from a bias when there is no exposure time.
- **lineness**: fraction of the light along the dispersion that is in
  narrow features, measured in bands of 32 rows (lines curve across a large
  detector) and taken as the median over the bands. Arcs are near 1, flats
  near 0, science in between (sky lines on a continuum).
- **floor**: the 20th percentile of the spectrum along the dispersion,
  relative to its peak (median over the bands). Arcs are dark between
  their lines; science frames have sky and object continuum.  A dense
  line forest at low resolution (ThAr) also has a floor, but its lines are
  as bright as a flat, while sky lines are faint.
- **brightness**: the 99th percentile level. Flats are the brightest smooth
  frames of a set.
- **dominance**: share of the light in the brightest region across the
  dispersion. A standard star puts most of the light in one fiber or slit.
  A long-slit flat, or an echelle flat whose packed, curved orders blend
  together when the image is collapsed, also has one dominant region; it is
  told from a star by its **lit** fraction (a star lights a trace, under 30% of
  the detector).
- **dom_width**: width of the dominant region as a fraction of the
  cross-dispersion axis (evidence only).
- **along / across**: correlation of the small-scale structure of the
  frame with itself shifted by 8 pixels along / across the dispersion.
  Spectra (traces, continua, lit slits) are smooth along the dispersion
  (about 0.99); a direct image (a field or mask-alignment image taken
  without the disperser) has structure only on the scale of the seeing
  or the slit, so both are low.  So are the dots of an echelle arc, and
  neighboring echelle orders do not agree (**band_agreement**) either, so
  these are evidence only: a frame is typed ``'image'`` (and not reduced)
  when its header says the disperser was out of the beam
  (:func:`prismatic.io.frames.imaging_mode`).
- **topflat**: how flat-topped the apertures are across the dispersion, in
  a narrow band in the middle of the dispersion (median over the bumps of
  the profile of their width at 80% over their width at 20% of their
  height: about 0.37 for peaked fiber or star profiles, 0.7 or more for a
  lamp filling a slit).  When a set's flats are flat-topped (slit data), a
  frame must be too to count as a flat: a bright star in a long echelle
  slit lights the orders like a flat, but as a narrow peak in each.

The frames are judged as a set. The dispersion axis comes from a
confidence-weighted vote over the lit frames. Flats are frames close to the
brightest smooth frame, or smooth frames that light the detector exactly
as such a flat does (cross-dispersion profiles agreeing to 0.98; a second,
dimmer lamp). Arc candidates are confirmed by sharing lines with
each other. Header types are only a cross-check: when the pixels are
unclear, the header wins, and every disagreement is logged.
"""

import numpy as np
from scipy.ndimage import median_filter

from ..detector import cosmic_ray_mask
from ..detector.basics import local_median_at
from ..tracing import dispersion_axis

__all__ = ['frame_features', 'classify_frames', 'TYPES']

TYPES = ('bias', 'dark', 'flat', 'arc', 'science', 'standard', 'image')


def frame_features(im, rn, axis=None, gain=1.0):
    """Measure the features of one overscan-subtracted image.

    See the module docstring for what each feature means.  Cosmic rays are
    replaced by the 5x5 median before the features are measured.

    Parameters
    ----------
    im : array_like
        2D overscan-subtracted image.
    rn : float
        Read noise in ADU.
    axis : {'x', 'y'}, optional
        Dispersion axis.  Default None: the axis is voted on with
        :func:`~prismatic.tracing.dispersion_axis` (stored as
        ``'axis_vote'``) and the axis-dependent features are measured
        along x.
    gain : float, optional
        Gain in electrons per ADU, for the errors.  Default 1.0.

    Returns
    -------
    dict
        ``'median'``, ``'p99'``, ``'lit'``, ``'crs'``, ``'base'``,
        ``'lineness_x'``, ``'lineness_y'``, ``'lineness'``, ``'axis'``,
        ``'cross'`` (cross-dispersion profile), ``'spec'`` (spectrum along
        the dispersion), ``'floor'``, ``'dominance'``, ``'dom_width'``,
        ``'topflat'`` and ``'nbumps'`` (see :func:`_topflat`) and, when
        `axis` is None, ``'axis_vote'`` (axis, confidence).
    """
    im = np.asarray(im, float)
    err = np.sqrt(rn**2 + np.maximum(im, 0)/gain)
    # the 5x5 median is needed only at the cosmic rays (cosmic_ray_mask
    # finds them without filtering the whole frame)
    cr = cosmic_ray_mask(im, err)
    clean = im.copy()
    iy, ix = np.nonzero(cr)
    if iy.size:
        clean[iy, ix] = local_median_at(im, iy, ix, 5)
    base = np.median(clean[clean < np.percentile(clean, 50)]) if clean.size else 0.0
    litmask = clean - base > 10*rn
    f = {'median': float(np.median(clean)), 'p99': float(np.percentile(clean - base, 99)),
         'lit': float(litmask.mean()), 'crs': float(cr.sum()/im.size*1e6),
         'base': float(base)}
    # lineness along each axis; the dispersion is the axis along which the
    # light is smooth in flats and continuum frames
    lin = {}
    f['_by_axis'] = {}
    for ax in ('x', 'y'):
        band_ax, cross_ax, spec_ax, floor_ax, lin[ax], agree_ax = _lineness(
            clean if ax == 'x' else clean.T, base)
        f['_by_axis'][ax] = (band_ax, cross_ax, spec_ax, floor_ax, agree_ax)
    f['lineness_x'], f['lineness_y'] = lin['x'], lin['y']
    # small-scale structure along each axis: spectra are smooth along the
    # dispersion, direct images are not
    f['lagcorr'] = _lag_correlation(clean)
    if axis is None:
        ax, conf = dispersion_axis(clean)
        f['axis_vote'] = (ax, float(conf))
        axis = 'x'
    _set_axis(f, clean, axis)
    return f


def _set_axis(f, im, axis):
    """Fill in the features of a frame that depend on the dispersion axis.

    Parameters
    ----------
    f : dict
        Features from :func:`frame_features` (with ``'_by_axis'``); updated
        in place.
    im : numpy.ndarray
        The overscan-subtracted image (cosmic rays removed, or not: the
        features used here are medians and sums over many pixels).
    axis : {'x', 'y'}
        Dispersion axis.

    Returns
    -------
    dict
        `f`.
    """
    band, cross, spec, floor, agree = f['_by_axis'][axis]
    f['band_agreement'] = agree
    f['axis'] = axis
    f['cross'] = cross
    # shapes above the dark level (the 1st percentile: unlit corners and
    # gaps), not above 'base', which is itself lit when a flat through a
    # diffuser lights most of the detector
    f['topflat'], f['nbumps'], f['fill'] = _topflat(im - np.percentile(im, 1), axis)
    f['spec'] = spec
    # the type rules use the band lineness along the dispersion; the axis
    # vote uses the whole-frame values in 'lineness_x' and 'lineness_y'
    f['lineness'] = band
    # continuum floor: arcs are dark between their lines, science is not
    f['floor'] = floor
    # structure along the dispersion (see _lag_correlation)
    f['along'] = f['lagcorr'][axis]
    f['across'] = f['lagcorr']['y' if axis == 'x' else 'x']
    crow = cross - np.median(cross[cross < np.percentile(cross, 30)]) if cross.size > 3 else cross
    # dominance: share of the cross-dispersion light in the brightest region
    c = np.clip(crow, 0, None)
    if c.sum() > 0:
        k = int(np.argmax(c))
        thr = 0.2*c[k]
        lo = k
        while lo > 0 and c[lo-1] > thr:
            lo -= 1
        hi = k
        while hi < c.size-1 and c[hi+1] > thr:
            hi += 1
        f['dominance'] = float(c[lo:hi+1].sum()/c.sum())
        # width of that region as a fraction of the cross-dispersion axis
        # (logged as evidence)
        f['dom_width'] = float((hi - lo + 1)/c.size)
    else:
        f['dominance'] = 0.0
        f['dom_width'] = 0.0
    return f


def _topflat(im, axis, frac=0.05):
    """Flatness of the apertures' tops in the middle of the dispersion.

    Parameters
    ----------
    im : numpy.ndarray
        Background-subtracted image.
    axis : {'x', 'y'}
        Dispersion axis.
    frac : float, optional
        Width of the band along the dispersion, as a fraction of its length
        (narrow, so curved orders do not blur).  Default 0.05.

    Returns
    -------
    topflat : float
        Median flatness of the profile's bumps (see
        :func:`prismatic.tracing.find._bump_shapes`), or NaN with fewer
        than 3 bumps.
    nbumps : int
        Number of bumps measured.
    fill : float
        How much light falls between the apertures: the median over the
        bumps of the lowest level between each and its neighbors over its
        peak.  Near 0 for separated apertures (a star makes a peak in each
        order with little light beside it), 0.5 or more for a flat through a
        diffuser ("milky" flat), which blurs the orders into each other; 0.0
        with fewer than 3 bumps.
    """
    from ..tracing.find import _bump_shapes
    work = im if axis == 'x' else im.T      # dispersion along axis 1
    n = work.shape[1]
    h = max(int(frac*n)//2, 2)
    prof = np.median(work[:, n//2-h:n//2+h], axis=1)
    _, fl, fills = _bump_shapes(prof, return_fill=True)
    fill = float(np.median(fills)) if fills.size >= 3 else 0.0
    if fl.size < 3:
        return float('nan'), int(fl.size), fill
    return float(np.median(fl)), int(fl.size), fill


def _band_profile(im, axis, frac=0.2):
    """Median cross-dispersion profile of the middle of the dispersion.

    Parameters
    ----------
    im : array_like
        2D image.
    axis : {'x', 'y'}
        Dispersion axis.
    frac : float, optional
        Width of the band along the dispersion, as a fraction of its
        length.  Default 0.2.

    Returns
    -------
    numpy.ndarray
        The profile across the dispersion.
    """
    work = np.asarray(im, float)
    work = work if axis == 'x' else work.T    # dispersion along axis 1
    n = work.shape[1]
    h = max(int(frac*n)//2, 2)
    return np.median(work[:, n//2-h:n//2+h], axis=1)


def _faint_signal(im, axis, biasprof=None, nsig=8.0):
    """Look for faint object traces in a frame that lights almost no pixel.

    The median across the middle 20% of the dispersion averages the noise
    down by the square root of the band length, so a trace a few ADU above
    the bias stands out.  A peak must be more than `nsig` noise units above
    the local level and wider than one pixel (hot columns are one pixel
    wide).

    Parameters
    ----------
    im : array_like
        2D overscan-subtracted image.
    axis : {'x', 'y'}
        Dispersion axis.
    biasprof : numpy.ndarray, optional
        The same profile of the zero-exposure frames (the bias pattern),
        subtracted first.  Default None.
    nsig : float, optional
        Detection threshold in noise units.  Default 8.0.

    Returns
    -------
    npeaks : int
        Number of traces found.
    peak : float
        Strongest trace in noise units (0.0 if none).
    """
    p = _band_profile(im, axis)
    if biasprof is not None and biasprof.shape == p.shape:
        p = p - biasprof
    r = p - median_filter(p, 31, mode='nearest')
    sig = 1.4826*np.median(np.abs(r - np.median(r)))
    if not sig > 0:
        return 0, 0.0
    i = np.arange(2, r.size-2)
    pk = i[(r[i] > nsig*sig) & (r[i] >= r[i-1]) & (r[i] > r[i+1])
           & (r[i-1] > 0.3*r[i]) & (r[i+1] > 0.3*r[i])]
    if pk.size == 0:
        return 0, 0.0
    return int(pk.size), float(r[pk].max()/sig)


def _lineness(work, base, band=32):
    """Measure the lineness of an image with the dispersion along axis 1.

    The lit rows (above 30% of the 95th percentile of the cross profile) are split into
    bands of `band` rows.  In each band, the spectrum is the mean of its lit
    rows minus `base`, and lineness is the positive part of the spectrum
    minus its 31-pixel running median, divided by the positive part of the
    spectrum.  The result is the median over the bands.  Narrow bands keep
    arc lines sharp: lines curve and tilt across a large detector, and the
    mean over every lit row smears them (on Magellan/M2FS a ThAr arc gave
    0.05 over all rows and 0.37 in bands).

    Parameters
    ----------
    work : numpy.ndarray
        2D image with the dispersion along axis 1.
    base : float
        Background level.
    band : int, optional
        Rows per band.  Default 32.

    Returns
    -------
    lineness : float
        Fraction of the light in narrow features (0 if there is none),
        median over the bands.
    cross : numpy.ndarray
        Cross-dispersion profile (mean along axis 1).
    spec : numpy.ndarray
        Spectrum of all lit rows (for comparing frames with each other).
    floor : float
        Median over the bands of the 20th percentile of the band spectrum
        relative to its 99th percentile.
    agree : float
        Median correlation of the narrow features (spectrum minus its
        31-pixel running median) of neighboring bands, over shifts of up to
        3 pixels (NaN with fewer than two bands).  Arc lines continue from
        band to band; the stars of a direct image do not.
    whole : float
        Lineness of the spectrum of all lit rows together.  This is the
        value used to vote for the dispersion axis: arc lines are smooth
        along the slit within one band, but the mean over the whole frame
        shows that arcs are smooth along neither axis.
    """
    cross = np.mean(work, axis=1)
    crow = cross - np.median(cross[cross < np.percentile(cross, 30)]) if cross.size > 3 else cross
    # lit rows: above 30% of the 95th percentile of the profile, not of its
    # peak: one much brighter feature (the wide mask-alignment boxes of an
    # IMACS slit mask, found 2026-12-31) would otherwise leave only its own
    # rows, whose broad lines look smooth
    top = np.percentile(crow, 95) if crow.size > 3 else np.max(crow)
    lit_rows = crow > 0.3*top if top > 0 else np.zeros(cross.size, bool)
    if lit_rows.sum() < 1:
        lit_rows = crow >= np.percentile(crow, 90)
    spec = np.mean(work[lit_rows], axis=0) - base

    def measure(sp):
        """Lineness and floor of one spectrum."""
        smooth = median_filter(sp, 31, mode='nearest')
        pos = np.sum(np.clip(sp - smooth, 0, None))
        tot = np.sum(np.clip(sp, 0, None))
        p99 = np.percentile(sp, 99)
        return (float(pos/tot) if tot > 0 else 0.0,
                float(np.percentile(sp, 20)/p99) if p99 > 0 else 0.0)

    vals, specs = [], []
    rows_all = np.nonzero(lit_rows)[0]
    for y0 in range(0, work.shape[0], band):
        rows = rows_all[(rows_all >= y0) & (rows_all < y0 + band)]
        if rows.size >= min(4, rows_all.size):
            sp = np.mean(work[rows], axis=0) - base
            vals.append(measure(sp))
            specs.append(sp)
    if not vals:
        vals = [measure(spec)]
    lineness = float(np.median([v[0] for v in vals]))
    floor = float(np.median([v[1] for v in vals]))
    whole = measure(spec)[0]
    # neighboring bands see the same arc lines; the stars of a direct image
    # differ from band to band (at most 16 pairs, spread over the frame)
    pairs = list(range(len(specs) - 1))
    if len(pairs) > 16:
        pairs = [pairs[k] for k in np.linspace(0, len(pairs) - 1, 16).astype(int)]
    agree = (float(np.median([_corr(specs[k] - median_filter(specs[k], 31, mode='nearest'),
                                    specs[k+1] - median_filter(specs[k+1], 31, mode='nearest'),
                                    maxlag=3) for k in pairs])) if pairs else float('nan'))
    return lineness, cross, spec, floor, whole, agree


def _lag_correlation(im, lag=8, size=25):
    """Correlation of the small-scale structure of an image with itself, shifted.

    The image minus its `size`-pixel running mean is correlated with itself
    shifted by `lag` pixels, along each axis.  Spectra are smooth along the
    dispersion (a trace, a continuum, a flat-lit slit), so their structure
    correlates far along it (0.99 for IMACS science frames and flats).  A
    direct image (stars, or the holes of a slit mask) has structure only
    on the scale of the seeing or the slit, along neither axis.

    Parameters
    ----------
    im : numpy.ndarray
        2D image.
    lag : int, optional
        Shift in pixels.  Default 8.
    size : int, optional
        Width of the running mean removed first.  Default 25.

    Returns
    -------
    dict
        ``{'x': r_x, 'y': r_y}``: the correlation for a shift along x
        (axis 1) and along y (axis 0), each from -1 to 1 (0 for an image
        without structure).
    """
    from scipy.ndimage import uniform_filter
    h = im - uniform_filter(im, size, mode='nearest')
    out = {}
    for ax, key in ((1, 'x'), (0, 'y')):
        if h.shape[ax] <= lag:
            out[key] = 0.0
            continue
        a = np.take(h, np.arange(h.shape[ax] - lag), axis=ax)
        b = np.take(h, np.arange(lag, h.shape[ax]), axis=ax)
        den = np.sqrt(np.sum(a*a)*np.sum(b*b))
        out[key] = float(np.sum(a*b)/den) if den > 0 else 0.0
    return out


def _groups(items, linked):
    """Find the connected groups of `items` under a pairwise test.

    Parameters
    ----------
    items : list
        The items (hashable).
    linked : callable
        ``linked(i, j)`` returns True if `i` and `j` belong together.

    Returns
    -------
    list of list
        The groups; linked items are in the same group, transitively.
    """
    parent = {i: i for i in items}

    def root(i):
        """Root of the group of `i` (with path halving)."""
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, i in enumerate(items):
        for j in items[a+1:]:
            if root(i) != root(j) and linked(i, j):
                parent[root(i)] = root(j)
    out = {}
    for i in items:
        out.setdefault(root(i), []).append(i)
    return list(out.values())


def _corr(a, b, maxlag=10):
    """Best normalized correlation of two profiles over small shifts.

    Parameters
    ----------
    a, b : array_like
        The profiles (median subtracted; the longer is truncated).
    maxlag : int, optional
        Largest shift tried, in pixels.  Default 10.

    Returns
    -------
    float
        The highest correlation coefficient, or -1.0 if none could be
        computed.
    """
    a = np.asarray(a, float) - np.median(a)
    b = np.asarray(b, float) - np.median(b)
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    best = -1.0
    for lag in range(-maxlag, maxlag+1):
        if lag >= 0:
            x, y = a[lag:], b[:n-lag]
        else:
            x, y = a[:n+lag], b[-lag:]
        d = np.sqrt(np.sum(x*x)*np.sum(y*y))
        if d > 0:
            best = max(best, float(np.sum(x*y)/d))
    return best


def classify_frames(images, exptimes=None, header_types=None, names=None, rn=None,
                    log=None, overrides=None, maxstarlit=0.3):
    """Classify a set of overscan-subtracted frames.

    The frames are judged as a set (see the module docstring).  With a log,
    every frame's type is logged, with its evidence.

    Parameters
    ----------
    images : list of array_like
        The 2D images.
    exptimes : list of float or None, optional
        Exposure times (None where unknown).  Default None (all unknown).
    header_types : list of str or None, optional
        Types suggested by the headers (cross-check only).  Default None.
    names : list of str, optional
        Frame names, for the log and `overrides`.  Default None
        (``'frame0'``, ``'frame1'``, ...).
    rn : float, optional
        Read noise in ADU (e.g. from the overscan).  Default None (estimated
        from the first 50 columns of each image).
    log : DecisionLog, optional
        The log.  Default None.
    overrides : dict, optional
        Frame name -> type; replaces the automatic type.  Default None.
    maxstarlit : float, optional
        Largest lit fraction of the detector for a frame whose light is in
        one dominant region to count as one star (a standard).  A star lights
        a trace, at most a few tenths of the detector even with sky in the
        slit; a frame that lights more is a flat filling a long slit or the
        packed orders of an echelle.  Default 0.3.

    Returns
    -------
    types : list of str
        Type of each frame, one of :data:`TYPES`.
    confidence : list of float
        Confidence of each type, from 0 to 1.
    features : list of dict
        Features of each frame, from :func:`frame_features`.
    axis : {'x', 'y'}
        The dispersion axis.
    """
    n = len(images)
    names = names or ['frame{:d}'.format(i) for i in range(n)]
    exptimes = exptimes or [None]*n
    header_types = header_types or [None]*n
    overrides = overrides or {}
    if rn is None:
        rn = float(np.median([1.4826*np.median(np.abs(np.diff(im[:, :50], axis=1)))/np.sqrt(2)
                              for im in images]))
    feats = [frame_features(im, rn) for im in images]

    # Dispersion axis.  Flats and continuum frames are smooth along the
    # dispersion: their lineness is near zero along one axis only.  Arcs of
    # fibers, slit masks and echelles are not smooth along either axis, so
    # they do not vote.  But in a long slit everything is smoothest ALONG THE
    # SLIT (flats, twilight and above all the arcs, whose lines cross the
    # whole slit and look like a fiber flat turned by 90 degrees), so those
    # votes point the wrong way.  A frame whose header calls it an arc and
    # that is smooth along one axis is a long-slit arc: it votes for its
    # LINED axis, with double weight (its lines are the clearest evidence in
    # the night).  Without any votes, fall back to the sharpness vote of
    # `dispersion_axis`.
    votes = {'x': 0.0, 'y': 0.0}
    method = 'smoothness'
    nlongarc = 0
    for i, f in enumerate(feats):
        if f['lit'] > 0.005 and min(f['lineness_x'], f['lineness_y']) < 0.05:
            lx, ly = max(f['lineness_x'], 1e-3), max(f['lineness_y'], 1e-3)
            w = abs(np.log(lx/ly))*f['lit']
            if header_types[i] == 'arc' and max(lx, ly) > 0.3:
                votes['x' if lx > ly else 'y'] += 2*w
                nlongarc += 1
            else:
                votes['x' if lx < ly else 'y'] += w
    if votes['x'] + votes['y'] == 0:
        method = 'sharpness'
        for f in feats:
            if f['lit'] > 0.005:
                ax, c = f['axis_vote']
                votes[ax] += np.log(max(c, 1.0))*f['lit']
    axis = 'x' if votes['x'] >= votes['y'] else 'y'
    if log is not None:
        tot = votes['x'] + votes['y']
        log.add('classify', 'dispersion_axis', axis,
                confidence=votes[axis]/tot if tot > 0 else 0.5,
                evidence={'votes': votes, 'method': method, 'long_slit_arcs': nlongarc})
    # recompute the axis-dependent features with the common axis
    # (from the values kept for both axes: no second pass over the pixels)
    for i, f in enumerate(feats):
        if f['axis'] != axis:
            _set_axis(f, np.asarray(images[i], float), axis)

    types = [None]*n
    conf = np.zeros(n)
    evid = [dict() for _ in range(n)]
    unlit = [i for i in range(n) if feats[i]['lit'] < 0.005]
    lit = [i for i in range(n) if i not in unlit]

    # --- unlit: bias or dark, or a faint object -------------------------------
    crs = np.array([feats[i]['crs'] for i in unlit])
    zero = [i for i in unlit if exptimes[i] is not None and exptimes[i] <= 0.01]
    biasprof = (np.median([_band_profile(images[i], axis) for i in zero], axis=0)
                if zero else None)
    for j, i in enumerate(unlit):
        t = exptimes[i]
        ev = {'lit': feats[i]['lit'], 'crs': feats[i]['crs'], 'exptime': t}
        if t is not None and t > 0.01 and header_types[i] not in ('dark', 'bias'):
            # an exposure that lights almost no pixel may still hold a faint
            # object: look for its trace across the dispersion
            npk, sig = _faint_signal(images[i], axis, biasprof)
            if npk:
                # several strong traces are decisive (the header may call a
                # long science exposure 'Comp'); one weak one is not
                types[i], conf[i] = 'science', (0.8 if npk >= 3 and sig >= 15 else 0.6)
                ev['note'] = ('faint: {:d} trace(s) across the dispersion, up to {:.0f} sigma'
                              .format(npk, sig))
                evid[i] = ev
                continue
        if t is not None:
            types[i], conf[i] = ('bias', 0.95) if t <= 0.01 else ('dark', 0.9)
            if types[i] == 'dark' and header_types[i] in ('science', 'standard'):
                # no light found in an exposure the header calls an object:
                # a dark and a very faint object (whose trace is lost under
                # the sky in every order) look alike, so the header decides
                conf[i] = 0.55
                ev['note'] = 'no light found: a dark, or an object too faint to see'
        else:
            # no exposure time: darks collect cosmic rays, biases hardly any
            # split at the largest gap in log(cosmic-ray density)
            lc = np.sort(np.log10(crs + 10.0))
            gaps = np.diff(lc)
            if crs.size > 1 and gaps.max() > 0.7:
                cut = 10**(0.5*(lc[np.argmax(gaps)] + lc[np.argmax(gaps)+1])) - 10.0
                types[i] = 'dark' if crs[j] > cut else 'bias'
                conf[i] = float(min(0.9, 0.5 + 0.3*gaps.max()))
            else:
                types[i], conf[i] = 'bias', 0.5
        evid[i] = ev

    # --- lit frames -----------------------------------------------------------
    if lit:
        line = np.array([feats[i]['lineness'] for i in lit])
        bright = np.array([feats[i]['p99'] for i in lit])
        smooth = [i for i in lit if feats[i]['lineness'] < 0.15]
        bmax = max([feats[i]['p99'] for i in smooth], default=np.max(bright))
        # slit data: the candidate flats are flat-topped across the
        # dispersion.  Then a flat must be too (a bright star in a long
        # echelle slit lights the orders, but as a peak in each)
        cand = [i for i in smooth if feats[i]['p99'] > 0.25*bmax and
                np.isfinite(feats[i].get('topflat', np.nan))]
        slitref = bool(cand) and np.median([feats[i]['topflat'] for i in cand]) > 0.6

        def flat_shaped(f):
            """Whether a frame lights the apertures as a flat does.

            Flat-topped apertures, or light that fills the gaps between them
            (a flat through a diffuser); a star makes a narrow peak in each
            aperture with little light between.
            """
            return ((not slitref) or not (f.get('topflat', np.nan) < 0.55)
                    or f.get('fill', 0.0) > 0.5)

        for i in lit:
            f = feats[i]
            ev = {'lit': f['lit'], 'lineness': f['lineness'], 'p99': f['p99'],
                  'along': f['along'], 'across': f['across'],
                  'dominance': f['dominance'], 'dom_width': f.get('dom_width', 0.0),
                  'crs': f['crs'], 'exptime': exptimes[i], 'topflat': f.get('topflat'),
                  'fill': f.get('fill')}
            # one dominant region lighting a small part of the detector: a
            # single star; lighting much of it: a flat filling a long slit or
            # the packed orders of an echelle (which blend into one region
            # when the image is collapsed)
            star = f['dominance'] > 0.5 and f['lit'] < maxstarlit
            L = f['lineness']
            fl = f['floor']
            ev['floor'] = fl
            # (along, across and band_agreement are kept as evidence only: a
            # direct image of stars and an echelle arc look the same to them,
            # and to a footprint test against the flats, so direct images are
            # recognized from the header; see the cross-check below)
            ev['band_agreement'] = f.get('band_agreement')
            if L > 0.6 and fl < 0.03 or (L > 0.35 and fl < 0.01):
                types[i] = 'arc'
                conf[i] = float(min(0.95, 0.6 + (L - 0.35) + 5*(0.03 - fl)))
            elif L > 0.3 and f['p99'] > 0.1*bmax and f['dominance'] < 0.5:
                # a dense line forest (ThAr at low resolution): the lines
                # blend into a floor, but they are as bright as a flat,
                # while sky lines in a science frame are faint
                types[i] = 'arc'
                conf[i] = float(min(0.85, 0.5 + (L - 0.3) + 0.3*min(f['p99']/bmax, 1.0)))
                ev['note'] = 'bright line forest ({:.0%} of the flat level)'.format(f['p99']/bmax)
            elif L < 0.15 and f['p99'] > 0.25*bmax and not star and flat_shaped(f):
                types[i] = 'flat'
                conf[i] = min(0.95, 0.5 + 0.45*(0.15 - L)/0.15)
            elif star and L < 0.4:
                types[i] = 'standard'
                conf[i] = 0.6
            else:
                types[i] = 'science'
                # a continuum under the lines and well away from the flats
                conf[i] = float(np.clip(0.4 + 10*fl + 2*max(L - 0.15, 0), 0.3, 0.9))
            evid[i] = ev

        # set level: frames dominated by sky lines can pass the arc rule
        # (faint object, bright sky).  Group the arc candidates by shared
        # lines; arcs are short exposures with few cosmic rays, so a group
        # whose lines differ from the cleanest group's and that collects many
        # cosmic rays is science.
        arcs = [i for i in lit if types[i] == 'arc']
        if len(arcs) > 1:
            groups = _groups(arcs, lambda i, j: _corr(feats[i]['spec'], feats[j]['spec']) > 0.8)
            if len(groups) > 1:
                gcr = [float(np.median([feats[i]['crs'] for i in g])) for g in groups]
                k0 = int(np.argmin(gcr))

                def gexp(g):
                    """Median exposure time of a group (None if any is unknown)."""
                    t = [exptimes[i] for i in g]
                    return None if any(v is None for v in t) else float(np.median(t))
                for k, g in enumerate(groups):
                    # sky lines need long exposures: a group exposed as
                    # briefly as the arcs is arcs of another setup (e.g. the
                    # other arm of a two-arm spectrograph), whose sharp,
                    # undersampled lines can count as cosmic rays
                    tk, t0 = gexp(g), gexp(groups[k0])
                    if tk is not None and t0 is not None and tk <= max(5*t0, 10.0):
                        continue
                    if k != k0 and gcr[k] > max(5*gcr[k0] + 20, 100):
                        for i in g:
                            types[i] = 'science'
                            conf[i] = 0.8
                            evid[i]['note'] = ('lines differ from the arcs and {:.0f} cosmic rays '
                                               'per Mpix (arcs {:.0f}): sky lines'.format(gcr[k], gcr[k0]))
        arcs = [i for i in lit if types[i] == 'arc']
        if len(arcs) > 1:
            for i in arcs:
                cs = [_corr(feats[i]['spec'], feats[j]['spec']) for j in arcs if j != i]
                evid[i]['arc_agreement'] = float(np.max(cs))
                if np.max(cs) > 0.8:
                    conf[i] = min(0.99, conf[i] + 0.1)
                else:
                    conf[i] *= 0.7
        # an arc with a continuum under it (FIRE's "ThAr twilight spectrum",
        # and the 10.6 s ThAr frames between its science exposures:
        # lineness 0.52-0.59, just under the arc cut) fails the arc rule.  A
        # line-rich frame whose lines are those of an arc, exposed no longer
        # than twice that arc, is an arc; sky lines need long exposures (FIRE
        # 159 s science frames also correlate with the arcs at 0.99).
        if arcs:
            for i in lit:
                t = exptimes[i]
                if types[i] != 'science' or not feats[i]['lineness'] > 0.35 or t is None:
                    continue
                cs = [(_corr(feats[i]['spec'], feats[j]['spec']), j) for j in arcs]
                best, jb = max(cs)
                tb = exptimes[jb]
                if best > 0.9 and tb is not None and t <= 2*tb:
                    types[i] = 'arc'
                    conf[i] = 0.75
                    evid[i]['arc_agreement'] = float(best)
                    evid[i]['note'] = ('the lines of an arc ({:s}, agreement {:.2f}) over a '
                                       'continuum (floor {:.3f}), exposed {:.0f} s (that arc {:.0f} s)'
                                       .format(str(names[jb]), best, feats[i]['floor'], t, tb))
        # a dimmer flat (a second, fainter lamp) fails the brightness test
        # but lights the detector exactly as the flats do: a smooth frame
        # whose cross-dispersion profile matches a flat's is a flat.  Only
        # flats typed by the rules above count, so this does not chain.
        primary = [i for i in lit if types[i] == 'flat']
        if primary:
            for i in lit:
                f = feats[i]
                if types[i] in ('flat', 'arc', 'image') or not f['lineness'] < 0.05 or \
                        (f['dominance'] > 0.5 and f['lit'] < maxstarlit) or f['p99'] < 0.02*bmax \
                        or not flat_shaped(f):
                    continue
                agree = max(_corr(f['cross'], feats[j]['cross']) for j in primary)
                if agree > 0.98:
                    evid[i]['note'] = ('dimmer than the flats ({:.0%}) but lit like them '
                                       '(profile agreement {:.4f})'.format(f['p99']/bmax, agree))
                    types[i] = 'flat'
                    conf[i] = 0.8
        flats = [i for i in lit if types[i] == 'flat']
        if len(flats) > 1:
            for i in flats:
                cs = [_corr(feats[i]['cross'], feats[j]['cross']) for j in flats if j != i]
                evid[i]['flat_agreement'] = float(np.max(cs))
                if np.max(cs) > 0.9:
                    conf[i] = min(0.99, conf[i] + 0.1)

    # --- header cross-check and overrides ------------------------------------
    for i in range(n):
        src = 'auto'
        h = header_types[i]
        if h is not None:
            evid[i]['header'] = h
        # a user override always wins, whatever the pixels or the header say
        if names[i] in overrides:
            if log is not None:
                log.add('classify', names[i], overrides[names[i]], confidence=1.0,
                        evidence={'auto': types[i], 'header': h}, source='override')
            types[i] = overrides[names[i]]
            conf[i] = 1.0
            continue
        if h == 'image':
            # the header says the disperser was out of the beam (IMACS
            # DISPERSR = 'f/2-Imaging'): not a spectrum, whatever the pixels
            # look like.  The pixels cannot tell a field of stars from the
            # dots of an echelle arc, so this call is left to the header.
            if log is not None:
                log.add('classify', names[i], 'image', confidence=0.9, evidence=evid[i],
                        source='header', note='no disperser in the beam: a direct image '
                        '(pixels: {:s}, {:.0%})'.format(str(types[i]), conf[i]))
            types[i] = 'image'
            conf[i] = 0.9
            continue
        if h is not None:
            same = (h == types[i]) or ({h, types[i]} <= {'science', 'standard'})
            if same:
                conf[i] = min(0.99, conf[i] + 0.05)
            elif conf[i] <= 0.6:
                # a weak pixel call (60% or less) gives way to the header
                if log is not None:
                    log.add('classify', names[i], h, confidence=0.6, evidence=evid[i],
                            source='header', note='pixels unclear ({:s}, {:.0%}); header used'.format(
                                types[i], conf[i]))
                types[i] = h
                conf[i] = 0.6
                continue
            elif log is not None:
                log.warn('classify', names[i], 'header says {:s} but the pixels say {:s} '
                         '({:.0%}); pixels used'.format(h, types[i], conf[i]), evidence=evid[i])
        if log is not None:
            log.add('classify', names[i], types[i], confidence=conf[i], evidence=evid[i], source=src)
    return types, [float(c) for c in conf], feats, axis
