"""Fiber flat-fielding and sky subtraction.

- **Throughput**: each fiber's flat spectrum, divided by the median flat
  spectrum of all fibers at the same wavelength (the lamp's shape cancels),
  and smoothed.  Without wavelengths, the comparison is made at the same s.
- **Sky fibers**: after the throughput correction, the fibers with the
  least light.  They can also be given.
- **Sky model**: a least-squares cubic B-spline in wavelength, fitted to
  all sky-fiber samples together.  The fibers sample the sky at different
  subpixel phases, so the spline can be finer than one fiber's sampling,
  as in Kelson (2003).  Densities per unit wavelength are fitted, so fibers
  with slightly different dispersions agree.
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.interpolate import BSpline

from ..extract.linear import Spectrum

__all__ = ['fiber_throughput', 'find_sky_fibers', 'sky_model', 'flatfield_and_sky']


def _density(sp):
    """Flux per unit s, and its inverse variance.

    Parameters
    ----------
    sp : Spectrum
        An extracted spectrum; samples with ``width <= 0`` give NaN.

    Returns
    -------
    density : numpy.ndarray
        ``flux/width``.
    ivar : numpy.ndarray
        Inverse variance of the density, ``ivar*width**2``.
    """
    w = np.where(sp.width > 0, sp.width, np.nan)
    return sp.flux/w, sp.ivar*w**2


def _interp_any(x, xp, fp):
    """Linear interpolation that works for increasing or decreasing `xp`.

    :func:`numpy.interp` needs increasing sample positions and silently
    returns wrong values otherwise, which happens for a fiber whose
    wavelength falls along the trace.  Non-finite samples are dropped and
    the samples are sorted first.

    Parameters
    ----------
    x : array_like
        Positions to interpolate to.
    xp : array_like
        Sample positions, in any order.
    fp : array_like
        Sample values, same shape as `xp`.

    Returns
    -------
    f : ndarray
        Interpolated values at `x`; NaN outside the range of the finite
        samples, or everywhere if there are fewer than 2 of them.
    """
    xp = np.asarray(xp, float)
    fp = np.asarray(fp, float)
    ok = np.isfinite(xp) & np.isfinite(fp)
    if ok.sum() < 2:
        return np.full(np.shape(x), np.nan)
    o = np.argsort(xp[ok])
    return np.interp(x, xp[ok][o], fp[ok][o], left=np.nan, right=np.nan)


def fiber_throughput(flat_spectra, smooth=51):
    """Relative throughput t_i(s) of each fiber (median 1 over fibers).

    Each fiber's density (per unit wavelength when the spectrum has
    wavelengths, otherwise per unit s) is divided by the median over all
    fibers at the same wavelength (or s), gaps are interpolated, and the
    ratio is median filtered.

    Parameters
    ----------
    flat_spectra : sequence of Spectrum
        The extracted flat, one spectrum per fiber.
    smooth : int, optional
        Median filter width in samples (reduced for short spectra).
        Default 51.

    Returns
    -------
    list of numpy.ndarray
        Throughput of each fiber on its own samples, normalized so the
        median of the fibers' medians is 1.  All NaN for a fiber with
        fewer than 10 good samples.
    """
    dens = []
    waves = []
    for sp in flat_spectra:
        d, _ = _density(sp)
        if sp.wave is not None:
            # per unit wavelength
            dl = np.abs(np.gradient(sp.wave, sp.s))
            d = d/np.where(dl > 0, dl, np.nan)
        dens.append(d)
        waves.append(sp.wave if sp.wave is not None else sp.s)
    # common reference: median over fibers at the same wavelength (or s)
    out = []
    for d, w in zip(dens, waves):
        others = [_interp_any(w, w2, d2) for d2, w2 in zip(dens, waves)]
        ref = np.nanmedian(np.array(others), axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            r = d/ref
        good = np.isfinite(r)
        if good.sum() < 10:
            out.append(np.full(d.size, np.nan))
            continue
        rr = np.interp(np.arange(r.size), np.nonzero(good)[0], r[good])
        rr = median_filter(rr, min(smooth, max(3, (rr.size//2)*2 - 1)), mode='nearest')
        out.append(rr)
    # normalize to a median of 1 over fibers
    med = np.nanmedian([np.nanmedian(t) for t in out])
    return [t/med for t in out]


def find_sky_fibers(spectra, throughput, frac=1.3, minsky=2, basefrac=0.05, mintp=0.3):
    """Find the fibers that look like sky: the faintest group.

    A fiber is sky if its throughput-corrected median flux is within
    `frac` of the faintest fibers' level (the median of the faintest
    ``max(minsky, basefrac*n)``).  Fibers that cannot be on the common
    wavelength axis (no wavelengths while others have them) and fibers with
    anomalously low throughput (broken or partly lit, below `mintp` times
    the median) are not candidates: they would set a level that no real sky
    fiber reaches.

    Parameters
    ----------
    spectra : sequence of Spectrum
        The extracted spectra, one per fiber.
    throughput : sequence of numpy.ndarray
        Relative throughput of each fiber, from :func:`fiber_throughput`.
    frac : float, optional
        Largest level, relative to the faintest fibers', for a sky fiber.
        Default 1.3.
    minsky : int, optional
        Smallest number of faintest fibers that set the base level.
        Default 2.
    basefrac : float, optional
        Fraction of the candidate fibers that set the base level, if more
        than `minsky`.  Default 0.05.
    mintp : float, optional
        Smallest median throughput, relative to the median of all fibers,
        for a candidate.  Default 0.3.

    Returns
    -------
    sky : list of int
        Indices of the sky fibers, faintest first.
    lev : numpy.ndarray
        The throughput-corrected median level of every fiber (NaN for
        fibers that are not candidates).
    """
    n = len(spectra)
    tmed = np.array([np.nanmedian(t) if np.size(t) else np.nan for t in throughput], float)
    ref = np.nanmedian(tmed)
    anywave = any(sp.wave is not None for sp in spectra)
    lev = np.full(n, np.nan)
    for i, (sp, t) in enumerate(zip(spectra, throughput)):
        if anywave and sp.wave is None:
            continue
        if not (tmed[i] >= mintp*ref):
            continue
        d, _ = _density(sp)
        lev[i] = np.nanmedian(d/t)
    cand = np.flatnonzero(np.isfinite(lev))
    if cand.size == 0:
        return [], lev
    order = cand[np.argsort(lev[cand])]
    nb = max(minsky, int(np.ceil(basefrac*cand.size)))
    base = np.median(lev[order[:nb]])
    sky = [int(i) for i in order if lev[i] <= frac*base]
    return sky, lev


def sky_model(spectra, throughput, sky_idx, knot_pix=0.8, ridge=1e-6, reject=True):
    """Fit a B-spline sky density in wavelength to the sky fibers.

    All sky-fiber samples are fitted together by weighted least squares
    (cubic spline, small ridge damping), then refitted once with samples
    beyond 5 robust sigma rejected (cosmic rays left in a sky fiber).  When
    some sky fibers have wavelengths, only those are used (the fit is in
    wavelength); non-finite positions are dropped.

    Parameters
    ----------
    spectra : sequence of Spectrum
        The extracted spectra, one per fiber.
    throughput : sequence of numpy.ndarray
        Relative throughput of each fiber.
    sky_idx : sequence of int
        Indices of the sky fibers.
    knot_pix : float, optional
        Knot spacing in units of the median sample spacing.  Default 0.8.
    ridge : float, optional
        Ridge (damping) term of the least-squares fit.  Default 1e-6.
    reject : bool, optional
        After the fit, drop sky fibers whose median residual is a positive
        outlier (more than 4 robust sigmas of the fibers' medians, and at
        least 0.5 sigma per sample: a faint star in a "sky" fiber) and fit
        again.  At most half the fibers are dropped.  Default True.

    Returns
    -------
    scipy.interpolate.BSpline
        A function ``sky(wave)`` giving the density per unit wavelength (per
        unit s if there are no wavelengths); NaN outside the fitted range.
    """
    xs, ys, ws, fids = [], [], [], []
    disp = []
    # the sky is a function of wavelength: when some sky fibers have
    # wavelengths, those without cannot be put on the same axis
    with_wave = [i for i in sky_idx if spectra[i].wave is not None]
    if with_wave:
        sky_idx = with_wave
    for i in sky_idx:
        sp = spectra[i]
        d, iv = _density(sp)
        t = throughput[i]
        w = np.asarray(sp.wave if sp.wave is not None else sp.s, float)
        dl = np.abs(np.gradient(w, sp.s))
        if not np.isfinite(dl).any():
            continue
        disp.append(np.nanmedian(dl))
        # (a single non-finite abscissa would make every knot NaN)
        ok = np.isfinite(d) & (iv > 0) & np.isfinite(t) & (t > 0) & np.isfinite(w) & np.isfinite(dl)
        xs.append(w[ok])
        ys.append((d/t/dl)[ok])
        ws.append((iv*t**2*dl**2)[ok])
        fids.append(np.full(int(ok.sum()), i))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    wt = np.concatenate(ws)
    o = np.argsort(x)
    x, y, wt = x[o], y[o], wt[o]
    fid = np.concatenate(fids)[o]               # fiber of each sample
    step = knot_pix*np.median(disp)
    inner = np.arange(x[0] + step, x[-1] - step/2, step)
    k = 3
    knots = np.concatenate([[x[0]]*(k+1), inner, [x[-1]]*(k+1)])
    B = BSpline.design_matrix(x, knots, k).tocsr()
    sw = np.sqrt(wt/np.median(wt))
    from scipy.sparse import diags
    from scipy.sparse.linalg import lsqr
    A = diags(sw) @ B
    c = lsqr(A, y*sw, damp=np.sqrt(ridge))[0]
    # iterate once with outlier rejection (cosmic rays left in a sky fiber)
    r = (y - B @ c)*np.sqrt(wt)
    good = np.abs(r) < 5*1.4826*np.median(np.abs(r))
    A = diags(sw*good) @ B
    c = lsqr(A, y*sw*good, damp=np.sqrt(ridge))[0]
    spl = BSpline(knots, c, k, extrapolate=False)
    if reject and np.unique(fid).size >= 4:
        # a "sky" fiber with a faint star has positive residuals everywhere:
        # drop fibers whose median residual (in sigmas of the fiber medians)
        # is a positive outlier, and fit again without them
        r = (y - B @ c)*np.sqrt(wt)
        ids = np.unique(fid)
        med = np.array([np.median(r[fid == f]) for f in ids])
        mad = 1.4826*np.median(np.abs(med - np.median(med)))
        drop = ids[med - np.median(med) > max(4*mad, 0.5)]
        if drop.size and drop.size <= ids.size//2:
            keep = [i for i in sky_idx if i not in set(drop.tolist())]
            return sky_model(spectra, throughput, keep, knot_pix=knot_pix, ridge=ridge,
                             reject=False)
    return spl


def flatfield_and_sky(spectra, throughput, sky_idx=None, log=None, name=''):
    """Make throughput-corrected, sky-subtracted copies of fiber spectra.

    Flux in the returned spectra is per sample (like the input) divided by
    the fiber's relative throughput, minus the sky; ``sky`` holds the sky
    that was subtracted (same units).  Samples where the sky model is
    undefined get zero inverse variance.  When the sky fibers have
    wavelengths, fibers without them are not sky-subtracted (``sky`` is
    None).

    Parameters
    ----------
    spectra : sequence of Spectrum
        The extracted spectra, one per fiber.
    throughput : sequence of numpy.ndarray
        Relative throughput of each fiber.
    sky_idx : sequence of int, optional
        Indices of the sky fibers.  Default None (found with
        :func:`find_sky_fibers` and logged).
    log : DecisionLog, optional
        The log.  Default None.
    name : str, optional
        Frame name for the log.  Default ''.

    Returns
    -------
    spectra : list of Spectrum
        The corrected spectra; ``meta`` gains ``throughput`` and
        ``sky_fiber``.
    sky_idx : list of int
        The sky fibers used.
    """
    if sky_idx is None:
        sky_idx, lev = find_sky_fibers(spectra, throughput)
        if log is not None:
            log.add('sky', name, {'sky_fibers': sky_idx},
                    evidence={'levels': [float(v) for v in lev]})
    spl = sky_model(spectra, throughput, sky_idx) if len(sky_idx) >= 1 else None
    sky_has_wave = any(spectra[i].wave is not None for i in sky_idx)
    out = []
    for i, (sp, t) in enumerate(zip(spectra, throughput)):
        w = sp.wave if sp.wave is not None else sp.s
        dl = np.abs(np.gradient(w, sp.s))
        tt = np.where(np.isfinite(t) & (t > 0), t, np.nan)
        flux = sp.flux/tt
        ivar = sp.ivar*tt**2
        sky = None
        # the sky model is in wavelength when the sky fibers had wavelengths;
        # a fiber without them cannot be sky-subtracted
        if spl is not None and (sp.wave is not None or not sky_has_wave):
            # evaluate on the model's own axis (wavelength, or s if the sky
            # fibers had no wavelengths)
            sky = spl(w if sky_has_wave else sp.s)*(dl if sky_has_wave else 1.0)*sp.width
            flux = flux - np.nan_to_num(sky, nan=0.0)
            bad = ~np.isfinite(sky)
            ivar = np.where(bad, 0.0, ivar)
        m = sp.mask.copy()
        out.append(Spectrum(sp.id, sp.s, flux, np.nan_to_num(ivar), m, sp.coverage, sky=sky,
                            wave=sp.wave, width=sp.width,
                            meta=dict(sp.meta, throughput=t, sky_fiber=i in sky_idx)))
    return out, sky_idx
