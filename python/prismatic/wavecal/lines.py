"""Emission-line detection in 1D (arc) spectra."""

import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from scipy.optimize import least_squares
from scipy.special import erf

__all__ = ['find_lines', 'continuum', 'gauss_centroid', 'rough_fwhm']


def continuum(flux, size=None):
    """Smooth lower envelope of an emission-line spectrum.

    A running 20th percentile followed by a running median, both of width
    `size`.

    Parameters
    ----------
    flux : array_like
        Spectrum.  NaNs are treated as zero.
    size : int, optional
        Filter width in samples.  Default is ``max(21, len(flux)//40)``.

    Returns
    -------
    cont : ndarray
        The continuum, same length as `flux`.
    """
    f = np.nan_to_num(np.asarray(flux, float))
    if size is None:
        size = max(21, f.size//40)
    return median_filter(percentile_filter(f, 20, size=size, mode='nearest'), size, mode='nearest')


def _gauss_pix(x, amp, cen, sig, bg):
    """Gaussian integrated over unit pixels centered on x, plus a constant.

    Parameters
    ----------
    x : array_like
        Pixel centers.
    amp : float
        Integrated flux of the Gaussian.
    cen : float
        Center.
    sig : float
        Gaussian sigma.
    bg : float
        Constant background.

    Returns
    -------
    model : ndarray
        Model value in each pixel.
    """
    a = (x + 0.5 - cen)/(np.sqrt(2)*sig)
    b = (x - 0.5 - cen)/(np.sqrt(2)*sig)
    return amp*0.5*(erf(a) - erf(b)) + bg


def _gauss_pix_jac(x, amp, cen, sig, bg):
    """Derivatives of :func:`_gauss_pix` with respect to its parameters.

    Parameters
    ----------
    x : array_like
        Pixel centers.
    amp, cen, sig, bg : float
        The parameters of :func:`_gauss_pix`.

    Returns
    -------
    jac : ndarray
        Shape ``(len(x), 4)``: d/d(amp), d/d(cen), d/d(sig), d/d(bg).
    """
    x = np.asarray(x, float)
    r2 = np.sqrt(2)*sig
    a = (x + 0.5 - cen)/r2
    b = (x - 0.5 - cen)/r2
    ea, eb = np.exp(-a*a), np.exp(-b*b)
    j = np.empty((x.size, 4))
    j[:, 0] = 0.5*(erf(a) - erf(b))
    j[:, 1] = -amp/(np.sqrt(np.pi)*r2)*(ea - eb)
    j[:, 2] = -amp/(np.sqrt(np.pi)*sig)*(a*ea - b*eb)
    j[:, 3] = 1.0
    return j


def rough_fwhm(q, c):
    """Rough half-maximum width of a peak, used to set the line-fit window.

    Walks outward from `c` until the value drops to half of ``q[c]``.

    Parameters
    ----------
    q : ndarray
        Continuum-subtracted spectrum.
    c : int
        Index of the peak.

    Returns
    -------
    fwhm : float
        Width in samples.
    """
    n = q.size
    half = q[c]/2
    lo = c
    while lo > 0 and q[lo] > half:
        lo -= 1
    hi = c
    while hi < n-1 and q[hi] > half:
        hi += 1
    return hi-lo-1+0.5


def gauss_centroid(q, e, c, fwhm):
    """Fit a pixel-integrated Gaussian plus constant to the peak at index c.

    This fit defines Prismatic's line centers, and so the wavelength scale
    (the LSF is built to agree with it, see :mod:`prismatic.wavecal.lsf`).

    Parameters
    ----------
    q : ndarray
        Continuum-subtracted spectrum.
    e : ndarray
        Errors of `q`; non-finite values mark samples to ignore.
    c : int
        Index of the peak.
    fwhm : float
        Expected FWHM in samples; sets the window, the starting width and
        the upper bound on sigma (``3*fwhm``).

    Returns
    -------
    result : scipy.optimize.OptimizeResult or None
        The :func:`scipy.optimize.least_squares` result, with
        ``x = (amp, center, sigma, background)``, or None if fewer than 5
        samples are usable or the fit fails.

    Notes
    -----
    The window is +-(ceil(1.5 fwhm) + 1) samples and the samples are weighted
    by their errors.  The center is bounded to within 1.5 samples of `c`.
    For an asymmetric line the center then depends slightly on the line's
    contrast; the LSF follows the bright-line limit, which dominates the
    wavelength fits.
    """
    n = q.size
    hw = int(np.ceil(1.5*fwhm)) + 1
    lo, hi = max(c-hw, 0), min(c+hw+1, n)
    xx = np.arange(lo, hi, dtype=float)
    yy = q[lo:hi]
    good = np.isfinite(e[lo:hi])
    if good.sum() < 5:
        return None
    p0 = [q[c]*fwhm*1.06, float(c), fwhm/2.355, 0.0]
    bounds = ([0, c-1.5, 0.25, -np.inf], [np.inf, c+1.5, 3*fwhm, np.inf])
    ee = np.where(good, e[lo:hi], np.inf)

    def resid(p):
        """Error-weighted residuals of the model for parameters p."""
        return (_gauss_pix(xx, *p) - yy)/ee

    def jac(p):
        """Analytic Jacobian of `resid` (rows: samples; columns: parameters)."""
        return _gauss_pix_jac(xx, *p)/ee[:, None]

    try:
        res = least_squares(resid, p0, jac=jac, bounds=bounds)
    except Exception:
        return None
    return res if res.success else None


def find_lines(flux, err=None, x=None, nsigma=5.0, fwhm=None, maxlines=None,
               blend=1.0):
    """Find and centroid emission lines.

    Candidates are local maxima more than `nsigma` above the continuum.  Each
    is fit with :func:`gauss_centroid`.  Features much narrower or wider than
    the typical line, lines near the ends, and duplicates are removed.

    Parameters
    ----------
    flux : array_like
        Spectrum (counts per sample).
    err : array_like, optional
        Errors; estimated from the scatter about the continuum if not given.
    x : array_like, optional
        Coordinate of each sample (default the index), e.g. the s of an
        extracted Spectrum.  Positions are returned in this coordinate.
    nsigma : float, optional
        Detection threshold (peak above continuum, in sigma).  Default is 5.0.
    fwhm : float, optional
        Expected FWHM in samples; estimated from the brightest lines if
        not given.
    maxlines : int, optional
        Keep only the brightest lines.  Default is None (keep all).
    blend : float, optional
        Lines closer than ``blend*FWHM`` to another line with more than 0.2 of
        their flux are flagged as blends.  Default is 1.0.

    Returns
    -------
    lines : astropy.table.Table
        Columns ``pixel`` (center in samples), ``x``, ``x_err`` (center in the
        `x` coordinate), ``flux``, ``flux_err``, ``fwhm`` (samples), ``peak``,
        ``snr`` and ``blend`` (bool), sorted by position.  ``meta['fwhm']`` is
        the median fitted FWHM of the brighter half of the lines.  If no lines
        are found the table is empty (and has no ``pixel`` column).
    """
    from astropy.table import Table
    f = np.nan_to_num(np.asarray(flux, float))
    n = f.size
    idx = np.arange(n, dtype=float)
    cont = continuum(f)
    q = f - cont
    if err is None:
        # noise from the scatter of the line-free part about a running median
        # sigma from first differences (std of a difference is sqrt(2) sigma),
        # using line-free pixels after a first pass
        dq = np.diff(q)
        sig0 = 1.4826*np.median(np.abs(dq - np.median(dq)))/np.sqrt(2)
        free = (np.abs(q[1:]) < 5*sig0) & (np.abs(q[:-1]) < 5*sig0)
        if np.sum(free) > 20:
            dq = dq[free]
            sig0 = 1.4826*np.median(np.abs(dq - np.median(dq)))/np.sqrt(2)
        e = np.full(n, max(sig0, 1e-12))
    else:
        e = np.where(np.isfinite(err) & (err > 0), err, np.inf)
    i = np.arange(1, n-1)
    cand = i[(q[i] > q[i-1]) & (q[i] >= q[i+1]) & (q[i] > nsigma*e[i])]
    if cand.size == 0:
        return Table(names=['x', 'x_err', 'flux', 'flux_err', 'fwhm', 'peak', 'snr', 'blend'],
                     dtype=[float]*7 + [bool])
    # rough FWHM from the brightest lines
    if fwhm is None:
        order = np.argsort(q[cand])[::-1][:20]
        ws = [rough_fwhm(q, c) for c in cand[order]]
        fwhm = float(np.median(ws)) if ws else 3.0
        fwhm = max(fwhm, 1.0)
    rows = []
    for c in cand:
        res = gauss_centroid(q, e, c, fwhm)
        if res is None:
            continue
        amp, cen, sg, bg = res.x
        try:
            J = res.jac
            cov = np.linalg.inv(J.T @ J)
            dg = np.diag(cov)
            perr = np.sqrt(np.where(dg > 0, dg, np.nan))
        except np.linalg.LinAlgError:
            perr = np.full(4, np.nan)
        rows.append((cen, perr[1], amp, perr[0], 2.3548*sg, q[c], q[c]/e[c]))
    if not rows:
        return Table(names=['x', 'x_err', 'flux', 'flux_err', 'fwhm', 'peak', 'snr', 'blend'],
                     dtype=[float]*7 + [bool])
    arr = np.array(rows)
    # drop features much narrower or wider than the lines (noise spikes,
    # cosmic rays, continuum bumps)
    bright = arr[:, 6] > np.percentile(arr[:, 6], 50)
    wref = np.median(arr[bright, 4]) if np.any(bright) else fwhm
    okw = (arr[:, 4] > 0.5*wref) & (arr[:, 4] < 2.0*wref)
    # lines cut by the ends of the spectrum have biased centers
    okw &= (arr[:, 0] > wref) & (arr[:, 0] < n - 1 - wref)
    arr = arr[okw]
    if arr.shape[0] == 0:
        return Table(names=['x', 'x_err', 'flux', 'flux_err', 'fwhm', 'peak', 'snr', 'blend'],
                     dtype=[float]*7 + [bool])
    # remove duplicates (two candidates converging on one line)
    order = np.argsort(arr[:, 2])[::-1]
    keep = []
    for k in order:
        if all(abs(arr[k, 0]-arr[j, 0]) > 0.5*fwhm for j in keep):
            keep.append(k)
    arr = arr[sorted(keep, key=lambda k: arr[k, 0])]
    if maxlines is not None and arr.shape[0] > maxlines:
        top = np.sort(np.argsort(arr[:, 2])[::-1][:maxlines])
        arr = arr[top]
    t = Table()
    t['pixel'] = arr[:, 0]
    if x is not None:
        xs = np.asarray(x, float)
        t['x'] = np.interp(arr[:, 0], idx, xs)
        dxdi = np.gradient(xs)
        t['x_err'] = arr[:, 1]*np.abs(np.interp(arr[:, 0], idx, dxdi))
    else:
        t['x'] = arr[:, 0]
        t['x_err'] = arr[:, 1]
    t['flux'] = arr[:, 2]
    t['flux_err'] = arr[:, 3]
    t['fwhm'] = arr[:, 4]
    t['peak'] = arr[:, 5]
    t['snr'] = arr[:, 6]
    bl = np.zeros(len(t), bool)
    for k in range(len(t)):
        near = np.abs(t['pixel'] - t['pixel'][k]) < blend*fwhm
        near[k] = False
        bl[k] = np.any(near & (t['flux'] > 0.2*t['flux'][k]))
    t['blend'] = bl
    # measured line width: median of the fitted FWHMs of the brighter half
    snr = np.asarray(t['snr'])
    bright = snr >= np.median(snr)
    t.meta['fwhm'] = float(np.median(np.asarray(t['fwhm'])[bright])) if len(t) else fwhm
    return t
