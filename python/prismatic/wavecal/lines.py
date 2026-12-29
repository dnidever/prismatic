"""Emission-line detection in 1D (arc) spectra."""

import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from scipy.optimize import least_squares
from scipy.special import erf

__all__ = ['find_lines', 'continuum', 'gauss_centroid', 'rough_fwhm']


def continuum(flux, size=None):
    """Smooth lower envelope of an emission-line spectrum."""
    f = np.nan_to_num(np.asarray(flux, float))
    if size is None:
        size = max(21, f.size//40)
    return median_filter(percentile_filter(f, 20, size=size, mode='nearest'), size, mode='nearest')


def _gauss_pix(x, amp, cen, sig, bg):
    """Gaussian integrated over unit pixels centred on x."""
    a = (x + 0.5 - cen)/(np.sqrt(2)*sig)
    b = (x - 0.5 - cen)/(np.sqrt(2)*sig)
    return amp*0.5*(erf(a) - erf(b)) + bg


def rough_fwhm(q, c):
    """Half-maximum width (samples) of the peak at index c, as used to set
    the line-fit window."""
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

    This fit defines Prismatic's line centres, and so the wavelength scale
    (the LSF is built to agree with it, see `prismatic.wavecal.lsf`).
    The window is +-(ceil(1.5 fwhm) + 1) samples and the samples are
    weighted by their errors.  (For an asymmetric line the centre then
    depends slightly on the line's contrast; the LSF follows the bright-line
    limit, which dominates the wavelength fits.)  Returns the least_squares
    result (x = amp, centre, sigma, background) or None.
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
        return (_gauss_pix(xx, *p) - yy)/ee

    try:
        res = least_squares(resid, p0, bounds=bounds)
    except Exception:
        return None
    return res if res.success else None


def find_lines(flux, err=None, x=None, nsigma=5.0, fwhm=None, maxlines=None,
               blend=1.0):
    """Find and centroid emission lines.

    Parameters
    ----------
    flux : array
       Spectrum (counts per sample).
    err : array, optional
       Errors; estimated from the scatter about the continuum if not given.
    x : array, optional
       Coordinate of each sample (default the index); e.g. the s of an
       extracted Spectrum.  Positions are returned in this coordinate.
    nsigma : float
       Detection threshold (peak above continuum, in sigma).
    fwhm : float, optional
       Expected FWHM in samples; estimated from the brightest lines if
       not given.
    maxlines : int, optional
       Keep only the brightest lines.
    blend : float
       Lines closer than blend*FWHM to a brighter one are flagged as blends.

    Returns
    -------
    astropy Table with columns x, x_err, flux, flux_err, fwhm, peak, snr,
    blend (bool), sorted by x.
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
    # lines cut by the ends of the spectrum have biased centres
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
