"""Measure the tilt of the lines of constant wavelength in a slit aperture.

Arc lines in a long slit or slitlet are seldom exactly perpendicular to the
trace. Their tilt theta(s) is measured like this:

1. Cut the aperture into strips along u and boxcar-extract each one with
   exact pixel areas, giving spectra in s.
2. Find the lines in the central strip, then follow each one outwards strip
   by strip, predicting its position from the slope found so far.
3. For each line, fit s_line(u) = s0 + m u, so m = ds/du.
4. Fit a smooth function m(s) robustly over all lines, and turn it into the
   tilt angle of the aperture's iso-wavelength direction.

If the aperture already has a tilt theta0, then u runs along that direction
d0 = cos(theta0) n + sin(theta0) t. An iso-wavelength line then points along
m t + d0, so the new angle is theta = atan2(sin(theta0) + m, cos(theta0)).
"""

import numpy as np

from ..aperture import SmoothFunction
from .lines import find_lines

__all__ = ['measure_tilt']


def measure_tilt(image, aperture, err=None, ivar=None, strip=3.0, nsigma=10.0,
                 deg=2, maxlines=60, edge=1.0, search=2.0, min_strips=3, clip=3.0):
    """Measure the line tilt of a slit aperture from an arc image.

    Parameters
    ----------
    image : 2D array_like
        Arc frame (sky/background need not be removed).
    aperture : Aperture
        The slit (needs a width: lower/upper edges or a profile extent).
    err : 2D array_like, optional
        Per-pixel errors, used only if `ivar` is not given.  Default is
        Poisson-like, ``sqrt(max(image, 0) + 1)``.
    ivar : 2D array_like, optional
        Per-pixel inverse variances.  Takes precedence over `err`.
    strip : float, optional
        Strip width in u (pixels).  Default is 3.0.
    nsigma : float, optional
        Detection threshold of lines in the central strip.  Default is 10.0.
    deg : int, optional
        Polynomial degree of the slope m(s).  Default is 2.
    maxlines : int, optional
        Number of the brightest lines to use.  Default is 60.
    edge : float, optional
        Distance kept from the slit edges (pixels).  Default is 1.0.
    search : float, optional
        Half-width (in s) of the search for a line in the next strip.
        Default is 2.0.
    min_strips : int, optional
        Minimum number of strips a line must be found in to be used.
        Default is 3.
    clip : float, optional
        Outlier rejection threshold, in robust sigma, for both the per-line
        fits and the fit of m(s).  Default is 3.0.

    Returns
    -------
    result : dict
        ``'tilt'``: SmoothFunction theta(s) (radians), to use as
        ``Aperture.tilt``.
        ``'aperture'``: copy of the aperture with the new tilt.
        ``'lines'``: Table of per-line ``s0``, ``slope``, ``slope_err``,
        ``nstrips``, ``rms`` and ``used`` (kept in the m(s) fit).
        ``'slope'``: SmoothFunction m(s) = ds/du in the input aperture's
        coordinates.
        ``'rms'``: rms of the line positions about their fits (in s).
        ``'strips'``: u centers of the strips.

    Raises
    ------
    ValueError
        If the aperture is too narrow, or too few lines are found or can be
        followed across the slit.
    """
    from ..extract import extract

    im = np.asarray(image, float)
    if ivar is None:
        if err is None:
            err = np.sqrt(np.maximum(im, 0) + 1.0)
        err = np.asarray(err, float)
        with np.errstate(divide='ignore'):
            ivar = np.where(err > 0, 1/np.where(err > 0, err, 1)**2, 0.0)
    L = aperture.length
    smid = np.linspace(0, L, 9)
    lo, hi = aperture.extent(smid)
    umin = float(np.max(np.broadcast_to(lo, smid.shape))) + edge
    umax = float(np.min(np.broadcast_to(hi, smid.shape))) - edge
    if umax - umin < 2*strip:
        raise ValueError('aperture too narrow to measure a tilt')
    nstrip = int(np.floor((umax - umin)/strip))
    edges = umin + (umax - umin - nstrip*strip)/2 + strip*np.arange(nstrip+1)
    uc = 0.5*(edges[:-1] + edges[1:])

    spectra = []
    for k in range(nstrip):
        ex = extract(im, [aperture], ivar=ivar, method='boxcar', ds=1.0,
                     window=(edges[k], edges[k+1]))
        sp = ex.spectra[0]
        spectra.append(sp)

    # central strip: the brightest lines
    kc = int(np.argmin(np.abs(uc)))
    sp = spectra[kc]
    ok = np.isfinite(sp.flux)
    lines0 = find_lines(np.where(ok, sp.flux, 0.0), err=np.where(ok, sp.err, np.inf),
                        x=sp.s, nsigma=nsigma, maxlines=maxlines)
    lines0 = lines0[~lines0['blend']] if 'blend' in lines0.colnames else lines0
    if len(lines0) < max(deg+2, 3):
        raise ValueError('too few arc lines found in the central strip')
    fwhm = float(lines0.meta.get('fwhm', 2.5))

    # per-strip line lists
    found = []
    for k, sp in enumerate(spectra):
        ok = np.isfinite(sp.flux)
        if k == kc:
            t = lines0
        else:
            t = find_lines(np.where(ok, sp.flux, 0.0), err=np.where(ok, sp.err, np.inf),
                           x=sp.s, nsigma=max(3.0, nsigma/np.sqrt(nstrip)), fwhm=fwhm)
        found.append((np.asarray(t['x'], float), np.asarray(t['x_err'], float)))

    order = np.argsort(np.abs(uc - uc[kc]), kind='stable')
    rows = []
    for s0, e0 in zip(np.asarray(lines0['x'], float), np.asarray(lines0['x_err'], float)):
        us, ss, es = [uc[kc]], [s0], [e0]
        for k in order[1:]:
            if len(us) >= 2:
                A = np.vstack([np.ones(len(us)), np.array(us)]).T
                c = np.linalg.lstsq(A, np.array(ss), rcond=None)[0]
                pred = c[0] + c[1]*uc[k]
            else:
                pred = s0
            xs, xe = found[k]
            if xs.size == 0:
                continue
            j = int(np.argmin(np.abs(xs - pred)))
            if abs(xs[j] - pred) < search:
                us.append(uc[k])
                ss.append(xs[j])
                es.append(max(xe[j], 1e-3))
        if len(us) < min_strips:
            continue
        us, ss, es = np.array(us), np.array(ss), np.array(es)
        w = 1/es**2
        good = np.ones(us.size, bool)
        for it in range(3):
            A = np.vstack([np.ones(good.sum()), us[good]]).T
            Aw = A*np.sqrt(w[good])[:, None]
            c, *_ = np.linalg.lstsq(Aw, ss[good]*np.sqrt(w[good]), rcond=None)
            r = ss - (c[0] + c[1]*us)
            sc = 1.4826*np.median(np.abs(r[good])) + 1e-4
            new = np.abs(r) < clip*max(sc, 2*np.median(es))
            if new.sum() < min_strips or np.array_equal(new, good):
                break
            good = new
        # final fit to exactly the strips that are kept
        A = np.vstack([np.ones(good.sum()), us[good]]).T
        Aw = A*np.sqrt(w[good])[:, None]
        c, *_ = np.linalg.lstsq(Aw, ss[good]*np.sqrt(w[good]), rcond=None)
        r = ss - (c[0] + c[1]*us)
        cov = np.linalg.inv(Aw.T @ Aw)
        chi2 = np.sum(w[good]*r[good]**2)/max(good.sum()-2, 1)
        serr = np.sqrt(cov[1, 1]*max(chi2, 1.0))
        rows.append((c[0], c[1], serr, int(good.sum()), float(np.sqrt(np.mean(r[good]**2)))))
    if len(rows) < max(deg+2, 3):
        raise ValueError('too few lines could be followed across the slit')
    rows = np.array(rows)
    s_l, m_l, me_l, n_l, rms_l = rows.T

    # smooth m(s), robust and weighted
    w = 1/np.maximum(me_l, 1e-6)**2
    good = np.ones(s_l.size, bool)
    d = int(min(deg, max(good.sum()-2, 0)))
    for it in range(5):
        mfun = SmoothFunction.fit(s_l[good], m_l[good], kind='poly', deg=d,
                                  weights=np.sqrt(w[good]), domain=(0.0, L))
        r = (m_l - mfun(s_l))/np.maximum(me_l, 1e-6)
        sc = 1.4826*np.median(np.abs(r[good]))
        new = np.abs(r) < clip*max(sc, 1.0)
        if new.sum() < d+2 or np.array_equal(new, good):
            break
        good = new
    # final fit to exactly the lines that are kept
    mfun = SmoothFunction.fit(s_l[good], m_l[good], kind='poly', deg=d,
                              weights=np.sqrt(w[good]), domain=(0.0, L))

    # tilt angle theta(s)
    sg = np.linspace(0, L, 64)
    th0 = aperture.tilt(sg) if aperture.tilt is not None else np.zeros_like(sg)
    th = np.arctan2(np.sin(th0) + mfun(sg), np.cos(th0))
    tdeg = int(max(d, 1 if aperture.tilt is None else 3))
    tilt = SmoothFunction.fit(sg, th, kind='poly', deg=min(tdeg+1, 6), domain=(0.0, L))
    new_ap = aperture.copy()
    new_ap.tilt = tilt

    from astropy.table import Table
    lines = Table([s_l, m_l, me_l, n_l.astype(int), rms_l, good],
                  names=['s0', 'slope', 'slope_err', 'nstrips', 'rms', 'used'])
    return {'tilt': tilt, 'aperture': new_ap, 'lines': lines, 'slope': mfun,
            'rms': float(np.sqrt(np.mean(rms_l[good]**2))), 'strips': uc}
