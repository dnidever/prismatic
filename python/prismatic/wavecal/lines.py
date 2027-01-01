"""Emission-line detection in 1D (arc) spectra."""

import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from scipy.optimize import least_squares
from scipy.special import erf

__all__ = ['find_lines', 'continuum', 'gauss_centroid', 'gauss_centroids', 'rough_fwhm']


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


def _fit_result(x, jac):
    """A minimal fit result with the attributes :func:`find_lines` uses.

    Parameters
    ----------
    x : ndarray
        Best-fit parameters ``(amp, center, sigma, background)``.
    jac : ndarray
        Jacobian of the error-weighted residuals at `x` (samples x 4).

    Returns
    -------
    scipy.optimize.OptimizeResult
        With ``x``, ``jac`` and ``success=True``.
    """
    from scipy.optimize import OptimizeResult
    return OptimizeResult(x=x, jac=jac, success=True)


def gauss_centroids(q, e, cands, fwhm, maxiter=200, maxchi2=25.0, refit='poor'):
    """Fit many lines of one spectrum at once, as :func:`gauss_centroid` does.

    Every candidate gets the same model, window, weights, starting values
    and bounds as in :func:`gauss_centroid`, and all are fit together by a
    vectorized Levenberg-Marquardt iteration (steps clipped to the
    bounds; a parameter on a bound that the gradient pushes outward is
    held fixed).  A fit that does not converge, or fits poorly (see
    `maxchi2`), is redone by :func:`gauss_centroid` itself, so those
    cases are unchanged (see `refit` for a faster option).  The others, including fits that end on a bound, reach the same least-squares minimum, iterated a little further
    than :func:`scipy.optimize.least_squares` does by default: on a
    synthetic arc the centers agree to 2e-4 samples, far below their
    errors, and the batched chi-square is never higher.

    Parameters
    ----------
    q : ndarray
        Continuum-subtracted spectrum.
    e : ndarray
        Errors of `q`; non-finite values mark samples to ignore.
    cands : array_like of int
        Indices of the peaks.
    fwhm : float
        Expected FWHM in samples (as in :func:`gauss_centroid`).
    maxiter : int, optional
        Most iterations of the batched fit.  Default 200.
    maxchi2 : float, optional
        Largest reduced chi-square accepted from the batched fit.  A worse
        fit (a blend, or a profile far from a Gaussian) can have several
        minima, and the batched and single fits may settle in different
        ones; such lines are refit by :func:`gauss_centroid`, so they come
        out exactly as before.  Default 25.
    refit : {'poor', 'suspect'}, optional
        Which poor fits are refit alone: all of them (``'poor'``, the
        default, exact), or only those that also end with a parameter on
        a bound (a zero amplitude included) or a sigma above `fwhm`
        (``'suspect'``: much faster on bright arcs whose lines are not
        quite Gaussian, where nearly every line fits poorly; centers can
        differ for a few lines, so it is for following lines, as in
        :func:`prismatic.wavecal.measure_tilt`, not for wavelengths).

    Returns
    -------
    list
        One entry per candidate: a result with ``x = (amp, center, sigma,
        background)`` and ``jac`` (the Jacobian of the weighted residuals,
        zero rows for ignored samples), or None as in
        :func:`gauss_centroid`.
    """
    q = np.asarray(q, float)
    e = np.asarray(e, float)
    cands = np.asarray(cands, int)
    m, n = cands.size, q.size
    if m == 0:
        return []
    hw = int(np.ceil(1.5*fwhm)) + 1
    off = np.arange(-hw, hw+1)
    xx = (cands[:, None] + off[None, :]).astype(float)          # (m, W)
    inside = (xx >= 0) & (xx < n)
    ii = np.clip(xx.astype(int), 0, n-1)
    yy = np.where(inside, q[ii], 0.0)
    ew = e[ii]
    good = inside & np.isfinite(ew)
    w = np.where(good, 1.0/np.where(good, ew, 1.0), 0.0)        # 1/err, 0 = ignored
    enough = good.sum(axis=1) >= 5
    c = cands.astype(float)
    P = np.column_stack([q[cands]*fwhm*1.06, c, np.full(m, fwhm/2.355), np.zeros(m)])
    lo = np.column_stack([np.zeros(m), c-1.5, np.full(m, 0.25), np.full(m, -np.inf)])
    hi = np.column_stack([np.full(m, np.inf), c+1.5, np.full(m, 3*fwhm), np.full(m, np.inf)])
    P = np.clip(P, lo, hi)
    r2 = np.sqrt(2)

    def model_jac(P, rows):
        """Weighted residuals and Jacobians of the fits in `rows`."""
        amp, cen, sig, bg = (P[rows, k][:, None] for k in range(4))
        x = xx[rows]
        a = (x + 0.5 - cen)/(r2*sig)
        b = (x - 0.5 - cen)/(r2*sig)
        ea, eb = np.exp(-a*a), np.exp(-b*b)
        g = 0.5*(erf(a) - erf(b))
        ww = w[rows]
        res = (amp*g + bg - yy[rows])*ww
        J = np.empty(x.shape + (4,))
        J[..., 0] = g
        J[..., 1] = -amp/(np.sqrt(np.pi)*r2*sig)*(ea - eb)
        J[..., 2] = -amp/(np.sqrt(np.pi)*sig)*(a*ea - b*eb)
        J[..., 3] = 1.0
        return res, J*ww[..., None]

    def cost(P, rows):
        """Sum of squared weighted residuals of the fits in `rows`."""
        amp, cen, sig, bg = (P[rows, k][:, None] for k in range(4))
        x = xx[rows]
        g = 0.5*(erf((x + 0.5 - cen)/(r2*sig)) - erf((x - 0.5 - cen)/(r2*sig)))
        return np.sum(((amp*g + bg - yy[rows])*w[rows])**2, axis=1)

    act = np.nonzero(enough)[0]
    lam = np.full(m, 1e-3)
    done = np.zeros(m, bool)
    C = np.full(m, np.inf)
    C[act] = cost(P, act)
    for it in range(maxiter):
        if act.size == 0:
            break
        res, J = model_jac(P, act)
        A = np.einsum('mwi,mwj->mij', J, J)
        g = np.einsum('mwi,mw->mi', J, res)
        d = np.einsum('mii->mi', A)
        M = A + (lam[act][:, None]*np.where(d > 0, d, 1.0))[:, :, None]*np.eye(4)[None]
        # active set: a parameter on a bound that the gradient pushes
        # outward is held fixed (otherwise clipped steps crawl along it)
        Pa, la, ha = P[act], lo[act], hi[act]
        frz = ((Pa <= la) & (g > 0)) | ((Pa >= ha) & (g < 0))
        if frz.any():
            keep = ~frz
            M = M*keep[:, :, None]*keep[:, None, :] + frz[:, :, None]*np.eye(4)[None]
            g = np.where(frz, 0.0, g)
        try:
            step = -np.linalg.solve(M, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.zeros_like(g)
            for k in range(act.size):
                try:
                    step[k] = -np.linalg.solve(M[k], g[k])
                except np.linalg.LinAlgError:
                    pass
        Pn = P.copy()
        Pn[act] = np.clip(P[act] + step, lo[act], hi[act])
        Cn = cost(Pn, act)
        better = Cn <= C[act]
        # scipy-style stopping rules (least_squares uses 1e-8 for both):
        # the step is small next to the parameter vector, or the cost
        # barely changes
        dP = np.linalg.norm(Pn[act] - P[act], axis=1)
        small = dP <= 1e-10*(1e-10 + np.linalg.norm(P[act], axis=1))
        flat = np.abs(C[act] - Cn) <= 1e-10*np.maximum(C[act], 1e-300)
        acc = act[better]
        P[acc] = Pn[acc]
        C[acc] = Cn[better]
        lam[act] = np.where(better, lam[act]*0.3, lam[act]*10.0)
        conv = better & (small | flat)
        # no step, however small, lowers the cost: the (bounded) minimum
        # is reached to machine precision, as scipy's stopping rules judge
        conv |= lam[act] > 1e12
        done[act[conv]] = True
        act = act[~conv]
    out = []
    for k in range(m):
        if not enough[k]:
            out.append(None)
            continue
        dof = max(int(good[k].sum()) - 4, 1)
        # with refit='suspect', a poor fit is refit alone only when it is
        # suspect: a parameter on a bound (a zero amplitude leaves the
        # center undefined) or a width far above the expected one.  Bright
        # IMACS arc lines that are not quite Gaussian fit poorly (65 of 94
        # lines of one strip) and mostly reach the same minimum (1557 lines:
        # 99th percentile 2e-4 samples), but on simulated slit arcs some
        # non-suspect poor fits did not, and a wavelength solution changed:
        # so only the tilt measurement, which just follows lines, uses it.
        Pk = P[k]
        poor = C[k]/dof > maxchi2
        if poor and refit == 'suspect':
            with np.errstate(invalid='ignore'):
                poor = bool(np.any(Pk <= lo[k] + 1e-9*np.maximum(np.abs(lo[k]), 1.0)) or
                            np.any(Pk >= hi[k] - 1e-9*np.maximum(np.abs(hi[k]), 1.0)) or
                            Pk[2] > fwhm)
        if not done[k] or not np.all(np.isfinite(Pk)) or poor:
            out.append(gauss_centroid(q, e, int(cands[k]), fwhm))
            continue
        _, J = model_jac(P, np.array([k]))
        out.append(_fit_result(P[k].copy(), J[0]))
    return out


def find_lines(flux, err=None, x=None, nsigma=5.0, fwhm=None, maxlines=None,
               blend=1.0, refit='poor'):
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
    refit : {'poor', 'suspect'}, optional
        Passed to :func:`gauss_centroids`: which poorly fitting lines are
        refit one by one.  Default ``'poor'`` (all of them; exact).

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
    for c, res in zip(cand, gauss_centroids(q, e, cand, fwhm, refit=refit)):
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
    # cosmic rays, continuum bumps).  The reference width is the median
    # fitted FWHM of the lines within a factor 2 of the rough FWHM of the
    # tallest peaks (`fwhm`).  Ranking by peak S/N alone fails when narrow
    # spikes (hot pixels) outnumber the real lines: on a FIRE order it gave a
    # 0.7-pixel reference and threw out every real 3.3-pixel line; ranking by
    # integrated flux fails the other way, on wide bumps.
    fw = arr[:, 4]
    near = np.isfinite(fw) & (fw > 0.5*fwhm) & (fw < 2.0*fwhm)
    if np.sum(near) >= 3:
        wref = float(np.median(fw[near]))
    else:
        bright = arr[:, 6] > np.percentile(arr[:, 6], 50)
        wref = float(np.median(fw[bright])) if np.any(bright) else fwhm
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


def line_width_x(lines):
    """Typical FWHM of detected lines in the units of their ``x`` column.

    Parameters
    ----------
    lines : astropy.table.Table
        Output of :func:`find_lines` (``meta['fwhm']`` in samples, columns
        ``pixel`` and ``x``).

    Returns
    -------
    fwhm : float or None
        ``meta['fwhm']`` times the median |dx/dpixel| (from the lines'
        positions), or None if it cannot be measured.
    """
    fw = lines.meta.get('fwhm') if hasattr(lines, 'meta') else None
    if fw is None or not np.isfinite(fw) or fw <= 0 or len(lines) < 2:
        return None
    if 'pixel' not in lines.colnames:
        return float(fw)
    p = np.asarray(lines['pixel'], float)
    x = np.asarray(lines['x'], float)
    if np.ptp(p) <= 0:
        return float(fw)
    scale = abs(np.polyfit(p, x, 1)[0])
    return float(fw*scale) if scale > 0 else None

