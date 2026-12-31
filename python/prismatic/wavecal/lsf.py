"""Line spread function: a Gauss-Hermite profile whose Gaussian center is zero.

The profile, in samples dx from the line center, is::

    L(dx) = G(y) [1 + h1 H1(y) + h3 H3(y) + h4 H4(y) + ...] / norm,   y = dx / sigma

with G the unit Gaussian and H_n the Hermite polynomials normalized as
``He_n(y)/sqrt(n!)`` (probabilists' Hermite polynomials, orthonormal with
respect to the unit Gaussian; see :func:`_hermite`).  It is integrated over
each sample and normalized to unit sum.

The center convention.  Arc lines are centered by fitting pixel-integrated
Gaussians (:func:`~prismatic.wavecal.find_lines`), and those centers set the
wavelength scale.  An asymmetric profile has no unique center, so the LSF is
built to agree with that convention: h1 is not free but set so that the same
Gaussian fit to the LSF, weighted as for a bright (Poisson-limited) arc line,
gives a center of exactly zero.  h2 is fixed at 0 (it is degenerate with
sigma).  The wavelengths are therefore never changed by the LSF, and a model
convolved with the LSF lands where the arc lines say it should.

sigma and h3..hN vary smoothly with position along the spectrum and with the
aperture; each is a product of Legendre polynomials in the two.  The fit is
two steps: each bright, isolated arc line is fitted on its own (center fixed
at its Gaussian center), then smooth surfaces are fitted to the per-line
values with outlier clipping.  The Hermite order is chosen by BIC unless
given.

Examples
--------
>>> from prismatic.wavecal import fit_lsf
>>> lsf = fit_lsf(arc_spectra)              # one 1D arc, or several apertures  # doctest: +SKIP
>>> k = lsf.kernel(1000.0, aperture=3)      # pixel-integrated, sums to 1       # doctest: +SKIP
>>> lsf.fwhm(1000.0, 3); lsf.params(1000.0, 3)                                  # doctest: +SKIP
"""

import numpy as np
from numpy.polynomial import legendre as L
from scipy.optimize import least_squares
from scipy.special import eval_hermite, factorial

__all__ = ['GaussHermiteLSF', 'fit_lsf', 'gh_profile', 'gaussian_center']

_SUB = (np.arange(10) + 0.5)/10 - 0.5          # sub-sample offsets for pixel integration


def _hermite(n, y):
    """Normalized probabilists' Hermite polynomial of order n.

    Computed as ``H_n(y/sqrt(2))/sqrt(2**n n!)`` with H_n the physicists'
    Hermite polynomial, which equals ``He_n(y)/sqrt(n!)``.  These are
    orthonormal under the unit Gaussian, so a term ``h_n He_n/sqrt(n!)`` with
    n >= 2 leaves the area and the first moment of the profile unchanged.
    Note that this is not the normalization of van der Marel & Franx (1993),
    whose polynomials are orthogonal under the squared Gaussian; fitted h3
    and h4 are therefore not on their scale.

    Parameters
    ----------
    n : int
        Order.
    y : array_like
        Argument (offset in units of sigma).

    Returns
    -------
    h : ndarray
        The polynomial at `y`.
    """
    return eval_hermite(n, y/np.sqrt(2.0))/np.sqrt(2.0**n*factorial(n))


def gh_profile(dx, sigma, h, pixel=True):
    """Gauss-Hermite profile at offsets dx (samples).

    Parameters
    ----------
    dx : array_like
        Offsets from the line center, in samples.
    sigma : float
        Gaussian sigma, in samples.
    h : dict
        ``{n: h_n}`` Hermite coefficients of any orders.  h1 is used as given
        (no centering is done here).
    pixel : bool, optional
        If True (default), integrate over unit samples centered on `dx`
        (by averaging 10 sub-samples); otherwise evaluate at `dx`.

    Returns
    -------
    profile : ndarray
        Profile values, same shape as `dx`.  The result is NOT normalized.
    """
    dx = np.asarray(dx, float)
    xx = dx[..., None] + _SUB if pixel else dx[..., None]
    y = xx/sigma
    g = np.exp(-0.5*y*y)/(np.sqrt(2*np.pi)*sigma)
    poly = np.ones_like(y)
    for n, hn in h.items():
        if hn != 0:
            poly = poly + hn*_hermite(n, y)
    return np.mean(g*poly, axis=-1)


def gaussian_center(sigma, h, phases=(0.0, 0.2, 0.4, -0.2, -0.4)):
    """Center that `find_lines` gives for a bright line with this profile.

    Uses the same pixel-integrated Gaussian fit, window and Poisson weights as
    :func:`~prismatic.wavecal.lines.gauss_centroid`, averaged over sub-pixel
    phases.

    Parameters
    ----------
    sigma : float
        Gaussian sigma of the profile, in samples.
    h : dict
        ``{n: h_n}`` Hermite coefficients.
    phases : sequence of float, optional
        Sub-pixel offsets of the line at which the fit is done.  Default is
        (0.0, 0.2, 0.4, -0.2, -0.4).

    Returns
    -------
    center : float
        Mean fitted center minus the true center, in samples; 0.0 if the
        fit failed at every phase.
    """
    from .lines import gauss_centroid, rough_fwhm
    hw = int(np.ceil(8*sigma)) + 4
    x = np.arange(-hw, hw + 1, dtype=float)
    out = []
    for ph in phases:
        y = gh_profile(x - ph, sigma, h)
        y = y/y.max()
        c = int(np.argmax(y))
        fw = max(rough_fwhm(y, c), 1.0)
        # weights of a bright arc line: Poisson errors from the line itself
        # over a faint background
        r = gauss_centroid(y, np.sqrt(np.clip(y, 0, None) + 1e-3), c, fw)
        if r is None:
            # the fit can fail for extreme trial profiles (e.g. while h1 is
            # being solved for); that phase is left out
            continue
        out.append(r.x[1] - hw - ph)
    # no phase could be fitted: no measurable shift
    return float(np.mean(out)) if out else 0.0


def _tie_h1(sigma, h, iters=3):
    """h1 such that the Gaussian-fit center of the profile is zero.

    Found by a secant step from h1 = 0 followed by up to ``iters - 1``
    Newton-like corrections with the same slope.

    Parameters
    ----------
    sigma : float
        Gaussian sigma, in samples.
    h : dict
        ``{n: h_n}`` Hermite coefficients (any h1 given is ignored).
    iters : int, optional
        Maximum number of evaluations of the slope-based update.  Default is 3.

    Returns
    -------
    h1 : float
        The tied h1; 0.0 if there are no odd orders above 1.
    """
    hh = dict(h)
    hh[1] = 0.0
    if not any(hh.get(n, 0) for n in hh if n % 2 == 1 and n > 1):
        return 0.0
    c0 = gaussian_center(sigma, hh)
    eps = 0.01
    hh[1] = eps
    slope = (gaussian_center(sigma, hh) - c0)/eps
    h1 = -c0/slope
    for _ in range(iters - 1):
        hh[1] = h1
        c = gaussian_center(sigma, hh)
        if abs(c) < 1e-5:
            break
        h1 -= c/slope
    return float(h1)


class _H1Table:
    """Linear h1 constraint coefficients as a function of sigma.

    Used in the per-line fits, where calling :func:`_tie_h1` at every
    evaluation is too slow.  For each odd order n > 1 the coefficient
    ``c_n(sigma) = -dC/dh_n / dC/dh1`` (C the Gaussian-fit center) is tabulated
    on a logarithmic sigma grid, so that ``h1 ~ sum_n c_n(sigma) h_n``.

    Parameters
    ----------
    orders : sequence of int
        Hermite orders of the fit; only odd orders above 1 are used.
    smin, smax : float, optional
        Range of sigma (samples) of the table.  Defaults are 0.4 and 12.0.

    Attributes
    ----------
    orders : list of int
        The odd orders above 1.
    sig : ndarray
        The 18 sigma grid points.
    coef : dict
        ``{n: ndarray}`` coefficient c_n at each grid point.
    """

    def __init__(self, orders, smin=0.4, smax=12.0):
        """Build the table; see the class docstring.

        Parameters
        ----------
        orders, smin, smax
            See the class docstring.
        """
        self.orders = [n for n in orders if n % 2 == 1 and n > 1]
        self.sig = np.geomspace(smin, smax, 18)
        self.coef = {}
        for n in self.orders:
            c = []
            for s in self.sig:
                c1 = gaussian_center(s, {1: 0.01})/0.01
                cn = gaussian_center(s, {n: 0.01})/0.01
                c.append(-cn/c1)
            self.coef[n] = np.array(c)

    def __call__(self, sigma, h):
        """Linear estimate of the tied h1.

        Parameters
        ----------
        sigma : float
            Gaussian sigma; clipped to the table's range.
        h : dict
            ``{n: h_n}`` Hermite coefficients.

        Returns
        -------
        h1 : float
            ``sum_n c_n(sigma) h_n``, interpolated in log sigma.
        """
        ls = np.log(np.clip(sigma, self.sig[0], self.sig[-1]))
        return sum(h.get(n, 0.0)*np.interp(ls, np.log(self.sig), self.coef[n]) for n in self.orders)


class GaussHermiteLSF:
    """Smoothly varying Gauss-Hermite LSF.

    Parameters are Legendre surfaces in t (position along the spectrum,
    mapped from [0, npix-1] to [-1, 1]) and a (aperture index, mapped from
    [0, naper-1] to [-1, 1]).  Positions are in samples of the extracted
    spectrum (``Spectrum.s`` for Prismatic spectra).

    Parameters
    ----------
    horder : int
        Highest Hermite order (0 for a pure Gaussian).
    coeffs : dict
        Legendre coefficient arrays, shape (deg_t + 1, deg_a + 1), keyed by
        ``'sigma'``, ``'h1'``, ``'h3'``, ...
    npix : int
        Number of samples of the spectra.
    naper : int, optional
        Number of apertures.  Default is 1.
    meta : dict, optional
        Fit information (number of lines, degrees, BIC, ...).

    Attributes
    ----------
    horder : int
        Highest Hermite order.
    coeffs : dict
        Legendre coefficients of each parameter, as float arrays.
    npix, naper : int
        Size of the position and aperture ranges.
    meta : dict
        Fit information.
    """

    def __init__(self, horder, coeffs, npix, naper=1, meta=None):
        """Store the model; see the class docstring.

        Parameters
        ----------
        horder, coeffs, npix, naper, meta
            See the class docstring.
        """
        self.horder = int(horder)
        self.coeffs = {k: np.asarray(v, float) for k, v in coeffs.items()}   # 'sigma', 'h1', 'h3', ...
        self.npix = int(npix)
        self.naper = int(naper)
        self.meta = meta or {}

    @property
    def orders(self):
        """Hermite orders 3..horder that are fitted (h1 is tied and h2 = 0).

        Returns
        -------
        orders : list of int
            The orders; empty for horder < 3.
        """
        return [n for n in range(3, self.horder + 1)]

    def _ta(self, s, aperture):
        """Map position and aperture index to the Legendre variables.

        Parameters
        ----------
        s : array_like
            Position along the spectrum, in samples.
        aperture : float or array_like
            Aperture index.

        Returns
        -------
        t, a : ndarray
            Scaled position and aperture, each in [-1, 1] over the model's range
            (a is 0 when there is only one aperture).
        """
        t = 2*np.asarray(s, float)/max(self.npix - 1, 1) - 1
        a = np.zeros_like(t) + (0.0 if self.naper < 2 else 2*np.asarray(aperture, float)/(self.naper - 1) - 1)
        return t, a

    def params(self, s, aperture=0):
        """Profile parameters at position s.

        Parameters
        ----------
        s : float or array_like
            Position along the spectrum, in samples.
        aperture : float or array_like, optional
            Aperture index.  Default is 0.

        Returns
        -------
        sigma : float or ndarray
            Gaussian sigma, in samples.
        h : dict
            ``{n: h_n}`` with h1 included (the tied value) and n = 3..horder;
            h2 = 0 is not listed.
        """
        t, a = self._ta(s, aperture)
        out = {}
        for k, c in self.coeffs.items():
            out[k] = L.legval2d(t, a, c)
        sig = out.pop('sigma')
        h = {1: out.pop('h1', 0.0)}
        for n in self.orders:
            h[n] = out.get('h{:d}'.format(n), 0.0)
        return sig, h

    def kernel(self, s, aperture=0, nhalf=None):
        """Pixel-integrated LSF at position s, normalized to unit sum.

        Parameters
        ----------
        s : float
            Position along the spectrum, in samples.
        aperture : float, optional
            Aperture index.  Default is 0.
        nhalf : int, optional
            Half-width of the kernel in samples.  Default is ``ceil(5 sigma)``.

        Returns
        -------
        offsets : ndarray
            Sample offsets -nhalf..nhalf.
        kernel : ndarray
            LSF values at the offsets, summing to 1.
        """
        sig, h = self.params(s, aperture)
        sig, h = float(sig), {n: float(v) for n, v in h.items()}
        if nhalf is None:
            nhalf = int(np.ceil(5*sig))
        dx = np.arange(-nhalf, nhalf + 1, dtype=float)
        k = gh_profile(dx, sig, h)
        return dx, k/np.sum(k)

    def fwhm(self, s, aperture=0):
        """FWHM in samples of the (unintegrated) profile.

        Parameters
        ----------
        s : float or array_like
            Position(s) along the spectrum, in samples.
        aperture : float, optional
            Aperture index.  Default is 0.

        Returns
        -------
        fwhm : float or ndarray
            Full width at half maximum, measured on a grid of 1601 points over
            +-4 sigma; a float if one position is given.
        """
        s = np.atleast_1d(np.asarray(s, float))
        out = []
        for si in s:
            sig, h = self.params(si, aperture)
            sig, h = float(sig), {n: float(v) for n, v in h.items()}
            x = np.linspace(-4*sig, 4*sig, 1601)
            y = gh_profile(x, sig, h, pixel=False)
            m = y >= 0.5*y.max()
            out.append(x[m][-1] - x[m][0])
        out = np.array(out)
        return out if out.size > 1 else float(out[0])

    def resolution(self, s, wavelength, aperture=0):
        """Resolving power lambda/FWHM given a wavelength function of s.

        Parameters
        ----------
        s : array_like
            Position(s) along the spectrum, in samples.
        wavelength : callable
            Wavelength as a function of s, e.g. a WavelengthSolution.
        aperture : float, optional
            Aperture index.  Default is 0.

        Returns
        -------
        R : float or ndarray
            Resolving power; the dispersion is the wavelength difference over one
            sample centered on s.
        """
        s = np.asarray(s, float)
        lam = np.asarray(wavelength(s), float)
        disp = np.abs(np.asarray(wavelength(s + 0.5), float) - np.asarray(wavelength(s - 0.5), float))
        return lam/(self.fwhm(s, aperture)*disp)

    # ------------------------------------------------------------------ io
    def to_dict(self):
        """Plain-Python (JSON-ready) form of the model.

        Returns
        -------
        d : dict
            Type, orders, sizes, center convention, coefficients as lists, and
            the scalar, list or dict entries of `meta`.
        """
        return {'type': 'gauss-hermite', 'horder': self.horder, 'npix': self.npix,
                'naper': self.naper, 'center': 'gaussian-fit center = 0 (h1 tied), h2 = 0',
                'coeffs': {k: v.tolist() for k, v in self.coeffs.items()},
                'meta': {k: v for k, v in self.meta.items() if np.isscalar(v) or isinstance(v, (list, dict))}}

    @classmethod
    def from_dict(cls, d):
        """Build a model from the output of :meth:`to_dict`.

        Parameters
        ----------
        d : dict
            Dictionary with ``'horder'``, ``'coeffs'``, ``'npix'`` and, optionally,
            ``'naper'`` and ``'meta'``.

        Returns
        -------
        lsf : GaussHermiteLSF
            The model.
        """
        return cls(d['horder'], d['coeffs'], d['npix'], d.get('naper', 1), d.get('meta'))

    def write(self, path, overwrite=True):
        """Write the model to a FITS file.

        The primary header has the type, order and sizes; one image extension
        per parameter holds its Legendre coefficients; a ``MODEL`` table holds
        the :meth:`to_dict` form as a JSON string (this is what :meth:`read` uses).

        Parameters
        ----------
        path : str
            Output file name.
        overwrite : bool, optional
            Overwrite an existing file.  Default is True.
        """
        import json
        from astropy.io import fits
        h = fits.PrimaryHDU()
        h.header['LSFTYPE'] = 'GAUSS-HERMITE'
        h.header['HORDER'] = self.horder
        h.header['NPIX'] = self.npix
        h.header['NAPER'] = self.naper
        h.header['Center'] = 'Gaussian-fit center zero (h1 tied); h2 = 0'
        hl = [h]
        for k, c in self.coeffs.items():
            e = fits.ImageHDU(c, name=k.upper())
            e.header['COMMENT'] = 'Legendre coefficients [i_t, i_aperture]'
            hl.append(e)
        hl.append(fits.BinTableHDU.from_columns(
            [fits.Column(name='JSON', format='{:d}A'.format(len(json.dumps(self.to_dict()))),
                         array=[json.dumps(self.to_dict())])], name='MODEL'))
        fits.HDUList(hl).writeto(path, overwrite=overwrite)

    @classmethod
    def read(cls, path):
        """Read a model written by :meth:`write`.

        Parameters
        ----------
        path : str
            FITS file name.

        Returns
        -------
        lsf : GaussHermiteLSF
            The model.
        """
        import json
        from astropy.io import fits
        with fits.open(path) as hl:
            return cls.from_dict(json.loads(hl['MODEL'].data['JSON'][0]))

    def __repr__(self):
        """Short description with the order and sizes.

        Returns
        -------
        text : str
            Representation string.
        """
        return 'GaussHermiteLSF(horder={:d}, npix={:d}, naper={:d})'.format(self.horder, self.npix, self.naper)


# --------------------------------------------------------------------- fitting
def _select_lines(flux, err, lines, nmax=60, snrmin=20.0, iso=3.0):
    """Bright, isolated, unblended lines for the LSF fit.

    Lines are taken in order of decreasing S/N.  A line is dropped if it is
    flagged as a blend, if its FWHM differs by more than 15% from the local
    median, if another line with more than 3% of its flux lies within
    ``iso*FWHM``, or if it is within 2.5 FWHM of an end.

    Parameters
    ----------
    flux : ndarray
        Spectrum (only its length is used).
    err : ndarray
        Errors (not used).
    lines : astropy.table.Table or None
        Output of :func:`~prismatic.wavecal.find_lines`.  Positions are
        taken from the ``pixel`` column (sample index) if present, else ``x``.
    nmax : int, optional
        Maximum number of lines.  Default is 60.
    snrmin : float, optional
        Minimum S/N.  Default is 20.0.
    iso : float, optional
        Isolation radius in units of the FWHM.  Default is 3.0.

    Returns
    -------
    selected : list of tuple
        ``(pixel, snr)`` of the kept lines, sorted by index.
    fwhm : float
        Typical line FWHM in samples.

    Notes
    -----
    If `lines` is None or empty, ``selected`` is empty and ``fwhm`` is NaN.
    """
    if lines is None or len(lines) == 0:
        return [], np.nan
    px = np.asarray(lines['pixel'] if 'pixel' in lines.colnames else lines['x'], float)
    fw = float(lines.meta.get('fwhm', np.median(lines['fwhm'])))
    snr = np.asarray(lines['snr'], float)
    flx = np.asarray(lines['flux'], float)
    # unresolved blends are wider than the lines around them
    lw = np.asarray(lines['fwhm'], float)
    o = np.argsort(px)
    from scipy.ndimage import median_filter
    wloc = np.empty_like(lw)
    wloc[o] = median_filter(lw[o], size=min(15, max(3, lw.size//3*2+1)), mode='nearest')
    keep = []
    for k in np.argsort(-snr):
        if snr[k] < snrmin or len(keep) >= nmax:
            break
        if lines['blend'][k] or abs(lw[k]/wloc[k] - 1) > 0.15:
            continue
        d = np.abs(px - px[k])
        d[k] = np.inf
        # no other line with more than 3% of its flux within iso*FWHM
        if np.any((d < iso*fw) & (flx > 0.03*flx[k])):
            continue
        if px[k] < 2.5*fw or px[k] > flux.size - 1 - 2.5*fw:
            continue
        keep.append(k)
    return [(px[k], snr[k]) for k in sorted(keep)], fw


def _fit_line(flux, err, x0, fw, orders, h1tab, exact=True):
    """Fit one line with the Gauss-Hermite profile, optionally with exact h1.

    Calls :func:`_fit_line1`.  With ``exact=True`` the linear h1 tie of
    `h1tab` is corrected to the exact one (:func:`_tie_h1`) for the fitted
    profile and the line is refitted once.

    Parameters
    ----------
    flux, err : ndarray
        Spectrum and its errors.
    x0 : float
        Line center (sample index), held fixed.
    fw : float
        Typical FWHM in samples; sets the window and starting sigma.
    orders : list of int
        Free Hermite orders (3 and up).
    h1tab : _H1Table or None
        Linear h1 tie; None means h1 = 0.
    exact : bool, optional
        Apply the exact h1 correction.  Default is True.

    Returns
    -------
    result : tuple or None
        As :func:`_fit_line1`; the first fit is returned if the refit fails.
    """
    r = _fit_line1(flux, err, x0, fw, orders, h1tab)
    if r is None or not exact or h1tab is None:
        return r
    p = r[0]
    h = {n: p[4 + j] for j, n in enumerate(orders)}
    off = _tie_h1(p[3], h) - h1tab(p[3], h)
    r2 = _fit_line1(flux, err, x0, fw, orders, h1tab, h1_offset=off, p0=p)
    return r2 if r2 is not None else r


def _fit_line1(flux, err, x0, fw, orders, h1tab, h1_offset=0.0, p0=None):
    """Fit one line: amplitude, linear background, sigma and h_n.

    The center is fixed at `x0` and h1 is tied through `h1tab`.  The window is
    +-(ceil(2 fw) + 2) samples.

    Parameters
    ----------
    flux, err : ndarray
        Spectrum and its errors; samples with non-finite or non-positive
        errors are skipped.
    x0 : float
        Line center (sample index).
    fw : float
        Typical FWHM in samples.
    orders : list of int
        Free Hermite orders (3 and up).
    h1tab : _H1Table or None
        Linear h1 tie; None means h1 = 0.
    h1_offset : float, optional
        Constant added to the tied h1.  Default is 0.0.
    p0 : sequence of float, optional
        Starting parameters (amp, b0, b1, sigma, h_n...).

    Returns
    -------
    result : tuple or None
        ``(params, errors, chi2, npts)``, or None if there are too few
        samples or the fit fails.
    """
    hw = int(np.ceil(2.0*fw)) + 2
    c = int(round(x0))
    lo, hi = max(c - hw, 0), min(c + hw + 1, flux.size)
    i = np.arange(lo, hi, dtype=float)
    y = flux[lo:hi]
    e = err[lo:hi]
    ok = np.isfinite(y) & np.isfinite(e) & (e > 0)
    if ok.sum() < 5 + len(orders):
        return None
    i, y, e = i[ok], y[ok], e[ok]
    dx = i - x0
    sig0 = fw/2.3548

    def model(p):
        """Line model for parameters p = (amp, b0, b1, sigma, h_n...)."""
        amp, b0, b1, sig = p[:4]
        h = {n: p[4 + j] for j, n in enumerate(orders)}
        h[1] = h1tab(sig, h) + h1_offset if h1tab is not None else 0.0
        return amp*gh_profile(dx, sig, h) + b0 + b1*dx

    if p0 is None:
        p0 = [max(np.sum(y - np.min(y)), 1e-3), float(np.min(y)), 0.0, sig0] + [0.0]*len(orders)
    p0 = list(p0)
    lob = [0, -np.inf, -np.inf, 0.3*sig0] + [-0.5]*len(orders)
    hib = [np.inf, np.inf, np.inf, 3*sig0] + [0.5]*len(orders)
    try:
        r = least_squares(lambda p: (model(p) - y)/e, p0, bounds=(lob, hib),
                          x_scale=[p0[0], max(np.std(y), 1.0), max(np.std(y), 1.0)/hw, 0.1*sig0]
                          + [0.02]*len(orders))
    except Exception:
        return None
    if not r.success:
        return None
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac)
        pe = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        return None
    chi2 = float(np.sum(r.fun**2))
    return r.x, pe, chi2, len(y)


def _surface(t, a, v, w, dt, da, nclip=3, clip=4.0):
    """Weighted Legendre surface v(t, a) with iterative clipping.

    Parameters
    ----------
    t, a : ndarray
        Scaled position and aperture of each point, in [-1, 1].
    v : ndarray
        Values to fit.
    w : ndarray
        Weights (inverse variances).
    dt, da : int
        Degrees in t and a.
    nclip : int, optional
        Number of clipping iterations.  Default is 3.
    clip : float, optional
        Clipping threshold, in robust sigma (at least 1).  Default is 4.0.

    Returns
    -------
    coeffs : ndarray
        Legendre coefficients, shape (dt + 1, da + 1).
    nused : int
        Number of points kept.
    """
    good = np.isfinite(v) & np.isfinite(w) & (w > 0)
    c = None
    for _ in range(nclip + 1):
        V = L.legvander2d(t[good], a[good], [dt, da])
        sw = np.sqrt(w[good])
        c, *_ = np.linalg.lstsq(V*sw[:, None], v[good]*sw, rcond=None)
        res = (v - L.legvander2d(t, a, [dt, da]) @ c)*np.sqrt(np.where(w > 0, w, 0))
        s = 1.4826*np.median(np.abs(res[good])) or 1.0
        new = np.isfinite(v) & (w > 0) & (np.abs(res) < clip*max(s, 1.0))
        if new.sum() == good.sum() or new.sum() < V.shape[1] + 2:
            break
        good = new
    return c.reshape(dt + 1, da + 1), int(good.sum())


def fit_lsf(spectra, err=None, lines=None, horder='auto', deg_s=2, deg_a=None, snrmin=20.0,
            nmax=60, log=None, name='lsf'):
    """Fit a Gauss-Hermite LSF to arc spectra.

    Parameters
    ----------
    spectra : array_like, list of array_like, Extraction or list of Spectrum
        One 1D spectrum, or one per aperture.  For Spectrum-like objects
        (with ``flux`` and ``err``) the errors are taken from them.
    err : array_like or list of array_like, optional
        Errors of each spectrum; estimated if not given (Poisson-like,
        scaled to the line-free scatter).
    lines : astropy.table.Table or list of Table, optional
        Output of :func:`~prismatic.wavecal.find_lines` for each spectrum
        (found here if not given).
    horder : {'auto', 0} or int, optional
        Highest Hermite order (0 = pure Gaussian, otherwise >= 3).  'auto'
        (default) picks from 0, 4 and 6 by the median per-line BIC.
    deg_s : int, optional
        Degree of the variation along the spectrum.  Default is 2; lowered
        when there are few lines.
    deg_a : int, optional
        Degree of the variation across apertures.  Default is 0 for fewer
        than 4 apertures, 1 for fewer than 20, else 2.
    snrmin : float, optional
        Minimum S/N of the lines used.  Default is 20.0.
    nmax : int, optional
        Maximum number of lines per spectrum (with many apertures, about 400
        lines in all are used).  Default is 60.
    log : object, optional
        Decision log; if given, the result is recorded with ``log.add`` (or a
        warning with ``log.warn``).
    name : str, optional
        Name used in the log.  Default is 'lsf'.

    Returns
    -------
    lsf : GaussHermiteLSF
        The fitted LSF.  With fewer than 3 usable lines it is a constant
        Gaussian from the measured line widths.
    """
    from .lines import find_lines
    fluxes, errs = [], []
    if isinstance(spectra, np.ndarray) and spectra.ndim == 1:
        spectra = [spectra]
        err = None if err is None else [err]
    for k, sp in enumerate(spectra):
        if hasattr(sp, 'flux'):
            f, e = np.asarray(sp.flux, float), np.asarray(sp.err, float)
        else:
            f = np.asarray(sp, float)
            e = None if err is None else np.asarray(err[k], float)
        fluxes.append(f)
        errs.append(e)
    naper = len(fluxes)
    npix = max(f.size for f in fluxes)
    if lines is None:
        lines = [None]*naper
    elif not isinstance(lines, (list, tuple)):
        lines = [lines]
    sel = []
    for k in range(naper):
        f = np.nan_to_num(fluxes[k])
        if lines[k] is None:
            lines[k] = find_lines(f, err=errs[k])
        if errs[k] is None:
            # Poisson-like errors scaled to the line-free scatter
            from .lines import continuum
            q = f - continuum(f)
            d = np.diff(q)
            s0 = 1.4826*np.median(np.abs(d - np.median(d)))/np.sqrt(2)
            # read-noise-like floor plus a Poisson term in units where the
            # continuum's variance is s0**2
            gain = max(np.median(np.clip(f, 1e-9, None)), 1e-9)/max(s0**2, 1e-12)
            errs[k] = np.sqrt(s0**2 + np.clip(q, 0, None)/max(gain, 1e-12))
        # bound the work for many apertures: ~400 lines in all
        nper = nmax if naper == 1 else max(8, min(nmax, 400//naper))
        sl, fw = _select_lines(f, errs[k], lines[k], nmax=nper, snrmin=snrmin)
        sel.extend([(k, x0, snr, fw) for x0, snr in sl])
    if deg_a is None:
        deg_a = 0 if naper < 4 else (1 if naper < 20 else 2)
    def constant_gaussian(nused):
        """Constant Gaussian LSF from the measured line widths, with a warning."""
        fws = [float(t.meta.get('fwhm', np.nan)) for t in lines if t is not None and len(t)]
        fws = [f for f in fws if np.isfinite(f)]
        sig = (np.median(fws) if fws else 2.5)/2.3548
        lsf = GaussHermiteLSF(0, {'sigma': np.array([[sig]]), 'h1': np.array([[0.0]])}, npix, naper,
                              meta={'nlines': int(nused), 'note': 'too few lines: constant Gaussian',
                                    'fwhm_median': float(2.3548*sig)})
        if log is not None:
            log.warn('lsf', name, 'only {:d} usable arc lines: constant Gaussian LSF'.format(int(nused)))
        return lsf

    if len(sel) < 3:
        # too few lines: a constant Gaussian from the measured widths
        return constant_gaussian(len(sel))

    # choose the Hermite order by BIC on a subset of lines
    cands = [0, 4, 6] if horder == 'auto' else [int(horder)]
    tabs = {}
    results = {}
    sub = sel if len(sel) <= 60 else [sel[i] for i in np.linspace(0, len(sel) - 1, 60).astype(int)]
    fits = {}
    for ho in cands:
        orders = list(range(3, ho + 1)) if ho >= 3 else []
        tabs[ho] = _H1Table(orders) if any(n % 2 for n in orders) else None
        if len(cands) == 1:
            continue
        fits[ho] = [_fit_line(fluxes[k], errs[k], x0, fw, orders, tabs[ho]) for k, x0, snr, fw in sub]
    if len(cands) > 1:
        top = max(cands)
        ok = np.array([r is not None for r in fits[top]])
        c2 = np.array([r[2]/r[3] if r is not None else np.inf for r in fits[top]])
        ok &= c2 < max(3*np.median(c2[ok]) if ok.any() else 1, 2.0)
        for ho in cands:
            ok &= np.array([r is not None for r in fits[ho]])
        # per-line BIC, relative to the Gaussian; the median over lines
        # decides, so a few lines with blends or defects cannot
        idx = np.nonzero(ok)[0]
        for ho in cands:
            npar = 4 + (ho - 2 if ho >= 3 else 0)
            b = [fits[ho][i][2] + npar*np.log(fits[ho][i][3]) - (fits[0][i][2] + 4*np.log(fits[0][i][3]))
                 if 0 in fits else fits[ho][i][2] + npar*np.log(fits[ho][i][3]) for i in idx]
            results[ho] = float(np.median(b)) if len(b) else 0.0
    ho = min(results, key=results.get) if results else cands[0]
    orders = list(range(3, ho + 1)) if ho >= 3 else []

    # per-line fits with the chosen order
    rows = []
    for k, x0, snr, fw in sel:
        r = _fit_line(fluxes[k], errs[k], x0, fw, orders, tabs[ho])
        if r is None:
            continue
        p, pe, chi2, npt = r
        rows.append([k, x0, chi2/max(npt - len(p), 1)] + list(p[3:]) + list(pe[3:]))
    if len(rows) < 3:
        # the per-line fits failed for nearly every line
        return constant_gaussian(len(rows))
    rows = np.array(rows)
    # lines the profile cannot fit (unresolved blends, cosmic rays, edges)
    c2 = rows[:, 2]
    rows = rows[c2 < max(3*np.median(c2), 2.0)]
    nl = rows.shape[0]
    if nl < 3:
        return constant_gaussian(nl)
    npar = 1 + len(orders)
    t = 2*rows[:, 1]/max(npix - 1, 1) - 1
    a = np.zeros(nl) if naper < 2 else 2*rows[:, 0]/(naper - 1) - 1
    ds = int(min(deg_s, max(0, nl//(4*(deg_a + 1)) - 1)))
    da = int(min(deg_a, max(0, nl//(4*(ds + 1)) - 1))) if naper > 1 else 0
    coeffs = {}
    names = ['sigma'] + ['h{:d}'.format(n) for n in orders]
    nused = {}
    for j, nm in enumerate(names):
        v = rows[:, 3 + j]
        e = rows[:, 3 + npar + j]
        w = 1.0/np.clip(e, 1e-6, None)**2
        coeffs[nm], nused[nm] = _surface(t, a, v, w, ds, da)
    # h1 surface: exact Gaussian-center zero on a grid, fitted like the rest
    lsf = GaussHermiteLSF(ho, dict(coeffs, h1=np.zeros((ds + 1, da + 1))), npix, naper)
    if any(n % 2 for n in orders):
        tg = np.linspace(-1, 1, max(3*(ds + 1), 7))
        ag = np.linspace(-1, 1, max(3*(da + 1), 1) if naper > 1 else 1)
        T, A = np.meshgrid(tg, ag, indexing='ij')
        T, A = T.ravel(), A.ravel()
        h1 = []
        for ti, ai in zip(T, A):
            s_ = (ti + 1)/2*(npix - 1)
            ap_ = 0 if naper < 2 else (ai + 1)/2*(naper - 1)
            sig, h = lsf.params(s_, ap_)
            h1.append(_tie_h1(float(sig), {n: float(h[n]) for n in orders}))
        V = L.legvander2d(T, A, [ds, da])
        c, *_ = np.linalg.lstsq(V, np.array(h1), rcond=None)
        lsf.coeffs['h1'] = c.reshape(ds + 1, da + 1)
    lsf.meta = {'nlines': int(nl), 'chi2_median': float(np.median(rows[:, 2])),
                'deg_s': ds, 'deg_a': da, 'bic': {str(k): float(v) for k, v in results.items()},
                'fwhm_median': float(lsf.fwhm(0.5*(npix - 1), 0.5*(naper - 1)))}
    if log is not None:
        log.add('lsf', name, 'Gauss-Hermite order {:d}'.format(ho) if ho else 'Gaussian',
                evidence={'nlines': int(nl), 'deg_s': ds, 'deg_a': da,
                          'fwhm_median': lsf.meta['fwhm_median'],
                          'chi2_median': lsf.meta['chi2_median'],
                          'bic': lsf.meta['bic']},
                source='measured' if len(cands) == 1 else 'auto')
    return lsf
