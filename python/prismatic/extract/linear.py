"""Front end of the linear extraction: extract(image, apertures, ...).

Boxcar, Horne/Marsh optimal and joint multi-aperture extraction are the
same linear model with different choices::

    | method    | profile                 | weights | apertures       | rejection |
    |-----------|-------------------------|---------|-----------------|-----------|
    | 'boxcar'  | flat inside a window    | uniform | one at a time   | no        |
    | 'optimal' | the aperture's profile  | 1/var   | one at a time   | yes       |
    | 'joint'   | the aperture's profile  | 1/var   | overlaps solved | yes       |
    |           |                         |         | together        |           |

A sky (or local background) can be fitted at the same time: a B-spline in
s, the coordinate along lines of constant wavelength, times Legendre
polynomials in u (Kelson 2003), on the aperture's footprint (plus `skypad`
pixels on each side).
"""

import numpy as np

from ..aperture import Aperture, ApertureSet, BoxcarProfile
from .design import flux_component, sky_component, sky_spectrum
from .solve import solve

__all__ = ['extract', 'Spectrum', 'Extraction', 'estimate_errors']

# mask bits
NODATA = 1      # no good pixels: flux undefined
PARTIAL = 2     # less than half of the profile on good pixels
REJECTED = 4    # some pixels rejected as outliers


class Spectrum:
    """One extracted spectrum.

    Parameters
    ----------
    id : object
        Aperture id.
    s : ndarray
        Sample centers along the trace (pixels).
    flux : ndarray
        Counts in each sample (NaN where undefined).
    ivar : ndarray
        Inverse variance of `flux` (0 where undefined).
    mask : ndarray of int
        Bit mask: 1 no data, 2 partial coverage, 4 outliers rejected.
    coverage : ndarray
        Fraction of each sample's profile on good pixels.
    sky : ndarray, optional
        Sky surface brightness on the centerline (counts/pixel), if fitted.
    wave : ndarray, optional
        Wavelength at `s`, if the aperture has a wavelength solution.
    meta : dict, optional
        Extra information (e.g. the aperture kind).
    width : ndarray, optional
        Sample widths in s.  Default is 1 for every sample.

    Attributes
    ----------
    id : object
        Aperture id.
    s : ndarray
        Sample centers along the trace (pixels).
    width : ndarray
        Sample widths in s (the sample covers s - width/2 .. s + width/2).
    flux : ndarray
        Counts in each sample.
    ivar : ndarray
        Inverse variance of flux (0 where undefined).
    mask : ndarray of int
        Bit mask (1 no data, 2 partial coverage, 4 outliers rejected).
    coverage : ndarray
        Fraction of each sample's profile on good pixels.
    sky : ndarray or None
        Sky surface brightness on the centerline (counts/pixel), if fitted.
    wave : ndarray or None
        Wavelength at s, if the aperture has a wavelength solution.
    meta : dict
        Extra information.
    """

    def __init__(self, id, s, flux, ivar, mask, coverage, sky=None, wave=None, meta=None,
                 width=None):
        """Store the arrays; see the class docstring.

        Parameters
        ----------
        id, s, flux, ivar, mask, coverage, sky, wave, meta, width
            See the class docstring.
        """
        self.id = id
        self.s = s
        self.width = np.ones_like(s) if width is None else width
        self.flux = flux
        self.ivar = ivar
        self.mask = mask
        self.coverage = coverage
        self.sky = sky
        self.wave = wave
        self.meta = {} if meta is None else meta

    @property
    def err(self):
        """Flux errors.

        Returns
        -------
        err : ndarray
            ``1/sqrt(ivar)``, inf where ivar is 0.
        """
        with np.errstate(divide='ignore'):
            return np.where(self.ivar > 0, 1/np.sqrt(np.where(self.ivar > 0, self.ivar, 1)), np.inf)

    def __len__(self):
        """Number of samples.

        Returns
        -------
        n : int
            Length of `flux`.
        """
        return self.flux.size

    def to_table(self):
        """The spectrum as a table.

        Returns
        -------
        table : astropy.table.Table
            Columns s, width, wave (if set), flux, err, ivar, mask, coverage and
            sky (if set); ``meta['APID']`` is the aperture id as a string.
        """
        from astropy.table import Table
        t = Table()
        t['s'] = self.s
        t['width'] = self.width
        if self.wave is not None:
            t['wave'] = self.wave
        t['flux'] = self.flux
        t['err'] = self.err
        t['ivar'] = self.ivar
        t['mask'] = self.mask
        t['coverage'] = self.coverage
        if self.sky is not None:
            t['sky'] = self.sky
        t.meta['APID'] = str(self.id)
        return t

    def __repr__(self):
        """Short description with the id, length and median S/N.

        Returns
        -------
        text : str
            Representation string.
        """
        good = self.ivar > 0
        snr = np.median(self.flux[good]*np.sqrt(self.ivar[good])) if np.any(good) else 0
        return 'Spectrum(id={!r}, n={:d}, median S/N={:.1f})'.format(self.id, len(self), snr)


class Extraction:
    """Result of :func:`extract`: spectra, model and residual images, diagnostics.

    Indexing and iteration go over the spectra.

    Parameters
    ----------
    spectra : list of Spectrum
        One spectrum per aperture.
    model : ndarray
        Model image (for 'boxcar', the sky model only).
    residual : ndarray
        Image minus model.
    rejected : ndarray of bool
        Pixels rejected as outliers.
    ivar : ndarray
        Inverse-variance image used.
    method : str
        Extraction method.
    settings : dict
        Options the extraction was run with.

    Attributes
    ----------
    spectra, model, residual, rejected, ivar, method, settings
        As the parameters.
    """

    def __init__(self, spectra, model, residual, rejected, ivar, method, settings):
        """Store the results; see the class docstring.

        Parameters
        ----------
        spectra, model, residual, rejected, ivar, method, settings
            See the class docstring.
        """
        self.spectra = spectra
        self.model = model
        self.residual = residual
        self.rejected = rejected
        self.ivar = ivar
        self.method = method
        self.settings = settings
        # design components (joint and optimal extractions), reusable by
        # extract(components=...) for other frames with the same apertures
        self.components = None

    def __len__(self):
        """Number of spectra.

        Returns
        -------
        n : int
            Number of spectra.
        """
        return len(self.spectra)

    def __getitem__(self, i):
        """Spectrum `i`.

        Parameters
        ----------
        i : int or slice
            Index into the spectra.

        Returns
        -------
        spectrum : Spectrum or list of Spectrum
            The selected spectrum (or spectra).
        """
        return self.spectra[i]

    def __iter__(self):
        """Iterate over the spectra.

        Returns
        -------
        it : iterator
            Iterator over the Spectrum objects.
        """
        return iter(self.spectra)

    def chi(self):
        """Residual / sigma image (0 on masked and rejected pixels).

        Returns
        -------
        chi : ndarray
            ``residual*sqrt(ivar)``, zeroed where rejected.
        """
        return self.residual*np.sqrt(self.ivar)*(~self.rejected)

    def flux_array(self):
        """Flux and ivar as 2D arrays, padded with NaN / 0.

        Returns
        -------
        flux : ndarray, shape (naperture, nsample)
            Fluxes; NaN beyond the end of shorter spectra.
        ivar : ndarray, shape (naperture, nsample)
            Inverse variances; 0 beyond the end of shorter spectra.
        """
        n = max(len(s) for s in self.spectra)
        f = np.full((len(self), n), np.nan)
        iv = np.zeros((len(self), n))
        for i, s in enumerate(self.spectra):
            f[i, :len(s)] = s.flux
            iv[i, :len(s)] = s.ivar
        return f, iv

    def write(self, filename, overwrite=False):
        """Write a FITS file: one binary-table HDU per spectrum, plus model and residual.

        The tables are named ``SPEC<id>`` and are followed by the ``MODEL``,
        ``RESID`` and ``REJECTED`` images.

        Parameters
        ----------
        filename : str
            Output file name.
        overwrite : bool, optional
            Overwrite an existing file.  Default is False.
        """
        from astropy.io import fits
        hdus = [fits.PrimaryHDU()]
        hdus[0].header['ORIGIN'] = 'prismatic'
        hdus[0].header['METHOD'] = self.method
        hdus[0].header['NSPEC'] = len(self)
        for sp in self.spectra:
            h = fits.table_to_hdu(sp.to_table())
            h.name = 'SPEC' + str(sp.id)
            hdus.append(h)
        hdus.append(fits.ImageHDU(self.model.astype(np.float32), name='MODEL'))
        hdus.append(fits.ImageHDU(self.residual.astype(np.float32), name='RESID'))
        hdus.append(fits.ImageHDU(self.rejected.astype(np.uint8), name='REJECTED'))
        fits.HDUList(hdus).writeto(filename, overwrite=overwrite)

    def __repr__(self):
        """Short description with the number of spectra and the method.

        Returns
        -------
        text : str
            Representation string.
        """
        return 'Extraction({:d} spectra, method={!r})'.format(len(self), self.method)


def estimate_errors(image, apertures=None, gain=1.0, readnoise=None):
    """Rough error image when none is given: Poisson (with `gain`) plus read noise.

    The read noise, if not given, is estimated robustly (scaled median absolute
    deviation) from the pixels more than 3 pixels outside every aperture, or
    from the whole image if fewer than 100 such pixels remain.

    Parameters
    ----------
    image : 2D array_like
        Image in counts.
    apertures : iterable of Aperture, optional
        Apertures whose pixels are excluded from the read-noise estimate.
    gain : float, optional
        Gain (electrons per count) for the Poisson term.  Default is 1.0.
    readnoise : float, optional
        Read noise in counts.  Estimated if not given.

    Returns
    -------
    err : ndarray
        ``sqrt(max(image, 0)/gain + readnoise**2)``.
    """
    im = np.asarray(image, float)
    if readnoise is None:
        sel = np.ones(im.shape, bool)
        if apertures is not None:
            for ap in apertures:
                sel &= ~ap.mask(im.shape, pad=3.0)
        vals = im[sel] if np.sum(sel) > 100 else im.ravel()
        vals = vals[np.isfinite(vals)]
        med = np.median(vals)
        readnoise = 1.4826*np.median(np.abs(vals-med))
        readnoise = max(readnoise, 1e-6)
    return np.sqrt(np.maximum(im, 0)/gain + readnoise**2)


def _as_apertureset(apertures, shape):
    """Wrap apertures in an ApertureSet.

    Parameters
    ----------
    apertures : ApertureSet, Aperture or iterable of Aperture
        The apertures.
    shape : tuple of int
        Image shape.

    Returns
    -------
    aps : ApertureSet
        `apertures` itself if it already is one.
    """
    if isinstance(apertures, ApertureSet):
        return apertures
    if isinstance(apertures, Aperture):
        return ApertureSet([apertures], shape=shape)
    return ApertureSet(list(apertures), shape=shape)


def extract(image, apertures, err=None, ivar=None, mask=None, method='joint',
            ds=None, order=0, oversample=5, sky=False, skypad=0.0, sky_bkspace=1.0,
            sky_udeg=0, window=None, reject=None, nsigma=5.0, niter=3,
            tile=128, margin=16, maxap=12, components=None, model_error=0.0):
    """Extract spectra from an image.

    Parameters
    ----------
    image : 2D array_like
        The image.
    apertures : ApertureSet, Aperture or list of Aperture
        Apertures to extract.
    err : 2D array_like, optional
        Error image.  Used only if `ivar` is not given.
    ivar : 2D array_like, optional
        Inverse-variance image.  If neither `err` nor `ivar` is given a rough
        error image is made (:func:`estimate_errors`: Poisson with gain 1
        plus a read noise estimated from the pixels between apertures).
    mask : 2D array_like of bool, optional
        True for bad pixels.
    method : {'boxcar', 'optimal', 'joint'}, optional
        Extraction method (see the module docstring).  Default is 'joint'.
    ds : float, optional
        Sample spacing along the trace, in pixels.  Default (None): native
        sampling, one sample per pixel column (or row) the trace crosses.
    order : int, optional
        0: each sample is a box of width ds; 1: hat functions.  Default is 0.
        Ignored for 'boxcar'.
    oversample : int, optional
        Sub-pixels per pixel side when building the model.  Default is 5.
    sky : bool, optional
        Fit a sky / local background with each aperture.  Default is False.
    skypad : float, optional
        Pixels on each side of the aperture used for the sky.  For fiber
        traces with no edges use a few pixels, so the background is measured
        next to the trace.  Default is 0.0.
    sky_bkspace : float, optional
        Knot spacing of the sky B-spline in s (pixels).  Below 1 is fine for
        tilted slits, whose pixels sample s finely.  Default is 1.0.
    sky_udeg : int, optional
        Degree of the sky's variation across the aperture.  Default is 0.
    window : float or tuple of float, optional
        Boxcar window in u, as a half-width or (lower, upper).  Default is the
        aperture's extent (edges, or the profile's extent, e.g. 4 sigma).
        Used only for 'boxcar'.
    reject : bool, optional
        Outlier rejection.  Default is on for 'optimal' and 'joint', off for
        'boxcar'.
    nsigma : float, optional
        Rejection threshold, in sigma.  Default is 5.0.
    niter : int, optional
        Maximum number of rejection iterations.  Default is 3.
    model_error : float, optional
        Fractional error of the profile model, added in quadrature to the
        noise in the outlier test (see :func:`prismatic.extract.solve.solve`).
        Use a few percent when the profile is an approximation (a Gaussian
        for a real star) and the S/N is high.  Default 0.0.
    tile : int, optional
        Solver tile size in samples (see :func:`prismatic.extract.solve.solve`).
        Default is 128.
    margin : int, optional
        Solver tile margin in samples.  Default is 16.
    maxap : int, optional
        Largest number of apertures solved together.  Default is 12.
    components : list, optional
        Design components from an earlier extraction by the same method
        (boxcar, or joint/optimal) with the same apertures, image shape and
        settings (its ``Extraction.components``).  They depend only on the apertures, so
        reusing them skips the most expensive setup step when many frames
        are extracted with the same apertures.  Default None (built here).

    Returns
    -------
    extraction : Extraction
        Spectra, model and residual images, and the settings used.

    Raises
    ------
    ValueError
        If `method` is not one of the three allowed values.
    """
    im = np.asarray(image, float)
    shape = im.shape
    aps = _as_apertureset(apertures, shape)
    if method not in ('boxcar', 'optimal', 'joint'):
        raise ValueError("method must be 'boxcar', 'optimal' or 'joint'")
    if ivar is None:
        if err is None:
            err = estimate_errors(im, aps)
        err = np.asarray(err, float)
        with np.errstate(divide='ignore'):
            ivar = np.where(err > 0, 1/err**2, 0.0)
    ivar = np.where(np.isfinite(ivar) & np.isfinite(im), ivar, 0.0)
    if mask is not None:
        ivar = np.where(mask, 0.0, ivar)
    if reject is None:
        reject = method != 'boxcar'

    if method == 'boxcar':
        return _boxcar(im, ivar, aps, ds=ds, oversample=oversample, window=window,
                       sky=sky, skypad=skypad, sky_bkspace=sky_bkspace,
                       sky_udeg=sky_udeg, tile=tile, margin=margin, maxap=maxap,
                       components=components)

    lengths = {i: ap.length for i, ap in enumerate(aps)}
    if components is not None:
        comps = list(components)
        nexp = len(aps)*(2 if sky else 1)
        if len(comps) != nexp or any(c.aperture >= len(aps) for c in comps) \
                or any(c.info.get('area') for c in comps):
            raise ValueError('components do not match the apertures and settings')
    else:
        comps = []
        for i, ap in enumerate(aps):
            comps.append(flux_component(ap, shape, index=i, ds=ds, order=order,
                                        oversample=oversample))
            if sky:
                comps.append(sky_component(ap, shape, index=i, bkspace=sky_bkspace,
                                           udeg=sky_udeg, pad=skypad))

    res = solve(im, ivar, comps, lengths, joint=(method == 'joint'), weighting='ivar',
                tile=tile, margin=margin, maxap=maxap, reject=reject,
                nsigma=nsigma, niter=niter, model_error=model_error)

    rejected = res['rejected'].reshape(shape)
    spectra = []
    for i, ap in enumerate(aps):
        ci = [j for j, c in enumerate(comps) if c.aperture == i]
        fc = [j for j in ci if comps[j].kind == 'flux'][0]
        c = comps[fc]
        flux = res['x'][fc]
        var = res['var'][fc]
        with np.errstate(divide='ignore', invalid='ignore'):
            iv = np.where(np.isfinite(var) & (var > 0), 1/var, 0.0)
        cov = res['coverage'][fc]
        m = np.zeros(c.n, np.int16)
        m[iv <= 0] |= NODATA
        m[cov < 0.5] |= PARTIAL
        if np.any(rejected):
            nrej = np.bincount(c.cols, weights=(c.vals > 0)*rejected.ravel()[c.rows],
                               minlength=c.n)
            m[nrej > 0] |= REJECTED
        flux = np.where(iv > 0, flux, np.nan)
        skyv = None
        sj = [j for j in ci if comps[j].kind == 'sky']
        if sj:
            skyv = sky_spectrum(comps[sj[0]], res['x'][sj[0]], c.info['s'])
        wave = ap.wavelength(c.info['s']) if ap.wavelength is not None else None
        spectra.append(Spectrum(ap.id, c.info['s'], flux, iv, m, cov, sky=skyv, wave=wave,
                                meta={'kind': ap.kind}, width=c.info['width']))

    model = res['model'].reshape(shape)
    settings = dict(ds=ds, order=order, oversample=oversample, sky=sky, skypad=skypad,
                    sky_bkspace=sky_bkspace, sky_udeg=sky_udeg, reject=reject,
                    nsigma=nsigma, model_error=model_error, tile=tile, margin=margin,
                    maxap=maxap, ntiles=res['ntiles'])
    out = Extraction(spectra, model, im-model, rejected, ivar, method, settings)
    out.components = comps
    return out


def _window(ap, window):
    """Boxcar window (lower, upper) in u for an aperture.

    Parameters
    ----------
    ap : Aperture
        The aperture.
    window : float, tuple of float or None
        Half-width, (lower, upper), or None for the aperture's full extent
        (the widest extent over 9 points along it).

    Returns
    -------
    lower, upper : float
        Window limits in u.
    """
    if window is None:
        lo, hi = ap.extent(np.linspace(0, ap.length, 9))
        return float(np.min(lo)), float(np.max(hi))
    if np.ndim(window) == 0:
        return -float(window), float(window)
    return float(window[0]), float(window[1])


def _boxcar(im, ivar, aps, ds=None, oversample=5, window=None, sky=False, skypad=0.0,
            sky_bkspace=1.0, sky_udeg=0, tile=128, margin=16, maxap=12, components=None):
    """Boxcar extraction: area-weighted sums of the pixels inside a window.

    If sky=True the sky model is first fitted (inverse-variance weighted) to
    the pixels of the sky region that lie outside the window, and subtracted.
    Bad pixels contribute nothing; their share shows up as coverage < 1.

    Parameters
    ----------
    im : ndarray
        Image.
    ivar : ndarray
        Inverse-variance image (0 for bad pixels).
    aps : ApertureSet
        Apertures.
    ds : float, optional
        Sample spacing along the trace.  Default is native sampling.
    oversample : int, optional
        Sub-pixels per pixel side.  Default is 5.
    window : float or tuple of float, optional
        Boxcar window (see :func:`_window`).
    sky : bool, optional
        Fit and subtract a sky.  Default is False.
    skypad : float, optional
        Sky padding on each side of the aperture, in pixels.  Default is 0.0.
    sky_bkspace : float, optional
        Sky B-spline knot spacing.  Default is 1.0.
    sky_udeg : int, optional
        Degree of the sky across the aperture.  Default is 0.
    tile, margin, maxap : int, optional
        Solver tiling for the sky fit.  Defaults are 128, 16 and 12.
    components : list, optional
        The window (area) components of an earlier boxcar extraction with
        the same apertures, shape and settings, to skip building them.

    Returns
    -------
    extraction : Extraction
        The spectra.  Its model is the sky model (zero without sky) and no
        pixels are marked rejected; ``components`` holds the window
        components (``info['area']`` True) for reuse.

    Raises
    ------
    ValueError
        If `components` do not match the apertures.
    """
    shape = im.shape
    good = ivar > 0
    with np.errstate(divide='ignore'):
        var = np.where(good, 1/np.where(good, ivar, 1), 0.0)
    skymodel = np.zeros(shape)
    sky_res = {}
    if sky:
        win_mask = np.zeros(shape, bool)
        wins = [BoxcarProfile(*_window(ap, window)) for ap in aps]
        for ap, w in zip(aps, wins):
            tmp = ap.copy()
            tmp.profile = w
            tmp.lower = tmp.upper = None
            win_mask |= tmp.mask(shape)
        comps, lengths = [], {}
        for i, ap in enumerate(aps):
            comps.append(sky_component(ap, shape, index=i, bkspace=sky_bkspace,
                                       udeg=sky_udeg, pad=skypad))
            lengths[i] = ap.length
        res = solve(im, np.where(win_mask, 0.0, ivar), comps, lengths, joint=True,
                    weighting='ivar', tile=tile, margin=margin, maxap=maxap, reject=True)
        skymodel = res['model'].reshape(shape)
        sky_res = {c.aperture: (c, x) for c, x in zip(comps, res['x'])}
    sub = (im - skymodel).ravel()
    if components is not None:
        wcomps = list(components)
        if len(wcomps) != len(aps) or not all(c.info.get('area') for c in wcomps):
            raise ValueError('components do not match the apertures and settings')
    else:
        wcomps = []
        for i, ap in enumerate(aps):
            c = flux_component(ap, shape, index=i, ds=ds, order=0, oversample=oversample,
                               profile=BoxcarProfile(*_window(ap, window)), area=True)
            c.info['area'] = True
            wcomps.append(c)
    spectra = []
    for i, ap in enumerate(aps):
        c = wcomps[i]
        g = good.ravel()[c.rows]
        flux = np.bincount(c.cols, weights=c.vals*sub[c.rows]*g, minlength=c.n)
        fvar = np.bincount(c.cols, weights=c.vals**2*var.ravel()[c.rows]*g, minlength=c.n)
        tot = np.bincount(c.cols, weights=c.vals, minlength=c.n)
        cov = np.bincount(c.cols, weights=c.vals*g, minlength=c.n)/np.where(tot > 0, tot, 1)
        with np.errstate(divide='ignore'):
            iv = np.where(fvar > 0, 1/np.where(fvar > 0, fvar, 1), 0.0)
        m = np.zeros(c.n, np.int16)
        m[iv <= 0] |= NODATA
        m[cov < 0.5] |= PARTIAL
        skyv = None
        if i in sky_res:
            skyv = sky_spectrum(sky_res[i][0], sky_res[i][1], c.info['s'])
        wave = ap.wavelength(c.info['s']) if ap.wavelength is not None else None
        spectra.append(Spectrum(ap.id, c.info['s'], np.where(iv > 0, flux, np.nan), iv, m,
                                cov, sky=skyv, wave=wave, meta={'kind': ap.kind}, width=c.info['width']))
    settings = dict(ds=ds, order=0, oversample=oversample, sky=sky, skypad=skypad,
                    sky_bkspace=sky_bkspace, sky_udeg=sky_udeg, window=window)
    out = Extraction(spectra, skymodel, im-skymodel, np.zeros(shape, bool), ivar,
                     'boxcar', settings)
    out.components = wcomps
    return out
