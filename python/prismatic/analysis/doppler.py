"""Stellar fits of extracted spectra with Doppler: is it a star, its parameters and velocity.

`Doppler <https://github.com/dnidever/doppler>`_ fits a spectrum with
Cannon models of stellar spectra (3000-18000 A) and returns the radial
velocity, Teff, log g and [Fe/H] with errors.  This module runs it on
Prismatic's wavelength-calibrated spectra and adds one decision Doppler does
not make itself: **does the spectrum look like a star at all?**

The test compares two models of the continuum-normalized spectrum:

- a featureless continuum (flux 1 everywhere), and
- Doppler's best stellar model.

``feature_sigma = sqrt(chi2_flat - chi2_star)`` measures how strongly
stellar lines are detected.  A spectrum is called a star when
``feature_sigma`` is at least `min_sigma` (default 10) and the fit gives a
finite velocity error.  Sky fibers, empty fibers and spectra that are too
faint give no such improvement.

Doppler is an optional dependency: it is imported only when a fit is run.

Examples
--------
::

    from prismatic.analysis import fit_stars
    table = fit_stars(result.calibrated['r1145.fits'], lsf=setup['lsf'],
                      header=frame.header)
    print(table['id', 'is_star', 'vhelio', 'teff', 'logg', 'feh'])
"""

import re
import functools
import numpy as np

__all__ = ['fit_stars', 'barycentric_correction', 'doppler_available']

_NAN = float('nan')

# strong telluric bands (air wavelengths, A): O2 B and A bands, the water
# bands near 7200, 8200 and 9300 A
TELLURIC_BANDS = ((6865.0, 6960.0), (7160.0, 7340.0), (7590.0, 7710.0),
                  (8130.0, 8350.0), (8940.0, 9800.0))


def _bad_sky_and_tellurics(wave, sky, err, air=True, nsig=5.0, grow=2):
    """Samples spoiled by sky-line residuals or strong telluric absorption.

    Parameters
    ----------
    wave : numpy.ndarray
        Wavelengths, A.
    sky : numpy.ndarray or None
        The sky spectrum subtracted from the object (same samples), if
        known.
    err : numpy.ndarray
        Flux errors.
    air : bool, optional
        The wavelengths are in air.  Default True.
    nsig : float, optional
        A sky line is where the sky stands more than `nsig` errors above its
        running median.  Default 5.0.
    grow : int, optional
        Samples masked on either side of each sky-line sample.  Default 2.

    Returns
    -------
    numpy.ndarray of bool
        True where the sample should not be fitted.
    """
    w = np.asarray(wave, float)
    bad = np.zeros(w.size, bool)
    scale = 1.0 if air else 1.000277      # air -> vacuum, near enough here
    for lo, hi in TELLURIC_BANDS:
        bad |= (w >= lo*scale) & (w <= hi*scale)
    if sky is not None:
        from scipy.ndimage import median_filter, maximum_filter1d
        sk = np.nan_to_num(np.asarray(sky, float))
        e = np.asarray(err, float)
        line = (sk - median_filter(sk, size=51, mode='nearest')) > nsig*np.where(np.isfinite(e), e, np.inf)
        if grow > 0:
            line = maximum_filter1d(line.astype(np.uint8), 2*grow + 1) > 0
        bad |= line
    return bad


def doppler_available():
    """Check whether Doppler can be imported.

    Returns
    -------
    bool
        True if ``import doppler`` works.
    """
    try:
        import doppler  # noqa: F401
        return True
    except Exception:
        return False


def _hdr_float(header, keys):
    """First header value among `keys` that converts to float.

    Parameters
    ----------
    header : astropy.io.fits.Header or dict
        The header.
    keys : sequence of str
        Keywords to try, in order.

    Returns
    -------
    float or None
        The value, or None if none is found.
    """
    for k in keys:
        if k in header:
            try:
                return float(header[k])
            except (TypeError, ValueError):
                continue
    return None


def _sexagesimal(value, hours=False):
    """Convert ``'dd:mm:ss.s'`` (or ``'hh:mm:ss'`` with `hours`) to degrees.

    Parameters
    ----------
    value : str or float
        Sexagesimal string or a number in degrees (or hours).
    hours : bool, optional
        The value is in hours of right ascension.  Default False.

    Returns
    -------
    float or None
        Degrees, or None if the value cannot be read.
    """
    try:
        v = float(value)
        return v*15.0 if hours else v
    except (TypeError, ValueError):
        pass
    m = re.match(r'\s*([+-]?)(\d+)[:\s]+(\d+)[:\s]+([\d.]+)', str(value))
    if m is None:
        return None
    sign = -1.0 if m.group(1) == '-' else 1.0
    d = float(m.group(2)) + float(m.group(3))/60.0 + float(m.group(4))/3600.0
    return sign*d*(15.0 if hours else 1.0)


def site_from_name(header):
    """Observatory coordinates from the name of the observatory in a header.

    Uses astropy's site registry (:meth:`astropy.coordinates.EarthLocation.of_site`,
    which knows the major observatories and their common names, e.g. 'CTIO',
    'Cerro Tololo', 'LCO', 'APO', 'KPNO').  The registry is downloaded once
    and cached by astropy; without it (offline, first use) nothing is found.

    Parameters
    ----------
    header : astropy.io.fits.Header or dict
        A frame header; ``OBSERVAT``, ``OBSERVATORY``, ``SITENAME`` and
        ``TELESCOP`` are tried in turn.

    Returns
    -------
    tuple or None
        ``(latitude deg, east longitude deg, altitude m)``, or None if no
        name is recognized.
    """
    for key in ('OBSERVAT', 'OBSERVATORY', 'SITENAME', 'TELESCOP'):
        v = header.get(key) if hasattr(header, 'get') else None
        if v in (None, ''):
            continue
        site = _site_lookup(str(v).strip())
        if site is not None:
            return site
    return None


@functools.lru_cache(maxsize=64)
def _site_lookup(name):
    """Look one observatory name up in astropy's site registry (cached).

    Parameters
    ----------
    name : str
        Observatory name as written in the header.

    Returns
    -------
    tuple or None
        ``(latitude deg, east longitude deg, altitude m)``, or None if the
        name is unknown or the registry cannot be read.
    """
    from astropy.coordinates import EarthLocation
    try:
        loc = EarthLocation.of_site(name)
    except Exception:       # unknown name, or no registry (offline)
        return None
    return (float(loc.lat.deg), float(loc.lon.deg), float(loc.height.to('m').value))


def barycentric_correction(header):
    """Barycentric velocity correction from a frame header.

    The site comes from ``SITELAT``/``SITELONG``/``SITEALT`` (or
    ``LATITUDE``/``LONGITUD``/``ALTITUDE``, or ``OBSGEO-B/L/H``); the
    pointing from ``RA-D``/``DEC-D`` (degrees) or ``RA``/``DEC``
    (sexagesimal hours and degrees, or degrees); the time from ``MJD-OBS``
    or ``MJD``, or ``DATE-OBS``/``UT-DATE`` (plus, if the date has no
    time, ``UT-START``, ``UT-TIME``, ``UT`` or ``TIME-OBS``, as
    ``hh:mm:ss`` or in seconds of the day as Magellan's ``UT-TIME``), moved
    to mid-exposure with ``EXPTIME``.  Without site coordinates, a named
    observatory (``OBSERVAT`` etc.) is looked up in astropy's site registry
    (:func:`site_from_name`).

    Parameters
    ----------
    header : astropy.io.fits.Header or dict
        The raw frame header.

    Returns
    -------
    float or None
        The correction in km/s (add it to the observed velocity), or None
        if the header lacks the site, pointing or time.
    """
    from astropy.coordinates import SkyCoord, EarthLocation
    from astropy.time import Time
    import astropy.units as u
    lat = _hdr_float(header, ('SITELAT', 'LATITUDE', 'OBSGEO-B', 'LAT-OBS'))
    lon = _hdr_float(header, ('SITELONG', 'LONGITUD', 'OBSGEO-L', 'LONG-OBS'))
    alt = _hdr_float(header, ('SITEALT', 'ALTITUDE', 'OBSGEO-H', 'ALT-OBS')) or 0.0
    if lat is None or lon is None:
        site = site_from_name(header)
        if site is None:
            return None
        lat, lon, alt = site
    ra = _hdr_float(header, ('RA-D', 'RA_DEG', 'RADEG'))
    dec = _hdr_float(header, ('DEC-D', 'DEC_DEG', 'DECDEG'))
    if ra is None and 'RA' in header:
        ra = _sexagesimal(header['RA'], hours=isinstance(header['RA'], str))
    if dec is None and 'DEC' in header:
        dec = _sexagesimal(header['DEC'])
    if ra is None or dec is None:
        return None
    mjd = _hdr_float(header, ('MJD-OBS', 'MJD'))
    try:
        if mjd is not None:
            t = Time(mjd, format='mjd', scale='utc')
        else:
            date = next((str(header[k]) for k in ('DATE-OBS', 'DATE_OBS', 'UT-DATE', 'UTDATE')
                         if k in header and header[k] not in (None, '')), '')
            if not date:
                return None
            if 'T' not in date:
                ut = next((header[k] for k in ('UT-START', 'UTSTART', 'UT-TIME', 'UT', 'TIME-OBS')
                           if k in header and header[k] not in (None, '')), None)
                if ut is None:
                    return None
                if isinstance(ut, (int, float)) and not isinstance(ut, bool):
                    # seconds of the day (Magellan UT-TIME)
                    sec = float(ut)
                    ut = '{:02d}:{:02d}:{:06.3f}'.format(int(sec//3600), int(sec % 3600//60), sec % 60)
                date = '{:s}T{:s}'.format(date.strip(), str(ut).strip())
            t = Time(date, format='isot', scale='utc')
    except ValueError:
        return None
    exptime = _hdr_float(header, ('EXPTIME', 'EXPOSURE', 'ITIME'))
    if exptime:
        t = t + 0.5*exptime*u.s
    loc = EarthLocation.from_geodetic(lon=lon*u.deg, lat=lat*u.deg, height=alt*u.m)
    sc = SkyCoord(ra=ra*u.deg, dec=dec*u.deg)
    v = sc.radial_velocity_correction(kind='barycentric', obstime=t, location=loc)
    return float(v.to(u.km/u.s).value)


def _lsf_sigma_coefs(spec, lsf, index, deg=2):
    """Gaussian sigma of the LSF in Angstroms as a polynomial in wavelength.

    The Gauss-Hermite LSF is replaced by the Gaussian with the same FWHM,
    converted to Angstroms with the local dispersion.

    Parameters
    ----------
    spec : Spectrum
        A wavelength-calibrated spectrum.
    lsf : LSF or None
        Prismatic's LSF of the setup (:func:`prismatic.wavecal.fit_lsf`).
        If None, a sigma of 1 sample is assumed.
    index : int
        Aperture index of `spec` in the LSF.
    deg : int, optional
        Polynomial degree.  Default 2.

    Returns
    -------
    coefs : numpy.ndarray
        Coefficients from the constant term up (Doppler's ``lsfpars``
        convention with ``lsfxtype='Wave'``).
    source : str
        ``'lsf'`` or ``'default'``.
    """
    s = np.asarray(spec.s, float)
    w = np.asarray(spec.wave, float)
    disp = np.abs(np.gradient(w)/np.gradient(s))
    ss = np.linspace(s.min(), s.max(), 15)
    src = 'default'
    sig_pix = np.ones_like(ss)
    if lsf is not None:
        try:
            sig_pix = np.atleast_1d(lsf.fwhm(ss, aperture=index))/2.3548
            src = 'lsf'
        except Exception:
            sig_pix = np.ones_like(ss)
    sig_a = sig_pix*np.interp(ss, s, disp)
    ws = np.interp(ss, s, w)
    c = np.polyfit(ws, sig_a, min(deg, len(ss) - 1))
    return c[::-1], src


def _feature_sigma(specm, model):
    """How strongly the best stellar model beats a featureless continuum.

    Parameters
    ----------
    specm : doppler.Spec1D
        The normalized observed spectrum as Doppler used it (outliers
        masked).
    model : doppler.Spec1D
        Doppler's best-fitting model spectrum.

    Returns
    -------
    sigma : float
        ``sqrt(max(chi2_flat - chi2_model, 0))``.
    chi2_model : float
        Reduced chi-square of the stellar model.
    chi2_flat : float
        Reduced chi-square of a flat continuum at 1.
    """
    f = np.asarray(specm.flux, float).ravel()
    e = np.asarray(specm.err, float).ravel()
    m = np.asarray(model.flux, float).ravel()
    good = np.isfinite(f) & np.isfinite(e) & (e > 0) & np.isfinite(m)
    if getattr(specm, 'mask', None) is not None:
        good &= ~np.asarray(specm.mask, bool).ravel()
    n = int(good.sum())
    if n < 10:
        return _NAN, _NAN, _NAN
    c2m = float(np.sum(((f[good] - m[good])/e[good])**2))
    c2f = float(np.sum(((f[good] - 1.0)/e[good])**2))
    return float(np.sqrt(max(c2f - c2m, 0.0))), c2m/n, c2f/n


def _degrade(wave, flux, err, mask, lsfpars, factor):
    """Lower the resolution of a spectrum by a factor, for Doppler's models.

    Doppler needs at least ~3 model pixels per FWHM of the observed line
    spread function; a high-resolution spectrograph (Magellan MIKE,
    R ~ 25,000 and more) is sharper than its model grids.  The spectrum is
    smoothed with a Gaussian that widens its FWHM by `factor` (a
    normalized convolution, so masked pixels neither enter nor spread),
    binned by ``floor(factor)`` pixels so the samples stay nearly
    independent, and its LSF widened to match.

    Parameters
    ----------
    wave, flux, err : numpy.ndarray
        The spectrum, sorted by wavelength.
    mask : numpy.ndarray of bool
        True for bad pixels.
    lsfpars : numpy.ndarray
        Gaussian sigma (Angstroms) as a polynomial in wavelength, constant
        term first.
    factor : float
        How much wider the FWHM becomes (> 1).

    Returns
    -------
    wave, flux, err, mask, lsfpars : numpy.ndarray
        The degraded spectrum and its LSF coefficients.

    Notes
    -----
    Smoothing correlates neighboring samples even after the binning, so
    the errors (propagated exactly through the smoothing, then combined as
    if independent in the binning) are somewhat too small.
    """
    from scipy.ndimage import convolve1d
    wave, flux, err = (np.asarray(a, float) for a in (wave, flux, err))
    good = (~np.asarray(mask, bool)) & np.isfinite(flux) & np.isfinite(err) & (err > 0) & (err < 1e29)
    disp = np.abs(np.gradient(wave))
    sig_pix = np.median(np.polyval(np.asarray(lsfpars)[::-1], wave)/np.maximum(disp, 1e-12))
    sig_add = sig_pix*np.sqrt(max(factor**2 - 1.0, 0.0))
    if not sig_add > 0.05:
        return wave, flux, err, np.asarray(mask, bool), np.asarray(lsfpars)
    half = int(np.ceil(4*sig_add))
    k = np.exp(-0.5*(np.arange(-half, half+1)/sig_add)**2)
    k /= k.sum()
    w = good.astype(float)
    den = convolve1d(w, k, mode='nearest')
    fs = convolve1d(np.where(good, flux, 0.0)*w, k, mode='nearest')/np.maximum(den, 1e-12)
    es = np.sqrt(convolve1d(np.where(good, err, 0.0)**2*w, k**2, mode='nearest'))/np.maximum(den, 1e-12)
    nb = max(1, int(np.floor(factor)))
    n = (wave.size//nb)*nb

    def binned(a):
        """Mean over bins of `nb` samples."""
        return a[:n].reshape(-1, nb).mean(axis=1)
    wb, fb, db = binned(wave), binned(fs), binned(den)
    eb = np.sqrt((es[:n]**2).reshape(-1, nb).sum(axis=1))/nb
    bad = db < 0.5
    eb = np.where(bad, 1e30, eb)
    fb = np.where(bad, 0.0, fb)
    return wb, fb, eb, bad, np.asarray(lsfpars, float)*factor


def _model_arrays(specm, model):
    """The normalized spectrum and best model of a Doppler fit, as plain arrays.

    Parameters
    ----------
    specm : doppler.Spec1D
        The continuum-normalized observed spectrum as Doppler fitted it.
    model : doppler.Spec1D
        Doppler's best model, on the same samples.

    Returns
    -------
    dict
        ``wave`` (A), ``flux``, ``err``, ``model`` (float32) and ``mask``
        (bool, True where the sample was not fitted), all 1-D and sorted by
        wavelength (the orders of a multi-order spectrum one after another).
    """
    w = np.asarray(specm.wave, float).ravel()
    f = np.asarray(specm.flux, float).ravel()
    e = np.asarray(specm.err, float).ravel()
    m = np.asarray(model.flux, float).ravel()
    if getattr(specm, 'mask', None) is not None:
        bad = np.asarray(specm.mask, bool).ravel()
    else:
        bad = np.zeros(w.size, bool)
    bad = bad | ~np.isfinite(f) | ~np.isfinite(e) | (e <= 0) | (e > 1e20)
    o = np.argsort(w)
    return {'wave': w[o].astype(np.float32), 'flux': f[o].astype(np.float32),
            'err': np.where(bad, np.nan, e)[o].astype(np.float32),
            'model': m[o].astype(np.float32), 'mask': bad[o]}


def _fit_one(args):
    """Fit one spectrum with Doppler (worker for :func:`fit_stars`).

    Parameters
    ----------
    args : tuple
        ``(wave, flux, err, mask, lsfpars, bc, air, header)``, optionally
        followed by ``keep_model`` (bool, default False); arrays are sorted
        by increasing wavelength.

    Returns
    -------
    dict
        Doppler's results (vrel, vrelerr, teff, tefferr, logg, loggerr,
        feh, feherr, chisq), the feature test (feature_sigma, chi2_model,
        chi2_flat), ``degrade`` (the factor by which the resolution was
        lowered to match the model grid, 1.0 if not; see
        :func:`_degrade`), and ``error`` (a message, or '' on success).
        With ``keep_model``, also ``model``: a dict of float32 arrays
        ``wave`` (A), ``flux`` and ``err`` (the continuum-normalized
        spectrum Doppler fitted), ``model`` (its best model, same
        normalization) and ``mask`` (bool, True where not fitted).
    """
    wave, flux, err, mask, lsfpars, bc, air, header = args[:8]
    keep_model = bool(args[8]) if len(args) > 8 else False
    import warnings
    out = {'error': ''}
    try:
        from doppler.spec1d import Spec1D
        from doppler import rv
        out['degrade'] = 1.0
        for attempt in range(2):
            sp = Spec1D(flux, err=err, wave=wave, mask=mask, lsfpars=lsfpars,
                        lsftype='Gaussian', lsfxtype='Wave', wavevac=not air)
            # the barycentric correction is applied here, not by Doppler
            # (which would look the site up over the internet)
            sp.bc = 0.0
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    res, model, specm = rv.fit(sp, verbose=False)[:3]
                break
            except Exception as e:
                # the spectrum is sharper than the model grid: lower its
                # resolution to ~4.2 model pixels per FWHM and try again
                m = re.search(r'Only ([0-9.eE+-]+) model pixels per resolution element', str(e))
                if attempt > 0 or m is None or not float(m.group(1)) > 0:
                    raise
                factor = 4.2/float(m.group(1))
                wave, flux, err, mask, lsfpars = _degrade(wave, flux, err, mask, lsfpars, factor)
                out['degrade'] = float(factor)
        r = res[0]
        for k in ('vrel', 'vrelerr', 'teff', 'tefferr', 'logg', 'loggerr', 'feh', 'feherr', 'chisq'):
            out[k] = float(r[k]) if k in r.dtype.names else _NAN
        out['feature_sigma'], out['chi2_model'], out['chi2_flat'] = _feature_sigma(specm, model)
        if keep_model:
            out['model'] = _model_arrays(specm, model)
    except Exception as e:
        out['error'] = '{}: {}'.format(type(e).__name__, e)
    return out


def fit_stars(spectra, lsf=None, header=None, frame=None, air=True, snrmin=3.0,
              min_sigma=10.0, nproc=1, log=None, mask_sky=True, models=None):
    """Fit wavelength-calibrated spectra with Doppler and decide which are stars.

    Parameters
    ----------
    spectra : list of Spectrum
        Extracted spectra with wavelengths (``spec.wave``), e.g. the
        sky-subtracted fiber spectra of one exposure.  Spectra without
        wavelengths are listed with status ``'no wavelengths'``.
    lsf : LSF, optional
        The setup's line-spread function, used to give Doppler the
        resolution.  Default None (a sigma of one sample).
    header : astropy.io.fits.Header, optional
        The raw frame header, for the barycentric correction.  Default None
        (``vhelio`` is NaN).
    frame : str, optional
        Frame name written in the table.  Default None.
    air : bool, optional
        The wavelengths are in air (true of most lamp line lists above
        2000 A).  Default True.
    snrmin : float, optional
        Spectra with a median signal-to-noise below this are not fitted
        (status ``'low S/N'``).  Default 3.0.
    min_sigma : float, optional
        Least ``feature_sigma`` for a spectrum to be called a star.
        Default 10.0.
    nproc : int, optional
        Number of processes.  Default 1.
    log : DecisionLog, optional
        Where to record a summary.  Default None.
    mask_sky : bool, optional
        Leave out of the fit the strong telluric bands
        (:data:`TELLURIC_BANDS`) and the residuals of sky lines (where the
        subtracted sky, ``spec.sky``, stands out above its running median):
        a star's model has neither, and long exposures fitted with them
        give velocities off by hundreds of km/s.  Default True.
    models : dict, optional
        If given, filled with spectrum id (str) -> the normalized spectrum
        and best model of each successful fit (see :func:`_model_arrays`),
        for plots (:mod:`prismatic.qa`).  Default None (models not kept).

    Returns
    -------
    astropy.table.Table
        One row per spectrum: ``frame``, ``id``, ``sky_fiber`` (the
        reduction used it as a sky fiber), ``snr``, ``status``
        (``'star'``, ``'no stellar features'``, ``'sky'`` (a sky
        spectrum, fitted but never a star), ``'low S/N'``,
        ``'no wavelengths'`` or ``'failed'``), ``is_star``,
        ``feature_sigma``, ``vrel``, ``vrelerr`` (km/s), ``bc``,
        ``vhelio`` (km/s, ``vrel + bc``), ``teff``, ``tefferr`` (K),
        ``logg``, ``loggerr``, ``feh``, ``feherr`` (dex), ``chisq``,
        ``chi2_flat``, ``lsf_from``, ``degrade`` (factor by which the
        resolution was lowered to match Doppler's models, 1.0 if not) and
        ``error``.

    Raises
    ------
    ImportError
        If Doppler is not installed.
    """
    if not doppler_available():
        raise ImportError('the Doppler step needs the doppler package '
                          '(pip install thedoppler)')
    from astropy.table import Table
    bc = barycentric_correction(header) if header is not None else None
    jobs, rows = [], []
    for k, sp in enumerate(spectra):
        row = {'frame': '' if frame is None else str(frame), 'id': str(sp.id),
               'sky_fiber': bool(sp.meta.get('sky_fiber', False)), 'snr': _NAN,
               'status': '', 'is_star': False, 'feature_sigma': _NAN, 'vrel': _NAN,
               'vrelerr': _NAN, 'bc': _NAN if bc is None else bc, 'vhelio': _NAN,
               'teff': _NAN, 'tefferr': _NAN, 'logg': _NAN, 'loggerr': _NAN, 'feh': _NAN,
               'feherr': _NAN, 'chisq': _NAN, 'chi2_flat': _NAN, 'lsf_from': '', 'degrade': 1.0,
               'error': ''}
        rows.append(row)
        if sp.wave is None:
            row['status'] = 'no wavelengths'
            continue
        wave = np.asarray(sp.wave, float)
        flux = np.asarray(sp.flux, float)
        ivar = np.asarray(sp.ivar, float)
        bad = (~np.isfinite(flux)) | (~np.isfinite(wave)) | (ivar <= 0) | ((np.asarray(sp.mask) & 1) > 0)
        if mask_sky:
            e = 1.0/np.sqrt(np.where(ivar > 0, ivar, np.nan))
            bad |= _bad_sky_and_tellurics(wave, getattr(sp, 'sky', None), e, air=air)
        good = ~bad
        if good.sum() < 50:
            row['status'] = 'low S/N'
            continue
        snr = float(np.median(flux[good]*np.sqrt(ivar[good])))
        row['snr'] = snr
        if not snr >= snrmin:
            row['status'] = 'low S/N'
            continue
        order = np.argsort(wave)
        err = np.where(good, 1.0/np.sqrt(np.where(ivar > 0, ivar, 1.0)), 1e30)
        flux = np.where(good, flux, 0.0)
        coefs, src = _lsf_sigma_coefs(sp, lsf, k)
        row['lsf_from'] = src
        args = (wave[order], flux[order], err[order], bad[order], coefs, bc, air, None)
        if models is not None:
            args = args + (True,)       # keep the model spectra (only when asked)
        jobs.append((k, args))
    if nproc > 1 and len(jobs) > 1:
        from multiprocessing import get_context
        with get_context('spawn').Pool(nproc) as pool:
            results = pool.map(_fit_one, [j[1] for j in jobs])
    else:
        results = [_fit_one(j[1]) for j in jobs]
    for (k, _), res in zip(jobs, results):
        row = rows[k]
        if res['error']:
            row['status'], row['error'] = 'failed', res['error']
            continue
        for key in ('vrel', 'vrelerr', 'teff', 'tefferr', 'logg', 'loggerr', 'feh', 'feherr',
                    'chisq', 'feature_sigma', 'chi2_flat'):
            row[key] = res.get(key, _NAN)
        row['degrade'] = res.get('degrade', 1.0)
        if models is not None and 'model' in res:
            models[row['id']] = res['model']
        if bc is not None:
            row['vhelio'] = row['vrel'] + bc
        star = (np.isfinite(row['feature_sigma']) and row['feature_sigma'] >= min_sigma
                and np.isfinite(row['vrelerr']) and row['vrelerr'] > 0)
        if row['sky_fiber']:
            # a sky spectrum can hold the moon's solar spectrum: fitted (its
            # vrel checks the wavelength zero point) but never a star
            star = False
        row['is_star'] = bool(star)
        row['status'] = 'sky' if row['sky_fiber'] else ('star' if star else 'no stellar features')
    t = Table(rows=rows, names=list(rows[0].keys())) if rows else Table()
    if log is not None and rows:
        nstar = int(np.sum(t['is_star']))
        counts = {s: int(np.sum(t['status'] == s)) for s in set(t['status'])}
        log.add('doppler', frame or 'spectra', '{:d} of {:d} spectra are stars'.format(nstar, len(t)),
                evidence={'status': counts, 'bc': bc, 'min_sigma': min_sigma, 'air': air,
                          'median_vrelerr': float(np.nanmedian(t['vrelerr'][t['is_star']]))
                          if nstar else None})
        if bc is None:
            log.warn('doppler', frame or 'spectra', 'no barycentric correction (header lacks site, '
                     'pointing or time): vhelio not set')
    return t
