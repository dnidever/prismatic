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
import numpy as np

__all__ = ['fit_stars', 'barycentric_correction', 'doppler_available']

_NAN = float('nan')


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


def barycentric_correction(header):
    """Barycentric velocity correction from a frame header.

    The site comes from ``SITELAT``/``SITELONG``/``SITEALT`` (or
    ``LATITUDE``/``LONGITUD``/``ALTITUDE``, or ``OBSGEO-B/L/H``); the
    pointing from ``RA-D``/``DEC-D`` (degrees) or ``RA``/``DEC``
    (sexagesimal hours and degrees, or degrees); the time from ``MJD-OBS``
    or ``MJD``, or ``DATE-OBS`` (plus ``UT-TIME``/``UT`` if the date has no
    time), moved to mid-exposure with ``EXPTIME``.  No site lookup over
    the internet is made.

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
        return None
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
            date = str(header.get('DATE-OBS', header.get('DATE_OBS', '')))
            if not date:
                return None
            if 'T' not in date:
                ut = header.get('UT-TIME', header.get('UT', header.get('TIME-OBS')))
                if ut is None:
                    return None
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


def _fit_one(args):
    """Fit one spectrum with Doppler (worker for :func:`fit_stars`).

    Parameters
    ----------
    args : tuple
        ``(wave, flux, err, mask, lsfpars, bc, air, header)``; arrays are
        sorted by increasing wavelength.

    Returns
    -------
    dict
        Doppler's results (vrel, vrelerr, teff, tefferr, logg, loggerr,
        feh, feherr, chisq), the feature test (feature_sigma, chi2_model,
        chi2_flat), and ``error`` (a message, or '' on success).
    """
    wave, flux, err, mask, lsfpars, bc, air, header = args
    import warnings
    out = {'error': ''}
    try:
        from doppler.spec1d import Spec1D
        from doppler import rv
        sp = Spec1D(flux, err=err, wave=wave, mask=mask, lsfpars=lsfpars,
                    lsftype='Gaussian', lsfxtype='Wave', wavevac=not air)
        # the barycentric correction is applied here, not by Doppler (which
        # would look the site up over the internet)
        sp.bc = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res, model, specm = rv.fit(sp, verbose=False)[:3]
        r = res[0]
        for k in ('vrel', 'vrelerr', 'teff', 'tefferr', 'logg', 'loggerr', 'feh', 'feherr', 'chisq'):
            out[k] = float(r[k]) if k in r.dtype.names else _NAN
        out['feature_sigma'], out['chi2_model'], out['chi2_flat'] = _feature_sigma(specm, model)
    except Exception as e:
        out['error'] = '{}: {}'.format(type(e).__name__, e)
    return out


def fit_stars(spectra, lsf=None, header=None, frame=None, air=True, snrmin=3.0,
              min_sigma=10.0, nproc=1, log=None):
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

    Returns
    -------
    astropy.table.Table
        One row per spectrum: ``frame``, ``id``, ``sky_fiber`` (the
        reduction used it as a sky fiber), ``snr``, ``status``
        (``'star'``, ``'no stellar features'``, ``'low S/N'``,
        ``'no wavelengths'`` or ``'failed'``), ``is_star``,
        ``feature_sigma``, ``vrel``, ``vrelerr`` (km/s), ``bc``,
        ``vhelio`` (km/s, ``vrel + bc``), ``teff``, ``tefferr`` (K),
        ``logg``, ``loggerr``, ``feh``, ``feherr`` (dex), ``chisq``,
        ``chi2_flat``, ``lsf_from`` and ``error``.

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
               'feherr': _NAN, 'chisq': _NAN, 'chi2_flat': _NAN, 'lsf_from': '', 'error': ''}
        rows.append(row)
        if sp.wave is None:
            row['status'] = 'no wavelengths'
            continue
        wave = np.asarray(sp.wave, float)
        flux = np.asarray(sp.flux, float)
        ivar = np.asarray(sp.ivar, float)
        bad = (~np.isfinite(flux)) | (~np.isfinite(wave)) | (ivar <= 0) | ((np.asarray(sp.mask) & 1) > 0)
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
        jobs.append((k, (wave[order], flux[order], err[order], bad[order], coefs, bc, air, None)))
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
        if bc is not None:
            row['vhelio'] = row['vrel'] + bc
        star = (np.isfinite(row['feature_sigma']) and row['feature_sigma'] >= min_sigma
                and np.isfinite(row['vrelerr']) and row['vrelerr'] > 0)
        row['is_star'] = bool(star)
        row['status'] = 'star' if star else 'no stellar features'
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
