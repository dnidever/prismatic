"""Spectral resolution: the resolving power from the arc LSF, checked on sky lines.

Two measurements, both made by :func:`prismatic.pipeline.reduce`:

1. :func:`setup_resolution` turns the LSF fitted to the arc lines
   (:func:`~prismatic.wavecal.fit_lsf`) into the resolving power
   R = lambda / FWHM, using each aperture's wavelength solution.  The LSF
   gives the FWHM in samples; the solution gives the dispersion (A per
   sample).  R is evaluated on a grid along every aperture with a reliable
   solution and summarized by its median, 16th-84th percentiles and range.

2. :func:`sky_line_check` measures the widths of the night-sky emission lines
   in a science frame and compares them with the widths of the arc lines in
   the same aperture and at the same place along the spectrum.  The arcs are
   usually taken before or after the science exposures, sometimes hours
   away; the sky lines are in the exposure itself, so they catch changes of
   focus, flexure or temperature during the night.  Both widths come from the
   same estimator (the Gaussian fits of :func:`~prismatic.wavecal.find_lines`),
   so their ratio does not depend on the shape of the profile.

Notes
-----
The sky fills a slit the way the arc lamp does, so its lines should have the
arc's width.  A star in a wide slit under good seeing can be sharper than
both; that does not show up here.  Many near-infrared OH lines are close
doublets (Lambda doubling) that merge at low resolution: they are only
flagged as blends when they are resolved, so the ratio is a median over many
lines.
"""

import numpy as np

__all__ = ['setup_resolution', 'arc_width_model', 'sky_line_check', 'SKY_RATIO_WARN']

#: Sky/arc width ratios farther than this from 1 are logged as warnings.
SKY_RATIO_WARN = 0.10


def setup_resolution(lsf, solutions, npos=9):
    """Resolving power of a setup from its LSF and wavelength solutions.

    Parameters
    ----------
    lsf : GaussHermiteLSF
        The LSF fitted to the setup's arc spectra (FWHM in samples).
    solutions : dict
        Aperture index -> wavelength solution (callable of the sample
        position, with ``meta['reliable']``), or None.
    npos : int, optional
        Number of positions along each aperture, spread evenly from 5% to 95%
        of its length.  Default is 9.

    Returns
    -------
    dict or None
        ``R_median``, ``R_p16``, ``R_p84``, ``R_min``, ``R_max`` (resolving
        power lambda/FWHM over all reliable apertures and positions),
        ``fwhm_A_median`` (FWHM in A), ``napertures`` (number used), and
        ``per_aperture`` (aperture index -> median R, as str -> float, ready
        for JSON).  None if no aperture has a reliable solution.
    """
    rel = [j for j, v in sorted((solutions or {}).items())
           if v is not None and v.meta.get('reliable')]
    if lsf is None or not rel:
        return None
    s = np.linspace(0.05, 0.95, npos)*(lsf.npix - 1)
    allr, allf, per = [], [], {}
    for j in rel:
        sol = solutions[j]
        a = float(min(j, lsf.naper - 1))
        try:
            lam = np.asarray(sol(s), float)
            disp = np.abs(np.asarray(sol(s + 0.5), float) - np.asarray(sol(s - 0.5), float))
            fw = np.atleast_1d(lsf.fwhm(s, aperture=a))
        except Exception:       # a solution or LSF that cannot be evaluated: skip it
            continue
        r = lam/(fw*disp)
        ok = np.isfinite(r) & (r > 0)
        if not ok.any():
            continue
        allr.append(r[ok])
        allf.append((fw*disp)[ok])
        per[str(j)] = float(np.median(r[ok]))
    if not allr:
        return None
    r = np.concatenate(allr)
    f = np.concatenate(allf)
    return {'R_median': float(np.median(r)), 'R_p16': float(np.percentile(r, 16)),
            'R_p84': float(np.percentile(r, 84)), 'R_min': float(r.min()), 'R_max': float(r.max()),
            'fwhm_A_median': float(np.median(f)), 'napertures': len(per), 'per_aperture': per}


def _good_lines(flux, snrmin, maxlines, err=None, min_contrast=None):
    """Isolated, well-measured emission lines of one spectrum.

    Parameters
    ----------
    flux : array_like
        Spectrum (counts per sample).
    snrmin : float
        Minimum S/N of a line.
    maxlines : int
        Keep at most this many of the brightest lines.
    err : array_like, optional
        Errors of `flux`; estimated by find_lines if not given.
    min_contrast : float, optional
        If given, keep only lines whose peak is at least this fraction of
        the continuum under them (:func:`~prismatic.wavecal.lines.continuum`).
        Real night-sky emission lines stand far above the sky continuum;
        the bumps between absorption lines of a moonlit (solar) sky do not.
        Default None (no cut, for arcs).

    Returns
    -------
    pix, fwhm : ndarray
        Line centers and fitted FWHM, both in samples (empty if none).
    """
    from .lines import find_lines
    f = np.asarray(flux, float)
    if f.size < 50 or not np.isfinite(f).any():
        return np.zeros(0), np.zeros(0)
    try:
        t = find_lines(np.nan_to_num(f), err=err, maxlines=maxlines)
    except Exception:
        return np.zeros(0), np.zeros(0)
    if len(t) == 0 or 'pixel' not in t.colnames:
        return np.zeros(0), np.zeros(0)
    ok = (~np.asarray(t['blend'], bool)) & (np.asarray(t['snr'], float) >= snrmin) \
        & np.isfinite(t['fwhm']) & (np.asarray(t['fwhm'], float) > 0)
    if min_contrast is not None:
        from .lines import continuum
        cont = continuum(np.nan_to_num(f))
        c = np.interp(np.asarray(t['pixel'], float), np.arange(f.size), cont)
        peak = np.asarray(t['peak'], float)
        ok &= peak >= min_contrast*np.maximum(c, 1e-10*np.nanmax(np.abs(f)) + 1e-30)
    return np.asarray(t['pixel'], float)[ok], np.asarray(t['fwhm'], float)[ok]


def arc_width_model(arc_spectra, snrmin=20.0, maxlines=60, deg=2):
    """Arc line width along each aperture, for comparison with sky lines.

    Parameters
    ----------
    arc_spectra : Extraction or list of Spectrum
        The setup's extracted master arc (objects with ``flux``).
    snrmin : float, optional
        Minimum S/N of the arc lines used.  Default is 20.0.
    maxlines : int, optional
        At most this many of the brightest lines per aperture.  Default 60.
    deg : int, optional
        Degree of the polynomial of FWHM against position (lowered with few
        lines; a constant below 6 lines).  Default is 2.

    Returns
    -------
    dict
        Aperture index -> ``(coefficients, npix)``: numpy polynomial
        coefficients of the arc FWHM (samples) against position scaled to
        [-1, 1] over the ``npix`` samples.  Apertures with fewer than 3 good
        lines are left out.
    """
    spectra = getattr(arc_spectra, 'spectra', arc_spectra)
    out = {}
    for j, sp in enumerate(spectra):
        if sp is None:
            continue
        f = np.asarray(sp.flux, float)
        pix, fw = _good_lines(f, snrmin, maxlines)
        if pix.size < 3:
            continue
        d = 0 if pix.size < 6 else min(deg, pix.size//6)
        x = 2*pix/max(f.size - 1, 1) - 1
        c = np.polyfit(x, fw, d)
        # one pass of outlier rejection (blends the finder missed, cosmic rays)
        res = fw - np.polyval(c, x)
        mad = 1.4826*np.median(np.abs(res - np.median(res)))
        keep = np.abs(res) <= 4*max(mad, 1e-3)
        if keep.sum() >= 3 and not keep.all():
            c = np.polyfit(x[keep], fw[keep], 0 if keep.sum() < 6 else d)
        out[j] = (c, f.size)
    return out


def sky_line_check(spectra, arc_model, kind='slit', snrmin=15.0, maxlines=40, maxaper=40,
                   resolution=None, min_contrast=0.5, minlines=5, max_ratio=2.0):
    """Compare the widths of sky lines in a science frame with the arc lines.

    Parameters
    ----------
    spectra : Extraction or list of Spectrum
        The extracted science frame.  For slits the fitted sky (``sky``) is
        used; for fibers, the extracted flux (every fiber sees the sky lines;
        the continuum is removed by the line finder).
    arc_model : dict
        Output of :func:`arc_width_model` for the same setup.
    kind : {'slit', 'fiber'}, optional
        The setup's kind.  Default 'slit'.
    snrmin : float, optional
        Minimum S/N of the sky lines used.  Default is 15.0.
    maxlines : int, optional
        At most this many of the brightest sky lines per aperture.  Default 40.
    maxaper : int, optional
        At most this many apertures, spread evenly over the frame (keeps the
        check fast for hundreds of fibers).  Default is 40.
    resolution : dict, optional
        Output of :func:`setup_resolution`; if given, the resolving power
        implied by the sky lines is added (``R_sky`` = R_median / ratio).
    min_contrast : float, optional
        A sky line's peak must be at least this fraction of the sky
        continuum under it (see :func:`_good_lines`).  Default 0.5.
    minlines : int, optional
        With fewer lines than this in the whole frame, no ratio is given
        (``nlines`` is still reported).  Default 5.
    max_ratio : float, optional
        Lines more than this many times wider than the arc lines are not
        sky lines (night-sky lines are unresolved; broad bumps are left
        between blended absorption lines of a moonlit sky) and are dropped
        (counted in ``nwide``).  So changes of resolution up to this factor
        can be measured.  Default 2.0.

    Returns
    -------
    dict
        ``nlines`` and ``napertures`` (lines and apertures used),
        ``ratio`` (median sky/arc FWHM ratio, NaN if no lines),
        ``ratio_err`` (its error, 1.2533 x 1.4826 MAD / sqrt(n)),
        ``ratio_p16`` and ``ratio_p84``, ``nwide`` (lines dropped as too
        wide), ``ratio_first`` and ``ratio_last``
        (median ratio in the first and last third of the spectrum, a hint of
        a focus gradient), and ``R_sky`` when `resolution` is given.
    """
    spectra = list(getattr(spectra, 'spectra', spectra))
    idx = [j for j in range(len(spectra)) if j in arc_model and spectra[j] is not None]
    if len(idx) > maxaper:
        idx = [idx[int(round(i))] for i in np.linspace(0, len(idx) - 1, maxaper)]
    ratios, where, naper, nwide = [], [], 0, 0
    for j in idx:
        sp = spectra[j]
        sky = getattr(sp, 'sky', None) if kind == 'slit' else sp.flux
        if sky is None:
            continue
        sky = np.asarray(sky, float)
        pix, fw = _good_lines(sky, snrmin, maxlines, min_contrast=min_contrast)
        if pix.size == 0:
            continue
        c, npix = arc_model[j]
        x = 2*pix/max(npix - 1, 1) - 1
        arc = np.polyval(c, np.clip(x, -1, 1))
        ok = (arc > 0) & (fw < max_ratio*np.maximum(arc, 1e-10))
        nwide += int(np.sum((arc > 0) & ~ok))
        if not ok.any():
            continue
        ratios.append(fw[ok]/arc[ok])
        where.append(x[ok])
        naper += 1
    out = {'nlines': 0, 'napertures': naper, 'ratio': float('nan'), 'ratio_err': float('nan'),
           'ratio_p16': float('nan'), 'ratio_p84': float('nan'),
           'ratio_first': float('nan'), 'ratio_last': float('nan'), 'nwide': nwide}
    if not ratios:
        return out
    r = np.concatenate(ratios)
    if r.size < minlines:
        out['nlines'] = int(r.size)
        return out
    x = np.concatenate(where)
    med = float(np.median(r))
    mad = 1.4826*np.median(np.abs(r - med))
    out.update({'nlines': int(r.size), 'ratio': med,
                'ratio_err': float(1.2533*mad/np.sqrt(r.size)),
                'ratio_p16': float(np.percentile(r, 16)), 'ratio_p84': float(np.percentile(r, 84))})
    lo, hi = x < -1/3., x > 1/3.
    if lo.sum() >= 3:
        out['ratio_first'] = float(np.median(r[lo]))
    if hi.sum() >= 3:
        out['ratio_last'] = float(np.median(r[hi]))
    if resolution and np.isfinite(resolution.get('R_median', np.nan)):
        out['R_sky'] = float(resolution['R_median']/med)
    return out
