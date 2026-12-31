"""One-call blind wavelength solution of an arc spectrum.

This is the "astrometry.net for arcs" piece of Prismatic on its own: it needs
only a 1D arc (or sky) spectrum and a list of laboratory wavelengths that
contains the lamp's lines.  No wavelength range, dispersion or direction has
to be given; priors, if known, make it faster and more certain.

Examples
--------
>>> from prismatic.wavecal import solve_arc
>>> sol = solve_arc(arc_flux, 'lamp_lines.txt')        # doctest: +SKIP
>>> wave = sol(np.arange(len(arc_flux)))               # doctest: +SKIP
>>> print(sol.meta['p_false'], sol.meta['reliable'])   # doctest: +SKIP
"""

import numpy as np

from .lines import find_lines
from .match import solve_blind, ReferenceIndex

__all__ = ['solve_arc', 'read_linelist']


def read_linelist(source):
    """Read a line list from a file or an array.

    Parameters
    ----------
    source : str or array_like
        A file name, or an array.  A file has wavelengths in the first column
        and, optionally, strengths in the second (columns may be separated by
        spaces or commas).  Empty lines, lines starting with '#', '%', ';' or
        '!', and lines whose first field is not a number are skipped.  An array
        is either 1D (wavelengths) or 2D with wavelengths in column 0 and
        strengths in column 1.

    Returns
    -------
    wave : ndarray
        Wavelengths.  Those read from a file are sorted in increasing order;
        an array is returned in its given order.
    strength : ndarray or None
        Line strengths, or None if none were given.  For a file, missing or
        non-numeric strengths are replaced by the median of the others.
    """
    if not isinstance(source, str):
        arr = np.asarray(source, float)
        if arr.ndim == 2:
            return arr[:, 0], arr[:, 1]
        return arr, None
    wave, strength = [], []
    with open(source) as f:
        for line in f:
            s = line.strip()
            if not s or s[0] in '#%;!':
                continue
            parts = s.replace(',', ' ').split()
            try:
                w = float(parts[0])
            except ValueError:
                continue
            wave.append(w)
            try:
                strength.append(float(parts[1]))
            except (IndexError, ValueError):
                strength.append(np.nan)
    wave = np.array(wave)
    strength = np.array(strength)
    o = np.argsort(wave)
    wave, strength = wave[o], strength[o]
    if np.all(np.isnan(strength)):
        return wave, None
    return wave, np.where(np.isfinite(strength), strength, np.nanmedian(strength))


def solve_arc(flux, linelist, err=None, x=None, deg=4, wave_range=None, disp_range=None,
              nsigma=5.0, lsf=False, verbose=False):
    """Blind wavelength solution of a 1D arc spectrum.

    Finds the lines with :func:`~prismatic.wavecal.find_lines`, solves for the
    wavelengths with :func:`~prismatic.wavecal.solve_blind`, and attaches a
    table of the detected lines (and, optionally, an LSF fit) to the solution.

    Parameters
    ----------
    flux : array_like
        The arc (or sky emission) spectrum.
    linelist : str, array_like or ReferenceIndex
        Laboratory wavelengths: a file (see :func:`read_linelist`), an array,
        or a prebuilt :class:`~prismatic.wavecal.ReferenceIndex`.  Extra lines
        in the list are fine; the lamp may also show lines that the list lacks.
    err : array_like, optional
        Errors of `flux`; estimated from the spectrum if not given.
    x : array_like, optional
        Coordinate of each sample.  Default is the pixel index.
    deg : int, optional
        Highest polynomial degree of the solution.  Default is 4.
    wave_range : tuple of float, optional
        (min, max) prior on the wavelength range covered.  It only removes
        hypotheses.  Default is None (no prior).
    disp_range : tuple of float, optional
        (min, max) prior on the dispersion (wavelength per sample, either
        sign).  It only removes hypotheses.  Default is None (no prior).
    nsigma : float, optional
        Line detection threshold, in sigma.  Default is 5.0.
    lsf : bool, optional
        Also fit the line spread function (:func:`~prismatic.wavecal.fit_lsf`);
        it is returned in ``sol.meta['lsf']``.  Default is False.
    verbose : bool, optional
        Print progress of the blind solver.  Default is False.

    Returns
    -------
    sol : WavelengthSolution or None
        The solution, or None if fewer than 5 lines were found or no solution
        was found.  ``sol(x)`` gives wavelengths; ``sol.meta['p_false']`` is
        the false-alarm probability and ``sol.meta['reliable']`` is True when
        it is below 1e-3.  ``sol.meta['lines']`` is the table of detected lines
        with added columns ``wave_lab`` (matched laboratory wavelength, NaN if
        unmatched), ``wave_fit`` (solution at the line) and ``resid_pix``
        (residual in pixels).

    Raises
    ------
    ValueError
        If the line list has fewer than 5 lines.
    """
    flux = np.asarray(flux, float)
    if x is None:
        x = np.arange(flux.size, dtype=float)
    if isinstance(linelist, ReferenceIndex):
        ref = linelist
    else:
        w, s = read_linelist(linelist)
        if w.size < 5:
            raise ValueError('the line list has fewer than 5 lines')
        ref = ReferenceIndex(w, s)
    lines = find_lines(flux, err=err, x=x, nsigma=nsigma)
    if len(lines) < 5:
        return None
    from .lines import line_width_x
    sol = solve_blind(lines['x'], ref, flux=lines['flux'], x_err=lines['x_err'],
                      fwhm=line_width_x(lines),
                      domain=(float(x[0]), float(x[-1])), deg=deg,
                      wave_range=wave_range, disp_range=disp_range, verbose=verbose)
    if sol is None:
        return None
    # matched wavelength for every detected line
    mw = np.full(len(lines), np.nan)
    res = np.full(len(lines), np.nan)
    for xi, wi in zip(sol.x, sol.wave):
        k = int(np.argmin(np.abs(lines['x'] - xi)))
        if abs(lines['x'][k] - xi) < 1e-6:
            mw[k] = wi
            res[k] = (wi - sol(xi))/sol.dispersion(xi)
    lines['wave_lab'] = mw
    lines['wave_fit'] = sol(np.asarray(lines['x']))
    lines['resid_pix'] = res
    sol.meta['lines'] = lines
    if lsf:
        from .lsf import fit_lsf
        sol.meta['lsf'] = fit_lsf(flux, err=err, lines=lines)
    return sol
