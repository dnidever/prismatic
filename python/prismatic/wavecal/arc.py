"""One-call blind wavelength solution of an arc spectrum.

    from prismatic.wavecal import solve_arc
    sol = solve_arc(arc_flux, 'lamp_lines.txt')
    wave = sol(np.arange(len(arc_flux)))
    print(sol.meta['p_false'], sol.meta['reliable'])

This is the "astrometry.net for arcs" piece of Prismatic on its own: it needs
only a 1D arc (or sky) spectrum and a list of laboratory wavelengths that
contains the lamp's lines.  No wavelength range, dispersion or direction has
to be given; priors, if known, make it faster and more certain.
"""

import numpy as np

from .lines import find_lines
from .match import solve_blind, ReferenceIndex

__all__ = ['solve_arc', 'read_linelist']


def read_linelist(source):
    """Read a line list: a file with wavelengths in the first column (and,
    optionally, strengths in the second), or an array.

    Lines starting with '#' or '%' and non-numeric lines are ignored.
    Returns (wave, strength); strength is None if not given.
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

    Parameters
    ----------
    flux : array
       The arc (or sky emission) spectrum.
    linelist : str, array, or ReferenceIndex
       Laboratory wavelengths (a file, see `read_linelist`, or an array).
       Extra lines in the list are fine; the lamp may also show lines that
       the list lacks.
    err : array, optional
       Errors of `flux`; estimated from the spectrum if not given.
    x : array, optional
       Coordinate of each sample (default the pixel index).
    deg : int
       Highest polynomial degree of the solution.
    wave_range, disp_range : (min, max), optional
       Priors on the wavelength range covered and on the dispersion
       (wavelength per sample, either sign); they only remove hypotheses.
    nsigma : float
       Line detection threshold.
    lsf : bool
       Also fit the line spread function (`fit_lsf`); it is returned in
       ``sol.meta['lsf']``.

    Returns
    -------
    WavelengthSolution or None.  ``sol(x)`` gives wavelengths;
    ``sol.meta['p_false']`` is the false-alarm probability and
    ``sol.meta['reliable']`` is True when it is below 1e-3;
    ``sol.meta['lines']`` is the table of detected lines, with the matched
    laboratory wavelength (NaN if unmatched) and the residual in pixels.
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
    sol = solve_blind(lines['x'], ref, flux=lines['flux'], x_err=lines['x_err'],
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
