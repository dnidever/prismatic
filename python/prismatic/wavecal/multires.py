"""Blind wavelength solutions at several resolution levels.

A laboratory line list (e.g. Fourier-transform measurements of a ThAr lamp)
is much sharper and denser than what a low- or medium-resolution
spectrograph sees.  Lines closer than the instrument's line width merge into
one feature whose center lies between the laboratory wavelengths, and most of
the listed lines are too faint to be detected.  Matched against the raw list,
the true solution then does not stand out from chance alignments.

This module matches the arc against the list *as the instrument would see
it*, at a ladder of resolving powers R:

1. **Blending.**  At each R the list is turned into a synthetic arc spectrum
   (Gaussian lines of FWHM lambda/R, heights the listed strengths) whose peaks
   are the features a spectrograph of that resolution measures, with their
   blended centers and summed strengths (:func:`blend_lines`).
2. **Bright features.**  Only the brightest features are kept, in each stretch
   of 30 resolution elements about three times as many as the bright
   detected lines per 30 line widths (:func:`bright_features`), so both
   sides of the match hold mostly the same lines.
3. **A dispersion prior per level.**  The detected lines have a measured
   FWHM (in x units).  At resolving power R that width is lambda/R, so the
   relative dispersion is |dlambda/dx| / lambda = 1/(R FWHM); each level only
   keeps hypotheses within a factor :data:`REL_WINDOW` of it.  The levels
   are a factor 2 apart, so together they cover every dispersion.
4. **Selection and refinement.**  The raw list (no blending, no prior) is one
   more level.  The levels' false-alarm probabilities are multiplied by the
   number of levels tried (look-elsewhere), the most significant solution is
   kept and refined on all blended features of its level, with a match
   tolerance of a fraction of the line width (:data:`TOL_FWHM`).

The line list needs strengths for this; without them, or without a measured
line width, :func:`~prismatic.wavecal.solve_blind` runs on the raw list only.
"""

import numpy as np

#: Resolving powers of the blended levels.
LEVELS = (250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000)
#: Hypotheses kept at a level: relative dispersion within this factor of 1/(R FWHM).
REL_WINDOW = 1.6
#: Match tolerance at a blended level, as a fraction of the line FWHM (at least the
#: position-error tolerance).
TOL_FWHM = 0.15
#: Bright features kept per bright detected line (per 100 resolution elements).
LIST_FACTOR = 3.0
#: Width of the selection bins, in resolution elements.
BIN_RES = 30
#: Hypotheses grown per blended level (the dispersion prior leaves few good ones).
NTRY_LEVEL = 15
#: Stop trying further levels once one has p_false below this (all levels counted).
STOP_PFALSE = 1e-12


def blend_lines(wave, strength, R, oversample=10):
    """Features of a line list as seen at resolving power R.

    The lines are summed into a synthetic spectrum on a log-wavelength grid
    (Gaussians of FWHM lambda/R with the listed strengths as peak heights) and its
    local maxima are returned, centered by a parabola through the three
    highest samples.

    Parameters
    ----------
    wave : array_like
        Line wavelengths (any unit).
    strength : array_like
        Line strengths (relative; non-finite or negative values count as 0).
    R : float
        Resolving power lambda / FWHM.
    oversample : int, optional
        Grid samples per FWHM.  Default 10.

    Returns
    -------
    fwave : ndarray
        Wavelengths of the blended features, increasing.
    fheight : ndarray
        Peak heights of the synthetic spectrum at the features.

    Examples
    --------
    Two lines 0.5 A apart at 5000 A merge at R = 2000 (FWHM 2.5 A):

    >>> w, h = blend_lines([5000.0, 5000.5], [1.0, 1.0], 2000)
    >>> len(w), round(float(w[0]), 2)
    (1, 5000.25)
    """
    wave = np.asarray(wave, float)
    strength = np.asarray(strength, float)
    ok = np.isfinite(wave) & (wave > 0) & np.isfinite(strength) & (strength > 0)
    wave, strength = wave[ok], strength[ok]
    if wave.size == 0:
        return np.zeros(0), np.zeros(0)
    o = np.argsort(wave)
    wave, strength = wave[o], strength[o]
    lw = np.log(wave)
    sig = 1.0/(2.3548*R)
    step = 1.0/(oversample*R)
    grid = np.arange(lw[0] - 5*sig, lw[-1] + 5*sig + step, step)
    spec = np.zeros(grid.size)
    # each line touches +-5 sigma of the grid: add them in one pass over the
    # offsets (the grid is uniform, so every line uses the same offsets)
    half = int(np.ceil(5*sig/step))
    k0 = np.rint((lw - grid[0])/step).astype(int)
    for off in range(-half, half + 1):
        k = k0 + off
        good = (k >= 0) & (k < grid.size)
        d = (grid[k[good]] - lw[good])/sig
        np.add.at(spec, k[good], strength[good]*np.exp(-0.5*d*d))
    i = np.arange(1, grid.size - 1)
    pk = i[(spec[i] > spec[i-1]) & (spec[i] >= spec[i+1]) & (spec[i] > 0)]
    a, b, c = spec[pk-1], spec[pk], spec[pk+1]
    den = a - 2*b + c
    off = np.where(den < 0, 0.5*(a - c)/np.where(den < 0, den, -1.0), 0.0)
    return np.exp(grid[pk] + off*step), b


def bright_features(fwave, fheight, R, nkeep, binres=BIN_RES):
    """The brightest features in each stretch of `binres` resolution elements.

    Parameters
    ----------
    fwave, fheight : ndarray
        Feature wavelengths (increasing) and heights.
    R : float
        Resolving power (sets the bin width, binres/R in log wavelength).
    nkeep : int
        Features kept per bin.
    binres : float, optional
        Bin width in resolution elements.  Default :data:`BIN_RES`.

    Returns
    -------
    keep : ndarray of int
        Indices of the kept features, increasing.
    """
    if fwave.size == 0:
        return np.zeros(0, int)
    b = np.floor(np.log(fwave)*R/binres).astype(int)
    keep = []
    for v in np.unique(b):
        m = np.nonzero(b == v)[0]
        keep.extend(m[np.argsort(fheight[m])[::-1][:nkeep]].tolist())
    return np.sort(np.array(keep, int))


def _level_index(ref, R, nkeep):
    """Cached ReferenceIndex of the bright blended features of `ref` at R.

    Parameters
    ----------
    ref : ReferenceIndex
        The full line list (with strengths).
    R : float
        Resolving power.
    nkeep : int
        Features kept per bin.

    Returns
    -------
    bright : ReferenceIndex or None
        Index of the kept features (None if fewer than 5).
    full : ndarray
        All blended feature wavelengths at R (for the refinement).
    """
    from .match import ReferenceIndex
    cache = ref.__dict__.setdefault('_multires', {})
    if ('blend', R) not in cache:
        cache[('blend', R)] = blend_lines(ref.wave, ref.strength, R)
    fw, fh = cache[('blend', R)]
    key = ('bright', R, nkeep)
    if key not in cache:
        k = bright_features(fw, fh, R, nkeep)
        cache[key] = ReferenceIndex(fw[k], fh[k], nnear=ref.nnear) if k.size >= 5 else None
    return cache[key], fw


def _consistent(sol, domain, R, fwhm, n=25):
    """Whether a level's solution has that level's resolution all along.

    At resolving power R the relative dispersion |dlambda/dx| / lambda is
    1/(R FWHM) wherever the lines have the measured FWHM.  The hypothesis
    was only required to have it at its center; a wrong solution grown from
    there by bending the polynomial to catch features drifts far from it.

    Parameters
    ----------
    sol : WavelengthSolution
        The solution.
    domain : tuple of float
        Its domain.
    R : float
        Resolving power of the level.
    fwhm : float
        Measured line FWHM, in x units.
    n : int, optional
        Points checked.  Default 25.

    Returns
    -------
    bool
        True if the wavelengths are positive, monotonic, and the relative
        dispersion is within a factor ``REL_WINDOW**1.5`` of 1/(R FWHM)
        everywhere in the domain.
    """
    xs = np.linspace(domain[0], domain[1], n)
    w = np.asarray(sol(xs), float)
    d = np.asarray(sol.function.derivative(xs), float)
    if not np.all(np.isfinite(w)) or np.any(w <= 0) or not (np.all(d > 0) or np.all(d < 0)):
        return False
    rel = np.abs(d)/w*R*fwhm
    lim = REL_WINDOW**1.5
    return bool(np.all(rel > 1/lim) and np.all(rel < lim))


def solve_blind_multires(x, ref, fwhm, flux=None, x_err=None, domain=None, deg=4,
                         levels=LEVELS, threshold=1e-3, verbose=False, **kwargs):
    """Blind solution matched at several resolution levels.

    See the module docstring for the method.

    Parameters
    ----------
    x : array_like
        Detected line positions.
    ref : ReferenceIndex
        Line list with strengths (``ref.strength`` not None).
    fwhm : float
        Measured FWHM of the detected lines, in units of `x`.
    flux : array_like, optional
        Line fluxes (the brightest lines form the patterns).
    x_err : array_like, optional
        Position errors.
    domain : tuple of float, optional
        Domain of the solution (default the range of `x`).
    deg : int, optional
        Highest polynomial degree.  Default 4.
    levels : sequence of float, optional
        Resolving powers of the blended levels.  Default :data:`LEVELS`.
    threshold : float, optional
        p_false below which a solution is reliable.  Default 1e-3.
    verbose : bool, optional
        Print each level's result.  Default False.
    **kwargs
        Passed to :func:`~prismatic.wavecal.solve_blind` (e.g. ``wave_range``,
        ``disp_range``, ``maxdet``, ``ntry``).

    Returns
    -------
    sol : WavelengthSolution or None
        The most significant solution.  ``sol.meta['level']`` is the
        resolving power of its level (None for the raw list),
        ``meta['nlevels']`` the number of levels tried, and ``p_false``
        includes that factor.
    """
    from .match import solve_blind, refine_solution, _significance
    x = np.asarray(x, float)
    if domain is None:
        domain = (float(x.min()), float(x.max()))
    span = domain[1] - domain[0]
    maxdet = kwargs.get('maxdet', 60)
    ndet = min(x.size, maxdet)
    # bright features per bin: about LIST_FACTOR times the detected lines per
    # BIN_RES line widths, rounded to a power of sqrt(2) (cache reuse)
    nk = LIST_FACTOR*ndet*fwhm*BIN_RES/max(span, 1e-9)
    nkeep = int(max(4, round(2**(np.round(2*np.log2(max(nk, 1)))/2))))
    tp = kwargs.pop('tol_pix', None)
    xe = None if x_err is None else np.asarray(x_err, float)
    tol0 = 0.3
    if tp is not None:
        tol0 = tp
    elif xe is not None and np.isfinite(xe).any():
        tol0 = max(0.3, 3*np.nanmedian(xe))
    cands = []
    # the raw list first (no blending, no prior): the classic solve
    raw = solve_blind(x, ref, flux=flux, x_err=x_err, domain=domain, deg=deg, levels=None,
                      tol_pix=tp, **kwargs)
    if raw is not None:
        raw.meta['level'] = None
        cands.append(raw)
        # a decisive raw-list solution needs no levels (the classic result,
        # at the classic cost); the levels are still counted in p_false
        if raw.meta.get('p_false', 1.0)*(1 + len(levels)) < STOP_PFALSE and raw.nmatch > 0.4*x.size:
            raw.meta['nlevels'] = 1 + len(levels)
            raw.meta['p_false'] = float(min(1.0, raw.meta['p_false']*(1 + len(levels))))
            raw.meta['reliable'] = bool(raw.meta['p_false'] < threshold)
            return raw
    for R in levels:
        bref, fw = _level_index(ref, R, nkeep)
        if bref is None:
            continue
        rel = 1.0/(R*fwhm)
        tol = max(tol0, TOL_FWHM*fwhm)
        kw = dict(kwargs)
        kw['ntry'] = min(kw.get('ntry', 40), NTRY_LEVEL)
        sol = solve_blind(x, bref, flux=flux, x_err=x_err, domain=domain, deg=deg,
                          tol_pix=tol, reldisp_range=(rel/REL_WINDOW, rel*REL_WINDOW),
                          levels=None, **kw)
        if sol is None or not _consistent(sol, domain, R, fwhm):
            continue
        sol.meta['level'] = R
        # refine on all blended features of the level (the bright selection
        # leaves out real lines); keep whichever is more significant
        ref_sol = refine_solution(x, fw, sol.function, domain, deg=deg, tol_pix=tol,
                                  x_err=x_err, tol_start=1.0,
                                  nhyp=max(sol.meta.get('nhypotheses', 1), 1))
        if ref_sol is not None:
            # the refit tunes the polynomial to the (denser) full feature list,
            # so its terms above linear buy chance matches there too: count
            # the significance as for a blind solve
            _significance(ref_sol, x.size, np.sort(fw), domain, tol,
                          max(sol.meta.get('nhypotheses', 1), 1), tuned=True)
        if (ref_sol is not None and ref_sol.meta.get('logp', 0.0) < sol.meta.get('logp', 0.0)
                and _consistent(ref_sol, domain, R, fwhm)):
            if 'ntried' in sol.meta:
                ref_sol.meta['ntried'] = sol.meta['ntried']
            ref_sol.meta['level'] = R
            ref_sol.meta['method'] = 'blind'
            sol = ref_sol
        cands.append(sol)
        # stop once a level is far beyond chance (with every level counted)
        if (sol.meta.get('p_false', 1.0)*(1 + len(levels)) < STOP_PFALSE
                and sol.nmatch > 0.4*x.size):
            break
        if verbose:
            print('level R={:g}: nmatch {:d}, p_false {:.2g}'.format(R, sol.nmatch,
                                                                    sol.meta.get('p_false', 1)))
    if not cands:
        return None
    nlev = 1 + len(levels)
    for s in cands:
        s.meta['nlevels'] = nlev
        s.meta['p_false'] = float(min(1.0, s.meta.get('p_false', 1.0)*nlev))
        s.meta['reliable'] = bool(s.meta['p_false'] < threshold)
    return min(cands, key=lambda s: (s.meta['p_false'], -s.nmatch))
