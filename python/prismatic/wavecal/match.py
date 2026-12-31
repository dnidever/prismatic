"""Blind wavelength solutions: pattern matching of arc lines to a line list.

This works like astrometry.net, but in one dimension.

1. **Codes.** Take four lines with positions p1 < p2 < p3 < p4. The pair

       t2 = (p2 - p1)/(p4 - p1),   t3 = (p3 - p1)/(p4 - p1)

   does not change under any linear map p -> a p + b. So a short stretch of
   the detector, where the dispersion is close to linear, gives the same
   code as the matching stretch of the line list in wavelength. If the
   dispersion runs the other way (a < 0), the matching code is
   (1 - t3, 1 - t2).
2. **Index.** The codes of every 4-line pattern among neighboring
   reference lines go into a KD-tree. For each line, patterns are made with
   up to `nnear_ref` following lines. The reference is denser than what is
   detected, because faint and missing lines are skipped, so this has to
   reach further than for the detected lines.
3. **Hypotheses.** Every detected pattern is looked up in the tree. Each
   code that matches gives a local linear solution, lambda = a x + b, from
   the four line pairs.
4. **Verification.** Each hypothesis is scored by how many detected lines
   within a window around its pattern land on a reference line.
5. **Growing.** The best distinct hypotheses are grown outwards, re-matching
   and refitting polynomials of rising degree, until they cover all lines.
   The solution with the most matched lines (and then the smallest rms)
   wins. The chance of getting that many matches at random is reported as
   well.

No prior on the wavelength range or the dispersion is needed. If priors
are given, they only remove hypotheses early.
"""

import numpy as np
from itertools import combinations
from numpy.polynomial import Chebyshev
from scipy.spatial import cKDTree

from ..aperture import SmoothFunction

__all__ = ['quad_codes', 'ReferenceIndex', 'solve_blind', 'WavelengthSolution',
           'match_lines', 'fit_solution', 'refine_solution', 'transfer_solution']


def quad_codes(pos, nnear):
    """Codes of all 4-line patterns whose ends are at most `nnear` lines apart.

    For lines i < a < b < j (with ``3 <= j - i <= nnear``) the code is
    ``((p_a - p_i)/(p_j - p_i), (p_b - p_i)/(p_j - p_i))``, which does not
    change under a linear map of the positions.

    Parameters
    ----------
    pos : array_like
        Sorted line positions (pixels or wavelengths).
    nnear : int
        Largest index difference between the two end lines of a pattern.

    Returns
    -------
    codes : ndarray, shape (M, 2)
        The codes (t2, t3).
    idx : ndarray of int, shape (M, 4)
        Line indices (p1, p2, p3, p4) of each pattern.
    """
    pos = np.asarray(pos, float)
    n = pos.size
    codes, idx = [], []
    for i in range(n):
        for j in range(i+3, min(n, i+nnear+1)):
            span = pos[j] - pos[i]
            if span <= 0:
                continue
            for a, b in combinations(range(i+1, j), 2):
                codes.append(((pos[a]-pos[i])/span, (pos[b]-pos[i])/span))
                idx.append((i, a, b, j))
    if not codes:
        return np.zeros((0, 2)), np.zeros((0, 4), int)
    return np.array(codes), np.array(idx, int)


class ReferenceIndex:
    """KD-tree of 4-line codes of a reference line list.

    Parameters
    ----------
    wave : array_like
        Reference wavelengths (sorted here).
    strength : array_like, optional
        Relative strengths; with `maxlines`, only the strongest are used.
    nnear : int, optional
        How far (in lines) a pattern may reach.  Default is 12.
    maxlines : int, optional
        Keep only the `maxlines` strongest lines (needs `strength`).
        Default is None (keep all).

    Attributes
    ----------
    wave : ndarray
        Sorted reference wavelengths.
    strength : ndarray or None
        Strengths in the same order.
    nnear : int
        Pattern reach.
    codes : ndarray, shape (M, 2)
        Codes of all patterns (see :func:`quad_codes`).
    idx : ndarray of int, shape (M, 4)
        Line indices of each pattern.
    tree : scipy.spatial.cKDTree or None
        Tree of the codes; None if there are none.
    """

    def __init__(self, wave, strength=None, nnear=12, maxlines=None):
        """Build the index; see the class docstring.

        Parameters
        ----------
        wave, strength, nnear, maxlines
            See the class docstring.
        """
        wave = np.asarray(wave, float)
        order = np.argsort(wave)
        wave = wave[order]
        if strength is not None:
            strength = np.asarray(strength, float)[order]
            if maxlines is not None and wave.size > maxlines:
                keep = np.sort(np.argsort(strength)[::-1][:maxlines])
                wave, strength = wave[keep], strength[keep]
        self.wave = wave
        self.strength = strength
        self.nnear = int(nnear)
        self.codes, self.idx = quad_codes(wave, self.nnear)
        self.tree = cKDTree(self.codes) if len(self.codes) else None

    def __len__(self):
        """Number of reference lines.

        Returns
        -------
        n : int
            Number of lines in the index.
        """
        return self.wave.size

    def __repr__(self):
        """Short description with the number of lines and codes.

        Returns
        -------
        text : str
            Representation string.
        """
        return 'ReferenceIndex({:d} lines, {:d} codes)'.format(self.wave.size, len(self.codes))


class WavelengthSolution:
    """A wavelength solution lambda(x) with the line matches behind it.

    Parameters
    ----------
    function : SmoothFunction
        lambda(x) on the domain of x (e.g. s along an aperture).
    x : array_like
        Matched line positions.
    wave : array_like
        Reference wavelengths of the matched lines.
    nlines : int
        Number of detected lines.
    tol : float
        Match tolerance, in units of x.
    meta : dict, optional
        Extra information (see below).

    Attributes
    ----------
    function : SmoothFunction
        lambda(x).
    x, wave : ndarray
        Matched line positions and reference wavelengths.
    resid : ndarray
        Residuals in wavelength.
    rms_pix : float
        rms of the residuals in units of x (inf if there are no matches).
    nlines : int
        Number of detected lines.
    tol : float
        Match tolerance, in units of x.
    meta : dict
        Includes ``p_random`` (chance of this many matches for one random
        solution), ``p_false`` (the same times the number of hypotheses
        tested) and ``reliable`` (p_false < 1e-3), when computed.
    """

    def __init__(self, function, x, wave, nlines, tol, meta=None):
        """Store the solution and compute its residuals; see the class docstring.

        Parameters
        ----------
        function, x, wave, nlines, tol, meta
            See the class docstring.
        """
        self.function = function
        self.x = np.asarray(x, float)
        self.wave = np.asarray(wave, float)
        self.nlines = int(nlines)
        self.tol = tol
        self.meta = {} if meta is None else meta
        self.resid = self.wave - function(self.x)
        disp = np.abs(function.derivative(self.x))
        self.rms_pix = float(np.sqrt(np.mean((self.resid/disp)**2))) if self.x.size else np.inf

    @property
    def nmatch(self):
        """Number of matched lines.

        Returns
        -------
        n : int
            Length of `x`.
        """
        return self.x.size

    def __call__(self, x):
        """Wavelength at x.

        Parameters
        ----------
        x : array_like
            Positions.

        Returns
        -------
        wave : ndarray or float
            lambda(x).
        """
        return self.function(x)

    def dispersion(self, x):
        """Dispersion dlambda/dx at x.

        Parameters
        ----------
        x : array_like
            Positions.

        Returns
        -------
        disp : ndarray or float
            Derivative of the solution (signed).
        """
        return self.function.derivative(x)

    def __repr__(self):
        """Short description: wavelength range, matches, rms and p_false.

        Returns
        -------
        text : str
            Representation string; ends with "UNRELIABLE" if the solution is
            flagged as not reliable.
        """
        x0, x1 = self.function._cheb.domain if self.function.kind == 'poly' else (0, 0)
        w0, w1 = self.function(x0), self.function(x1)
        return ('WavelengthSolution({:.2f}-{:.2f}, {:d}/{:d} lines, rms {:.3f} px, '
                'p_false {:.1e}{})').format(float(w0), float(w1), self.nmatch, self.nlines,
                                            self.rms_pix, self.meta.get('p_false', np.nan),
                                            '' if self.meta.get('reliable', True) else ', UNRELIABLE')


def match_lines(xpred_wave, ref_wave, tol_wave):
    """One-to-one matches of predicted wavelengths to reference lines.

    Each predicted wavelength is paired with its nearest reference line if it
    is within the tolerance; when several detected lines pair with the same
    reference line, only the closest is kept.

    Parameters
    ----------
    xpred_wave : array_like
        Predicted wavelengths of the detected lines.
    ref_wave : array_like
        Sorted reference wavelengths (at least 2).
    tol_wave : float or array_like
        Match tolerance in wavelength, scalar or one per detected line.

    Returns
    -------
    det_idx : ndarray of int
        Indices of the matched detected lines, in increasing order.
    ref_idx : ndarray of int
        Indices of the matching reference lines.
    """
    ref = np.asarray(ref_wave)
    pw = np.asarray(xpred_wave)
    j = np.clip(np.searchsorted(ref, pw), 1, ref.size-1)
    left, right = ref[j-1], ref[j]
    jj = np.where(np.abs(pw-left) < np.abs(pw-right), j-1, j)
    d = np.abs(pw - ref[jj])
    tol = np.broadcast_to(np.asarray(tol_wave, float), pw.shape)
    ok = d < tol
    di = np.nonzero(ok)[0]
    rj = jj[ok]
    # keep the closest detected line for each reference line
    order = np.argsort(d[ok])
    seen = set()
    keep = []
    for k in order:
        if rj[k] not in seen:
            seen.add(rj[k])
            keep.append(k)
    keep = np.array(sorted(keep, key=lambda k: di[k]), int)
    return di[keep], rj[keep]


def fit_solution(x, wave, deg, domain, weights=None, clip=3.0, niter=3, floor_pix=0.05):
    """Robust Chebyshev fit lambda(x).

    Points beyond `clip` robust sigmas are dropped, but the sigma is never
    taken below `floor_pix` pixels (a near-perfect fit must not reject good
    lines over a few thousandths of a pixel).

    Parameters
    ----------
    x : array_like
        Line positions.
    wave : array_like
        Wavelengths of the lines.
    deg : int
        Polynomial degree; lowered to ``max(len(x) - 2, 1)`` if needed.
    domain : tuple of float
        (xmin, xmax) domain of the Chebyshev series.
    weights : array_like, optional
        Fit weights.  Default is None (equal weights).
    clip : float, optional
        Clipping threshold, in robust sigma.  Default is 3.0.
    niter : int, optional
        Maximum number of fit-and-clip iterations.  Default is 3.
    floor_pix : float, optional
        Floor on the clipping sigma, in pixels.  Default is 0.05.

    Returns
    -------
    func : SmoothFunction
        The fitted polynomial.
    good : ndarray of bool
        Lines kept in the fit.
    """
    x = np.asarray(x, float)
    wave = np.asarray(wave, float)
    good = np.ones(x.size, bool)
    if x.size >= 2 and np.ptp(x) > 0:
        floor = floor_pix*abs(np.polyfit(x, wave, 1)[0])
    else:
        floor = 0.0
    deg = int(min(deg, max(x.size-2, 1)))
    for it in range(niter):
        ch = Chebyshev.fit(x[good], wave[good], deg, domain=domain,
                           w=None if weights is None else weights[good])
        r = wave - ch(x)
        mad = 1.4826*np.median(np.abs(r[good])) + 1e-12
        new = np.abs(r) < clip*max(mad, floor, 1e-9)
        if np.array_equal(new, good) or new.sum() < deg+2:
            break
        good = new
    return SmoothFunction.poly(ch.coef, domain), good


def _hypotheses(xdet, index, nnear, tol, flip):
    """Local linear hypotheses from matching codes.

    Parameters
    ----------
    xdet : ndarray
        Sorted detected line positions.
    index : ReferenceIndex
        Index of the reference codes.
    nnear : int
        Pattern reach among detected lines.
    tol : float
        Code-space search radius.
    flip : bool
        Look up the codes of a reversed dispersion, (1 - t3, 1 - t2).

    Returns
    -------
    hyp : ndarray, shape (H, 3)
        ``(a, b, xcenter)`` of each hypothesis lambda = a x + b, with xcenter
        the mean position of the pattern's four lines.
    """
    codes, didx = quad_codes(xdet, nnear)
    if len(codes) == 0 or index.tree is None:
        return np.zeros((0, 3))
    q = np.column_stack([1-codes[:, 1], 1-codes[:, 0]]) if flip else codes
    hits = index.tree.query_ball_point(q, r=tol)
    dsel, rsel = [], []
    for k, h in enumerate(hits):
        if h:
            dsel.extend([k]*len(h))
            rsel.extend(h)
    if not dsel:
        return np.zeros((0, 3))
    dsel = np.array(dsel)
    rsel = np.array(rsel)
    X = xdet[didx[dsel]]                     # (H, 4)
    W = index.wave[index.idx[rsel]]          # (H, 4)
    if flip:
        W = W[:, ::-1]
    xm = X.mean(1, keepdims=True)
    wm = W.mean(1, keepdims=True)
    a = np.sum((X-xm)*(W-wm), 1)/np.sum((X-xm)**2, 1)
    b = wm[:, 0] - a*xm[:, 0]
    return np.column_stack([a, b, xm[:, 0]])


def solve_blind(x, ref, flux=None, x_err=None, domain=None, deg=4, nnear=6, tol=0.006,
                window=0.12, tol_pix=None, maxdet=60, ntry=40, wave_range=None,
                disp_range=None, verbose=False, fwhm=None, levels='auto',
                reldisp_range=None):
    """Find the wavelength solution of detected lines with no prior.

    Parameters
    ----------
    x : array_like
        Detected line positions (pixels, or s along an aperture).
    ref : ReferenceIndex or array_like
        Reference index, or an array of reference wavelengths.
    flux : array_like, optional
        Line fluxes; the brightest `maxdet` lines are used for the patterns.
    x_err : array_like, optional
        Position errors; used to set the default `tol_pix`.
    domain : tuple of float, optional
        (xmin, xmax) range of x the solution is for (default the range of x).
    deg : int, optional
        Final polynomial degree.  Default is 4.
    nnear : int, optional
        Pattern reach among detected lines.  Default is 6.
    tol : float, optional
        Code tolerance.  Default is 0.006.
    window : float, optional
        Fraction of the domain used to verify a local hypothesis.
        Default is 0.12.
    tol_pix : float, optional
        Match tolerance in x units.  Default is 3 times the median position
        error, at least 0.3 (0.3 if `x_err` is not given).
    maxdet : int, optional
        Number of the brightest lines used for the patterns.  Default is 60.
    ntry : int, optional
        Maximum number of distinct hypotheses grown.  Default is 40.
    wave_range : tuple of float, optional
        (min, max) prior on the wavelength range covered.
    disp_range : tuple of float, optional
        (min, max) prior on the absolute dispersion.
    verbose : bool, optional
        Print progress.  Default is False.
    fwhm : float, optional
        Measured FWHM of the detected lines, in units of `x`.  With it and a
        line list with strengths, the search runs at several resolution
        levels (:func:`~prismatic.wavecal.multires.solve_blind_multires`).
    levels : 'auto', sequence of float or None, optional
        Resolving powers of those levels: 'auto' (the default) uses
        :data:`~prismatic.wavecal.multires.LEVELS`; None searches the list
        as given only.
    reldisp_range : tuple of float, optional
        (min, max) prior on the relative dispersion |dlambda/dx| / lambda at
        the hypothesis (used by the resolution levels).

    Returns
    -------
    sol : WavelengthSolution or None
        The best solution (smallest chance probability), or None if nothing
        convincing was found.  ``sol.meta`` holds the significance (see
        :func:`_significance`) and ``ntried``.
    """
    if not isinstance(ref, ReferenceIndex):
        ref = ReferenceIndex(ref)
    if (levels is not None and fwhm is not None and np.isfinite(fwhm) and fwhm > 0
            and ref.strength is not None):
        from .multires import solve_blind_multires, LEVELS
        return solve_blind_multires(x, ref, float(fwhm), flux=flux, x_err=x_err, domain=domain,
                                    deg=deg, levels=LEVELS if levels == 'auto' else levels,
                                    verbose=verbose, nnear=nnear, tol=tol, window=window,
                                    tol_pix=tol_pix, maxdet=maxdet, ntry=ntry,
                                    wave_range=wave_range, disp_range=disp_range)
    x = np.asarray(x, float)
    order = np.argsort(x)
    x = x[order]
    flux = None if flux is None else np.asarray(flux, float)[order]
    if domain is None:
        domain = (x.min(), x.max())
    span = domain[1] - domain[0]
    if tol_pix is None:
        tol_pix = 0.3
        if x_err is not None:
            xe = np.asarray(x_err, float)
            xe = xe[np.isfinite(xe)]
            if xe.size:
                tol_pix = max(0.3, 3*np.median(xe))
    # lines used for the patterns: the brightest ones
    if flux is not None and x.size > maxdet:
        sel = np.sort(np.argsort(flux)[::-1][:maxdet])
    else:
        sel = np.arange(x.size)
    xp = x[sel]
    hyp = np.vstack([_hypotheses(xp, ref, nnear, tol, flip=False),
                     _hypotheses(xp, ref, nnear, tol, flip=True)])
    if verbose:
        print('hypotheses:', len(hyp))
    if len(hyp) == 0:
        return None
    a, b, xc = hyp.T
    keep = np.isfinite(a) & (a != 0)
    w0, w1 = a*domain[0]+b, a*domain[1]+b
    lo, hi = np.minimum(w0, w1), np.maximum(w0, w1)
    pad = 0.5*(hi-lo)
    keep &= (hi > ref.wave[0]-pad) & (lo < ref.wave[-1]+pad)
    if wave_range is not None:
        keep &= (hi > wave_range[0]) & (lo < wave_range[1])
    if disp_range is not None:
        keep &= (np.abs(a) >= disp_range[0]) & (np.abs(a) <= disp_range[1])
    if reldisp_range is not None:
        lc = a*xc + b
        rel = np.abs(a)/np.where(lc > 0, lc, np.inf)
        keep &= (lc > 0) & (rel >= reldisp_range[0]) & (rel <= reldisp_range[1])
    a, b, xc = a[keep], b[keep], xc[keep]
    if a.size == 0:
        return None
    # verify each local hypothesis on the lines in a window around it; the
    # window holds at least ~12 lines (all of them for sparse spectra)
    W = min(max(window, 10.0/max(x.size, 1))*span, 2*span)
    # Score: how unlikely the matches in the window are by chance.  A line
    # lands within +-tol of a reference line at random with probability
    # p = 2 tol |a| rho, rho the reference density over the window, so a
    # hypothesis with a large dispersion does not win just by being lenient.
    from scipy.stats import binom
    scores = np.zeros(a.size)
    nmat = np.zeros(a.size, int)
    rw = ref.wave
    for start in range(0, a.size, 20000):
        sl = slice(start, start+20000)
        aa, bb, cc = a[sl, None], b[sl, None], xc[sl, None]
        inwin = np.abs(x[None, :] - cc) <= W/2
        pw = aa*x[None, :] + bb
        j = np.clip(np.searchsorted(rw, pw), 1, rw.size-1)
        d = np.minimum(np.abs(pw - rw[j-1]), np.abs(pw - rw[j]))
        k = np.sum(inwin & (d < tol_pix*np.abs(aa)), axis=1)
        n = np.sum(inwin, axis=1)
        wlo = a[sl]*(xc[sl]-W/2) + b[sl]
        whi = a[sl]*(xc[sl]+W/2) + b[sl]
        w0, w1 = np.minimum(wlo, whi), np.maximum(wlo, whi)
        nref = np.searchsorted(rw, w1) - np.searchsorted(rw, w0)
        rho = nref/np.maximum(w1-w0, 1e-12)
        p = np.clip(2*tol_pix*np.abs(a[sl])*rho, 1e-6, 1-1e-9)
        scores[sl] = -binom.logsf(k-1, np.maximum(n, 1), p)
        nmat[sl] = k
    # distinct best hypotheses
    order = np.argsort(scores)[::-1]
    tried = []
    best = None
    for k in order:
        if len(tried) >= ntry:
            break
        if nmat[k] < 4 or scores[k] < 5:
            break
        if any(abs(a[k]/a2 - 1) < 0.01 and abs((a[k]*xc[k]+b[k]) - (a2*xc[k]+b2)) < 2*tol_pix*abs(a2)
               for a2, b2 in tried):
            continue
        tried.append((a[k], b[k]))
        sol = _grow(x, rw, a[k], b[k], xc[k], domain, deg, tol_pix, window)
        if sol is None:
            continue
        if verbose:
            print('  try', len(tried), 'score', scores[k], '->', sol)
        _significance(sol, x.size, rw, domain, tol_pix, a.size)
        if best is None or sol.meta['logp'] < best.meta['logp']:
            best = sol
        # stop early once a solution is far beyond chance and covers most lines
        if best.meta['p_false'] < 1e-12 and best.nmatch > 0.5*x.size:
            break
    if best is None:
        return None
    best.meta['ntried'] = len(tried)
    return best


def _significance(sol, nlines, rw, domain, tol_pix, nhyp, threshold=1e-3, tuned=True):
    """Chance that a wrong solution matches this well; sets ``sol.meta``.

    Each detected line lands within +-tol of some reference line at random
    with probability p = 2 tol |dlambda/dx| rho (rho the reference density
    within +-50 dispersions of its predicted wavelength).  The four lines of
    the seed pattern match by construction, so they are not counted, and
    neither are the chance matches bought by the polynomial terms above
    linear (terms tuned to catch lines): about one per term for a dense list
    such as ThAr at low resolution (n p >= 1), fewer for a sparse one.
    p_false multiplies by the number of hypotheses tested (look-elsewhere),
    and the solution is called reliable if p_false is below `threshold`.

    Parameters
    ----------
    sol : WavelengthSolution
        Solution; ``sol.meta['xall']`` must hold all detected positions.
    nlines : int
        Number of detected lines (not used).
    rw : ndarray
        Sorted reference wavelengths.
    domain : tuple of float
        Domain of x (not used).
    tol_pix : float
        Match tolerance in x units.
    nhyp : int
        Number of hypotheses tested.
    threshold : float, optional
        p_false below which the solution is reliable.  Default is 1e-3.
    tuned : bool, optional
        The polynomial terms above linear were fitted to these lines (a
        blind solve).  For a solution whose shape came from elsewhere (a
        guess or a transfer) pass False: no matches are discounted for
        them.  Default is True.

    Notes
    -----
    Sets ``p_line``, ``logp``, ``p_random``, ``nhypotheses``, ``p_false`` and
    ``reliable`` in ``sol.meta``.  Returns nothing.
    """
    from scipy.stats import binom
    # chance of a match for every detected line, from the reference density
    # near its predicted wavelength (+-50 dispersions)
    pw = sol.function(sol.meta['xall'])
    disp = np.abs(sol.function.derivative(sol.meta['xall']))
    h = 50*disp
    nnear = np.searchsorted(rw, pw+h) - np.searchsorted(rw, pw-h)
    inref = (pw > rw[0]) & (pw < rw[-1])
    pi = np.clip(2*tol_pix*disp*nnear/(2*h), 0, 1)[inref]
    n = int(inref.sum())
    p1 = float(np.clip(pi.mean() if n else 1.0, 1e-12, 1.0))
    # the four lines of the pattern that seeded the solution match by
    # construction, so they do not count (as in astrometry.net).  The seed
    # fixes a linear solution; each higher polynomial term was then tuned to
    # catch lines, and in a dense line list each such term buys about one
    # chance match, so those do not count either
    f = sol.function
    deg = len(f._cheb.coef) - 1 if getattr(f, 'kind', '') == 'poly' else 1
    # expected chance matches bought by each term above linear: about one
    # when the list is dense (n p1 >= 1), negligible when it is sparse
    nextra = int(round(max(deg - 1, 0)*min(1.0, n*p1))) if tuned else 0
    nseed = 4 + nextra
    k = max(sol.nmatch, sol.meta.get('nmatch_all', 0)) - nseed
    n = max(n - nseed, 1)
    # matches can not outnumber the lines that could match (those predicted
    # inside the list's range); without this cap a wrong solution that puts
    # most lines outside the list got logp = -inf, i.e. p_false = 0
    k = min(k, n)
    logp = float(binom.logsf(k-1, n, p1)) if k > 0 else 0.0
    sol.meta['p_line'] = p1
    sol.meta['logp'] = logp
    sol.meta['p_random'] = float(np.exp(logp))
    sol.meta['nhypotheses'] = int(nhyp)
    sol.meta['p_false'] = float(min(1.0, np.exp(logp + np.log(max(nhyp, 1)))))
    sol.meta['reliable'] = bool(sol.meta['p_false'] < threshold)


def _fit_best_degree(x, wave, maxdeg, domain, cap_pix=0.3):
    """Robust fit with the degree (1..maxdeg) chosen by the BIC.

    Extra terms that the lines do not need make the solution swing beyond
    the outermost lines, so the lowest adequate degree is preferred (a higher
    degree must lower the BIC by more than 2).  All degrees are judged on the
    same lines, with residuals capped at `cap_pix` pixels (a truncated-quadratic
    loss), so a fit that clips a line does not look better for it.

    Parameters
    ----------
    x : array_like
        Line positions.
    wave : array_like
        Wavelengths of the lines.
    maxdeg : int
        Highest degree tried.
    domain : tuple of float
        (xmin, xmax) domain of the fit.
    cap_pix : float, optional
        Residual cap, in pixels.  Default is 0.3.

    Returns
    -------
    func : SmoothFunction
        The chosen fit.
    good : ndarray of bool
        Lines kept in it.
    """
    x = np.asarray(x, float)
    wave = np.asarray(wave, float)
    n = x.size
    disp = abs(np.polyfit(x, wave, 1)[0]) if n >= 2 and np.ptp(x) > 0 else 1.0
    cap = cap_pix*disp
    best = None
    for d in range(1, int(maxdeg)+1):
        if n <= d + 2:
            break
        f, g = fit_solution(x, wave, d, domain)
        r = wave - f(x)
        rss = max(float(np.sum(np.minimum(r**2, cap**2))), 1e-30)
        bic = n*np.log(rss/n) + (d+1)*np.log(n)
        if best is None or bic < best[0] - 2.0:
            best = (bic, f, g)
    if best is None:
        return fit_solution(x, wave, 1, domain)
    return best[1], best[2]


def _plausible(func, domain, a0, maxratio=3.0):
    """Check that a solution's dispersion is physically plausible.

    Parameters
    ----------
    func : SmoothFunction
        Candidate lambda(x).
    domain : tuple of float
        Range of x checked (65 points).
    a0 : float
        Dispersion of the starting hypothesis.
    maxratio : float, optional
        Largest allowed ratio.  Default is 3.0.

    Returns
    -------
    ok : bool
        True if the dispersion keeps the sign of `a0`, varies by less than
        `maxratio` over the range, and stays within a factor `maxratio` of
        ``|a0|``.
    """
    xs = np.linspace(domain[0], domain[1], 65)
    d = func.derivative(xs)
    if np.any(np.sign(d) != np.sign(a0)):
        return False
    d = np.abs(d)
    return (d.max()/d.min() < maxratio) and (d.max() < maxratio*abs(a0)) and \
        (d.min() > abs(a0)/maxratio)


def _grow(x, rw, a, b, xc, domain, deg, tol_pix, window, start=0.04, step=0.1,
          tol_min=0.05, crowd=3.0):
    """Grow a local linear hypothesis into a full solution.

    Starts from the lines within +-start*span of the pattern and widens the
    range by `step` of its width on each side per iteration, so the
    extrapolated solution stays accurate to within the match tolerance.
    Lines are matched strictly: tol_pix inside the fitted range, and outside
    it 1.5 tol_pix plus the extrapolation uncertainty (the difference from a
    fit one degree lower), at most max(3, 4 tol_pix).  With a dense line list
    a looser tolerance gives many chance matches.  The degree rises with the
    number of matched lines (about 2 per coefficient while growing).  At the
    end :func:`_finalize` matches every line at the full degree.

    Parameters
    ----------
    x : ndarray
        Sorted detected line positions.
    rw : ndarray
        Sorted reference wavelengths.
    a, b : float
        Hypothesis lambda = a x + b.
    xc : float
        Center of the seed pattern.
    domain : tuple of float
        (xmin, xmax) domain of the solution.
    deg : int
        Final polynomial degree.
    tol_pix : float
        Match tolerance in x units.
    window : float
        Verification window fraction (not used here).
    start : float, optional
        Initial half-range as a fraction of the domain.  Default is 0.04.
    step : float, optional
        Growth per iteration as a fraction of the fitted range.  Default is 0.1.
    tol_min : float, optional
        Smallest match tolerance, in pixels.  Default is 0.05.
    crowd : float, optional
        Reference lines with a neighbor closer than `crowd` pixels are left
        out while enough isolated ones remain.  Default is 3.0.

    Returns
    -------
    sol : WavelengthSolution or None
        The grown solution, or None if the hypothesis fails.
    """
    span = domain[1] - domain[0]
    func = SmoothFunction.poly(Chebyshev.fit([domain[0], domain[1]],
                                             [a*domain[0]+b, a*domain[1]+b], 1,
                                             domain=domain).coef, domain)
    # start with the lines near the pattern: +-start*span, but at least the
    # 5 nearest lines (sparse spectra)
    near = np.sort(np.abs(x - xc))
    h0 = max(start*span, near[min(4, near.size-1)] + 1e-6)
    flo, fhi = xc - h0, xc + h0                       # range of fitted lines
    g = 0.0
    prev = None
    alt = None
    maxtol = max(3.0, 4*tol_pix)
    gaps = np.diff(rw)
    near = np.minimum(np.concatenate([[np.inf], gaps]), np.concatenate([gaps, [np.inf]]))
    excluded = np.zeros(x.size, bool)
    for it in range(300):
        lo, hi = max(flo - g, domain[0]), min(fhi + g, domain[1])
        inwin = (x >= lo) & (x <= hi) & ~excluded
        disp = np.abs(func.derivative(x))
        # outside the fitted range the tolerance grows by the extrapolation
        # uncertainty, estimated as the difference from a fit one degree lower
        outside = (x < flo) | (x > fhi)
        extra = 0.0 if alt is None else np.abs(func(x) - alt(x))/disp
        tolw = np.where(outside, np.minimum(1.5*tol_pix + extra, maxtol), tol_pix)
        di, rj = match_lines(func(x[inwin]), rw, (tolw*disp)[inwin])
        idx = np.nonzero(inwin)[0][di]
        if idx.size < 3:
            return None
        # leave out lines blended in the reference while growing, as long as
        # enough isolated ones remain
        iso = near[rj] > crowd*disp[idx]
        if iso.sum() >= 6:
            idx, rj = idx[iso], rj[iso]
        d = int(min(deg, max(1, (idx.size-1)//2)))
        nfunc, good = fit_solution(x[idx], rw[rj], d, domain, clip=3.0, floor_pix=0.02)
        # The new lines must not disturb the fit of the lines matched before:
        # a wrong match across a gap bends the polynomial to fit it, which
        # shows up as larger residuals of the old lines.  Then the new lines
        # outside the old range are set aside and the old solution kept.
        if prev:
            old = np.array(sorted(prev))
            dold = np.abs(nfunc.derivative(x[old]))
            r_new = (prev_wave - nfunc(x[old]))/dold
            r_old = (prev_wave - func(x[old]))/dold
            s_new = 1.4826*np.median(np.abs(r_new)) + np.sqrt(np.mean(r_new**2))
            s_old = 1.4826*np.median(np.abs(r_old)) + np.sqrt(np.mean(r_old**2))
            if s_new > 2.0*s_old + 2*tol_min:
                newl = idx[outside[idx]]
                if newl.size == 0:
                    return None
                excluded[newl] = True
                g *= 1.6
                if lo <= domain[0] and hi >= domain[1] and g > 2*span:
                    break
                continue
        func = nfunc
        alt = None
        if d >= 2:
            alt, _ = fit_solution(x[idx][good], rw[rj][good], d-1, domain, niter=1)
        # (checked only where there are lines: a local fit may wander outside)
        if not _plausible(func, (max(lo, x[idx].min()), min(hi, x[idx].max())), a):
            return None
        matched = frozenset(idx[good].tolist())
        newlo, newhi = x[idx][good].min(), x[idx][good].max()
        full = lo <= domain[0] and hi >= domain[1]
        if full and matched == prev:
            break
        if newlo < flo - 1e-9 or newhi > fhi + 1e-9 or matched != prev:
            # progress: continue from the new fitted range with a normal step
            flo, fhi = min(flo, newlo), max(fhi, newhi)
            g = max(step*(fhi-flo), 0.01*span)
        else:
            # nothing new: reach further (gaps in the line list)
            g *= 1.6
            if full:
                break
        prev = matched
        order = np.array(sorted(prev))
        sel = np.searchsorted(idx, order)
        prev_wave = rw[rj][sel]
    return _finalize(x, rw, func, domain, deg, tol_pix, a, near, crowd, tol_min)


def _finalize(x, rw, func, domain, deg, tol_pix, a, near, crowd=3.0, tol_min=0.05):
    """Final passes from a solution that covers the domain (see `_grow`).

    Matches all lines at full degree with a tolerance that shrinks toward a
    few times the residual scatter, then removes lines that stand out in a
    leave-one-out check.

    Parameters
    ----------
    x : ndarray
        Sorted detected line positions.
    rw : ndarray
        Sorted reference wavelengths.
    func : SmoothFunction
        Starting solution.
    domain : tuple of float
        (xmin, xmax) domain of the solution.
    deg : int
        Highest polynomial degree.
    tol_pix : float
        Starting match tolerance in x units.
    a : float
        Dispersion of the hypothesis (for :func:`_plausible`).
    near : ndarray
        Distance of each reference line to its nearest neighbor.
    crowd : float, optional
        Crowding threshold, in pixels.  Default is 3.0.
    tol_min : float, optional
        Smallest match tolerance, in pixels.  Default is 0.05.

    Returns
    -------
    sol : WavelengthSolution or None
        The solution, with ``meta`` holding ``deg``, ``xall``, ``nmatch_all``
        and ``tol_final``; None if too few lines match or the dispersion is
        not plausible.
    """
    # final passes over everything at full degree; the tolerance shrinks
    # toward a few times the residual scatter, which removes chance matches
    # picked up while extrapolating (they bias the fit, so do it gradually)
    # (reference lines with a neighbor within `crowd` pixels are blended in
    # the lamp, so their measured centroids are pulled: they are left out
    # of the final fits when enough isolated lines remain)
    tol = tol_pix
    for it in range(12):
        disp = np.abs(func.derivative(x))
        di, rj = match_lines(func(x), rw, tol*disp)
        if di.size < 4:
            return None
        iso = near[rj] > crowd*disp[di]
        if iso.sum() >= max(2*(deg+1), 8):
            di, rj = di[iso], rj[iso]
        # degree chosen by the BIC, up to one coefficient per two lines
        func, good = _fit_best_degree(x[di], rw[rj], min(deg, max(1, (di.size-2)//2)), domain)
        if not _plausible(func, domain, a):
            return None
        r = (rw[rj] - func(x[di]))/disp[di]
        scat = 1.4826*np.median(np.abs(r[good]))
        new = max(min(tol, 3*scat), tol_min, 0.6*tol)
        if new >= tol - 1e-6 and it >= 2:
            break
        tol = new
    di, rj = di[good], rj[good]
    # Leave-one-out check: with few lines a single wrong match bends the fit
    # enough to hide in a 3-sigma clip, but it stands out when the fit is
    # made without it.
    ncoef = len(func.to_dict().get('coef', [0, 0]))
    while di.size > ncoef + 3:
        dsp = np.abs(func.derivative(x[di]))
        loo = np.zeros(di.size)
        for m in range(di.size):
            keep = np.arange(di.size) != m
            f_m, _ = fit_solution(x[di][keep], rw[rj][keep], ncoef-1, domain, niter=1)
            loo[m] = abs(rw[rj][m] - f_m(x[di][m]))/dsp[m]
        worst = int(np.argmax(loo))
        rest = np.delete(loo, worst)
        scale = max(1.4826*np.median(rest), tol_min)
        if loo[worst] < 5*scale:
            break
        di, rj = np.delete(di, worst), np.delete(rj, worst)
        func, _ = fit_solution(x[di], rw[rj], ncoef-1, domain, niter=1)
    # all lines that match the final solution (blended ones included) count
    # toward its significance
    disp = np.abs(func.derivative(x))
    dall, rall = match_lines(func(x), rw, tol*disp)
    return WavelengthSolution(func, x[di], rw[rj], nlines=x.size, tol=tol_pix,
                              meta={'deg': deg, 'xall': x, 'nmatch_all': int(dall.size),
                                    'tol_final': float(tol)})


def refine_solution(x, ref, guess, domain, deg=4, tol_pix=None, x_err=None, tol_start=1.5,
                    nhyp=1, crowd=3.0):
    """Wavelength solution starting from an approximate one (no blind search).

    Parameters
    ----------
    x : array_like
        Detected line positions.
    ref : ReferenceIndex or array_like
        Reference index, or an array of reference wavelengths.
    guess : callable
        Approximate lambda(x) (e.g. from another aperture, shifted).
    domain : tuple of float
        (xmin, xmax) domain of the solution.
    deg : int, optional
        Highest polynomial degree.  Default is 4.
    tol_pix : float, optional
        Final match tolerance in x units.  Default is 3 times the median of
        `x_err`, at least 0.3 (0.3 if `x_err` is not given).
    x_err : array_like, optional
        Position errors; used to set the default `tol_pix`.
    tol_start : float, optional
        Initial match tolerance in pixels (the guess's accuracy).
        Default is 1.5.
    nhyp : int, optional
        Number of guesses tried (for the false-alarm probability).
        Default is 1.
    crowd : float, optional
        Crowding threshold for reference lines, in pixels.  Default is 3.0.

    Returns
    -------
    sol : WavelengthSolution or None
        The solution (``meta['method'] = 'guess'``), or None if it fails.
    """
    # only the wavelengths are needed (no pattern index)
    rw = ref.wave if isinstance(ref, ReferenceIndex) else np.sort(np.asarray(ref, float))
    x = np.sort(np.asarray(x, float))
    if tol_pix is None:
        tol_pix = 0.3
        if x_err is not None:
            xe = np.asarray(x_err, float)
            xe = xe[np.isfinite(xe)]
            if xe.size:
                tol_pix = max(0.3, 3*np.median(xe))
    gaps = np.diff(rw)
    near = np.minimum(np.concatenate([[np.inf], gaps]), np.concatenate([gaps, [np.inf]]))
    xs = np.linspace(domain[0], domain[1], 50)
    func = SmoothFunction.poly(Chebyshev.fit(xs, guess(xs), min(deg, 5), domain=domain).coef, domain)
    a0 = float(func.derivative(0.5*(domain[0]+domain[1])))
    # a few passes from the loose starting tolerance down to tol_pix
    for tol in np.geomspace(tol_start, tol_pix, 4):
        disp = np.abs(func.derivative(x))
        di, rj = match_lines(func(x), rw, tol*disp)
        if di.size < 4:
            return None
        func, good = _fit_best_degree(x[di], rw[rj], min(deg, max(1, (di.size-2)//2)), domain)
        if not _plausible(func, domain, a0):
            return None
    sol = _finalize(x, rw, func, domain, deg, tol_pix, a0, near, crowd)
    if sol is None:
        return None
    _significance(sol, x.size, rw, domain, tol_pix, nhyp, tuned=False)
    sol.meta['method'] = 'guess'
    return sol


def transfer_solution(ref_s, ref_flux, ref_func, s, flux, x, ref, domain, x_err=None,
                      deg=4, maxlag=None, npeaks=3, fwhm=2.5):
    """Wavelength solution of an aperture from a solved one with a similar arc.

    The two arc spectra are cross-correlated in s.  Each of the `npeaks`
    best lags gives a guess lambda(s) = ref_func(s - lag), refined with
    :func:`refine_solution`.  The look-elsewhere factor is the number of
    independent lags searched (range / fwhm), not the size of a blind search,
    so far fewer lines are needed for a reliable answer.

    Parameters
    ----------
    ref_s, ref_flux : array_like
        Arc spectrum (positions and flux) of the solved aperture.
    ref_func : callable
        Its wavelength solution lambda(s).
    s, flux : array_like
        Arc spectrum of this aperture.
    x : array_like
        Detected line positions in this aperture.
    ref : ReferenceIndex or array_like
        Reference index, or an array of reference wavelengths.
    domain : tuple of float
        (smin, smax) domain of the solution.
    x_err : array_like, optional
        Position errors of the lines.
    deg : int, optional
        Highest polynomial degree.  Default is 4.
    maxlag : float, optional
        Largest lag searched, in samples.  Default is 0.75 times the larger
        of ``domain[1]`` and ``max(ref_s)``.
    npeaks : int, optional
        Number of correlation peaks tried.  Default is 3.
    fwhm : float, optional
        Line FWHM in samples; sets the separation of peaks and the number of
        independent lags.  Default is 2.5.

    Returns
    -------
    sol : WavelengthSolution or None
        The best solution, with ``meta['lag']``, or None.
    """
    if not isinstance(ref, ReferenceIndex):
        ref = ReferenceIndex(ref)
    L = max(domain[1], np.max(ref_s))
    grid = np.arange(-np.ceil(L), np.ceil(L) + 1.0)
    def prep(ss, ff):
        """Resample a spectrum on the lag grid, subtract its median, clip at zero."""
        ff = np.nan_to_num(np.asarray(ff, float))
        g = np.interp(grid, ss, ff, left=0.0, right=0.0)
        g = g - np.median(g[g != 0]) if np.any(g != 0) else g
        return np.clip(g, 0, None)
    a = prep(ref_s, ref_flux)
    b = prep(s, flux)
    cc = np.correlate(b, a, mode='full')            # cc[k]: b shifted against a
    lags = np.arange(-grid.size + 1, grid.size)
    if maxlag is None:
        maxlag = 0.75*L
    okl = np.abs(lags) <= maxlag
    cc = np.where(okl, cc, -np.inf)
    cand = []
    order = np.argsort(cc)[::-1]
    for k in order:
        if not np.isfinite(cc[k]) or len(cand) >= npeaks:
            break
        if all(abs(lags[k] - c) > 3*fwhm for c in cand):
            cand.append(int(lags[k]))
    nhyp = max(int(2*maxlag/fwhm), 1)
    best = None
    for lag in cand:
        # b(t) ~ a(t - lag): a line at s in this aperture is at s - lag in the reference
        guess = (lambda ss, lag=lag: ref_func(np.asarray(ss) - lag))
        sol = refine_solution(x, ref, guess, domain, deg=deg, x_err=x_err, nhyp=nhyp)
        if sol is None:
            continue
        sol.meta['lag'] = lag
        if best is None or sol.meta['logp'] < best.meta['logp']:
            best = sol
    return best
