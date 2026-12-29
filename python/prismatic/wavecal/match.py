"""Blind wavelength solutions: pattern matching of arc lines to a line list.

This works like astrometry.net, but in one dimension.

1. **Codes.** Take four lines with positions p1 < p2 < p3 < p4. The pair

       t2 = (p2 - p1)/(p4 - p1),   t3 = (p3 - p1)/(p4 - p1)

   does not change under any linear map p -> a p + b. So a short stretch of
   the detector, where the dispersion is close to linear, gives the same
   code as the matching stretch of the line list in wavelength. If the
   dispersion runs the other way (a < 0), the matching code is
   (1 - t3, 1 - t2).
2. **Index.** The codes of every 4-line pattern among neighbouring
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
           'match_lines', 'fit_solution']


def quad_codes(pos, nnear):
    """Codes of all 4-line patterns whose ends are at most `nnear` lines apart.

    Parameters
    ----------
    pos : sorted array
    nnear : int

    Returns
    -------
    codes : (M, 2) array of (t2, t3)
    idx : (M, 4) int array of line indices (p1, p2, p3, p4)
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
    wave : array
       Reference wavelengths.
    strength : array, optional
       Relative strengths; with `maxlines`, only the strongest are used.
    nnear : int
       How far (in lines) a pattern may reach.
    maxlines : int, optional
    """

    def __init__(self, wave, strength=None, nnear=12, maxlines=None):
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
        return self.wave.size

    def __repr__(self):
        return 'ReferenceIndex({:d} lines, {:d} codes)'.format(self.wave.size, len(self.codes))


class WavelengthSolution:
    """A wavelength solution lambda(x) with the line matches behind it.

    Attributes
    ----------
    function : SmoothFunction
       lambda(x) on the domain of x (e.g. s along an aperture).
    x, wave : arrays
       Matched line positions and reference wavelengths.
    resid : array
       Residuals in wavelength.
    rms_pix : float
       rms of the residuals in units of x.
    nmatch, nlines : int
       Matched lines and detected lines.
    meta : dict
       p_random (chance of this many matches for one random solution),
       p_false (the same times the number of hypotheses tested) and
       reliable (p_false < 1e-3).
    """

    def __init__(self, function, x, wave, nlines, tol, meta=None):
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
        return self.x.size

    def __call__(self, x):
        return self.function(x)

    def dispersion(self, x):
        return self.function.derivative(x)

    def __repr__(self):
        x0, x1 = self.function._cheb.domain if self.function.kind == 'poly' else (0, 0)
        w0, w1 = self.function(x0), self.function(x1)
        return ('WavelengthSolution({:.2f}-{:.2f}, {:d}/{:d} lines, rms {:.3f} px, '
                'p_false {:.1e}{})').format(float(w0), float(w1), self.nmatch, self.nlines,
                                            self.rms_pix, self.meta.get('p_false', np.nan),
                                            '' if self.meta.get('reliable', True) else ', UNRELIABLE')


def match_lines(xpred_wave, ref_wave, tol_wave):
    """One-to-one matches of predicted wavelengths to reference lines.

    Returns (detected index, reference index) arrays.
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


def fit_solution(x, wave, deg, domain, weights=None, clip=3.0, niter=3):
    """Robust Chebyshev fit lambda(x).  Returns (SmoothFunction, good mask)."""
    x = np.asarray(x, float)
    wave = np.asarray(wave, float)
    good = np.ones(x.size, bool)
    deg = int(min(deg, max(x.size-2, 1)))
    for it in range(niter):
        ch = Chebyshev.fit(x[good], wave[good], deg, domain=domain,
                           w=None if weights is None else weights[good])
        r = wave - ch(x)
        mad = 1.4826*np.median(np.abs(r[good])) + 1e-12
        new = np.abs(r) < clip*max(mad, 1e-9)
        if np.array_equal(new, good) or new.sum() < deg+2:
            break
        good = new
    return SmoothFunction.poly(ch.coef, domain), good


def _hypotheses(xdet, index, nnear, tol, flip):
    """Local linear hypotheses (a, b, xcentre) from matching codes."""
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
                disp_range=None, verbose=False):
    """Find the wavelength solution of detected lines with no prior.

    Parameters
    ----------
    x : array
       Detected line positions (pixels, or s along an aperture).
    ref : ReferenceIndex or array of wavelengths
    flux : array, optional
       Line fluxes; the brightest `maxdet` lines are used for the patterns.
    domain : (xmin, xmax), optional
       Range of x the solution is for (default the range of x).
    deg : int
       Final polynomial degree.
    nnear : int
       Pattern reach among detected lines.
    tol : float
       Code tolerance.
    window : float
       Fraction of the domain used to verify a local hypothesis.
    tol_pix : float, optional
       Match tolerance in x units (default 3x the median position error, at
       least 0.5).
    wave_range, disp_range : optional priors (min, max).

    Returns
    -------
    WavelengthSolution, or None if nothing convincing was found.
    """
    if not isinstance(ref, ReferenceIndex):
        ref = ReferenceIndex(ref)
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
        _significance(sol, x.size, rw, domain, tol_pix, len(hyp))
        if best is None or sol.meta['logp'] < best.meta['logp']:
            best = sol
        # stop early once a solution is far beyond chance and covers most lines
        if best.meta['p_false'] < 1e-12 and best.nmatch > 0.5*x.size:
            break
    if best is None:
        return None
    best.meta['ntried'] = len(tried)
    return best


def _significance(sol, nlines, rw, domain, tol_pix, nhyp, threshold=1e-3):
    """Chance that a wrong solution matches this well; sets sol.meta.

    Each detected line lands within +-tol of some reference line at random
    with probability p = 2 tol |dlambda/dx| rho (rho the reference density).
    The lines that fix the polynomial's coefficients match by construction,
    so they are not counted.  p_false multiplies by the number of hypotheses
    tested (look-elsewhere), and the solution is called reliable if p_false
    is below `threshold`.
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
    ncoef = len(sol.function.to_dict().get('coef', [0, 0]))
    k = sol.nmatch - ncoef
    n = max(n - ncoef, 1)
    logp = float(binom.logsf(k-1, n, p1)) if k > 0 else 0.0
    sol.meta['p_line'] = p1
    sol.meta['logp'] = logp
    sol.meta['p_random'] = float(np.exp(logp))
    sol.meta['nhypotheses'] = int(nhyp)
    sol.meta['p_false'] = float(min(1.0, np.exp(logp + np.log(max(nhyp, 1)))))
    sol.meta['reliable'] = bool(sol.meta['p_false'] < threshold)


def _plausible(func, domain, a0, maxratio=3.0):
    """A dispersion that keeps its sign and varies by less than `maxratio`
    over the domain, and stays within a factor `maxratio` of the hypothesis."""
    xs = np.linspace(domain[0], domain[1], 65)
    d = func.derivative(xs)
    if np.any(np.sign(d) != np.sign(a0)):
        return False
    d = np.abs(d)
    return (d.max()/d.min() < maxratio) and (d.max() < maxratio*abs(a0)) and \
        (d.min() > abs(a0)/maxratio)


def _grow(x, rw, a, b, xc, domain, deg, tol_pix, window, start=0.04, step=0.1,
          tol_min=0.05):
    """Grow a local linear hypothesis into a full solution.

    Starts from the lines within +-start*span of the pattern and widens the
    range by `step` of its width on each side per iteration, so the
    extrapolated solution stays accurate to within the match tolerance.
    Lines are matched strictly: tol_pix inside the fitted range, and outside
    it 1.5 tol_pix plus the extrapolation uncertainty (the difference from a
    fit one degree lower), at most max(3, 4 tol_pix).  With a dense line list
    a looser tolerance gives many chance matches.  The degree rises with the number of matched lines (about 5 per
    coefficient).  At the end every line is matched at the full degree.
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
        d = int(min(deg, max(1, (idx.size-1)//2)))
        nfunc, good = fit_solution(x[idx], rw[rj], d, domain, clip=3.0)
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
    # final passes over everything at full degree; the tolerance shrinks
    # towards a few times the residual scatter, which removes chance matches
    # picked up while extrapolating (they bias the fit, so do it gradually)
    tol = tol_pix
    for it in range(12):
        disp = np.abs(func.derivative(x))
        di, rj = match_lines(func(x), rw, tol*disp)
        if di.size < 4:
            return None
        func, good = fit_solution(x[di], rw[rj], min(deg, max(1, di.size//4)), domain)
        if not _plausible(func, domain, a):
            return None
        r = (rw[rj] - func(x[di]))/disp[di]
        scat = 1.4826*np.median(np.abs(r[good]))
        new = max(min(tol, 3*scat), tol_min, 0.6*tol)
        if new >= tol - 1e-6 and it >= 2:
            break
        tol = new
    di, rj = di[good], rj[good]
    return WavelengthSolution(func, x[di], rw[rj], nlines=x.size, tol=tol_pix,
                              meta={'deg': deg, 'xall': x})
