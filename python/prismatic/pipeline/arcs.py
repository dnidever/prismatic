"""Wavelength solutions of a setup from one or more arc lamps.

A setup can have arcs of several lamps (e.g. a sparse NeHgArXe lamp and a
dense ThAr lamp) and the user can give one line list per lamp.  Which list
belongs to which lamp is not known in advance, and at low resolution a dense
lamp such as ThAr is a forest of blended lines that no blind search can
solve.  The solution therefore runs in four steps:

1. **Seeds.**  Every lamp is tried against every line list: the apertures
   with the most lines are solved blind, and the (lamp, list) pair with the
   most significant solution becomes the *primary* lamp.  Its blind
   solutions that agree with the best one are the seeds.
2. **Transfer.**  Every other aperture gets its solution from the nearest
   solved aperture by cross-correlating the primary lamp's arc spectra (a
   small search, so a few lines suffice), or from its own blind solve when
   that is more significant.  Apertures still not reliable get a second
   transfer from the nearest reliable ones.
3. **Other lamps.**  Each remaining lamp is matched to the remaining list
   that its lines fit best, starting from the primary solution.  Every
   aperture is then refined on that lamp's clean lines (no detected blends,
   no reference line within two line widths of another), and the lines of
   all lamps are fitted together.  The false-alarm probabilities of the lamps are
   independent, so they are combined (Fisher's method).
4. **Consistency.**  In a multi-aperture setup the dispersion and the
   wavelength at the center change smoothly from aperture to aperture.
   Solutions far from the common trend are flagged as not reliable, so a
   wrong solution cannot spread (it once did: two wrong blind seeds in a
   dense ThAr list were transferred to 50 fibers).

With one lamp and one list this reduces to the single-lamp solution with
several cross-checked seeds and the consistency test.

For the orders of an echelle (``echelle=True``), the transfers between
apertures do not work (neighboring orders share few wavelengths).  After
step 2 the reliable orders are carried to the others with
:func:`echelle_chain`: m * lambda at a detector column is nearly the same
in every order, so once the order numbers are known each order is predicted
from the solved ones and refined on its own lines.
"""

import numpy as np

from ..wavecal import find_lines, solve_blind, transfer_solution
from ..wavecal.lines import line_width_x
from ..wavecal.match import refine_solution, WavelengthSolution, _fit_best_degree


def _corr(a, b, maxlag=10):
    """Largest normalized cross-correlation of two spectra within +-maxlag samples.

    Parameters
    ----------
    a, b : array_like
        Spectra (NaN treated as 0; the shorter length is used).
    maxlag : int, optional
        Largest lag tried.  Default 10.

    Returns
    -------
    float
        Peak correlation coefficient (-1 to 1).
    """
    from ..classify.frames import _corr as corr
    return corr(a, b, maxlag=maxlag)


# line overlap above which two arcs are the same lamp (see group_lamps)
MINOVERLAP = 0.35


def _peaks(spec, n):
    """Positions of the brightest local maxima of a spectrum.

    Parameters
    ----------
    spec : array_like
        Spectrum (NaN treated as 0).
    n : int
        Most peaks returned.

    Returns
    -------
    numpy.ndarray
        Positions (samples) of up to `n` local maxima more than 5 robust
        sigma above the median, brightest first.
    """
    q = np.nan_to_num(np.asarray(spec, float))
    q = q - np.median(q)
    if q.size < 3:
        return np.zeros(0)
    d = np.diff(q)
    sig = 1.4826*np.median(np.abs(d - np.median(d)))/np.sqrt(2)
    i = np.arange(1, q.size-1)
    c = i[(q[i] > q[i-1]) & (q[i] >= q[i+1]) & (q[i] > 5*max(sig, 1e-12))]
    return c[np.argsort(q[c])[::-1][:n]].astype(float)


def line_overlap(a, b, n=30, tol=1.5, maxlag=10, far=(30, 110)):
    """How much more than by chance the brightest lines of two arcs coincide.

    Two exposures of one lamp have their lines in the same places even
    when their brightness differs so much (short exposures; saturated
    lines in long ones) that their spectra correlate poorly.  The `n`
    brightest peaks of one spectrum are looked for among the ``3n``
    brightest of the other, within `tol` samples, at the best common
    shift up to `maxlag`.  The share found by chance is measured the same
    way in blocks of shifts within `far` (where no real match is
    expected), and the
    result is the excess over chance, ``(f - f0) / (1 - f0)``: about 0 for
    unrelated spectra and 1 for the same lines.  The larger of the two
    directions is returned.

    Parameters
    ----------
    a, b : array_like
        Spectra along the dispersion.
    n : int, optional
        Peaks tested.  Default 30.
    tol : float, optional
        Match distance in samples.  Default 1.5.
    maxlag : float, optional
        Largest shift tried, in samples.  Default 10.
    far : tuple of float, optional
        Range of shifts (both signs) that measures the chance level, in
        blocks as wide as ``2*maxlag``.  Default (30, 110).

    Returns
    -------
    float
        The excess share (at most 1); 0 if either spectrum has fewer than
        5 peaks.
    """
    near = np.arange(-maxlag, maxlag+0.01, 0.5)
    cs = np.arange(far[0] + maxlag, far[1] - maxlag + 0.01, 2*maxlag)
    if cs.size == 0:
        cs = np.array([0.5*(far[0] + far[1])])
    centers = np.concatenate([-cs, cs])
    best = 0.0
    for x, y in ((a, b), (b, a)):
        pa, pb = _peaks(x, n), np.sort(_peaks(y, 3*n))
        if pa.size < 5 or pb.size < 5:
            return 0.0

        def share(lag):
            """Share of the peaks of x, shifted by lag, near a peak of y."""
            xx = pa + lag
            j = np.clip(np.searchsorted(pb, xx), 1, pb.size-1)
            dmin = np.minimum(np.abs(pb[j]-xx), np.abs(pb[j-1]-xx))
            return float(np.mean(dmin <= tol))

        f = max(share(lag) for lag in near)
        # chance level: the same best-of-the-block statistic over blocks
        # of shifts as wide as `near`, centered away from zero
        f0 = float(np.median([max(share(c+lag) for lag in near) for c in centers]))
        if f0 < 1:
            best = max(best, (f - f0)/(1 - f0))
    return best


def group_lamps(arc_idx, feats, minr=0.8, minoverlap=MINOVERLAP):
    """Group arc frames by lamp.

    Two frames are the same lamp if their spectra correlate (above `minr`)
    or, failing that, if most of the brightest lines of one are at the
    lines of the other (:func:`line_overlap` at least `minoverlap`): this
    keeps exposures of one lamp of very different length together.

    Parameters
    ----------
    arc_idx : list of int
        Indices of the arc frames.
    feats : list of dict
        Classification features; ``'spec'`` (spectrum along the dispersion)
        is used.
    minr : float, optional
        Correlation above which two frames are the same lamp.  Default 0.8.
    minoverlap : float, optional
        Line overlap (excess over chance, see :func:`line_overlap`) above
        which two frames are the same lamp.  Default 0.35: on real arcs,
        FIRE ThAr exposures of 10 to 42 s give 0.42-0.74, while different
        lamps (M2FS ThAr and NeHgArXe), arcs shifted by flexure and random
        spectra give at most 0.21.  A frame joins a group if it is like
        any of its members.

    Returns
    -------
    list of list of int
        The groups, in order of first appearance.
    """
    def same(i, j):
        """True if frames i and j look like the same lamp."""
        a, b = feats[i]['spec'], feats[j]['spec']
        return _corr(a, b) > minr or line_overlap(a, b) >= minoverlap

    groups = []
    for i in arc_idx:
        # a frame joins the first group with any member like it
        for g in groups:
            if any(same(i, j) for j in g):
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def detect_lines(aex):
    """Detect the arc lines of every aperture.

    Parameters
    ----------
    aex : Extraction
        Extracted arc spectra (one per aperture).

    Returns
    -------
    list of astropy.table.Table
        Lines of each aperture (``x``, ``x_err``, ``flux``, ...).
    """
    out = []
    for sp in aex:
        ok = np.isfinite(sp.flux)
        out.append(find_lines(np.where(ok, sp.flux, 0.0), err=np.where(ok, sp.err, np.inf),
                              x=sp.s))
    return out


def _logpf(sol):
    """Natural log of a solution's false-alarm probability (0 if unknown).

    Parameters
    ----------
    sol : WavelengthSolution or None
        The solution.

    Returns
    -------
    float
        log(p_false); 0 for None.
    """
    if sol is None:
        return 0.0
    p = sol.meta.get('p_false')
    if p is None:
        return 0.0
    if p > 0:
        return float(np.log(p))
    # p_false underflowed: rebuild it from log(p_random) and the trials
    return float(sol.meta.get('logp', -700.0) + np.log(max(sol.meta.get('nhypotheses', 1), 1)))


def _agree(sol_a, sol_b, len_a, len_b, maxshift=0.15, maxdisp=0.05):
    """Do two solutions of different apertures describe the same setup?

    Apertures of one setup can be shifted along the dispersion, but their
    dispersions are nearly equal and their wavelength ranges overlap.

    Parameters
    ----------
    sol_a, sol_b : WavelengthSolution
        The solutions.
    len_a, len_b : float
        Lengths of the two apertures.
    maxshift : float, optional
        Largest allowed shift of the central wavelength, as a fraction of
        the wavelength range.  Default 0.15.
    maxdisp : float, optional
        Largest allowed relative difference of the mean dispersion.
        Default 0.05.

    Returns
    -------
    bool
        True if they agree.
    """
    wa = sol_a(np.array([0.0, len_a]))
    wb = sol_b(np.array([0.0, len_b]))
    da, db = (wa[1]-wa[0])/len_a, (wb[1]-wb[0])/len_b
    if da*db <= 0 or abs(da/db - 1) > maxdisp:
        return False
    rng = abs(wa[1]-wa[0])
    return abs(np.mean(wa) - np.mean(wb)) < maxshift*rng


def find_seeds(lamps, refs, aps, nseed=5, log=None, tag=''):
    """Choose the primary (lamp, list) pair and its seed solutions.

    Parameters
    ----------
    lamps : list of dict
        One per lamp: ``'aex'`` (extracted arc), ``'lines'`` (from
        :func:`detect_lines`) and ``'name'``.
    refs : list of ReferenceIndex
        The line lists.
    aps : ApertureSet
        The apertures.
    nseed : int, optional
        Apertures (most lines first) solved blind per (lamp, list) pair.
        Default 5.
    log : DecisionLog, optional
        The log.
    tag : str, optional
        Setup name for the log.

    Returns
    -------
    dict or None
        ``'lamp'``, ``'ref'`` (indices of the primary pair), ``'seeds'``
        (list of (aperture index, solution)), ``'scores'`` (best log p_false
        of every pair), or None if no pair gives any solution.
    """
    best = None
    scores = {}
    for k, lamp in enumerate(lamps):
        order = np.argsort([-len(t) for t in lamp['lines']])
        cand = [j for j in order if len(lamp['lines'][j]) >= 5][:nseed]
        for r, ref in enumerate(refs):
            sols = []
            for j in cand:
                t = lamp['lines'][j]
                sol = solve_blind(t['x'], ref, flux=t['flux'], x_err=t['x_err'],
                                  domain=(0.0, aps[j].length), fwhm=line_width_x(t))
                if sol is not None:
                    sols.append((j, sol))
            if not sols:
                scores[(k, r)] = 0.0
                continue
            sols.sort(key=lambda js: _logpf(js[1]))
            j0, s0 = sols[0]
            # seeds: the best solution and the reliable ones that agree with it
            seeds = [(j0, s0)] + [(j, s) for j, s in sols[1:]
                                  if s.meta.get('reliable') and
                                  _agree(s0, s, aps[j0].length, aps[j].length)]
            score = _logpf(s0)
            scores[(k, r)] = score
            if best is None or score < best['score']:
                best = {'lamp': k, 'ref': r, 'seeds': seeds, 'score': score}
    if best is None:
        return None
    best['scores'] = scores
    if log is not None:
        k, r = best['lamp'], best['ref']
        j0, s0 = best['seeds'][0]
        log.add('wavecal', tag, 'primary lamp {:s} with line list {:d}'.format(lamps[k]['name'], r+1),
                confidence=float(1 - min(1.0, np.exp(best['score']))),
                evidence={'seed_apertures': [int(j) for j, _ in best['seeds']],
                          'seed_range': [float(s0(0.0)), float(s0(aps[j0].length))],
                          'log_p_false': {'{:s}/list{:d}'.format(lamps[a]['name'], b+1): float(v)
                                          for (a, b), v in scores.items()}})
    return best


def assign_lists(lamps, refs, primary, aps, minfrac=0.4):
    """Match every other lamp to the line list its lines fit best.

    Each remaining lamp is refined, in the seed aperture, on every line
    list not taken by the primary lamp, starting from the seed solution;
    the list that matches the largest fraction of its lines is chosen if
    the fraction reaches `minfrac`.

    Parameters
    ----------
    lamps : list of dict
        The lamps (see :func:`find_seeds`).
    refs : list of ReferenceIndex
        The line lists.
    primary : dict
        Result of :func:`find_seeds`.
    aps : ApertureSet
        The apertures.
    minfrac : float, optional
        Smallest fraction of a lamp's lines that must match.  Default 0.4.

    Returns
    -------
    dict
        Lamp index -> (list index, matched fraction) for the lamps that got
        a list.  The primary lamp maps to its own list.
    """
    k0, r0 = primary['lamp'], primary['ref']
    j0, s0 = primary['seeds'][0]
    out = {k0: (r0, 1.0)}
    free = [r for r in range(len(refs)) if r != r0] or [r0]
    for k, lamp in enumerate(lamps):
        if k == k0:
            continue
        t = lamp['lines'][j0]
        if len(t) < 5:
            continue
        bestr = None
        for r in free:
            sol = refine_solution(t['x'], refs[r], s0.function, (0.0, aps[j0].length),
                                  x_err=t['x_err'], tol_start=2.0)
            if sol is None:
                continue
            frac = sol.nmatch/max(len(t), 1)
            if bestr is None or frac > bestr[1]:
                bestr = (r, frac)
        if bestr is not None and bestr[1] >= minfrac:
            out[k] = bestr
    return out


def _fisher(logps):
    """Combine independent p-values with Fisher's method.

    Parameters
    ----------
    logps : list of float
        Natural logs of the p-values.

    Returns
    -------
    float
        Natural log of the combined p-value.
    """
    from scipy.stats import chi2
    logps = [min(lp, 0.0) for lp in logps]
    if not logps:
        return 0.0
    if len(logps) == 1:
        return logps[0]
    return float(chi2.logsf(-2*np.sum(logps), 2*len(logps)))


def _match_within(t, ref, primary_sol, ap, nsig=3.0, min_pix=0.1, maxiter=5):
    """Match a lamp's lines to a line list within the primary solution's uncertainty.

    A dense list (ThAr at low resolution) has a line every pixel or two, so
    any tolerance of a few tenths of a pixel catches chance coincidences.
    Here a line is matched only if a single reference line lies within
    `nsig` times the propagated uncertainty of the solution at its position
    (at least `min_pix` pixels).  The matches are fitted together with the
    primary lines and the window shrinks with the joint fit's uncertainty.

    Parameters
    ----------
    t : astropy.table.Table
        Detected lines of the lamp (``x``).
    ref : ReferenceIndex
        The lamp's line list.
    primary_sol : WavelengthSolution
        Solution from the primary lamp.
    ap : Aperture
        The aperture (for its length).
    nsig : float, optional
        Window half-width in sigmas.  Default 3.
    min_pix : float, optional
        Smallest window half-width, in pixels.  Default 0.1.
    maxiter : int, optional
        Match-and-fit iterations.  Default 5.

    Returns
    -------
    WavelengthSolution or None
        The lamp's matches (fitted with the primary lines), with
        ``meta['p_false']`` for the lamp's matches alone; None if fewer than
        3 lines match.
    """
    from scipy.stats import binom
    rw = np.sort(np.asarray(ref.wave if hasattr(ref, 'wave') else ref, float))
    x = np.asarray(t['x'], float)
    dom = (0.0, ap.length)
    cur = primary_sol
    di = np.array([], int)
    for _ in range(maxiter):
        pw = cur(x)
        disp = np.abs(cur.dispersion(x))
        win = np.maximum(nsig*_fit_uncertainty(cur, x), min_pix*disp)
        lo = np.searchsorted(rw, pw - win)
        hi = np.searchsorted(rw, pw + win)
        one = (hi - lo) == 1                        # exactly one candidate
        new = np.flatnonzero(one)
        if new.size < 3:
            return None
        rj = lo[new]
        xx = np.concatenate([primary_sol.x, x[new]])
        ww = np.concatenate([primary_sol.wave, rw[rj]])
        func, good = _fit_best_degree(xx, ww, 4, dom)
        cur = WavelengthSolution(func, xx[good], ww[good], primary_sol.nlines + x.size,
                                 primary_sol.tol)
        if np.array_equal(new, di):
            break
        di = new
    keep = good[primary_sol.x.size:]
    di, rj = di[keep], rj[keep]
    if di.size < 3:
        return None
    # chance of this many matches: a line matches at random with probability
    # (2 window) x (local density); no search is involved, so no trials factor
    pw = cur(x)
    disp = np.abs(cur.dispersion(x))
    win = np.maximum(nsig*_fit_uncertainty(cur, x), min_pix*disp)
    h = 50*disp
    dens = (np.searchsorted(rw, pw + h) - np.searchsorted(rw, pw - h))/(2*h)
    inref = (pw > rw[0]) & (pw < rw[-1])
    p1 = float(np.clip(np.mean(2*win[inref]*dens[inref]) if inref.any() else 1.0, 1e-12, 1.0))
    logp = float(binom.logsf(di.size - 1, max(int(inref.sum()), di.size), p1))
    sol = WavelengthSolution(cur.function, x[di], rw[rj], x.size, float(np.median(win/disp)),
                             meta={'p_line': p1, 'logp': logp, 'nhypotheses': 1,
                                   'p_false': float(np.exp(logp)),
                                   'reliable': bool(logp < np.log(1e-3))})
    return sol


def _fit_uncertainty(sol, s):
    """Propagated 1-sigma uncertainty of a fitted solution at positions s.

    Uses the least-squares covariance of a Chebyshev fit of the solution's
    degree to its matched lines, scaled by the residual scatter (at least
    0.05 pixels).

    Parameters
    ----------
    sol : WavelengthSolution
        The solution (polynomial).
    s : array_like
        Positions.

    Returns
    -------
    ndarray
        Uncertainty of lambda(s), in wavelength units (inf if the fit has
        too few lines).
    """
    from numpy.polynomial import chebyshev as C
    s = np.asarray(s, float)
    f = sol.function
    if getattr(f, 'kind', '') != 'poly' or sol.x.size == 0:
        return np.full(s.shape, np.inf)
    dom = f._cheb.domain
    deg = len(f._cheb.coef) - 1
    if sol.x.size <= deg + 1:
        return np.full(s.shape, np.inf)

    def scaled(v):
        return (2*np.asarray(v, float) - dom[0] - dom[1])/(dom[1] - dom[0])

    A = C.chebvander(scaled(sol.x), deg)
    disp = np.abs(f.derivative(sol.x))
    sigma = max(float(np.sqrt(np.sum(sol.resid**2)/(sol.x.size - deg - 1))),
                0.05*float(np.median(disp)))
    cov = np.linalg.pinv(A.T @ A)*sigma**2
    B = C.chebvander(scaled(s), deg)
    return np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', B, cov, B), 0))


def combine_lamps(j, primary_sol, lamps, refs, assign, k0, ap, threshold=1e-3):
    """Refine one aperture on the other lamps and fit all lamps' lines together.

    Parameters
    ----------
    j : int
        Aperture index.
    primary_sol : WavelengthSolution
        The aperture's solution from the primary lamp.
    lamps : list of dict
        The lamps.
    refs : list of ReferenceIndex
        The line lists.
    assign : dict
        Lamp -> (list, fraction), from :func:`assign_lists`.
    k0 : int
        Index of the primary lamp.
    ap : Aperture
        The aperture.
    threshold : float, optional
        Combined false-alarm probability below which the solution is
        reliable.  Default 1e-3.

    Returns
    -------
    WavelengthSolution
        The combined solution, with ``meta['lamps']`` (lines matched per
        lamp), ``meta['p_false']`` (combined) and ``meta['reliable']``.
    """
    dom = (0.0, ap.length)
    xs, ws = [primary_sol.x], [primary_sol.wave]
    logps = [_logpf(primary_sol)]
    nl = primary_sol.nlines
    per = {lamps[k0]['name']: int(primary_sol.nmatch)}
    for k, (r, _) in assign.items():
        if k == k0:
            continue
        t = lamps[k]['lines'][j]
        # only clean lines: a blend of two lines (common in a dense lamp at low
        # resolution) has a biased center and would pull the joint fit
        if 'blend' in t.colnames:
            t = t[~np.asarray(t['blend'], bool)]
        if len(t) < 3:
            continue
        sol = _match_within(t, refs[r], primary_sol, ap)
        if sol is None:
            continue
        xs.append(sol.x)
        ws.append(sol.wave)
        logps.append(_logpf(sol))
        nl += sol.nlines
        per[lamps[k]['name']] = int(sol.nmatch)
    if len(xs) == 1:
        primary_sol.meta['lamps'] = per
        return primary_sol
    x, w = np.concatenate(xs), np.concatenate(ws)
    func, good = _fit_best_degree(x, w, 4, dom)
    # In a dense list many matches are chance coincidences that can tilt the
    # joint fit.  The joint fit may move away from the primary solution only
    # where the primary is uncertain (e.g. extrapolated beyond its lines).
    s = np.linspace(0, ap.length, 100)
    sig = _fit_uncertainty(primary_sol, s)
    disp = np.abs(primary_sol.dispersion(s))
    if np.any(np.abs(func(s) - primary_sol(s)) > 3*sig + 0.05*disp):
        primary_sol.meta['lamps'] = {lamps[k0]['name']: per[lamps[k0]['name']]}
        primary_sol.meta['other_lamps_rejected'] = True
        return primary_sol
    disp = np.abs(func.derivative(x))
    tol = float(np.median(np.abs(w[good] - func(x[good]))/disp[good])*3 + 0.1) if good.sum() else 0.5
    logp = _fisher(logps)
    meta = {'method': primary_sol.meta.get('method', ''), 'lamps': per,
            'p_false': float(np.exp(logp)), 'logp': logp, 'nhypotheses': 1,
            'p_false_lamps': [float(np.exp(lp)) for lp in logps],
            'reliable': bool(logp < np.log(threshold))}
    return WavelengthSolution(func, x[good], w[good], nl, tol, meta=meta)


def _trimmed_trend(x, y, ok, deg, frac=0.6, niter=10):
    """Polynomial trend of `y` with `x`, started from a trimmed fit.

    The best `frac` of the points (smallest residuals) are refitted until the
    set no longer changes, so a few outliers cannot pull the trend toward
    themselves.

    Parameters
    ----------
    x, y : ndarray
        The points.
    ok : ndarray of bool
        Points that may be used.
    deg : int
        Polynomial degree.
    frac : float, optional
        Fraction of the usable points kept in the trimmed fit.  Default 0.6.
    niter : int, optional
        Largest number of refits.  Default 10.

    Returns
    -------
    coef : ndarray
        Polynomial coefficients (``np.polyval`` order).
    use : ndarray of bool
        The points of the final trimmed fit.
    """
    use = ok.copy()
    h = max(int(np.ceil(frac*ok.sum())), deg + 2)
    c = np.polyfit(x[use], y[use], deg)
    for _ in range(niter):
        c = np.polyfit(x[use], y[use], deg)
        ar = np.where(ok, np.abs(y - np.polyval(c, x)), np.inf)
        new = np.zeros_like(ok)
        new[np.argsort(ar)[:h]] = True
        if np.array_equal(new, use):
            break
        use = new
    return c, use


def _common_column(aps, idx):
    """Position along each aperture of one detector column common to all.

    Parameters
    ----------
    aps : ApertureSet
        The apertures.
    idx : array_like of int
        The apertures to use.

    Returns
    -------
    s : ndarray
        For each aperture in `idx`, the s at which its centerline crosses the
        median of the apertures' middle columns (along the dispersion axis);
        the aperture middle where it does not reach that column (and for
        all, if the apertures have no ``centerline``).
    """
    idx = [int(j) for j in idx]
    if not all(hasattr(aps[j], 'centerline') for j in idx):
        return np.array([0.5*aps[j].length for j in idx])
    xs, ys = aps[idx[0]].centerline(np.linspace(0, aps[idx[0]].length, 5))
    ax = 0 if np.ptp(xs) >= np.ptp(ys) else 1
    grids = []
    for j in idx:
        sg = np.linspace(0, aps[j].length, 200)
        grids.append((sg, np.asarray(aps[j].centerline(sg)[ax], float)))
    xmid = float(np.median([np.interp(0.5*aps[j].length, sg, xg)
                            for j, (sg, xg) in zip(idx, grids)]))
    out = []
    for j, (sg, xg) in zip(idx, grids):
        o = np.argsort(xg)
        if xg.min() <= xmid <= xg.max():
            out.append(float(np.interp(xmid, xg[o], sg[o])))
        else:
            out.append(0.5*aps[j].length)
    return np.array(out)


def check_consistency(sols, aps, log=None, tag='', nmad=6.0, maxdisp=0.05, maxfrac=0.3):
    """Flag solutions far from the common trend of a multi-aperture setup.

    Works for fibers or slitlets that share one wavelength range and for the
    orders of an echelle, whose ranges and dispersions change from order to
    order.  Two quantities are compared with smooth trends over the aperture
    index:

    Both are evaluated at one detector column common to the apertures
    (:func:`_common_column`; the aperture middle when there is none).

    * the relative dispersion ``(dlambda/dx)/lambda_c``, which is the same
      for all apertures of a fiber setup and for all orders of an echelle
      (constant resolving power per pixel); it must lie within `maxdisp` of
      a robust quadratic trend;
    * the inverse central wavelength ``1/lambda_c``, which is nearly linear
      in the order number of an echelle and smooth for fibers (when the
      apertures carry order numbers, ``meta['order']``, ``m*lambda_c``
      against m is used instead); its
      residual, converted to pixels, must be within `nmad` robust sigmas (at
      least 3 pixels) of a robust quadratic trend.

    Needs at least 5 reliable solutions; otherwise nothing is flagged.

    A check that would flag more than `maxfrac` of the reliable solutions is
    not applied (and the log says so): the setup does not follow that trend.
    This is the case of a slit mask, where the position of each slit in the
    mask sets its wavelength range, so the central wavelength at a common
    column (and with it the relative dispersion) jumps from slit to slit
    (IMACS, 2027-01-01: on one chip the check rejected 12 of 30 solutions
    with false-alarm probabilities of 1e-7 to 1e-60).  Each solution then
    rests on its own false-alarm probability.

    Parameters
    ----------
    sols : dict
        Aperture index -> WavelengthSolution or None; flagged solutions get
        ``meta['reliable'] = False`` and ``meta['inconsistent'] = True``.
    aps : ApertureSet
        The apertures.
    log : DecisionLog, optional
        The log.
    tag : str, optional
        Setup name.
    nmad : float, optional
        Threshold on the central-wavelength residual, in robust sigmas.
        Default 6.
    maxdisp : float, optional
        Largest relative difference of the relative dispersion from its
        trend.  Default 0.05.
    maxfrac : float, optional
        Largest fraction of the reliable solutions one check may flag; a
        check that would flag more is skipped.  Default 0.3.

    Returns
    -------
    list of int
        The apertures flagged.
    """
    idx = [j for j, s in sols.items() if s is not None and s.meta.get('reliable')]
    if len(idx) < 5:
        return []
    idx = np.array(sorted(idx))
    sc = _common_column(aps, idx)
    # wavelength and dispersion (per unit s, from a +-1 sample difference) at
    # a common detector column: in an echelle m*lambda and the relative
    # dispersion there are nearly the same in every order, while the
    # aperture middles (and the mean dispersions) differ with the orders'
    # different column ranges
    wc = np.array([float(sols[j](sc[k])) for k, j in enumerate(idx)])
    dc = np.array([float(sols[j](sc[k] + 1.0) - sols[j](sc[k] - 1.0))/2.0
                   for k, j in enumerate(idx)])
    # all dispersions must have one sign (and the central wavelength be > 0)
    sgn = np.sign(np.median(dc))
    bad = (dc*sgn <= 0) | (wc <= 0)
    skipped = []                    # checks not applied (see maxfrac)
    ok = ~bad
    if ok.sum() >= 5:
        deg = min(2, int(ok.sum()) - 3)
        # 1. relative dispersion against its robust trend
        rd = np.where(ok, dc/np.where(wc > 0, wc, 1.0), 0.0)
        c, _ = _trimmed_trend(idx, rd, ok, deg)
        off = ok & (np.abs(rd/np.polyval(c, idx) - 1) > maxdisp)
        if off.sum() > maxfrac*ok.sum():
            # most solutions off the trend: the setup has none (a slit mask)
            skipped.append('dispersion ({:d} of {:d} off the trend)'.format(int(off.sum()), int(ok.sum())))
        else:
            bad |= off
        ok = ~bad
    if ok.sum() >= 5:
        deg = min(2, int(ok.sum()) - 3)
        # 2. inverse central wavelength against its robust trend; residuals
        # in pixels: d(lambda) = lambda^2 d(1/lambda), divided by dispersion
        morder = [(getattr(aps[int(j)], 'meta', None) or {}).get('order') for j in idx]
        if all(m is not None for m in morder):
            # echelle orders with known numbers: m*lambda against m (the
            # grating equation at a fixed column; smoother than 1/lambda
            # against the index, and it bridges gaps in the solved orders)
            mo = np.array(morder, float)
            u = mo
            iw = np.where(ok, mo*wc, 0.0)
            # the curve has real curvature beyond quadratic (FIRE: a
            # quadratic misses a correct order beyond a gap by 5 pixels, a
            # cubic by 1.7); a wrong order is off by thousands of pixels
            mdeg = 3 if ok.sum() >= 8 else deg

            def pix(coef):
                """Residuals of the central wavelength from the trend, in pixels."""
                return (iw - np.polyval(coef, u))/mo/np.abs(dc)
        else:
            u = idx.astype(float)
            iw = np.where(ok, 1.0/np.where(wc > 0, wc, 1.0), 0.0)
            mdeg = deg

            def pix(coef):
                """Residuals of the central wavelength from the trend, in pixels."""
                return (iw - np.polyval(coef, u))*wc**2/np.abs(dc)

        ok0 = ok.copy()
        c, use = _trimmed_trend(u, iw, ok, mdeg)
        r = pix(c)
        sig = 1.4826*np.median(np.abs(r[use] - np.median(r[use])))
        ok = ~bad & (np.abs(r) <= max(nmad*sig, 3.0))
        for _ in range(5):
            if ok.sum() < 4:
                break
            c = np.polyfit(u[ok], iw[ok], min(mdeg, int(ok.sum()) - 3))
            r = pix(c)
            sig = 1.4826*np.median(np.abs(r[ok] - np.median(r[ok])))
            new = ~bad & (np.abs(r) <= max(nmad*sig, 3.0))
            if np.array_equal(new, ok):
                break
            ok = new
        off = ok0 & ~ok
        if off.sum() > maxfrac*ok0.sum():
            # most central wavelengths off the trend: a slit mask
            skipped.append('central wavelength ({:d} of {:d} off the trend)'.format(
                int(off.sum()), int(ok0.sum())))
        else:
            bad = ~ok
    if log is not None and skipped:
        log.add('wavecal', tag, 'consistency checks skipped',
                note='the apertures follow no common trend (a slit mask?): '
                     + '; '.join(skipped) + '; each solution rests on its false-alarm probability')
    flagged = [int(j) for j in idx[bad]]
    for j in flagged:
        sols[j].meta['reliable'] = False
        sols[j].meta['inconsistent'] = True
    if log is not None and flagged:
        log.warn('wavecal', tag, '{:d} solutions disagree with the other apertures: {}'.format(
            len(flagged), flagged))
    return flagged


def _shift_scan(xl, func, rw, maxshift, step=0.5, tol=1.5):
    """Best shift of a predicted solution: most detected lines near list lines.

    Parameters
    ----------
    xl : ndarray
        Detected line positions (samples along the aperture).
    func : callable
        Predicted lambda(s).
    rw : ndarray
        Sorted reference wavelengths.
    maxshift : float
        Largest shift tried, in samples (both signs).
    step : float, optional
        Shift step in samples.  Default 0.5.
    tol : float, optional
        Match distance in samples.  Default 1.5.

    Returns
    -------
    shift : float
        The best shift (the prediction is ``func(s + shift)``).
    nmatch : int
        Lines matched at that shift.
    ntried : int
        Number of shifts tried.
    """
    shifts = np.arange(-maxshift, maxshift + 0.5*step, step)
    # all shifts at once: three calls of func on (nshift * nline) positions
    X = (np.asarray(xl, float)[None, :] + shifts[:, None]).ravel()
    w = np.asarray(func(X), float)
    disp = np.abs(np.asarray(func(X + 0.5), float) - np.asarray(func(X - 0.5), float))
    j = np.clip(np.searchsorted(rw, w), 1, rw.size - 1)
    dmin = np.minimum(np.abs(rw[j] - w), np.abs(rw[j-1] - w))
    counts = np.sum((dmin <= tol*disp).reshape(shifts.size, -1), axis=1)
    k = int(np.argmax(counts))          # first (most negative) shift among ties
    return float(shifts[k]), int(counts[k]), shifts.size


def _order_model(solved, lam, xdisp, lengths, morder, deg_x=3):
    """Fit m*lambda = M(x, m) to the solved orders of an echelle.

    Parameters
    ----------
    solved : list of int
        Apertures with reliable solutions.
    lam : dict
        Aperture -> callable lambda(s).
    xdisp : list of callable
        Aperture -> dispersion coordinate on the detector, x(s).
    lengths : list of float
        Aperture lengths.
    morder : dict
        Aperture -> order number m.
    deg_x : int, optional
        Polynomial degree in x.  Default 3.

    Returns
    -------
    callable
        ``M(x, m)``; it is linear in m with two solved orders and quadratic
        with four or more (constant with one).
    """
    X, Mv, Y = [], [], []
    for j in solved:
        sg = np.linspace(0, lengths[j], 25)
        X.append(xdisp[j](sg))
        Mv.append(np.full(sg.size, float(morder[j])))
        Y.append(morder[j]*lam[j](sg))
    X, Mv, Y = np.concatenate(X), np.concatenate(Mv), np.concatenate(Y)
    x0, xs = 0.5*(X.max() + X.min()), max(0.5*(X.max() - X.min()), 1.0)
    m0 = float(np.mean(Mv))
    km = 0 if len(solved) < 2 else (1 if len(solved) < 4 else 2)
    terms = [(i, k) for i in range(deg_x + 1) for k in range(km + 1) if not (k == 2 and i > 1)]

    def design(x, m):
        """Design matrix of the model terms at (x, m)."""
        u = (np.asarray(x, float) - x0)/xs
        dm = np.asarray(m, float) - m0
        return np.column_stack([u**i * dm**k for i, k in terms])

    c, *_ = np.linalg.lstsq(design(X, Mv), Y, rcond=None)
    return lambda x, m: design(np.atleast_1d(x), np.broadcast_to(m, np.shape(np.atleast_1d(x)))) @ c


def echelle_chain(sols, lines, xdisp, lengths, ref, pos, mrange=(2, 300), maxshift=25.0,
                  threshold=1e-3, log=None, tag=''):
    """Carry reliable solutions across the orders of an echelle.

    In an echelle, m * lambda at a given detector column x is nearly the
    same in every order (it drifts slowly with m), so a solved order
    predicts its neighbors once the order numbers are known.  The order
    numbers come from two reliable orders (their wavelength ratio at the
    same x), or else from a search over the seed's order number and the
    direction in which m runs across the apertures, scored on the nearest
    order with lines.  Then, outward from the solved orders, each order is
    predicted from a fit of m * lambda = M(x, m) to all the solved ones,
    shifted to its lines and refined (:func:`refine_solution`).  The
    number of hypotheses tried enters each false-alarm probability.

    Parameters
    ----------
    sols : dict
        Aperture -> WavelengthSolution or None (the solutions so far).
    lines : list of astropy.table.Table
        Detected lines of each aperture (``x``, ``x_err``).
    xdisp : list of callable
        Aperture -> detector coordinate along the dispersion, x(s).
    lengths : list of float
        Aperture lengths.
    ref : ReferenceIndex
        The line list.
    pos : array_like
        Cross-dispersion position of each aperture (orders are neighbors in
        this order).
    mrange : tuple of int, optional
        Order numbers tried for the seed.  Default (2, 300).
    maxshift : float, optional
        Largest shift (samples) searched around a prediction from one
        order; later predictions use a fifth of it.  Default 25.
    threshold : float, optional
        False-alarm probability below which a solution is reliable.
        Default 1e-3.
    log : DecisionLog, optional
        The log.
    tag : str, optional
        Setup name for the log.

    Returns
    -------
    new : dict
        Aperture -> new reliable WavelengthSolution (``meta['method']`` is
        ``'echelle'``), for apertures that had none.
    morder : dict
        Aperture -> order number (empty if the order numbers could not be
        found).
    """
    rw = ref.wave
    n = len(lengths)
    rank = np.argsort(np.argsort(np.asarray(pos, float)))
    good = [j for j in range(n) if sols.get(j) is not None and sols[j].meta.get('reliable')]
    if not good or n < 3:
        return {}, {}
    lam = {j: sols[j].function for j in good}

    def predict_from(j0, m0, j, mj):
        """lambda_j(s) predicted from order j0 (number m0) for order j (number mj)."""
        sg = np.linspace(-0.3*lengths[j0], 1.3*lengths[j0], 400)
        xg = xdisp[j0](sg)
        o = np.argsort(xg)

        def f(s):
            """Predicted wavelength at s along aperture j."""
            s0 = np.interp(xdisp[j](s), xg[o], sg[o])
            return lam[j0](s0)*m0/mj
        return f

    def try_order(j, func, nhyp_extra, shift):
        """Shift-scan and refine one prediction; return the solution or None."""
        t = lines[j]
        if len(t) < 4:
            return None
        xl = np.asarray(t['x'], float)
        d, nm, ns = _shift_scan(xl, func, rw, shift)
        if nm < 4:
            return None
        sol = refine_solution(xl, ref, lambda s: func(s + d), (0.0, lengths[j]),
                              x_err=np.asarray(t['x_err'], float), tol_start=2.0,
                              nhyp=ns*nhyp_extra)
        if sol is not None:
            sol.meta['reliable'] = sol.meta.get('p_false', 1.0) < threshold
            sol.meta['method'] = 'echelle'
        return sol

    # --- order numbers ---------------------------------------------------
    morder = {}
    j0 = max(good, key=lambda j: sols[j].nmatch)
    if len(good) >= 2:
        # two reliable orders: m0*lambda0(x) = m1*lambda1(x), m1 = m0 + d*(r1 - r0)
        votes = {}
        for j1 in good:
            if j1 == j0:
                continue
            f = predict_from(j0, 1.0, j1, 1.0)         # lambda0 at the x of j1's samples
            sg = np.linspace(0.2*lengths[j1], 0.8*lengths[j1], 9)
            ratio = np.median(f(sg)/lam[j1](sg))          # = m1/m0
            dr = rank[j1] - rank[j0]
            if abs(ratio - 1) < 1e-6:
                continue
            m0 = dr/(ratio - 1)                             # with d = +1
            d = 1 if m0 > 0 else -1
            m0 = abs(m0)
            if abs(m0 - round(m0)) < 0.25 and round(m0) >= 1:
                votes[(int(round(m0)), d)] = votes.get((int(round(m0)), d), 0) + 1
        if votes:
            (m0, d), nv = max(votes.items(), key=lambda kv: kv[1])
            morder = {j: m0 + d*int(rank[j] - rank[j0]) for j in range(n)}
            how = 'from {:d} reliable orders'.format(nv + 1)
    if not morder:
        # one seed: search m0 and the direction on the nearest order with lines
        cand = sorted((j for j in range(n) if j not in good and len(lines[j]) >= 4),
                      key=lambda j: abs(int(rank[j]) - int(rank[j0])))
        best = None
        for j1 in cand[:2]:
            dr = int(rank[j1] - rank[j0])
            hyps = []
            for m0 in range(mrange[0], mrange[1] + 1):
                for d in (1, -1):
                    m1 = m0 + d*dr
                    if m1 < 1:
                        continue
                    f = predict_from(j0, m0, j1, m1)
                    xl = np.asarray(lines[j1]['x'], float)
                    sh, nm, ns = _shift_scan(xl, f, rw, maxshift)
                    hyps.append((nm, m0, d))
            ntot = len(hyps)*int(2*maxshift/0.5 + 1)
            # refine the few best-scoring hypotheses
            for nm, m0, d in sorted(hyps, reverse=True)[:5]:
                sol = try_order(j1, predict_from(j0, m0, j1, m0 + d*dr), len(hyps), maxshift)
                if sol is not None and sol.meta['reliable'] and \
                        (best is None or _logpf(sol) < _logpf(best[0])):
                    best = (sol, m0, d, j1)
            if best is not None:
                break
        if best is None:
            if log is not None:
                log.add('wavecal', tag, 'echelle: order numbers not found',
                        evidence={'seed': int(j0)})
            return {}, {}
        sol, m0, d, j1 = best
        morder = {j: m0 + d*int(rank[j] - rank[j0]) for j in range(n)}
        lam[j1] = sol.function
        good.append(j1)
        sols = dict(sols)
        sols[j1] = sol
        how = 'search from ap{:d}'.format(int(j0))
    if min(morder.values()) < 1:
        return {}, {}
    if log is not None:
        log.add('wavecal', tag, 'echelle orders',
                evidence={'seed': int(j0), 'm_seed': int(morder[j0]), 'how': how,
                          'orders': {int(j): int(m) for j, m in morder.items()}})
    # --- outward from the solved orders -------------------------------------
    new = {j: sols[j] for j in good if sols[j].meta.get('method') == 'echelle'}
    tried = set()
    while True:
        todo = [j for j in range(n) if j not in good and j not in tried and len(lines[j]) >= 4]
        if not todo:
            break
        j = min(todo, key=lambda k: min(abs(int(rank[k]) - int(rank[g])) for g in good))
        tried.add(j)
        M = _order_model(good, lam, xdisp, lengths, morder)
        mj = morder[j]
        sol = try_order(j, lambda s, M=M, mj=mj, j=j: M(xdisp[j](s), mj)/mj, 1, maxshift/5)
        if sol is not None and sol.meta['reliable']:
            new[j] = sol
            lam[j] = sol.function
            good.append(j)
            tried.clear()               # a better model may now solve orders that failed
    return new, morder


def solve_lamps(lamps, refs, aps, log=None, tag='', nseed=5, echelle=False):
    """Solve the wavelengths of all apertures of a setup from one or more lamps.

    See the module docstring for the method.

    Parameters
    ----------
    lamps : list of dict
        One per lamp: ``'name'`` and ``'aex'`` (the lamp's combined arc,
        extracted with the setup's apertures).  ``'lines'`` is added.
    refs : list of ReferenceIndex
        The line lists (one per lamp, in any order; one list may serve all).
    aps : ApertureSet
        The apertures; reliable solutions are set as their ``wavelength``.
    log : DecisionLog, optional
        The log.
    tag : str, optional
        Setup name for the log.
    nseed : int, optional
        Apertures solved blind per (lamp, list) pair.  Default 5.
    echelle : bool, optional
        The apertures may be the orders of an echelle: apertures still not
        reliable after the transfers are tried with :func:`echelle_chain`.
        Default False.

    Returns
    -------
    sols : dict
        Aperture index -> WavelengthSolution, or None where none was found.
    info : dict
        ``'primary'`` (lamp index), ``'assign'`` (lamp -> list, fraction).
    """
    for lamp in lamps:
        lamp['lines'] = detect_lines(lamp['aex'])
    n = len(aps)
    sols = {j: None for j in range(n)}
    prim = find_seeds(lamps, refs, aps, nseed=nseed, log=log, tag=tag)
    if prim is None:
        if log is not None:
            log.warn('wavecal', tag, 'no solution for any lamp and line list')
        return sols, {'primary': None, 'assign': {}}
    k0, r0 = prim['lamp'], prim['ref']
    assign = assign_lists(lamps, refs, prim, aps)
    if log is not None and len(lamps) > 1:
        log.add('wavecal', tag, 'lamps and line lists',
                evidence={lamps[k]['name']: {'list': r+1, 'matched_fraction': float(f)}
                          for k, (r, f) in assign.items()})
    lamp0 = lamps[k0]
    ref0 = refs[r0]
    aex0 = lamp0['aex']
    psol = {}                                   # primary-lamp solutions
    for j, s in prim['seeds']:
        psol[j] = s
    # transfer outward from the seeds: nearest unsolved aperture first, from
    # the nearest solved apertures (positions change smoothly across a setup)
    todo = [j for j in range(n) if j not in psol]
    while todo:
        solved = np.array(sorted(j for j, s in psol.items()
                                 if s is not None and s.meta.get('reliable', True)))
        if solved.size == 0:
            solved = np.array(sorted(prim['seeds'][0][:1]))
        dist = [np.min(np.abs(solved - j)) for j in todo]
        j = todo.pop(int(np.argmin(dist)))
        t = lamp0['lines'][j]
        ap = aps[j]
        if len(t) < 3:
            psol[j] = None
            continue
        near = solved[np.argsort(np.abs(solved - j))[:2]]
        best = None
        for r in near:
            cand = transfer_solution(aex0[r].s, aex0[r].flux, psol[r].function, aex0[j].s,
                                     aex0[j].flux, t['x'], ref0, (0.0, ap.length),
                                     x_err=t['x_err'])
            if cand is not None:
                cand.meta['method'] = 'transfer from ap{:d}'.format(int(r))
                if best is None or _logpf(cand) < _logpf(best):
                    best = cand
        if (best is None or not best.meta.get('reliable')) and len(t) >= 5:
            cand = solve_blind(t['x'], ref0, flux=t['flux'], x_err=t['x_err'],
                               domain=(0.0, ap.length), fwhm=line_width_x(t))
            if cand is not None and (best is None or _logpf(cand) < _logpf(best)):
                cand.meta['method'] = 'blind'
                best = cand
        psol[j] = best
    # second pass: apertures still not reliable get another transfer from the
    # nearest reliable ones (which may have been solved after them)
    good = np.array(sorted(j for j, s in psol.items() if s is not None and s.meta.get('reliable')))
    for j in range(n):
        s = psol.get(j)
        t = lamp0['lines'][j]
        if good.size == 0 or len(t) < 3 or (s is not None and s.meta.get('reliable')):
            continue
        for r in good[np.argsort(np.abs(good - j))[:2]]:
            cand = transfer_solution(aex0[r].s, aex0[r].flux, psol[r].function, aex0[j].s,
                                     aex0[j].flux, t['x'], ref0, (0.0, aps[j].length),
                                     x_err=t['x_err'])
            if cand is not None and (psol[j] is None or _logpf(cand) < _logpf(psol[j])):
                cand.meta['method'] = 'transfer from ap{:d}'.format(int(r))
                psol[j] = cand
    # echelle orders: carry the reliable orders to the others
    nrel = sum(1 for s_ in psol.values() if s_ is not None and s_.meta.get('reliable'))
    if echelle and 0 < nrel < n and n >= 4:
        xs_, ys_ = aps[0].centerline(np.linspace(0, aps[0].length, 5))
        along_x = np.ptp(xs_) >= np.ptp(ys_)
        xdisp = [(lambda s_, a=a: a.centerline(s_)[0 if along_x else 1]) for a in aps]
        pos = [float(a.centerline(0.5*a.length)[1 if along_x else 0]) for a in aps]
        new, morder = echelle_chain(psol, lamp0['lines'], xdisp, [a.length for a in aps], ref0,
                                    pos, log=log, tag=tag)
        for j, sol in new.items():
            if psol.get(j) is None or not psol[j].meta.get('reliable'):
                psol[j] = sol
        for j, m in morder.items():
            aps[j].meta['order'] = int(m)
    # the other lamps, and all lamps' lines fitted together
    for j in range(n):
        s = psol.get(j)
        if s is None:
            continue
        if 'method' not in s.meta:
            s.meta['method'] = 'blind (seed)'
        sols[j] = combine_lamps(j, s, lamps, refs, assign, k0, aps[j])
    check_consistency(sols, aps, log=log, tag=tag)
    for j in range(n):
        sol = sols[j]
        subj = '{:s}/ap{:d}'.format(tag, j)
        if sol is None:
            if log is not None:
                log.warn('wavecal', subj, 'no solution')
            continue
        if log is not None:
            log.add('wavecal', subj, [float(sol(0.0)), float(sol(aps[j].length))],
                    confidence=1 - sol.meta.get('p_false', 1.0),
                    evidence={'method': sol.meta.get('method'), 'nmatch': sol.nmatch,
                              'nlines': sol.nlines, 'rms_pix': sol.rms_pix,
                              'p_false': sol.meta.get('p_false'),
                              'lamps': sol.meta.get('lamps')})
        if sol.meta.get('reliable'):
            aps[j].wavelength = sol.function
        elif log is not None:
            log.warn('wavecal', subj, 'solution not reliable (p_false {:.2g}{})'.format(
                sol.meta.get('p_false', 1.0),
                ', inconsistent with the other apertures' if sol.meta.get('inconsistent') else ''))
    return sols, {'primary': k0, 'assign': assign}
