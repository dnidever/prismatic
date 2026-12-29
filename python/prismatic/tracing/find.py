"""Find apertures in flat-field images, with no instrument information.

    aps = find_apertures(flat)

1. `dispersion_axis` decides whether the spectra run along x or along y.
2. `classify_profile` decides whether the flat shows narrow peaks (fibres,
   echelle orders of point-like width) or wide flat-topped regions (slits,
   slitlets, long slits).
3. The image is cut into bins along the dispersion axis.  In each bin the
   cross-dispersion profile is searched for peaks (fibres) or for rising and
   falling edges (slits), and these are linked from bin to bin into chains.
4. Fibre chains become `Trace` objects (centreline + Gaussian width); slit chains
   are paired into `Aperture` objects with lower and upper edges.
5. `refine_traces` then measures the centre and width of each trace again
   from the pixels themselves, with a pixel-integrated Gaussian, in short
   stretches along the trace.

Everything is done in a working frame where the dispersion runs along the
first image axis ("columns" below); positions are converted back to (x, y)
before the apertures are built, so curved and steep traces are fine as long
as they are closer to the dispersion axis than to the other one.
"""

import numpy as np
from scipy.ndimage import median_filter, percentile_filter
from scipy.optimize import least_squares

from ..aperture import Centerline, Trace, Aperture, ApertureSet, SmoothFunction

__all__ = ['find_apertures', 'dispersion_axis', 'classify_profile', 'find_traces',
           'find_slits', 'refine_traces', 'binned_profiles', 'link_peaks']


# --- basic decisions -------------------------------------------------------

def _contrast(profile, trim=0.05):
    """Sharpness of a profile: steepest step over its range (outer `trim` cut off)."""
    p = np.asarray(profile, float)
    k = max(2, int(trim*p.size))
    p = p[k:p.size-k]
    if p.size < 5:
        return 0.0
    level = np.percentile(p, 99) - np.percentile(p, 1)
    if level <= 0:
        return 0.0
    return np.percentile(np.abs(np.diff(p)), 99.5)/level


def dispersion_axis(im):
    """Return ('x' or 'y', confidence).

    The flat is smooth along the dispersion and sharp across it, so the
    profile made by averaging the image along the dispersion axis has sharp
    features (fibre peaks, slit edges) and the profile made by averaging
    across it does not.  Confidence is the ratio of the two sharpnesses.
    """
    im = np.nan_to_num(np.asarray(im, float))
    cy = _contrast(np.mean(im, axis=1))   # profile in y: sharp if spectra run along x
    cx = _contrast(np.mean(im, axis=0))
    if cy >= cx:
        return 'x', cy/max(cx, 1e-12)
    return 'y', cx/max(cy, 1e-12)


def binned_profiles(work, nbin):
    """Median cross-dispersion profiles in bins of `nbin` columns.

    `work` has the dispersion along axis 1.  Returns (centres, profiles)
    with profiles of shape (nbins, ny).
    """
    ny, nx = work.shape
    nb = max(nx//nbin, 1)
    centres = (np.arange(nb)+0.5)*nbin - 0.5
    prof = np.array([np.median(work[:, i*nbin:(i+1)*nbin], axis=1) for i in range(nb)])
    return centres, prof


def _regions(mask):
    """Start and end (inclusive) of runs of True."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]-1


def classify_profile(profile, wide=10.0):
    """'fiber' or 'slit' from a cross-dispersion profile of a flat.

    Regions above half of the local signal level are measured; if their
    median width is more than `wide` pixels the apertures are slits.
    Returns (kind, median width).
    """
    p = np.asarray(profile, float)
    bg = np.percentile(p, 5)
    top = np.percentile(p, 99)
    if top <= bg:
        return 'fiber', 0.0
    st, en = _regions(p > bg + 0.5*(top-bg))
    if st.size == 0:
        return 'fiber', 0.0
    widths = en - st + 1
    w = float(np.median(widths))
    return ('slit' if w > wide else 'fiber'), w


# --- peaks and linking -------------------------------------------------------

def _noise(p):
    """Robust noise of a profile from its smallest-gradient part."""
    d = np.diff(p)
    d = d[np.abs(d) <= np.percentile(np.abs(d), 30)]
    if d.size < 3:
        return 0.0
    return 1.4826*np.median(np.abs(d - np.median(d)))/np.sqrt(2)*1.8


def find_peaks1d(p, nsigma=5.0, rel=0.02, bgsize=None):
    """Peaks of a 1D profile: positions (sub-pixel), heights, sigmas."""
    p = np.asarray(p, float)
    n = p.size
    if bgsize is None:
        bgsize = max(15, n//20)
    bg = median_filter(percentile_filter(p, 5, size=bgsize, mode='nearest'), bgsize, mode='nearest')
    q = p - bg
    noise = _noise(p)
    peakmax = np.max(q) if n else 0
    thresh = max(nsigma*noise, rel*peakmax)
    i = np.arange(1, n-1)
    cand = i[(q[i] > q[i-1]) & (q[i] >= q[i+1]) & (q[i] > thresh)]
    pos, hts, sig = [], [], []
    for c in cand:
        a, b, d = q[c-1], q[c], q[c+1]
        if a > 0 and d > 0:
            la, lb, ld = np.log(a), np.log(b), np.log(d)
            den = la - 2*lb + ld
            if den < 0:
                off = 0.5*(la-ld)/den
                s2 = -1.0/den
            else:
                off, s2 = 0.0, np.nan
        else:
            den = a - 2*b + d
            off = 0.5*(a-d)/den if den < 0 else 0.0
            s2 = np.nan
        off = float(np.clip(off, -0.5, 0.5))
        pos.append(c+off)
        hts.append(b)
        sig.append(np.sqrt(s2) if np.isfinite(s2) and s2 > 0 else np.nan)
    return np.array(pos), np.array(hts), np.array(sig)


def find_edges1d(p, nsigma=5.0, rel=0.1):
    """Rising and falling edges of a flat-topped profile.

    Returns (rising positions, falling positions), sub-pixel, at the steepest
    point of each edge (half maximum for a symmetric blur).
    """
    p = np.asarray(p, float)
    g = np.diff(p)                      # g[i] is between pixels i and i+1
    if g.size < 3:
        return np.zeros(0), np.zeros(0)
    # local noise of the gradient (Poisson noise is larger on bright slit tops)
    r = g - median_filter(g, 7, mode='nearest')
    local = 1.4826*median_filter(np.abs(r), 31, mode='nearest')
    local = np.maximum(local, _noise(p)*np.sqrt(2))
    gmax = np.max(np.abs(g))
    thresh = np.maximum(nsigma*local, rel*gmax)
    out = []
    for sign in (1, -1):
        h = sign*g
        i = np.arange(1, h.size-1)
        cand = i[(h[i] > h[i-1]) & (h[i] >= h[i+1]) & (h[i] > thresh[i])]
        pos = []
        for c in cand:
            a, b, d = h[c-1], h[c], h[c+1]
            den = a - 2*b + d
            off = 0.5*(a-d)/den if den < 0 else 0.0
            pos.append(c + 0.5 + float(np.clip(off, -0.5, 0.5)))
        out.append(np.array(pos))
    return out[0], out[1]


def link_peaks(cols, peaks, tol, maxgap=3, minpts=5, extra=None):
    """Link peaks found in successive columns into chains.

    Parameters
    ----------
    cols : array
       Column positions (increasing).
    peaks : list of arrays
       Peak positions in each column.
    tol : float
       Largest allowed distance between a predicted and a found position.
    maxgap : int
       Columns a chain may miss before it ends.
    minpts : int
       Shortest chain kept.
    extra : list of arrays, optional
       Values carried along with each peak (e.g. widths).

    Returns
    -------
    list of dicts with 'col', 'pos' (and 'extra') arrays.
    """
    chains = []
    active = []
    for j, c in enumerate(cols):
        pk = np.asarray(peaks[j], float)
        ex = None if extra is None else np.asarray(extra[j], float)
        used = np.zeros(pk.size, bool)
        still = []
        if active and pk.size:
            preds = []
            for ch in active:
                cc, pp = np.array(ch['col'][-5:]), np.array(ch['pos'][-5:])
                if cc.size >= 3:
                    k = np.polyfit(cc, pp, 1)
                    preds.append(np.polyval(k, c))
                else:
                    preds.append(pp[-1])
            preds = np.array(preds)
            dist = np.abs(preds[:, None] - pk[None, :])
            # greedy one-to-one matching, closest pairs first
            order = np.argsort(dist, axis=None)
            taken = np.zeros(len(active), bool)
            for flat in order:
                a, b = np.unravel_index(flat, dist.shape)
                if dist[a, b] > tol:
                    break
                if taken[a] or used[b]:
                    continue
                taken[a] = used[b] = True
                ch = active[a]
                ch['col'].append(c)
                ch['pos'].append(pk[b])
                ch['extra'].append(np.nan if ex is None else ex[b])
                ch['gap'] = 0
        for ch in active:
            if ch['col'][-1] != c:
                ch['gap'] += 1
            if ch['gap'] <= maxgap:
                still.append(ch)
            else:
                chains.append(ch)
        for b in np.nonzero(~used)[0]:
            still.append({'col': [c], 'pos': [pk[b]],
                          'extra': [np.nan if ex is None else ex[b]], 'gap': 0})
        active = still
    chains.extend(active)
    out = []
    for ch in chains:
        if len(ch['col']) >= minpts:
            out.append({'col': np.array(ch['col']), 'pos': np.array(ch['pos']),
                        'extra': np.array(ch['extra'])})
    out.sort(key=lambda ch: np.median(ch['pos']))
    return out


def _to_xy(col, pos, axis):
    """Working-frame (column, position) -> image (x, y)."""
    return (col, pos) if axis == 'x' else (pos, col)


def _fit_centerline(col, pos, axis, end0, end1):
    """Smoothing centreline through chain points, extended to the ends."""
    order = np.argsort(col)
    col, pos = col[order], pos[order]
    # extend by a straight continuation to the requested end columns
    k0 = np.polyfit(col[:min(5, col.size)], pos[:min(5, col.size)], 1) if col.size > 1 else [0, pos[0]]
    k1 = np.polyfit(col[-min(5, col.size):], pos[-min(5, col.size):], 1) if col.size > 1 else [0, pos[-1]]
    cc = np.concatenate([[end0], col, [end1]])
    pp = np.concatenate([[np.polyval(k0, end0)], pos, [np.polyval(k1, end1)]])
    keep = np.concatenate([[end0 < col[0]-0.5], np.ones(col.size, bool), [end1 > col[-1]+0.5]])
    cc, pp = cc[keep], pp[keep]
    x, y = _to_xy(cc, pp, axis)
    nk = int(np.clip(cc.size//6, 0, 40))
    return Centerline.from_points(x, y, nknots=nk if cc.size > 8 else None)


def _shift_function(f, s0, length, deg=3):
    """f(s + s0) on [0, length], refitted as a SmoothFunction."""
    if f is None:
        return None
    if f.kind == 'constant':
        return f
    s = np.linspace(0, length, 200)
    return SmoothFunction.fit(s, f(s+s0), kind='poly', deg=deg, domain=[0.0, length])


def trim_ends(ap, image, err=None, nsigma=5.0, rel=0.02, step=1.0):
    """Cut an aperture back to where light is actually seen along it.

    The image is sampled along the centreline.  The aperture keeps the range
    between the first and last points above max(nsigma*noise, rel*median),
    and each end is then placed where the signal falls to half of the level
    just inside it.  Returns a new aperture (or the same one if nothing is
    cut).
    """
    from scipy.ndimage import map_coordinates
    L = ap.length
    s = np.arange(0, L+1e-9, step)
    if s.size < 10:
        return ap
    x, y = ap.centerline(s)
    val = map_coordinates(image, [y, x], order=1, mode='nearest')
    sm = median_filter(val, 7, mode='nearest')
    if err is not None:
        noise = map_coordinates(err, [y, x], order=1, mode='nearest')
    else:
        d = np.diff(image, axis=1).ravel()
        noise = np.full(s.size, 1.4826*np.median(np.abs(d - np.median(d)))/np.sqrt(2))
    med = np.median(sm[sm > 0]) if np.any(sm > 0) else 0.0
    good = sm > np.maximum(nsigma*noise, rel*med)
    if not np.any(good):
        return ap
    i0, i1 = np.nonzero(good)[0][[0, -1]]
    # half-level crossing just outside each end of the good range
    def crossing(i, direction):
        inner = sm[i:i+direction*15:direction] if direction > 0 else sm[max(i-14, 0):i+1]
        level = np.median(inner)
        half = 0.5*level
        j = i
        # move inward to a point at or above half level ...
        while 0 <= j+direction < s.size and sm[j] < half:
            j += direction
        # ... then outward while the next point is still above it
        while 0 <= j-direction < s.size and sm[j-direction] >= half:
            j -= direction
        k = j - direction
        if 0 <= k < s.size and sm[j] != sm[k]:
            f = float(np.clip((sm[j] - half)/(sm[j] - sm[k]), 0, 1))
            return s[j] + f*(s[k]-s[j])
        return s[j]
    s0 = max(0.0, crossing(i0, 1))
    s1 = min(L, crossing(i1, -1))
    if s0 <= 0.5 and s1 >= L-0.5:
        return ap
    if s1 - s0 < 5:
        return ap
    cl = Centerline.from_function(lambda t: ap.centerline(t), s0, s1)
    new = ap.copy()
    new.centerline = cl
    Ln = cl.length
    if isinstance(ap, Trace) and hasattr(ap.profile, 'sigma'):
        new.profile.sigma = _shift_function(ap.profile.sigma, s0, Ln)
        new.profile.center = _shift_function(ap.profile.center, s0, Ln)
    if ap.lower is not None:
        new.lower = _shift_function(ap.lower, s0, Ln, deg=2)
        new.upper = _shift_function(ap.upper, s0, Ln, deg=2)
        if hasattr(new.profile, 'lower'):
            new.profile.lower, new.profile.upper = new.lower, new.upper
    new.meta = dict(ap.meta)
    new.meta['trimmed'] = [float(s0), float(L-s1)]
    return new


# --- fibres ---------------------------------------------------------------------

def find_traces(work, axis='x', nbin=None, nsigma=5.0, rel=0.02, minfrac=0.1,
                maxgap=3, refine=True, image=None, err=None):
    """Fibre-like traces in a flat (working frame: dispersion along axis 1).

    Returns an ApertureSet of Traces in the original image frame.
    """
    ny, nx = work.shape
    if nbin is None:
        nbin = int(np.clip(nx//100, 3, 25))
    cols, prof = binned_profiles(work, nbin)
    peaks, sigs = [], []
    for p in prof:
        pos, hts, sg = find_peaks1d(p, nsigma=nsigma, rel=rel)
        peaks.append(pos)
        sigs.append(sg)
    # spacing from the middle bins sets the linking tolerance
    mid = len(cols)//2
    sp = []
    for j in range(max(mid-2, 0), min(mid+3, len(cols))):
        if peaks[j].size > 1:
            sp.append(np.min(np.diff(np.sort(peaks[j]))))
    spacing = float(np.median(sp)) if sp else 10.0
    tol = float(np.clip(0.4*spacing, 0.75, 5.0))
    minpts = max(3, int(minfrac*len(cols)))
    chains = link_peaks(cols, peaks, tol, maxgap=maxgap, minpts=minpts, extra=sigs)
    traces = []
    for ch in chains:
        end0 = max(ch['col'][0] - nbin, 0.0)
        end1 = min(ch['col'][-1] + nbin, nx-1.0)
        cl = _fit_centerline(ch['col'], ch['pos'], axis, end0, end1)
        sg = ch['extra']
        good = np.isfinite(sg) & (sg > 0.3)
        if np.sum(good) >= 3:
            sig0 = float(np.median(sg[good]))
            sig0 = np.sqrt(max(sig0**2 - 1/12., 0.09))      # remove pixel smoothing
        else:
            sig0 = max(spacing/6, 0.8)
        traces.append(Trace(cl, sigma=sig0, kind='fiber',
                            meta={'npoints': int(ch['col'].size), 'nbin': int(nbin)}))
    shape = work.shape if axis == 'x' else work.shape[::-1]
    aps = ApertureSet(traces, shape=shape)
    aps.sort()
    for i, ap in enumerate(aps):
        ap.id = i
    if image is not None and len(aps):
        # trim on the best centreline available, then refine the trimmed traces
        if refine:
            aps = refine_traces(image, aps, err=err, niter=1)
        aps = ApertureSet([trim_ends(tr, image, err=err, nsigma=nsigma) for tr in aps],
                          shape=shape)
        if refine:
            aps = refine_traces(image, aps, err=err, niter=1)
    return aps


def _neighbour_distance(aps, i, s):
    """Distance along the normal from trace i at positions s to the nearest other trace."""
    ap = aps[i]
    x, y = ap.centerline(s)
    d = np.full(np.shape(s), np.inf)
    for j, other in enumerate(aps):
        if j == i:
            continue
        so, uo = other.centerline.project(x, y)
        ok = (so >= 0) & (so <= other.length)
        d = np.where(ok, np.minimum(d, np.abs(uo)), d)
    return d


def refine_traces(image, aps, err=None, chunk=25.0, niter=2, maxdeg=3):
    """Re-measure the centre and Gaussian width of each trace from the pixels.

    In stretches of `chunk` pixels along each trace, the pixels near the
    trace are fitted with

        (A0 + A1 (s - s0)) N(u; c, sqrt(sigma^2 + w^2/12)) + B

    where N is a normal density and w the pixel's extent in u (so the fit
    gives the intrinsic, not the pixel-smoothed, width).  The fit window is
    narrowed where another trace is close.  The centres c(s) move the
    centreline and sigma(s) is fitted with a low-order polynomial.
    """
    im = np.asarray(image, float)
    shape = im.shape
    ivar = None
    if err is not None:
        with np.errstate(divide='ignore'):
            ivar = np.where(err > 0, 1/np.asarray(err, float)**2, 0.0)
    new = []
    for it in range(niter):
        new = []
        for i, ap in enumerate(aps):
            L = ap.length
            nch = max(int(round(L/chunk)), 1)
            edges = np.linspace(0, L, nch+1)
            if nch >= 3:
                # half-length stretches at both ends, so the ends are measured
                h = 0.5*(edges[1]-edges[0])
                edges = np.concatenate([[0.0, h], edges[1:-1], [L-h, L]])
                nch = edges.size-1
            smid = 0.5*(edges[1:]+edges[:-1])
            sig_s = ap.sigma(smid) if ap.sigma is not None else np.full(smid.size, 1.5)
            dnear = _neighbour_distance(aps, i, smid)
            fp = ap.footprint(shape, pad=2.0)
            if len(fp) == 0:
                new.append(ap)
                continue
            vals = im[fp.iy, fp.ix]
            wts = np.ones_like(vals) if ivar is None else ivar[fp.iy, fp.ix]
            from ..extract.design import _gradients
            sc = np.clip(fp.s, 0, L)
            _, gu, _ = _gradients(ap, sc, fp.u)
            wpix2 = gu[0]**2 + gu[1]**2
            cs, ss, ws = [], [], []
            for k in range(nch):
                sel = (fp.s >= edges[k]) & (fp.s < edges[k+1])
                s0 = sig_s[k]
                hw = 4*s0 + 1.0
                if np.isfinite(dnear[k]):
                    hw = min(hw, max(2.5*s0, dnear[k] - 2.5*s0))
                sel &= np.abs(fp.u) <= hw
                sel &= np.isfinite(vals) & (wts > 0)
                if np.sum(sel) < 8:
                    continue
                u = fp.u[sel]
                ds_ = fp.s[sel] - smid[k]
                v = vals[sel]
                sw = np.sqrt(wts[sel])
                w2 = wpix2[sel]
                tot = max(np.sum(v), 1e-6)

                def resid(p):
                    a0, a1, c, sg, b = p
                    sig = np.sqrt(sg**2 + w2/12.0)
                    m = (a0 + a1*ds_)*np.exp(-0.5*((u-c)/sig)**2)/(np.sqrt(2*np.pi)*sig) + b
                    return (v - m)*sw

                p0 = [tot/max(np.ptp(fp.s[sel]), 1.0), 0.0, 0.0, s0, np.percentile(v, 5)*0]
                try:
                    r = least_squares(resid, p0, bounds=([-np.inf, -np.inf, -hw/2, 0.2, -np.inf],
                                                         [np.inf, np.inf, hw/2, 3*hw, np.inf]),
                                      x_scale='jac')
                except Exception:
                    continue
                if not r.success:
                    continue
                cs.append(r.x[2])
                ws.append(abs(r.x[3]))
                ss.append(smid[k])
            cs, ss, ws = np.array(cs), np.array(ss), np.array(ws)
            if ss.size < 3:
                new.append(ap)
                continue
            # robust clip of bad chunks
            good = np.ones(ss.size, bool)
            for rep in range(3):
                kc = np.polyfit(ss[good], cs[good], min(3, good.sum()-1))
                rc = cs - np.polyval(kc, ss)
                mad = 1.4826*np.median(np.abs(rc[good])) + 1e-3
                good = np.abs(rc) < 5*mad
            x0, y0 = ap.centerline(ss[good])
            nx_, ny_ = ap.centerline.normal(ss[good])
            px, py = x0 + cs[good]*nx_, y0 + cs[good]*ny_
            # keep the ends: shift them by the nearest chunk offsets
            xa, ya = ap.centerline(0.0)
            xb, yb = ap.centerline(L)
            na = ap.centerline.normal(0.0)
            nb = ap.centerline.normal(L)
            ca = np.polyval(kc, 0.0)
            cb = np.polyval(kc, L)
            px = np.concatenate([[float(xa)+ca*float(na[0])], px, [float(xb)+cb*float(nb[0])]])
            py = np.concatenate([[float(ya)+ca*float(na[1])], py, [float(yb)+cb*float(nb[1])]])
            nk = int(np.clip(px.size//4, 0, 40))
            cl = Centerline.from_points(px, py, nknots=nk if px.size > 8 else None)
            # width as a function of the new s
            snew, _ = cl.project(px[1:-1], py[1:-1])
            wg = ws[good]
            deg = int(min(maxdeg, max(0, wg.size//6)))
            okw = np.ones(wg.size, bool)
            for rep in range(3):
                sf = SmoothFunction.fit(snew[okw], wg[okw], kind='poly', deg=deg,
                                        domain=[0.0, cl.length])
                rw = wg - sf(snew)
                mad = 1.4826*np.median(np.abs(rw[okw])) + 1e-3
                okw = np.abs(rw) < 5*mad
            meta = dict(ap.meta)
            meta['refined'] = True
            t = Trace(cl, sigma=sf, kind=ap.kind, id=ap.id, meta=meta)
            new.append(t)
        aps = ApertureSet(new, shape=aps.shape, meta=aps.meta)
    return aps


# --- slits -------------------------------------------------------------------------

def find_slits(work, axis='x', nbin=None, nsigma=5.0, rel=0.1, minfrac=0.1, maxgap=3,
               edgedeg=2, image=None, err=None):
    """Slits (pairs of rising and falling edges) in a flat (working frame)."""
    ny, nx = work.shape
    if nbin is None:
        nbin = int(np.clip(nx//100, 3, 25))
    cols, prof = binned_profiles(work, nbin)
    rise, fall = [], []
    for p in prof:
        r, f = find_edges1d(p, nsigma=nsigma, rel=rel)
        rise.append(r)
        fall.append(f)
    minpts = max(3, int(minfrac*len(cols)))
    rch = link_peaks(cols, rise, 1.5, maxgap=maxgap, minpts=minpts)
    fch = link_peaks(cols, fall, 1.5, maxgap=maxgap, minpts=minpts)
    slits = []
    usedf = set()
    for ri, r in enumerate(rch):
        best, bestd = None, np.inf
        for fi, f in enumerate(fch):
            if fi in usedf:
                continue
            common, ia, ib = np.intersect1d(r['col'], f['col'], return_indices=True)
            if common.size < minpts:
                continue
            d = np.median(f['pos'][ib] - r['pos'][ia])
            if d <= 1.0 or d >= bestd:
                continue
            # no other rising edge between them
            between = False
            for rj, r2 in enumerate(rch):
                if rj == ri:
                    continue
                c2, ja, jb = np.intersect1d(r['col'], r2['col'], return_indices=True)
                if c2.size and 0 < np.median(r2['pos'][jb] - r['pos'][ja]) < d:
                    between = True
                    break
            if not between:
                best, bestd = fi, d
        if best is None:
            continue
        usedf.add(best)
        f = fch[best]
        common, ia, ib = np.intersect1d(r['col'], f['col'], return_indices=True)
        mid = 0.5*(r['pos'][ia] + f['pos'][ib])
        end0 = max(common[0] - nbin, 0.0)
        end1 = min(common[-1] + nbin, nx-1.0)
        cl = _fit_centerline(common, mid, axis, end0, end1)
        # edges relative to the centreline
        xr, yr = _to_xy(r['col'], r['pos'], axis)
        xf, yf = _to_xy(f['col'], f['pos'], axis)
        sr, ur = cl.project(xr, yr)
        sf, uf = cl.project(xf, yf)
        er = SmoothFunction.fit(sr, ur, kind='poly', deg=edgedeg, domain=[0.0, cl.length])
        ef = SmoothFunction.fit(sf, uf, kind='poly', deg=edgedeg, domain=[0.0, cl.length])
        # which is the lower (more negative u) edge
        if np.median(ur) < np.median(uf):
            lower, upper = er, ef
        else:
            lower, upper = ef, er
        slits.append(Aperture(cl, lower=lower, upper=upper, kind='slit',
                              meta={'width': float(bestd), 'nbin': int(nbin)}))
    shape = work.shape if axis == 'x' else work.shape[::-1]
    if image is not None:
        slits = [trim_ends(sl, image, err=err, nsigma=nsigma) for sl in slits]
    aps = ApertureSet(slits, shape=shape)
    aps.sort()
    for i, ap in enumerate(aps):
        ap.id = i
    return aps


# --- driver -----------------------------------------------------------------------

def find_apertures(flat, err=None, kind='auto', axis='auto', nbin=None, refine=True,
                   nsigma=5.0, wide=10.0):
    """Find the apertures in a flat-field image.

    Parameters
    ----------
    flat : 2D array
    err : 2D array, optional
       Errors, used to weight the trace refinement.
    kind : 'auto', 'fiber' or 'slit'
    axis : 'auto', 'x' or 'y'
       Direction the spectra run along.
    nbin : int, optional
       Columns per bin along the dispersion (default ~1% of the length).
    refine : bool
       Re-measure trace centres and widths from the pixels (fibres).

    Returns
    -------
    ApertureSet, with meta recording what was decided and how confidently.
    """
    im = np.nan_to_num(np.asarray(flat, float))
    decisions = {}
    if axis == 'auto':
        axis, conf = dispersion_axis(im)
        decisions['axis'] = axis
        decisions['axis_confidence'] = float(conf)
    else:
        decisions['axis'] = axis
    work = im if axis == 'x' else im.T
    if kind == 'auto':
        nb = max(work.shape[1]//20, 1)
        mid = work.shape[1]//2
        prof = np.median(work[:, max(mid-nb, 0):mid+nb], axis=1)
        kind, width = classify_profile(prof, wide=wide)
        decisions['kind'] = kind
        decisions['median_width'] = width
    else:
        decisions['kind'] = kind
    if kind == 'fiber':
        aps = find_traces(work, axis=axis, nbin=nbin, nsigma=nsigma, refine=refine,
                          image=im, err=err)
    elif kind == 'slit':
        aps = find_slits(work, axis=axis, nbin=nbin, nsigma=nsigma, image=im, err=err)
    else:
        raise ValueError("kind must be 'auto', 'fiber' or 'slit'")
    aps.meta.update(decisions)
    aps.meta['napertures'] = len(aps)
    return aps
