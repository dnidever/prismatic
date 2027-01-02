"""Join the pieces of one slit's spectrum that fall on two chips of a mosaic.

In a mosaic camera (e.g. the 8 CCDs of Magellan/IMACS) the spectrum of a
slit can run off one chip, across the gap between chips, and onto the
chip next to it along the dispersion direction.  Each chip is reduced on
its own (:func:`prismatic.pipeline.reduce._reduce_detectors`), so such a
slit comes out as two half-spectra: a blue piece on one chip and a red
piece on the other.  This module finds the two pieces of each slit and
joins them into one spectrum.

How the pieces are found
------------------------
1. **Neighboring chips** come from the chip positions in the headers
   (``DETSEC``, or IMACS's ``CHOFFX``/``CHOFFY`` with ``SCALE``): two chips
   are neighbors if they are side by side along the dispersion axis and
   aligned across it.  Without positions nothing is stitched.
2. **Which edges face each other, and whether one chip is rotated**, are
   *not* taken from the headers (IMACS chips 5-8 are rotated by 180
   degrees relative to chips 1-4, which no header card says).  They are
   found from the data.  Every aperture whose trace ends at a chip's edge
   along the dispersion axis gives an *edge end*: its position across the
   dispersion, its wavelength at the end, and how fast the wavelength
   changes toward the edge.  For every choice of edges (low/high on each
   chip) and of mirroring across the dispersion (same or reversed), pairs
   of reliable edge ends are accepted when

   - the wavelength rises toward the edge on one chip and falls toward it
     on the other (the spectrum runs on across the gap),
   - the jump in wavelength corresponds to a gap of -50 to `maxgap`
     pixels,

   and then voted on: the pairs must agree on one cross-dispersion offset
   (within `tol_cross` pixels, after a linear fit for a small rotation
   between the chips) and one gap (within `tol_gap` pixels).  The choice
   with the most agreeing pairs wins, if it has at least `minpairs`.
3. **Every edge end** on the two chips (reliable wavelengths or not) is
   then paired by position alone with that mapping.  Pairs where both
   pieces have reliable wavelengths must also fit the gap.

Joining
-------
The pieces are put in order of wavelength, blue piece first, with no
samples in the gap.  Nothing is resampled or rescaled: each piece keeps
its own samples, flux and flags.  ``s`` of the joined spectrum is a
continuous pixel coordinate (the blue piece's samples, then the gap, then
the red piece's).  ``meta['parts']`` records the pieces,
``meta['gap']`` the gap in pixels and ``meta['edge_ratio']`` the ratio of
the red to the blue piece's median flux next to the gap (it is not
corrected: it shows how well the two chips' responses agree).

Spectra of single exposures and stacks are both joined.  Slits that lie
wholly on one chip are kept as they are, so the joined set of an
exposure holds every slit of the mosaic once.
"""

import re

import numpy as np

from ..extract.linear import Spectrum

__all__ = ['chip_position', 'edge_ends', 'match_chip_pair', 'join_spectra', 'stitch_mosaic']


def chip_position(header):
    """Position of a chip's center in the mosaic, in pixels.

    Parameters
    ----------
    header : astropy.io.fits.Header or dict
        Header of one chip's frame.

    Returns
    -------
    tuple of float or None
        ``(x, y)`` of the chip center in mosaic pixels (along the chip's own
        x and y axes), from ``DETSEC`` (``'[x1:x2,y1:y2]'``, FITS 1-based)
        or from ``CHOFFX``/``CHOFFY`` (arcsec) divided by ``SCALE``
        (arcsec/pixel; IMACS).  None if neither is there.

    Notes
    -----
    Only the positions are used, never the orientation: which way each
    chip is turned is found from the spectra (see the module docstring).
    """
    get = header.get
    det = get('DETSEC')
    if det:
        m = re.match(r'\s*\[\s*(\d+)\s*:\s*(\d+)\s*,\s*(\d+)\s*:\s*(\d+)\s*\]', str(det))
        if m:
            x1, x2, y1, y2 = (float(v) for v in m.groups())
            return 0.5*(x1+x2), 0.5*(y1+y2)
    if get('CHOFFX') is not None and get('CHOFFY') is not None:
        scale = get('SCALE') or get('PIXSCALE')
        try:
            scale = float(scale)
        except (TypeError, ValueError):
            return None
        if scale > 0:
            return float(get('CHOFFX'))/scale, float(get('CHOFFY'))/scale
    return None


def _limits(aps, shape, axis='y', tol=15.0):
    """Where the traces of one chip stop along the dispersion.

    The lowest and highest trace ends mark the chip's usable edges.  They
    can differ from the image shape: an image may carry extra rows (IMACS
    frames have 64 bias rows above the 4096 data rows), and traces may run
    a few pixels past the data.

    Parameters
    ----------
    aps : ApertureSet or list of Aperture
        The apertures of one chip.
    shape : tuple of int
        ``(ny, nx)`` of the image the apertures were traced on.
    axis : {'x', 'y'}, optional
        Dispersion axis.  Default 'y'.
    tol : float, optional
        Ends this far outside the image still count.  Default 15.

    Returns
    -------
    tuple of float
        ``(lo, hi)``: the lowest and highest trace end (pixels).  Either
        falls back to the image edge (0 or n - 1) unless at least two
        traces end within `tol` of it and it is within 10% of the image
        edge.
    """
    nd = shape[0] if axis == 'y' else shape[1]
    ds = []
    for ap in aps:
        cl = getattr(ap, 'centerline', None)
        if cl is None:
            continue
        for s in (0.0, float(ap.length)):
            x, y = (float(v) for v in cl(s))
            d = y if axis == 'y' else x
            if -tol <= d <= nd - 1 + tol:
                ds.append(d)
    if not ds:
        return 0.0, float(nd - 1)
    # an edge is where at least two traces stop together, not far inside
    # the image; otherwise keep the image edge, so that a lone short trace
    # is not taken for the edge
    ds = np.array(ds)
    lo, hi = ds.min(), ds.max()
    if np.sum(ds < lo + tol) < 2 or lo > 0.1*nd:
        lo = 0.0
    if np.sum(ds > hi - tol) < 2 or hi < 0.9*(nd - 1):
        hi = float(nd - 1)
    return float(lo), float(hi)


def edge_ends(aps, shape, axis='y', reliable=None, tol=15.0, limits=None):
    """Aperture ends that lie at a chip edge along the dispersion axis.

    Parameters
    ----------
    aps : ApertureSet or list of Aperture
        The apertures of one chip (with ``centerline`` and, where solved,
        ``wavelength``).
    shape : tuple of int
        ``(ny, nx)`` of the chip's data section.
    axis : {'x', 'y'}, optional
        Dispersion axis.  Default 'y'.
    reliable : dict, optional
        Aperture index -> True if its wavelength solution is reliable.
        Default None: none is.
    tol : float, optional
        An end is at an edge if it is within `tol` pixels of it (traces
        may run a few pixels past the data).  Default 15.
    limits : tuple of float, optional
        ``(lo, hi)``: the edges along the dispersion, in pixels.  Default
        None: where the traces stop (:func:`_limits`), which also works when
        the image has extra rows past the data.

    Returns
    -------
    list of dict
        One per aperture end at an edge, with keys ``index`` and ``id``
        (of the aperture), ``s`` (trace coordinate of the end), ``edge``
        (``'low'`` or ``'high'``), ``cross`` (position across the
        dispersion, pixels), ``wave`` (wavelength at the end, NaN without a
        solution), ``grad`` (change of wavelength per pixel moving toward
        the edge, NaN without a solution) and ``reliable``.
    """
    reliable = reliable or {}
    lo, hi = limits if limits is not None else _limits(aps, shape, axis, tol)
    out = []
    for j, ap in enumerate(aps):
        cl = getattr(ap, 'centerline', None)
        if cl is None:
            continue
        for s in (0.0, float(ap.length)):
            x, y = (float(v) for v in cl(s))
            d, c = (y, x) if axis == 'y' else (x, y)
            if d < lo + tol:
                edge = 'low'
            elif d > hi - tol:
                edge = 'high'
            else:
                continue
            wave = grad = np.nan
            wf = getattr(ap, 'wavelength', None)
            if wf is not None:
                wave = float(wf(s))
                tx, ty = (float(v) for v in cl.tangent(s))
                dd = ty if axis == 'y' else tx           # d(disp pixel)/ds
                if abs(dd) > 0.1:
                    dlam = float(wf.derivative(s))/dd    # wavelength per disp pixel
                    grad = dlam if edge == 'high' else -dlam
            out.append({'index': j, 'id': ap.id, 's': s, 'edge': edge, 'cross': c,
                        'wave': wave, 'grad': grad, 'reliable': bool(reliable.get(j, False))})
    return out


def _gap(ea, eb):
    """Gap in pixels implied by the wavelengths of two edge ends.

    Parameters
    ----------
    ea, eb : dict
        Edge ends (:func:`edge_ends`) on the two chips.

    Returns
    -------
    float
        ``(wave_b - wave_a)/g`` with g the mean of the two gradients'
        sizes, signed as A's gradient; NaN unless the wavelength rises
        toward one edge and falls toward the other.
    """
    ga, gb = ea['grad'], eb['grad']
    if not (np.isfinite(ga) and np.isfinite(gb)) or ga*gb >= 0:
        return np.nan
    g = 0.5*(abs(ga) + abs(gb))*np.sign(ga)
    return (eb['wave'] - ea['wave'])/g


def _vote(cands, tol_cross, tol_gap):
    """The cross offset and gap most pairs agree on, and those pairs.

    Parameters
    ----------
    cands : list of tuple
        ``(i, k, cross_a, cross_b_minus_sign_cross_a, gap)`` per candidate
        pair (i, k index the edge ends of A and B).
    tol_cross, tol_gap : float
        Agreement windows in pixels.

    Returns
    -------
    list of tuple
        The agreeing candidates, one per edge end (closest first), or an
        empty list.
    """
    if not cands:
        return []
    c = np.array([x[3] for x in cands])
    g = np.array([x[4] for x in cands])
    # densest cross offset, then the gap most of those agree on
    best = max(range(len(c)), key=lambda i: (np.sum(np.abs(c - c[i]) < tol_cross), -i))
    near = np.abs(c - c[best]) < tol_cross
    g0 = np.median(g[near])
    c0 = np.median(c[near])
    keep = near & (np.abs(g - g0) < tol_gap)
    sel = [cands[i] for i in np.where(keep)[0]]
    sel.sort(key=lambda x: abs(x[3] - c0)/tol_cross + abs(x[4] - g0)/tol_gap)
    used_a, used_b, out = set(), set(), []
    for x in sel:
        if x[0] in used_a or x[1] in used_b:
            continue
        used_a.add(x[0]); used_b.add(x[1]); out.append(x)
    return out


def match_chip_pair(ends_a, ends_b, maxgap=400.0, tol_cross=8.0, tol_gap=20.0, minpairs=3):
    """Find how two neighboring chips fit together, and the slits they share.

    Parameters
    ----------
    ends_a, ends_b : list of dict
        Edge ends (:func:`edge_ends`) of chips A and B.
    maxgap : float, optional
        Largest gap between the chips, in pixels.  Default 400.
    tol_cross : float, optional
        Cross-dispersion agreement of the two pieces of a slit, in pixels,
        after the linear fit.  Default 8.
    tol_gap : float, optional
        Agreement of the gaps implied by different slits, in pixels.
        Default 20.
    minpairs : int, optional
        Fewest reliable pairs that must agree.  Default 3.

    Returns
    -------
    dict or None
        None if no mapping has `minpairs` agreeing reliable pairs.
        Otherwise ``edge_a``, ``edge_b`` (the facing edges), ``sign`` (+1:
        the cross axis runs the same way on both chips, -1: reversed),
        ``coef`` (``cross_b = coef[0] + coef[1]*cross_a``), ``gap``
        (median, pixels), ``nvote`` (agreeing reliable pairs), ``runner_up``
        (the most agreeing pairs of any other mapping) and ``pairs``: list
        of ``(index_a, index_b)`` into `ends_a` and `ends_b`, one per slit,
        from all edge ends (reliable or not) at the facing edges.
    """
    scores = []
    for ea_edge in ('low', 'high'):
        for eb_edge in ('low', 'high'):
            for sign in (1, -1):
                cands = []
                for i, ea in enumerate(ends_a):
                    if ea['edge'] != ea_edge or not ea['reliable']:
                        continue
                    for k, eb in enumerate(ends_b):
                        if eb['edge'] != eb_edge or not eb['reliable']:
                            continue
                        gap = _gap(ea, eb)
                        if np.isfinite(gap) and -50 <= gap <= maxgap:
                            cands.append((i, k, ea['cross'], eb['cross'] - sign*ea['cross'], gap))
                sel = _vote(cands, tol_cross, tol_gap)
                scores.append((len(sel), ea_edge, eb_edge, sign, sel))
    scores.sort(key=lambda x: -x[0])
    n, ea_edge, eb_edge, sign, sel = scores[0]
    runner = scores[1][0] if len(scores) > 1 else 0
    if n < minpairs:
        return None
    xa = np.array([ends_a[x[0]]['cross'] for x in sel])
    xb = np.array([ends_b[x[1]]['cross'] for x in sel])
    if n >= 5 and np.ptp(xa) > 100:
        # a small rotation between the chips: fit the slope too
        coef = np.polyfit(xa, xb, 1)[::-1]
    else:
        coef = np.array([np.median(xb - sign*xa), float(sign)])
    gap0 = float(np.median([x[4] for x in sel]))
    # every edge end at the facing edges, paired by position
    cands = []
    for i, ea in enumerate(ends_a):
        if ea['edge'] != ea_edge:
            continue
        for k, eb in enumerate(ends_b):
            if eb['edge'] != eb_edge:
                continue
            dc = eb['cross'] - (coef[0] + coef[1]*ea['cross'])
            if abs(dc) >= tol_cross:
                continue
            gap = _gap(ea, eb)
            if ea['reliable'] and eb['reliable'] and not abs(gap - gap0) < tol_gap:
                continue
            cands.append((abs(dc), i, k))
    cands.sort()
    used_a, used_b, pairs = set(), set(), []
    for _, i, k in cands:
        if i in used_a or k in used_b:
            continue
        used_a.add(i); used_b.add(k); pairs.append((i, k))
    return {'edge_a': ea_edge, 'edge_b': eb_edge, 'sign': int(sign),
            'coef': [float(v) for v in coef], 'gap': gap0, 'nvote': int(n),
            'runner_up': int(runner), 'pairs': pairs}


def _ordered(sp, s_edge):
    """A piece's samples ordered by distance from its edge end.

    Parameters
    ----------
    sp : Spectrum
        One piece.
    s_edge : float
        Trace coordinate of the piece's end at the chip edge.

    Returns
    -------
    order : ndarray of int
        Sample indices, farthest from the edge first.
    dist : ndarray
        Distance of each sample (in that order) from the edge end, pixels.
    """
    d = np.abs(np.asarray(sp.s, float) - s_edge)
    order = np.argsort(-d, kind='stable')
    return order, d[order]


def join_spectra(sp_a, sp_b, end_a, end_b, gap, id=None, parts=None, nedge=50):
    """Join the two pieces of one slit's spectrum.

    Parameters
    ----------
    sp_a, sp_b : Spectrum
        The pieces on chips A and B.
    end_a, end_b : dict
        Their edge ends (:func:`edge_ends`); ``grad`` decides which piece is
        blue (the one whose wavelength rises toward its edge).  If neither
        has a gradient, A is taken as blue.
    gap : float
        Gap between the pieces, pixels.
    id : object, optional
        Id of the joined spectrum.  Default ``'<id_a>+<id_b>'``.
    parts : list of dict, optional
        Description of the two pieces (A then B) for ``meta['parts']``.
        Default ``[{'id': id_a}, {'id': id_b}]``.
    nedge : int, optional
        Samples next to the gap used for ``meta['edge_ratio']``.  Default 50.

    Returns
    -------
    Spectrum
        Blue piece then red piece (a piece without a wavelength solution
        gets NaN wavelengths, the other keeps its own), with ``meta`` keys ``parts`` (blue
        first, each with ``n``: its number of samples), ``gap``,
        ``edge_ratio`` and ``reliable`` (both pieces' wavelengths reliable).
    """
    parts = parts or [{'id': sp_a.id}, {'id': sp_b.id}]
    ga, gb = end_a.get('grad', np.nan), end_b.get('grad', np.nan)
    a_blue = ga > 0 if np.isfinite(ga) else (gb < 0 if np.isfinite(gb) else True)
    pieces = [(sp_a, end_a, parts[0]), (sp_b, end_b, parts[1])]
    if not a_blue:
        pieces = pieces[::-1]
    (bsp, bend, bpart), (rsp, rend, rpart) = pieces
    ob, db = _ordered(bsp, bend['s'])     # blue: far end first, edge last
    orr, dr = _ordered(rsp, rend['s'])
    orr, dr = orr[::-1], dr[::-1]         # red: edge first
    dmax = float(db[0]) if db.size else 0.0
    s = np.concatenate([dmax - db, dmax + max(gap, 0.0) + dr])

    def cat(attr):
        # a piece without this array (e.g. no wavelength solution) gets NaN,
        # so the other piece keeps its own values; None only if neither has it
        va, vb = getattr(bsp, attr), getattr(rsp, attr)
        if va is None and vb is None:
            return None
        pa = np.asarray(va, float)[ob] if va is not None else np.full(ob.size, np.nan)
        pb = np.asarray(vb, float)[orr] if vb is not None else np.full(orr.size, np.nan)
        return np.concatenate([pa, pb])

    wave = cat('wave')
    flux, ivar = cat('flux'), cat('ivar')
    if wave is not None:
        # a wavelength overlap (two slightly different solutions): drop the
        # red piece's samples that are not redder than the blue piece
        nb = ob.size
        wb = wave[:nb][np.isfinite(wave[:nb])]
        if wb.size:
            keep = np.ones(s.size, bool)
            keep[nb:] = ~(wave[nb:] <= wb.max())
        else:
            keep = np.ones(s.size, bool)
    else:
        keep = np.ones(s.size, bool)

    def edge_med(sp, order):
        f = np.asarray(sp.flux)[order]
        iv = np.asarray(sp.ivar)[order]
        ok = np.isfinite(f) & (iv > 0)
        return np.median(f[ok]) if ok.sum() >= 5 else np.nan

    mb = edge_med(bsp, ob[-nedge:])
    mr = edge_med(rsp, orr[:nedge])
    ratio = float(mr/mb) if np.isfinite(mb) and np.isfinite(mr) and mb != 0 else np.nan
    meta = {'kind': bsp.meta.get('kind', rsp.meta.get('kind')),
            'parts': [dict(bpart, n=int(ob.size)), dict(rpart, n=int(keep[ob.size:].sum()))],
            'gap': float(gap), 'edge_ratio': ratio,
            'reliable': bool(bend.get('reliable') and rend.get('reliable'))}
    for k in ('sky_fiber',):
        if k in bsp.meta:
            meta[k] = bsp.meta[k]
    sky = cat('sky')
    mask = np.concatenate([np.asarray(bsp.mask)[ob], np.asarray(rsp.mask)[orr]])
    return Spectrum(id if id is not None else '{}+{}'.format(bpart['id'], rpart['id']),
                    s[keep], flux[keep], ivar[keep], mask[keep], cat('coverage')[keep],
                    sky=None if sky is None else sky[keep],
                    wave=None if wave is None else wave[keep], meta=meta,
                    width=cat('width')[keep])


def _strip_chip(name, det):
    """Name of an exposure (or stack) without the chip number.

    Parameters
    ----------
    name : str
        Frame or stack name, e.g. ``'ift1055c4.fits.gz'`` or
        ``'stack_ift1055c4+2'``.
    det : str
        The chip id, e.g. ``'4'``.

    Returns
    -------
    str
        E.g. ``'ift1055'`` or ``'stack_ift1055+2'``; the stem unchanged if
        it does not end in the chip number.
    """
    from ..io.assemble import _stem
    stem = _stem(name)
    m = re.match(r'^(.*?)[_\-.]?(?:c|chip|ccd)?0*{}((?:\+\d+)?)$'.format(re.escape(str(det))),
                 stem, re.IGNORECASE)
    return m.group(1) + m.group(2) if m else stem


def _setup_bases(sub, s, det):
    """Exposure names (without chip number) of a setup's frames.

    Parameters
    ----------
    sub : Reduction
        One chip's reduction.
    s : dict
        One of its setups.
    det : str
        The chip id.

    Returns
    -------
    set of str
    """
    out = set()
    for key in ('science', 'standard', 'arc', 'flat'):
        for i in s.get(key, []) or []:
            if isinstance(i, (int, np.integer)) and 0 <= i < len(sub.frames):
                out.add(_strip_chip(sub.frames[i].name, det))
    return out


def _reliable(s):
    """Aperture index -> reliable wavelength solution, for one setup.

    Parameters
    ----------
    s : dict
        A setup.

    Returns
    -------
    dict
    """
    sols = s.get('solutions') or {}
    return {j: bool(v is not None and v.meta.get('reliable')) for j, v in sols.items()}


def _frame_spectra(sub):
    """Spectra of every extracted exposure and stack of one chip.

    Parameters
    ----------
    sub : Reduction
        One chip's reduction.

    Returns
    -------
    dict
        Name -> list of Spectrum (calibrated where there is a calibrated
        version).
    """
    out = {}
    for name, ex in sub.spectra.items():
        out[name] = sub.calibrated.get(name) or list(ex.spectra)
    for name, d in sub.stacks.items():
        out[name] = list(d['spectra'])
    return out


def stitch_mosaic(R, maxgap=400.0, tol_cross=8.0, tol_gap=20.0, minpairs=3):
    """Join the pieces of slits split between the chips of a mosaic.

    Parameters
    ----------
    R : Reduction
        A mosaic reduction (``R.parts`` filled by
        :func:`prismatic.pipeline.reduce._reduce_detectors`).
    maxgap, tol_cross, tol_gap, minpairs
        See :func:`match_chip_pair`.

    Returns
    -------
    Reduction
        `R`, with ``R.stitch`` (the chip pairs found: one dict per pair of
        neighboring chips with ``detectors``, ``setups``, the mapping of
        :func:`match_chip_pair` and ``slits``: list of ``(id_a, id_b)``)
        and ``R.stitched`` (exposure or stack name without chip number ->
        list of Spectrum: every slit of the mosaic once, the split ones
        joined).  Both are empty when no pair of chips could be matched.

    Notes
    -----
    Decisions go to ``R.log`` under step ``'stitch'``.
    """
    log = R.log
    R.stitch, R.stitched = [], {}
    dets = list(R.parts)
    if len(dets) < 2:
        return R
    info = {}
    for det in dets:
        sub = R.parts[det]
        if not sub.frames or not sub.setups:
            continue
        pos = chip_position(sub.frames[0].header)
        shape = None
        for s in sub.setups:
            if s.get('master_flat') is not None:
                shape = s['master_flat'].shape
                break
        if pos is None or shape is None:
            continue
        info[det] = {'pos': pos, 'shape': shape, 'axis': sub.detector.get('axis', 'y')}
    if len(info) < 2:
        log.add('stitch', 'mosaic', 'not stitched: no chip positions in the headers')
        return R

    for ia, da in enumerate(dets):
        for db in dets[ia+1:]:
            if da not in info or db not in info:
                continue
            A, B = info[da], info[db]
            if A['axis'] != B['axis'] or \
               any(abs(p - q) > 0.1*max(p, q) for p, q in zip(A['shape'], B['shape'])):
                continue
            ax = A['axis']
            nd, nc = (A['shape'][0], A['shape'][1]) if ax == 'y' else (A['shape'][1], A['shape'][0])
            k = 1 if ax == 'y' else 0
            dd = B['pos'][k] - A['pos'][k]          # offset along the dispersion
            dc = B['pos'][1-k] - A['pos'][1-k]      # offset across it
            if not (abs(dc) < 0.25*nc and 0.8*nd < abs(dd) < 1.3*nd):
                continue
            tag = 'chip{}+chip{}'.format(da, db)
            subA, subB = R.parts[da], R.parts[db]
            for ka, sa in enumerate(subA.setups):
                if sa.get('apertures') is None:
                    continue
                basesA = _setup_bases(subA, sa, da)
                kb, nshare = None, 0
                for j, sb in enumerate(subB.setups):
                    n = len(basesA & _setup_bases(subB, sb, db))
                    if sb.get('apertures') is not None and n > nshare:
                        kb, nshare = j, n
                if kb is None:
                    continue
                sb = subB.setups[kb]
                ends_a = edge_ends(sa['apertures'], A['shape'], ax, _reliable(sa))
                ends_b = edge_ends(sb['apertures'], B['shape'], ax, _reliable(sb))
                m = match_chip_pair(ends_a, ends_b, maxgap=maxgap, tol_cross=tol_cross,
                                    tol_gap=tol_gap, minpairs=minpairs)
                stag = '{}/setup{:d}+{:d}'.format(tag, ka+1, kb+1)
                if m is None:
                    log.add('stitch', stag, 'no split slits found',
                            evidence={'edge_ends': [len(ends_a), len(ends_b)],
                                      'header_gap': float(abs(dd) - nd)})
                    continue
                slits = [(ends_a[i]['id'], ends_b[j]['id']) for i, j in m['pairs']]
                log.add('stitch', stag, '{:d} slits split between the chips'.format(len(slits)),
                        confidence=min(1.0, m['nvote']/(m['nvote'] + m['runner_up'] + 1.0)),
                        evidence={'edges': [m['edge_a'], m['edge_b']], 'sign': m['sign'],
                                  'coef': m['coef'], 'gap': m['gap'], 'nvote': m['nvote'],
                                  'runner_up': m['runner_up'],
                                  'header_gap': float(abs(dd) - nd)},
                        note='facing edges and orientation found from the reliable slits')
                R.stitch.append(dict(m, detectors=[da, db], setups=[ka, kb], slits=slits,
                                     ends=[[ends_a[i] for i, _ in m['pairs']],
                                           [ends_b[j] for _, j in m['pairs']]]))
    if not R.stitch:
        return R

    # --- join the spectra of every exposure and stack --------------------------
    spectra = {det: _frame_spectra(R.parts[det]) for det in dets}
    bybase = {}
    for det in dets:
        for name in spectra[det]:
            bybase.setdefault(_strip_chip(name, det), {})[det] = name
    joined_ids = {}
    for base, names in bybase.items():
        out = []
        taken = set()
        for p in R.stitch:
            da, db = p['detectors']
            if da not in names or db not in names:
                continue
            spa = {str(sp.id): sp for sp in spectra[da][names[da]]}
            spb = {str(sp.id): sp for sp in spectra[db][names[db]]}
            for (ida, idb), ea, eb in zip(p['slits'], p['ends'][0], p['ends'][1]):
                a, b = spa.get(str(ida)), spb.get(str(idb))
                if a is None or b is None:
                    continue
                parts = [{'detector': str(da), 'id': str(ida)}, {'detector': str(db), 'id': str(idb)}]
                sp = join_spectra(a, b, ea, eb, p['gap'], parts=parts)
                sp.id = '+'.join('chip{}:{}'.format(q['detector'], q['id']) for q in sp.meta['parts'])
                out.append(sp)
                taken.add((da, str(ida)))
                taken.add((db, str(idb)))
                joined_ids[(da, str(ida))] = joined_ids[(db, str(idb))] = sp.id
        if not out:
            continue
        for det, name in names.items():
            for sp in spectra[det][name]:
                if (det, str(sp.id)) in taken:
                    continue
                single = Spectrum('chip{}:{}'.format(det, sp.id), sp.s, sp.flux, sp.ivar, sp.mask,
                                  sp.coverage, sky=sp.sky, wave=sp.wave,
                                  meta=dict(sp.meta, parts=[{'detector': str(det), 'id': str(sp.id),
                                                             'n': len(sp)}]),
                                  width=sp.width)
                out.append(single)
        R.stitched[base] = out
    njoin = len({v for v in joined_ids.values()})
    log.add('stitch', 'mosaic', '{:d} chip pairs, {:d} exposures/stacks joined'.format(
        len(R.stitch), len(R.stitched)),
            evidence={'pairs': {'+'.join(p['detectors']): len(p['slits']) for p in R.stitch},
                      'joined_spectra': njoin})
    return R
