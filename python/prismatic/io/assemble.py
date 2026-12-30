"""Multi-amplifier exposures: find the pieces of one exposure and put them together.

Many detectors are read out through several amplifiers at once, and some
instruments (e.g. Magellan/M2FS) write each amplifier to its own file:
``r1152c1.fits`` ... ``r1152c4.fits``.  Each piece has its own overscan,
bias level and gain, and most pieces are stored mirrored, because every
amplifier reads out from its own corner of the detector.

This module finds such pieces and assembles them into one image, from the
pixels where it can:

1. **Grouping.**  Files whose names differ only in a short amplifier token
   at the end (``c1``, ``_2``, ``amp3``, ``-q4``, ...) and that have the same
   shape and exposure time are pieces of one exposure.  The header keywords
   ``NOPAMPS``/``OPAMP`` (or ``NAMPS``/``AMP``) are used as a cross-check
   when present.
2. **Overscan.**  Each amplifier's overscan is found and subtracted on its
   own (:func:`prismatic.detector.find_overscan`).
3. **Layout.**  The pieces are placed in a grid, each with one of four
   flips, so that the image is continuous across the seams: fibers or slits
   must continue across one seam and arc lines across the other.  Every
   arrangement is scored by the correlation of the pixel bands on either
   side of each seam, each seam with the exposure that shows it best.  A mosaic and
   its mirror images score the same; the header (the signs of
   ``CHOFFX``/``CHOFFY``) picks one of them when it can, otherwise the
   first amplifier is left unflipped.  Where the seams cannot decide (e.g.
   a whole row mirrored when the arc lines are straight), the readout
   geometry does: amplifiers read out from the outer corners, so the
   overscan of each piece faces the seams.
4. **Gains.**  The relative gain of the amplifiers is the median flux
   ratio across the seams, and all pieces are scaled to the units of the
   first amplifier.  The header gains (``EGAIN``/``GAIN``) are compared and
   logged.

Every choice is returned in a layout dictionary for the decision log.
"""

import os
import re
import itertools
import numpy as np
from scipy.ndimage import median_filter

from ..detector import find_overscan, subtract_overscan
from .frames import Frame, _isnum

__all__ = ['AssembledFrame', 'group_amplifiers', 'piece_edges', 'find_layout', 'assemble_frames']

# a short amplifier token at the end of the file stem: c1, _2, -3, amp4, q1, a2
_AMP_RE = re.compile(r'^(?P<base>.+?)(?P<sep>[_\-.]?)(?P<tok>c|amp|a|q|ccd|chip|)(?P<num>\d)$',
                     re.IGNORECASE)
_TIME_KEYS = ('DATE-OBS', 'DATE_OBS', 'UT-TIME', 'UT', 'TIME-OBS', 'UTSHUT', 'MJD-OBS', 'MJD')
_GAIN_KEYS = ('EGAIN', 'GAIN', 'CCDGAIN')
_RN_KEYS = ('ENOISE', 'RDNOISE', 'READNOIS', 'RON')


def _stem(name):
    """File name without directory, compression suffix and FITS extension.

    Parameters
    ----------
    name : str
        A path or file name, e.g. ``'/data/r1152c1.fits.fz'``.

    Returns
    -------
    str
        The stem, e.g. ``'r1152c1'``.
    """
    base = os.path.basename(str(name))
    for ext in ('.gz', '.fz', '.bz2'):
        if base.lower().endswith(ext):
            base = base[:-len(ext)]
            break
    for ext in ('.fits', '.fit', '.fts'):
        if base.lower().endswith(ext):
            return base[:-len(ext)]
    return os.path.splitext(base)[0]


def _amp_token(frame):
    """Split a frame's file stem into an exposure base and an amplifier number.

    Parameters
    ----------
    frame : Frame
        A raw frame.

    Returns
    -------
    tuple or None
        ``(base, amp)``: the exposure stem with the amplifier token removed
        (e.g. ``'r1152'``) and the amplifier number (int), or None if the
        name has no amplifier token.
    """
    m = _AMP_RE.match(_stem(frame.name))
    if m is None:
        return None
    # a bare trailing digit (obj1, flat_2) is usually a frame number: it
    # counts as an amplifier only if the header names the amplifier too
    if not m.group('tok') and _header_amp(frame)[1] is None:
        return None
    return m.group('base'), int(m.group('num'))


def _header_amp(frame):
    """Amplifier count and number from the header, if given.

    Parameters
    ----------
    frame : Frame
        A raw frame.

    Returns
    -------
    tuple
        ``(namps, amp)``, each an int or None.
    """
    h = frame.header
    namps = next((int(h[k]) for k in ('NOPAMPS', 'NAMPS', 'NAMPLIF') if k in h and _isnum(h[k])), None)
    amp = next((int(h[k]) for k in ('OPAMP', 'AMP', 'AMPLIFIE') if k in h and _isnum(h[k])), None)
    return namps, amp


def group_amplifiers(frames):
    """Find the frames that are amplifier pieces of one exposure.

    Frames are grouped by the exposure base of their name (the name with a
    trailing amplifier token removed, see :func:`_amp_token`), their shape,
    exposure time and start time (header date and time keywords).  A bare
    trailing digit (``obj1``) counts as an amplifier number only when the
    header also gives one (``OPAMP``/``AMP``).  A group is kept only if it has 2 to 16 pieces
    with distinct amplifier numbers, and only if every group of that kind
    has the same set of amplifier numbers.  When the header gives the number
    of amplifiers, it must match the group size.

    Parameters
    ----------
    frames : list of Frame
        Raw frames.

    Returns
    -------
    groups : list of list of int
        Indices into `frames`, one list per exposure, sorted by amplifier
        number.
    singles : list of int
        Indices of frames that are not part of a multi-amplifier exposure.
    """
    keyed = {}
    singles = []
    for i, f in enumerate(frames):
        t = _amp_token(f)
        if t is None:
            singles.append(i)
            continue
        base, amp = t
        # pieces of one exposure share its start time
        tstamp = tuple(str(f.header.get(k)) for k in _TIME_KEYS if k in f.header)
        key = (base, f.shape, f.exptime, tstamp)
        keyed.setdefault(key, []).append((amp, i))
    groups = []
    for key, members in keyed.items():
        amps = [a for a, _ in members]
        namps = _header_amp(frames[members[0][1]])[0]
        ok = (2 <= len(members) <= 16 and len(set(amps)) == len(amps)
              and (namps is None or namps == len(members)))
        if ok:
            groups.append([i for _, i in sorted(members)])
        else:
            singles.extend(i for _, i in members)
    # every exposure must have the same amplifier set; otherwise do not assemble
    sets = {tuple(sorted(_amp_token(frames[i])[1] for i in g)) for g in groups}
    if len(sets) > 1:
        singles.extend(i for g in groups for i in g)
        groups = []
    return sorted(groups, key=lambda g: frames[g[0]].name), sorted(singles)


# --- layout -------------------------------------------------------------------

def _flip(im, f):
    """Flip an image.

    Parameters
    ----------
    im : numpy.ndarray
        2D image.
    f : int
        0 none, 1 mirror in x (columns reversed), 2 mirror in y (rows
        reversed), 3 both.

    Returns
    -------
    numpy.ndarray
        The flipped image (a view).
    """
    if f & 1:
        im = im[:, ::-1]
    if f & 2:
        im = im[::-1, :]
    return im


def _edges(im, width=3):
    """Profiles of the bands along the four edges of an image.

    Narrow bands (up to 5 pixels) use the median across the band, which
    ignores cosmic rays.  Wide bands use the mean, so that structure in
    part of the band (e.g. the nearest fiber bundle beyond a dark gap at
    the seam) still shows.

    Parameters
    ----------
    im : numpy.ndarray
        2D image.
    width : int or float, optional
        Band width: pixels if 1 or more, otherwise a fraction of the image
        size across the band (columns for the left and right bands, rows
        for the bottom and top ones).  Default 3.

    Returns
    -------
    dict
        ``'left'``, ``'right'`` (length ny) and ``'bottom'``, ``'top'``
        (length nx) profiles.
    """
    ny, nx = im.shape
    wx = int(width) if width >= 1 else max(1, int(width*nx))
    wy = int(width) if width >= 1 else max(1, int(width*ny))
    fx = np.median if wx <= 5 else np.mean
    fy = np.median if wy <= 5 else np.mean
    return {'left': fx(im[:, :wx], axis=1),
            'right': fx(im[:, -wx:], axis=1),
            'bottom': fy(im[:wy, :], axis=0),
            'top': fy(im[-wy:, :], axis=0)}


def _highpass(p, size=31):
    """Remove the smooth part of a profile (keep peaks and lines).

    Parameters
    ----------
    p : numpy.ndarray
        1D profile.
    size : int, optional
        Running-median width.  Default 31.

    Returns
    -------
    numpy.ndarray
        ``p - median_filter(p, size)``.
    """
    return p - median_filter(p, min(size, max(3, p.size//4*2 + 1)), mode='nearest')


def _lag(ha, hb, maxlag=5):
    """Sub-pixel shift that best aligns two high-passed profiles.

    Parameters
    ----------
    ha, hb : numpy.ndarray
        High-passed profiles of the same length.
    maxlag : int, optional
        Largest shift tried, in pixels.  Default 5.

    Returns
    -------
    float
        The shift of `hb` relative to `ha` (pixels), from the peak of the
        cross-correlation refined with a parabola.
    """
    lags = np.arange(-maxlag, maxlag + 1)
    m = maxlag + 1
    c = np.array([np.sum(ha[m:-m]*np.roll(hb, l)[m:-m]) for l in lags])
    k = int(np.argmax(c))
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2*c[k] + c[k + 1]
        if den != 0:
            return float(lags[k] + 0.5*(c[k - 1] - c[k + 1])/den)
    return float(lags[k])


def _seam_score(a, b, adjacent=False, lag_sigma=0.3, both=False):
    """How well two edge profiles continue each other across a seam.

    Parameters
    ----------
    a, b : numpy.ndarray
        Profiles of the bands on either side of the seam (same length).
    adjacent : bool, optional
        True for narrow bands of touching pixels.  Then the structure must
        also line up with no shift: fibers continue across the seam to a
        small fraction of a pixel, while a wrongly mirrored piece shows
        the same fibers shifted by their tilt across the piece.  Wide
        bands reach across a gap, where tilted lines may shift by a pixel,
        so no shift is required.  Default False.
    lag_sigma : float, optional
        Shift (pixels) at which the score of adjacent bands drops to
        ``exp(-1/2)`` of the correlation.  Default 0.3.
    both : bool, optional
        Also return the correlation without the shift penalty.  Default
        False.

    Returns
    -------
    float or tuple
        Correlation coefficient of the high-passed profiles, from -1 to 1
        (times the shift penalty for adjacent bands); 0 if either is flat.
        With `both`, ``(score, correlation)``.
    """
    ha, hb = _highpass(a), _highpass(b)
    sa, sb = np.std(ha), np.std(hb)
    if not (sa > 0 and sb > 0):
        return (0.0, 0.0) if both else 0.0
    r = float(np.mean((ha - ha.mean())*(hb - hb.mean()))/(sa*sb))
    score = r
    if adjacent and r > 0:
        score = r*float(np.exp(-0.5*(_lag(ha, hb)/lag_sigma)**2))
    return (score, r) if both else score


def _grids(n):
    """Grid shapes (rows, columns) that hold `n` pieces.

    Parameters
    ----------
    n : int
        Number of pieces.

    Returns
    -------
    list of tuple
        ``(nrow, ncol)`` with ``nrow*ncol == n``.
    """
    return [(r, n//r) for r in range(1, n + 1) if n % r == 0]


def piece_edges(pieces, widths=(3, 1/6, 1/3)):
    """Edge profiles of the pieces of one exposure, for every flip and band width.

    Parameters
    ----------
    pieces : list of numpy.ndarray
        Overscan-subtracted pieces in amplifier order (all the same shape).
    widths : tuple, optional
        Band widths, in pixels (1 or more) or as fractions of the piece
        size (see :func:`_edges`); the first must be the narrow band of
        touching pixels.  Default (3, 1/6, 1/3): the narrow band
        follows fibers or slits across a seam; the wide ones reach lit
        structure beyond a dark gap at the seam (M2FS has a gap between
        fiber bundles there; arc lines are nearly straight, so they still
        line up across it).

    Returns
    -------
    list of list of list of dict
        ``edges[i][f][w]`` holds the :func:`_edges` profiles of piece ``i``
        with flip ``f`` and band width ``widths[w]``.
    """
    return [[[_edges(_flip(p, f), w) for w in widths] for f in range(4)] for p in pieces]


def _oriented_side(side, f):
    """Where an edge of a stored piece ends up after a flip.

    Parameters
    ----------
    side : {'left', 'right', 'bottom', 'top'}
        Edge of the piece as stored.
    f : int
        Flip code (see :func:`_flip`).

    Returns
    -------
    str
        The edge after the flip.
    """
    if side in ('left', 'right') and f & 1:
        return 'right' if side == 'left' else 'left'
    if side in ('bottom', 'top') and f & 2:
        return 'top' if side == 'bottom' else 'bottom'
    return side


def find_layout(edge_sets, hints=None, overscan_sides=None, readout_weight=0.05):
    """Find how amplifier pieces fit together, from seam continuity.

    Parameters
    ----------
    edge_sets : list
        For each exposure, the result of :func:`piece_edges`.  Different
        exposures show different seams best (fibers or slits continue
        across one seam, arc lines across the other), so each seam is
        scored with the exposure that shows it best.
    hints : list of tuple, optional
        For each piece, the ``(sign_x, sign_y)`` of its position relative to
        the detector center from the header (e.g. the signs of
        ``CHOFFX``/``CHOFFY``), or None.  Used only to choose among the
        mirror images of the best mosaic.  Default None.
    overscan_sides : list of set, optional
        For each piece, the edges of the stored piece that carry overscan
        (``'left'``, ``'right'``, ``'bottom'``, ``'top'``).  Amplifiers read
        out from the outer corners of a mosaic, so the overscan normally
        faces the seams: each overscan edge that faces a neighbor adds
        `readout_weight` to the score and each that faces outward
        subtracts it.  This only decides between layouts the seams cannot
        tell apart (e.g. a whole row mirrored when arc lines are straight).
        Default None.
    readout_weight : float, optional
        Weight of that rule.  Default 0.05.

    Returns
    -------
    dict
        ``'grid'``: (nrow, ncol); ``'position'``: (row, col) of each piece,
        row 0 at the bottom; ``'flip'``: flip code of each piece (see
        :func:`_flip`); ``'score'``: sum over seams of the seam
        correlation minus ``'baseline'`` (the median correlation of all
        possible pairings); ``'next_score'``: best score of a layout that is
        not a mirror image of it; ``'seams'``: per-seam correlations;
        ``'oriented_by'``: ``'header'`` or ``'default'``.

    Raises
    ------
    ValueError
        If there are more than 4 pieces (too many arrangements to search;
        pieces would need ``DETSEC`` in the header).

    Notes
    -----
    All ``n! * 4**n`` arrangements on every grid shape are scored from
    precomputed edge profiles, so the search is fast for up to 4 pieces.
    A seam's score is its highest correlation over the exposures.
    """
    n = len(edge_sets[0])
    if n > 4:
        raise ValueError('layout search supports up to 4 pieces, got {:d}'.format(n))
    E = edge_sets

    def pair(i, fi, j, fj, how, structure=0.5):
        """Seam score of piece i (flip fi) next to piece j (flip fj).

        how='h': i left of j; how='v': i below j.  If the touching pixels
        (the first, narrow band) correlate above `structure` in any
        exposure, the seam is judged by them alone, shift included: wide
        bands blur tilted fibers and cannot tell mirror images apart.
        Otherwise (a dark gap at the seam) the best wide-band score is
        used.  Best over exposures.
        """
        sa, sb = ('right', 'left') if how == 'h' else ('top', 'bottom')
        narrow = [_seam_score(e[i][fi][0][sa], e[j][fj][0][sb], adjacent=True, both=True) for e in E]
        if max(r for _, r in narrow) > structure:
            return max(sc for sc, _ in narrow)
        wide = [_seam_score(a[sa], b[sb]) for e in E for a, b in zip(e[i][fi][1:], e[j][fj][1:])]
        return max([sc for sc, _ in narrow] + wide)

    cache = {}

    def P(i, fi, j, fj, how):
        """Cached :func:`pair`."""
        k = (i, fi, j, fj, how)
        if k not in cache:
            cache[k] = pair(i, fi, j, fj, how)
        return cache[k]

    # typical score of a pairing, most of which are wrong: a layout gains
    # only from seams that beat it, so grids with fewer seams are not
    # favored for having fewer weak ones
    allpairs = [P(i, fi, j, fj, how) for i in range(n) for j in range(n) if i != j
                for fi in range(4) for fj in range(4) for how in 'hv']
    base = float(np.median(allpairs)) if allpairs else 0.0
    results = []
    for nr, nc in _grids(n):
        cells = [(r, c) for r in range(nr) for c in range(nc)]
        for perm in itertools.permutations(range(n)):
            # perm[k] = piece in cell k
            for flips in itertools.product(range(4), repeat=n):
                seams = []
                for k, (r, c) in enumerate(cells):
                    i, fi = perm[k], flips[perm[k]]
                    if c + 1 < nc:
                        j = perm[k + 1]
                        seams.append(P(i, fi, j, flips[j], 'h'))
                    if r + 1 < nr:
                        j = perm[k + nc]
                        seams.append(P(i, fi, j, flips[j], 'v'))
                score = float(np.sum(np.array(seams) - base)) if seams else 0.0
                pos = [None]*n
                for k, cell in enumerate(cells):
                    pos[perm[k]] = cell
                if overscan_sides is not None:
                    for i in range(n):
                        r, c = pos[i]
                        for side in overscan_sides[i]:
                            o = _oriented_side(side, flips[i])
                            nb = {'left': (r, c - 1), 'right': (r, c + 1),
                                  'bottom': (r - 1, c), 'top': (r + 1, c)}[o]
                            inside = 0 <= nb[0] < nr and 0 <= nb[1] < nc
                            score += readout_weight if inside else -readout_weight
                results.append((score, (nr, nc), tuple(pos), tuple(flips), seams))
    results.sort(key=lambda t: -t[0])
    best = results[0]
    nr, nc = best[1]

    def mirror(layout, m):
        """Mirror a whole layout: m=1 in x, 2 in y, 3 both."""
        pos, flips = layout
        newpos = tuple(((nr - 1 - r) if m & 2 else r, (nc - 1 - c) if m & 1 else c) for r, c in pos)
        return newpos, tuple(f ^ m for f in flips)

    family = [mirror((best[2], best[3]), m) for m in range(4)]
    others = [t for t in results if t[1] == best[1] and (t[2], t[3]) not in family] + \
             [t for t in results if t[1] != best[1]]
    next_score = others[0][0] if others else np.nan
    next_layout = ({'grid': others[0][1], 'position': list(others[0][2]), 'flip': list(others[0][3]),
                    'seams': list(others[0][4])} if others else None)
    # choose a member of the mirror family
    chosen, how = family[0], 'default'
    if hints is not None and all(h is not None for h in hints):
        def agrees(layout):
            """Count pieces whose grid cell is on the side the header says."""
            pos = layout[0]
            k = 0
            for (r, c), (sx, sy) in zip(pos, hints):
                if nc > 1:
                    k += (c >= nc/2) == (sx > 0)
                if nr > 1:
                    k += (r >= nr/2) == (sy > 0)
            return k
        votes = [agrees(L) for L in family]
        if max(votes) > min(votes):
            chosen, how = family[int(np.argmax(votes))], 'header'
    if how == 'default':
        # leave the first amplifier unflipped
        chosen = next((L for L in family if L[1][0] == 0), family[0])
    return {'grid': (nr, nc), 'position': list(chosen[0]), 'flip': list(chosen[1]),
            'score': best[0], 'next_score': float(next_score), 'seams': list(best[4]),
            'baseline': base, 'oriented_by': how, 'next_layout': next_layout}


def _edge_lines(pieces):
    """The outermost row and column on each side of every piece.

    Parameters
    ----------
    pieces : list of numpy.ndarray
        Overscan-subtracted pieces of one exposure.

    Returns
    -------
    list of dict
        For each piece, ``'left'``, ``'right'`` (columns, length ny) and
        ``'bottom'``, ``'top'`` (rows, length nx), unflipped.
    """
    return [{'left': p[:, 0].copy(), 'right': p[:, -1].copy(),
             'bottom': p[0, :].copy(), 'top': p[-1, :].copy()} for p in pieces]


def _oriented_line(lines, f, side):
    """Edge line of a piece after it is flipped.

    Parameters
    ----------
    lines : dict
        The piece's unflipped edge lines, from :func:`_edge_lines`.
    f : int
        Flip code (see :func:`_flip`).
    side : {'left', 'right', 'bottom', 'top'}
        Side of the flipped piece.

    Returns
    -------
    numpy.ndarray
        The pixels along that side of the flipped piece.
    """
    swap_x = {'left': 'right', 'right': 'left'}
    swap_y = {'bottom': 'top', 'top': 'bottom'}
    if side in swap_x:
        src = swap_x[side] if f & 1 else side
        v = lines[src]
        return v[::-1] if f & 2 else v
    src = swap_y[side] if f & 2 else side
    v = lines[src]
    return v[::-1] if f & 1 else v


def _relative_gains(line_sets, layout, header_ratio=None, litfrac=0.1, minpix=20, minlevel=0.0):
    """Relative gains of the pieces from the flux ratio across the seams.

    For every seam and exposure, the ratio of the touching pixels is taken
    where both are well lit, with its scatter along the seam.  Each seam
    uses the exposure where that ratio is most consistent (smallest
    standard error): a flat gives a nearly constant ratio, arc lines next
    to the seam do not.  When the lit seams do not link every piece (e.g.
    a dark gap between fiber bundles at a seam), the header gain ratios,
    if given, link the groups with a low weight; seam ratios win wherever
    they exist.

    Parameters
    ----------
    line_sets : list
        For each exposure, the result of :func:`_edge_lines`.
    layout : dict
        Result of :func:`find_layout`.
    header_ratio : list of float, optional
        Header gain of each piece divided by that of piece 0, or None.
        Default None.
    litfrac : float, optional
        Pixels count as lit above this fraction of the 99th percentile of
        the seam pixels of that exposure.  Default 0.1.
    minpix : int, optional
        Fewest lit pixel pairs a seam needs.  Default 20.
    minlevel : float, optional
        Lit pixels must also be above this level (ADU), e.g. a multiple of
        the read noise.  Default 0.

    Returns
    -------
    factors : numpy.ndarray or None
        Factor to multiply each piece by to put it in the units of piece 0,
        or None if the pieces cannot all be linked.
    seams : list of dict
        The seams used: pieces ``i``, ``j``, ``ratio`` (b/a),
        ``error`` and ``exposure`` (index into `line_sets`).
    linked : bool
        Whether the seams alone link every piece (otherwise the header
        ratios were needed).
    """
    n = len(layout['position'])
    cell = {tuple(p): i for i, p in enumerate(layout['position'])}
    flips = layout['flip']
    used = []
    parent = list(range(n))

    def root(i):
        """Union-find root of piece i."""
        while parent[i] != i:
            i = parent[i]
        return i

    for (r, c), i in cell.items():
        for dr, dc in ((0, 1), (1, 0)):
            j = cell.get((r + dr, c + dc))
            if j is None:
                continue
            sa, sb = ('right', 'left') if dc else ('top', 'bottom')
            best = None
            for e, lines in enumerate(line_sets):
                a = _oriented_line(lines[i], flips[i], sa)
                b = _oriented_line(lines[j], flips[j], sb)
                lev = max(litfrac*np.percentile(np.r_[a, b], 99), minlevel)
                ok = (a > lev) & (b > lev)
                if ok.sum() < minpix:
                    continue
                lr = np.log(b[ok]/a[ok])
                med = float(np.median(lr))
                err = 1.4826*float(np.median(np.abs(lr - med)))/np.sqrt(ok.sum())
                if best is None or err < best['error']:
                    best = {'i': i, 'j': j, 'ratio': float(np.exp(med)), 'error': err,
                            'exposure': e, 'npix': int(ok.sum())}
            if best is not None:
                used.append(best)
                parent[root(i)] = root(j)
    linked = len({root(i) for i in range(n)}) == 1
    rows, rhs, wts = [], [], []
    for u in used:
        # f_i a = f_j b  ->  log f_i - log f_j = log(b/a)
        row = np.zeros(n)
        row[u['i']], row[u['j']] = 1.0, -1.0
        rows.append(row)
        rhs.append(np.log(u['ratio']))
        wts.append(1.0)
    if not linked:
        if header_ratio is None or any(h is None for h in header_ratio):
            return None, used, False
        for k in range(n):
            row = np.zeros(n)
            row[k] = 1.0
            rows.append(row)
            rhs.append(np.log(header_ratio[k]))
            wts.append(0.01)
    # fix piece 0 at 1
    row = np.zeros(n)
    row[0] = 1.0
    rows.append(row)
    rhs.append(0.0)
    wts.append(100.0)
    w = np.array(wts)
    sol, *_ = np.linalg.lstsq(np.array(rows)*w[:, None], np.array(rhs)*w, rcond=None)
    return np.exp(sol), used, linked


class AssembledFrame(Frame):
    """One exposure assembled from its amplifier pieces.

    It behaves like a :class:`Frame`: the header is that of the first
    piece, and :attr:`data` is the overscan-subtracted, gain-matched mosaic
    (made on first use).

    Parameters
    ----------
    pieces : list of Frame
        The amplifier pieces, in amplifier order.
    layout : dict
        The full layout from :func:`assemble_frames`: grid, positions,
        flips, overscan sections, gain factors, and the read noise.
    name : str
        Name of the exposure (the shared file stem plus ``.fits``).

    Attributes
    ----------
    pieces : list of Frame
        The amplifier pieces.
    layout : dict
        The layout used to assemble them.
    readnoise : float or None
        Read noise of the mosaic in ADU (in the units of the first
        amplifier), measured from the overscans.
    """

    def __init__(self, pieces, layout, name):
        """Make an assembled frame (no pixels are read yet).

        Parameters
        ----------
        pieces : list of Frame
            The amplifier pieces, in amplifier order.
        layout : dict
            The layout from :func:`assemble_frames`.
        name : str
            Name of the exposure.
        """
        p0 = pieces[0]
        self.pieces = list(pieces)
        self.layout = layout
        self.path = p0.path
        self.name = name
        self.hdu = p0.hdu
        self.header = p0.header.copy()
        self.header['PRISMAMP'] = (len(pieces), 'amplifier pieces assembled by prismatic')
        g0 = layout.get('header_gain', [None])[0]
        if g0 is not None:
            # the mosaic is in the units of the first amplifier
            for k in _GAIN_KEYS:
                if k in self.header:
                    self.header[k] = g0
        nr, nc = layout['grid']
        ny, nx = layout['piece_shape']
        self.shape = (nr*ny, nc*nx)
        self.exptime = p0.exptime
        self.header_type_raw = p0.header_type_raw
        self.header_type = p0.header_type
        self.date = p0.date
        self.object = p0.object
        self.readnoise = layout.get('readnoise')
        self._data = None

    @property
    def data(self):
        """The assembled image (float), made on first use.

        Returns
        -------
        numpy.ndarray
            The mosaic, overscan subtracted and in the units of the first
            amplifier.
        """
        if self._data is None:
            self._data = _assemble(self.pieces, self.layout)
            for p in self.pieces:
                p.release()
        return self._data


def _assemble(pieces, layout):
    """Put the pieces of one exposure together.

    Parameters
    ----------
    pieces : list of Frame
        The amplifier pieces, in amplifier order.
    layout : dict
        Layout from :func:`assemble_frames`.

    Returns
    -------
    numpy.ndarray
        The mosaic.
    """
    nr, nc = layout['grid']
    ny, nx = layout['piece_shape']
    out = np.zeros((nr*ny, nc*nx))
    for k, p in enumerate(pieces):
        sec = layout['sections'][k]
        im = _crop(subtract_overscan(p.data, sec), sec, ny, nx)*layout['gain_factor'][k]
        r, c = layout['position'][k]
        out[r*ny:(r + 1)*ny, c*nx:(c + 1)*nx] = _flip(im, layout['flip'][k])
    return out


def _crop(im, sec, ny, nx):
    """Cut an overscan-subtracted piece to the common size of all pieces.

    Pixels are removed on the side away from the overscan: amplifiers read
    out from the outer corners of a mosaic, so the overscan side faces the
    seams, and pixels next to a seam must be kept.

    Parameters
    ----------
    im : numpy.ndarray
        The overscan-subtracted light-sensitive area of one piece.
    sec : dict
        That piece's overscan sections (from :func:`find_overscan`).
    ny, nx : int
        Common size.

    Returns
    -------
    numpy.ndarray
        The piece cut to (ny, nx).
    """
    high_x = any(ax == 1 and sl.start > 0 for ax, sl in sec['overscan'])
    high_y = any(ax == 0 and sl.start > 0 for ax, sl in sec['overscan'])
    ys = slice(im.shape[0] - ny, im.shape[0]) if high_y else slice(0, ny)
    xs = slice(im.shape[1] - nx, im.shape[1]) if high_x else slice(0, nx)
    return im[ys, xs]


def _datasec(header):
    """Parse the header DATASEC (1-based, inclusive) into Python slices.

    Parameters
    ----------
    header : astropy.io.fits.Header
        A header.

    Returns
    -------
    tuple or None
        ``(slice_y, slice_x)``, or None if DATASEC is missing or not
        understood.
    """
    v = header.get('DATASEC')
    m = re.match(r'\[\s*(\d+):(\d+)\s*,\s*(\d+):(\d+)\s*\]', str(v)) if v else None
    if m is None:
        return None
    x0, x1, y0, y1 = (int(g) for g in m.groups())
    return slice(y0 - 1, y1), slice(x0 - 1, x1)


def assemble_frames(frames, log=None, nlayout=20):
    """Replace multi-amplifier pieces by assembled exposures.

    Parameters
    ----------
    frames : list of Frame
        Raw frames, as from :func:`prismatic.io.read_frames`.
    log : DecisionLog, optional
        Where to record the grouping, layout, overscans and gains.  Default
        None.
    nlayout : int, optional
        Largest number of exposures (brightest first) whose edges are used
        to find the layout.  Default 20.

    Returns
    -------
    frames : list of Frame
        The single frames as they were, and one :class:`AssembledFrame` per
        multi-amplifier exposure, sorted like the input.
    layout : dict or None
        The layout used (see :class:`AssembledFrame`), or None if there
        were no multi-amplifier exposures.

    Notes
    -----
    The overscan of each amplifier is found on the pixel-by-pixel maximum of
    its brightest exposures.  The light-sensitive area of a piece runs up
    to the start of its overscan, unless the header gives DATASEC, which
    then wins (an unlit detector edge can look like a prescan, and the
    first pixels next to an overscan can be smeared); disagreements of more
    than 4 pixels are logged.
    """
    groups, singles = group_amplifiers(frames)
    if not groups:
        return frames, None
    namp = len(groups[0])
    # brightest exposures (by the 99th percentile of the first piece), and
    # the most widely lit ones (by the 70th percentile)
    p99, p70 = [], []
    for g in groups:
        sub = frames[g[0]].data[::4, ::4]
        p99.append(np.percentile(sub, 99))
        p70.append(np.percentile(sub, 70))
        frames[g[0]].release()
    order = list(np.argsort(p99)[::-1])
    bright = [groups[i] for i in order[:nlayout]]
    ref_idx = list(dict.fromkeys(order[:3] + list(np.argsort(p70)[::-1][:3])))
    longest = sorted(range(len(groups)), key=lambda i: -(frames[groups[i][0]].exptime or 0))[:8]
    # overscan per amplifier, found on the pixel-by-pixel maximum of the
    # reference exposures: a flat and an arc together light every column,
    # so the dark columns between arc lines (or rows between fibers) are not
    # mistaken for overscan, while the overscan stays at the bias in all
    sections, levels, noises = [], [], []
    for k in range(namp):
        ref = frames[groups[ref_idx[0]][k]]
        comp = np.max([frames[groups[i][k]].data for i in ref_idx], axis=0)
        others = [frames[groups[i][k]].data for i in longest]
        sec = find_overscan(comp, others=others)
        ny, nx = ref.shape
        # data area up to the overscan: undo the transition margin, then
        # prefer DATASEC when it agrees
        cols = [sl for ax, sl in sec['overscan'] if ax == 1]
        rows = [sl for ax, sl in sec['overscan'] if ax == 0]
        y0, y1, x0, x1 = 0, ny, 0, nx
        for sl in cols:
            if sl.start == 0:
                x0 = sl.stop + 2
            else:
                x1 = sl.start - 2
        for sl in rows:
            if sl.start == 0:
                y0 = sl.stop + 2
            else:
                y1 = sl.start - 2
        ds = _datasec(ref.header)
        used, disagree = 'pixels', None
        if ds is not None and ds[0].stop <= ny and ds[1].stop <= nx:
            # the instrument's own light-sensitive area wins; an unlit
            # detector edge can look like a prescan in the pixels
            pix = (y0, y1, x0, x1)
            (y0, y1), (x0, x1) = (ds[0].start, ds[0].stop), (ds[1].start, ds[1].stop)
            used = 'DATASEC'
            off = max(abs(a - b) for a, b in zip(pix, (y0, y1, x0, x1)))
            if off > 4:
                disagree = {'pixels': list(map(int, pix)), 'datasec': [y0, y1, x0, x1]}
            # overscan strips inside the DATASEC area are detector
            keep = []
            for ax, sl in sec['overscan']:
                lo, hi = (x0, x1) if ax == 1 else (y0, y1)
                if sl.stop <= lo or sl.start >= hi:
                    keep.append((ax, sl))
            sec = dict(sec)
            sec['overscan'] = keep
        sec = dict(sec)
        sec['data'] = (slice(y0, y1), slice(x0, x1))
        sec['boundary_from'] = used
        sec['boundary_disagreement'] = disagree
        # read noise from the overscan strips of one frame (the maximum of
        # several frames is not Gaussian): scatter about each row's (or
        # column's) median
        res = []
        for ax, sl in sec['overscan']:
            st = ref.data[:, sl] if ax == 1 else ref.data[sl, :].T
            st = st[:, 2:-2] if st.shape[1] > 6 else st      # skip transition pixels
            res.append((st - np.median(st, axis=1)[:, None]).ravel())
        if res:
            r = np.concatenate(res)
            sec['noise'] = float(1.4826*np.median(np.abs(r - np.median(r))))
        sections.append(sec)
        levels.append(sec['level'])
        noises.append(sec['noise'])
        for i in set(longest) | set(ref_idx):
            frames[groups[i][k]].release()
    ny = min(s['data'][0].stop - s['data'][0].start for s in sections)
    nx = min(s['data'][1].stop - s['data'][1].start for s in sections)
    # edges of every exposure, for the layout and the gains
    edge_sets, line_sets = [], []
    for g in bright:
        pieces = [_crop(subtract_overscan(frames[i].data, sections[k]), sections[k], ny, nx)
                  for k, i in enumerate(g)]
        edge_sets.append(piece_edges(pieces))
        line_sets.append(_edge_lines(pieces))
        for i in g:
            frames[i].release()
    # header hints: signs of CHOFFX/CHOFFY
    hints = []
    for i in groups[0]:
        h = frames[i].header
        if 'CHOFFX' in h and 'CHOFFY' in h and _isnum(h['CHOFFX']) and _isnum(h['CHOFFY']):
            hints.append((np.sign(float(h['CHOFFX'])), np.sign(float(h['CHOFFY']))))
        else:
            hints.append(None)
    # which stored edges carry overscan (for the readout-corner rule)
    os_sides = []
    for sc in sections:
        sides = set()
        for ax, sl in sc['overscan']:
            if ax == 1:
                sides.add('left' if sl.start == 0 else 'right')
            else:
                sides.add('bottom' if sl.start == 0 else 'top')
        os_sides.append(sides)
    lay = find_layout(edge_sets, hints=hints if all(hints) else None, overscan_sides=os_sides)
    hg = []
    for i in groups[0]:
        h = frames[i].header
        hg.append(next((float(h[k]) for k in _GAIN_KEYS if k in h and _isnum(h[k])), None))
    hratio = None if any(g is None for g in hg) else [g/hg[0] for g in hg]
    rnmax = max([sc['noise'] for sc in sections if sc['noise']] or [0.0])
    gf, gseams, linked = _relative_gains(line_sets, lay, header_ratio=hratio, minlevel=100*rnmax)
    if gf is not None:
        gsrc = 'seams' if linked else 'seams+header'
    elif all(g is not None for g in hg):
        gf = np.array(hg)/hg[0]
        gsrc = 'header'
    else:
        gf = np.ones(namp)
        gsrc = 'default'
    # read noise of the mosaic, in units of amplifier 1
    rn = [s['noise']*f for s, f in zip(sections, gf) if s['noise']]
    rn = float(np.sqrt(np.mean(np.square(rn)))) if rn else None
    layout = dict(lay)
    layout.update({'piece_shape': (ny, nx), 'sections': sections,
                   'gain_factor': [float(x) for x in gf], 'gain_from': gsrc,
                   'gain_seams': gseams, 'header_gain': hg, 'readnoise': rn, 'namp': namp})
    for g in bright:
        for i in g:
            frames[i].release()
    out = [frames[i] for i in singles]
    for g in groups:
        base = _amp_token(frames[g[0]])[0]
        out.append(AssembledFrame([frames[i] for i in g], layout, base + '.fits'))
    if all(f.date for f in out):
        out.sort(key=lambda f: (f.date, f.name))
    else:
        out.sort(key=lambda f: f.name)
    if log is not None:
        hg_ratio = [None if (h is None or hg[0] is None) else h/hg[0] for h in hg]
        log.add('ingest', 'amplifiers',
                '{:d} exposures of {:d} amplifiers assembled'.format(len(groups), namp),
                confidence=float(np.clip((lay['score'] - lay['next_score'])/max(abs(lay['score']), 1e-9), 0, 1)),
                evidence={'grid': list(lay['grid']), 'position': [list(p) for p in lay['position']],
                          'flip': lay['flip'], 'seam_score': lay['score'],
                          'next_best_score': lay['next_score'], 'baseline': lay['baseline'], 'oriented_by': lay['oriented_by'],
                          'overscan_level': levels, 'overscan_noise': noises,
                          'boundary_from': [s['boundary_from'] for s in sections],
                          'boundary_disagreement': [s['boundary_disagreement'] for s in sections],
                          'gain_factor': layout['gain_factor'], 'gain_from': gsrc,
                          'gain_seams': [{k: v for k, v in u.items()} for u in gseams],
                          'header_gain_ratio': hg_ratio, 'readnoise': rn,
                          'singles': len(singles)})
        if lay['score'] - lay['next_score'] < 0.1*max(abs(lay['score']), 1e-9):
            log.warn('ingest', 'amplifiers', 'layout is ambiguous: seam score {:.2f} vs {:.2f}'.format(
                lay['score'], lay['next_score']))
        if gsrc.startswith('seams') and all(r is not None for r in hg_ratio):
            # gain factor multiplies counts: f_k = g_k/g_0
            dev = max(abs(a/b - 1) for a, b in zip(layout['gain_factor'], hg_ratio))
            if dev > 0.05:
                log.warn('ingest', 'amplifiers',
                         'seam gains differ from header gains by {:.1%}'.format(dev))
    return out, layout
