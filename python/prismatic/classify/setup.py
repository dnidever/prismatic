"""Group frames by instrument setup from what the pixels look like.

Frames of different shape, or from instruments of different names (the
``INSTRUME`` header keyword, e.g. the blue and red arms of Magellan MIKE,
which have the same shape), never share a setup.  Within a shape, flats are
grouped by their cross-dispersion profile (where the apertures are), and
each arc and science frame joins the flat group whose profile it matches
clearly best; a frame that matches no group well, or none clearly better
than the others, joins the main group (the one with the most flats).  A flat group that gets
no arc or science frame is not a setup: it is an odd flat (a lamp change,
a twilight frame), and its flats are left out.  Biases and darks are shared
by every setup of the same shape.

Found on Magellan/FIRE (2026-12-30): one flat taken just after a lamp
change started a group of its own, and the arcs, whose profiles hardly
resemble any flat (correlations 0.15-0.3), all joined it by chance, leaving
the science frames without arcs.
"""

import numpy as np

from .frames import _corr

__all__ = ['group_setups']


def group_setups(types, feats, shapes, threshold=0.8, margin=0.1, minscore=0.5, log=None,
                 names=None, instruments=None):
    """Group frames into instrument setups from their pixels.

    Frames are first split by shape.  Within a shape, flats join the first
    group whose first flat's cross-dispersion profile correlates with
    theirs above `threshold` (lags up to 5 pixels), or start a new group.
    Each arc, science and standard frame then joins the flat group with
    the best correlation to any of its flats, if that correlation is at
    least `minscore` and beats every other group by at least `margin`;
    otherwise the match says nothing and it joins the main group (the group
    with the most flats).  Flat groups that get no arc, science or
    standard frame are dropped (unless every group would be), with a
    warning.  Biases and darks of that shape are put in every group.

    Parameters
    ----------
    types : sequence of str
        Frame type of each frame.
    feats : sequence of dict
        Features of each frame, from
        :func:`~prismatic.classify.frame_features`; the ``'cross'``
        profile is used.
    shapes : sequence of tuple
        Image shape of each frame.
    threshold : float, optional
        Correlation above which two flats share a setup.  Default 0.8.
    margin : float, optional
        How much better than the next group a frame must match a group to
        join it rather than the main group.  Default 0.1.
    minscore : float, optional
        Smallest best correlation that counts as a match.  Default 0.5.
    log : DecisionLog, optional
        If given, one ``'setup'`` entry is added per setup.  Default None.
    names : sequence of str, optional
        Frame names for the log.  Default None (the frame indices).
    instruments : sequence of str or None, optional
        Instrument name of each frame (None where unknown).  Frames with
        different known names are split like frames of different shape;
        a frame without a name goes with the frames of its shape.  The
        sparse lines of an arc often match no flat clearly, and such a
        frame joins the main group, which for a two-arm spectrograph
        with detectors of the same shape is the wrong arm half the time.
        Default None.

    Returns
    -------
    list of dict
        One dict per setup, with ``'shape'`` (tuple) and, for each of
        ``'flat'``, ``'arc'``, ``'science'``, ``'standard'``, ``'bias'`` and
        ``'dark'``, a list of frame indices.
    """
    n = len(types)
    names = names or [str(i) for i in range(n)]
    inst = list(instruments) if instruments is not None else [None]*n
    setups = []
    for shape in sorted(set(map(tuple, shapes))):
        ids = [i for i in range(n) if tuple(shapes[i]) == shape]
        known = sorted({inst[i] for i in ids if inst[i]})
        if len(known) > 1 and log is not None:
            log.add('setup', 'instruments', 'split by instrument name: {}'.format(known),
                    evidence={'shape': list(shape)})
        for name in (known if len(known) > 1 else [None]):
            # frames without a name (or all of one name) stay together
            idx = [i for i in ids if name is None or inst[i] == name or not inst[i]]
            setups.extend(_group_one(idx, types, feats, shape, threshold, margin, minscore,
                                     log, names, len(setups)))
    return setups


def _fully_lit(cross, floor=0.15):
    """Whether a cross-dispersion profile is lit from one edge to the other.

    Parameters
    ----------
    cross : array_like
        The profile across the dispersion (``feats['cross']``).
    floor : float, optional
        The faintest part must be above this fraction of the brightest.
        Fibers, slit masks and echelle orders have dark gaps between their
        apertures; a long slit longer than the readout window does not.
        Default 0.15.

    Returns
    -------
    bool
        True for a profile with no unlit part.
    """
    p = np.asarray(cross, float)
    p = p[np.isfinite(p)]
    if p.size < 10:
        return False
    # ignore the outermost 2% on each side (edge rows, transition pixels)
    m = max(int(0.02*p.size), 1)
    q = p[m:-m]
    hi = np.percentile(q, 99)
    return bool(hi > 0 and np.percentile(q, 1) > floor*hi)


def _group_one(idx, types, feats, shape, threshold, margin, minscore, log, names, nprev):
    """Group the frames of one shape and instrument into setups.

    Parameters
    ----------
    idx : list of int
        The frames to group.
    types, feats : sequence
        As for :func:`group_setups`.
    shape : tuple
        Their image shape.
    threshold, margin, minscore : float
        As for :func:`group_setups`.
    log : DecisionLog or None
        The log.
    names : sequence of str
        Frame names for the log.
    nprev : int
        Number of setups already made (for the setup numbers in the log).

    Returns
    -------
    list of dict
        The setups (see :func:`group_setups`).
    """
    setups = []
    flats = [i for i in idx if types[i] == 'flat']
    groups = []
    for i in flats:
        for g in groups:
            # a long slit that fills the readout window lights every row: its
            # profile across the dispersion is only the slit illumination,
            # which differs between a lamp and the twilight sky and says
            # nothing about the setup; such flats go together
            if (_corr(feats[i]['cross'], feats[g[0]]['cross'], maxlag=5) > threshold
                    or (_fully_lit(feats[i]['cross']) and _fully_lit(feats[g[0]]['cross']))):
                g.append(i)
                break
        else:
            groups.append([i])
    if not groups:
        groups = [[]]
    sets = [{'shape': shape, 'flat': g, 'arc': [], 'science': [], 'standard': [],
             'bias': [i for i in idx if types[i] == 'bias'],
             'dark': [i for i in idx if types[i] == 'dark']} for g in groups]
    main = int(np.argmax([len(g) for g in groups]))
    for i in idx:
        t = types[i]
        if t not in ('arc', 'science', 'standard'):
            continue
        if len(sets) == 1 or not sets[0]['flat']:
            k = 0
        else:
            # arcs light the apertures sparsely; compare where light falls
            score = np.array([max(_corr(feats[i]['cross'], feats[j]['cross'], maxlag=5)
                                  for j in s['flat']) for s in sets])
            order = np.argsort(score)[::-1]
            k = int(order[0])
            if score[order[0]] < minscore or score[order[0]] - score[order[1]] < margin:
                # no group matches clearly: the main setup
                k = main
        sets[k][t].append(i)
    used = [s for s in sets if s['arc'] or s['science'] or s['standard']]
    if used and len(used) < len(sets):
        for s in sets:
            if s not in used and log is not None:
                log.warn('setup', 'flats', '{:d} flats match no arc or science frame '
                         'better than the main setup; left out: {}'.format(
                             len(s['flat']), [names[i] for i in s['flat']]))
        sets = used
    for k, s in enumerate(sets):
        if log is not None:
            log.add('setup', 'setup{:d}'.format(nprev+len(setups)+1),
                    {t: [names[i] for i in s[t]] for t in ('flat', 'arc', 'science',
                                                           'standard', 'bias', 'dark')},
                    evidence={'shape': list(shape)})
        setups.append(s)
    return setups
