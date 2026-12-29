"""Group frames by instrument setup from what the pixels look like.

Frames of different shape never share a setup.  Within a shape, flats are
grouped by their cross-dispersion profile (where the apertures are), and
each arc and science frame joins the flat group whose profile it matches
best.  Biases and darks are shared by every setup of the same shape.
"""

import numpy as np

from .frames import _corr

__all__ = ['group_setups']


def group_setups(types, feats, shapes, threshold=0.8, log=None, names=None):
    """Group frames into instrument setups from their pixels.

    Frames are first split by shape.  Within a shape, flats join the first
    group whose first flat's cross-dispersion profile correlates with
    theirs above `threshold` (lags up to 5 pixels), or start a new group.
    Each arc, science and standard frame then joins the flat group with
    the best correlation to any of its flats.  Biases and darks of that
    shape are put in every group.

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
    log : DecisionLog, optional
        If given, one ``'setup'`` entry is added per setup.  Default None.
    names : sequence of str, optional
        Frame names for the log.  Default None (the frame indices).

    Returns
    -------
    list of dict
        One dict per setup, with ``'shape'`` (tuple) and, for each of
        ``'flat'``, ``'arc'``, ``'science'``, ``'standard'``, ``'bias'`` and
        ``'dark'``, a list of frame indices.
    """
    n = len(types)
    names = names or [str(i) for i in range(n)]
    setups = []
    for shape in sorted(set(map(tuple, shapes))):
        idx = [i for i in range(n) if tuple(shapes[i]) == shape]
        flats = [i for i in idx if types[i] == 'flat']
        groups = []
        for i in flats:
            for g in groups:
                if _corr(feats[i]['cross'], feats[g[0]]['cross'], maxlag=5) > threshold:
                    g.append(i)
                    break
            else:
                groups.append([i])
        if not groups:
            groups = [[]]
        sets = [{'shape': shape, 'flat': g, 'arc': [], 'science': [], 'standard': [],
                 'bias': [i for i in idx if types[i] == 'bias'],
                 'dark': [i for i in idx if types[i] == 'dark']} for g in groups]
        for i in idx:
            t = types[i]
            if t not in ('arc', 'science', 'standard'):
                continue
            if len(sets) == 1 or not sets[0]['flat']:
                k = 0
            else:
                # arcs light the apertures sparsely; compare where light falls
                score = [max(_corr(feats[i]['cross'], feats[j]['cross'], maxlag=5)
                             for j in s['flat']) for s in sets]
                k = int(np.argmax(score))
            sets[k][t].append(i)
        for k, s in enumerate(sets):
            if log is not None:
                log.add('setup', 'setup{:d}'.format(len(setups)+1),
                        {t: [names[i] for i in s[t]] for t in ('flat', 'arc', 'science',
                                                               'standard', 'bias', 'dark')},
                        evidence={'shape': list(shape)})
            setups.append(s)
    return setups
