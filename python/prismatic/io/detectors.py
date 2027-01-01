"""Mosaic cameras: split the frames of separate detectors.

Some cameras are mosaics of separate CCDs, each written to its own file
(e.g. Magellan/IMACS: ``ift1055c1.fits`` ... ``ift1055c8.fits``, one file
per chip, with gaps between the chips).  Such pieces must not be assembled
like the amplifiers of one detector (:mod:`prismatic.io.assemble`): there
are gaps between the chips, so nothing is continuous across a seam, and
each chip has its own bias pattern, gain and light path.  Each chip is
reduced as a detector of its own instead.

The header tells the two cases apart:

- pieces of **separate detectors** carry a chip number (``CHIP``,
  ``CCDNUM``, ``CCD_NUM``, ``DETECTOR`` or ``CCDNAME``) that takes more
  than one value, and, when ``NCHIPS`` (or ``NCCDS``) is given, it is
  above 1;
- the **amplifiers of one detector** (e.g. Magellan/M2FS ``r1152c1`` ...
  ``c4``) carry an amplifier number (``OPAMP``) and no chip number.

Found on Magellan/IMACS (2026-12-31): the f/2 camera has 8 chips
(``NCHIPS = 8``, ``CHIP = 1..8``), each 2048x4096 plus a 64-column
overscan, and every slit spectrum runs along the columns from a chip of
the top row into one of the bottom row.
"""

import numpy as np

from .frames import _isnum

__all__ = ['detector_id', 'split_detectors']

# header keywords that number (or name) a separate detector of a mosaic
_CHIP_KEYS = ('CHIP', 'CCDNUM', 'CCD_NUM', 'DETECTOR', 'CCDNAME')
_NCHIP_KEYS = ('NCHIPS', 'NCCDS')


def detector_id(frame):
    """Chip number or name of a frame from its header.

    Parameters
    ----------
    frame : Frame
        A raw frame.

    Returns
    -------
    str or None
        The value of the first chip keyword found (``CHIP``, ``CCDNUM``,
        ``CCD_NUM``, ``DETECTOR``, ``CCDNAME``) as a string, or None.  A
        header that says there is only one chip (``NCHIPS = 1``) gives None.
    """
    h = frame.header
    nchip = next((h[k] for k in _NCHIP_KEYS if k in h and _isnum(h[k])), None)
    if nchip is not None and int(nchip) <= 1:
        return None
    for k in _CHIP_KEYS:
        if k in h and h[k] is not None and str(h[k]).strip():
            v = h[k]
            # integers as plain numbers: CHIP = 1 gives '1', not '1.0'
            if _isnum(v) and float(v) == int(float(v)):
                return str(int(float(v)))
            return str(v).strip()
    return None


def split_detectors(frames, log=None):
    """Split the frames of a mosaic camera by detector.

    Parameters
    ----------
    frames : list of Frame
        Raw frames.
    log : DecisionLog, optional
        Where to record the split.  Default None.

    Returns
    -------
    dict
        Detector id (str) -> list of Frame, in the order of `frames`.  A
        single entry with the key None when the frames are not from
        several detectors: every frame lacks a chip number, or all have the
        same one.  Frames without a chip number, among frames that have
        one, join every detector's list (e.g. a file written by other
        software), with a warning.

    Examples
    --------
    >>> parts = split_detectors(read_frames('imacs_night/'))   # doctest: +SKIP
    >>> sorted(parts)                                          # doctest: +SKIP
    ['1', '2', '3', '4', '5', '6', '7', '8']
    """
    ids = [detector_id(f) for f in frames]
    known = sorted({i for i in ids if i is not None}, key=lambda s: (len(s), s))
    if len(known) <= 1:
        return {None: list(frames)}
    loose = [f for f, i in zip(frames, ids) if i is None]
    parts = {k: [f for f, i in zip(frames, ids) if i == k] + loose for k in known}
    if log is not None:
        log.add('ingest', 'detectors', '{:d} separate detectors'.format(len(known)),
                source='header',
                evidence={'ids': known, 'frames': [len(parts[k]) - len(loose) for k in known],
                          'note': 'each detector is reduced on its own'})
        if loose:
            log.warn('ingest', 'detectors', '{:d} frames have no chip number: used with every '
                     'detector'.format(len(loose)), evidence={'names': [f.name for f in loose]})
        counts = np.array([len(parts[k]) for k in known])
        if counts.min() != counts.max():
            log.warn('ingest', 'detectors', 'detectors have different numbers of frames',
                     evidence={k: int(c) for k, c in zip(known, counts)})
    return parts
