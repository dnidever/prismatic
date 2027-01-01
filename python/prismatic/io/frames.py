"""Raw frames: pixels plus whatever the header says, read lazily.

Header keywords are hints, never requirements: :class:`Frame` records what
it can find under the common names (EXPTIME/EXPOSURE/ITIME,
IMAGETYP/OBSTYPE/..., DATE-OBS/MJD-OBS) and leaves the rest as None.
"""

import os
import re
import glob
import numpy as np
from astropy.io import fits

__all__ = ['Frame', 'read_frames']

EXPTIME_KEYS = ('EXPTIME', 'EXPOSURE', 'ITIME', 'EXPTIM', 'ELAPTIME', 'TEXP')
TYPE_KEYS = ('IMAGETYP', 'OBSTYPE', 'IMGTYPE', 'FRAMETYP', 'EXPTYPE', 'OBSMODE', 'FLAVOR')
DATE_KEYS = ('DATE-OBS', 'DATE_OBS', 'UTSHUT', 'DATE')

# header type words -> our types (a hint for cross-checking only)
_TYPE_WORDS = [
    ('bias', ('BIAS', 'ZERO')),
    ('dark', ('DARK',)),
    ('flat', ('FLAT', 'QUARTZ', 'LAMP FLAT', 'DOMEFLAT', 'SKYFLAT', 'TWILIGHT', 'FIBERFLAT')),
    ('arc', ('ARC', 'COMP', 'LAMP', 'THAR', 'NEON', 'ARGON', 'HENEAR', 'CUAR', 'WAVE')),
    ('science', ('OBJECT', 'SCIENCE', 'OBJ', 'TARGET', 'SKY')),
    ('standard', ('STD', 'STANDARD', 'FLUX')),
]


# lamp names written as element symbols, each capitalized or in capitals:
# ThAr, THAr, NeHgArXe, HgAr, HeNeAr, CuAr, THNEAR (but not 'Hearth')
_SYMS = ('He', 'Ne', 'Ar', 'Hg', 'Xe', 'Kr', 'Th', 'Cu', 'Fe', 'Cd', 'Zn')
_LAMP_RE = re.compile(r'(?<![A-Za-z])(?:' + '|'.join(_SYMS + tuple(x.upper() for x in _SYMS))
                      + r'){2,}(?![A-Za-z])')


def object_type(value):
    """Frame type suggested by an OBJECT string that names a lamp or flat.

    Some instruments (e.g. Magellan/M2FS) mark every exposure as 'Object'
    and give the calibration only in OBJECT ('SMASH Field ThAr',
    '... Quartz').  This reads such names, as whole words (OBJECT is
    usually a target name, and 'Arcturus' is no arc): calibration words
    (flat, quartz, twilight, bias, dark, arc, comp, lamp, ...) and lamp
    names written as element symbols (ThAr, NeHgArXe, HgAr, HeNeAr, CuAr,
    ...).

    Parameters
    ----------
    value : object
        The OBJECT header value.

    Returns
    -------
    str or None
        ``'flat'``, ``'arc'``, ``'bias'`` or ``'dark'``, or None if the
        string names no calibration.
    """
    if value is None:
        return None
    # whole words only: OBJECT is usually a target name ('Arcturus' is no arc)
    words = set(re.findall(r'[a-z]+', str(value).lower()))
    if words & {'flat', 'flats', 'quartz', 'domeflat', 'skyflat', 'twilight', 'twiflat', 'fiberflat'}:
        return 'flat'
    if words & {'bias', 'zero'}:
        return 'bias'
    if words & {'dark', 'darks'}:
        return 'dark'
    if words & {'arc', 'arcs', 'comp', 'comparison', 'thar', 'cuar', 'henear', 'wave', 'lamp'}:
        return 'arc'
    if _LAMP_RE.search(str(value)):
        return 'arc'
    return None


def header_type(value):
    """Map a header type string to one of our frame types.

    The string is matched (in upper case) against word lists, flats first
    so that ``'LAMP FLAT'`` does not become an arc, then bias, dark,
    standard, arc and science.

    Parameters
    ----------
    value : object
        The header value, e.g. ``'Comp'`` or ``'OBJECT'``.

    Returns
    -------
    str or None
        ``'bias'``, ``'dark'``, ``'flat'``, ``'arc'``, ``'science'`` or
        ``'standard'``, or None if `value` is None, empty or not
        recognized.
    """
    if value is None:
        return None
    v = str(value).strip().upper()
    if not v:
        return None
    # flats first: 'LAMP FLAT' must not become an arc
    for t, words in [_TYPE_WORDS[2], _TYPE_WORDS[0], _TYPE_WORDS[1], _TYPE_WORDS[5],
                     _TYPE_WORDS[3], _TYPE_WORDS[4]]:
        if any(w in v for w in words):
            return t
    return None


# header cards naming the disperser (grism, grating) in the beam
DISPERSER_KEYS = ('DISPERSR', 'DISPERSER', 'GRISM', 'GRATING', 'GRATNAME', 'GRISMNAM',
                  'DISPNAME')
# words in such a card that mean no disperser: an imaging mode
_IMAGING_WORDS = {'imaging', 'image', 'mirror', 'open', 'clear', 'none', 'empty'}


def imaging_mode(header):
    """Whether the header says the exposure was taken without a disperser.

    Imaging spectrographs (Magellan IMACS, for example) take direct images
    of the field or of the slit mask with the grism out of the beam; IMACS
    then writes ``DISPERSR = 'f/2-Imaging'``.  Such frames are not spectra.
    The pixels alone cannot tell a field of stars from the dots of an
    echelle arc, so this call is left to the header.

    Parameters
    ----------
    header : astropy.io.fits.Header or dict
        The frame's header.

    Returns
    -------
    bool
        True if at least one disperser card (:data:`DISPERSER_KEYS`) is
        present and every one present names an imaging mode (a word such
        as 'Imaging', 'Mirror', 'Open', 'Clear' or 'None'); False
        otherwise.  ``GRISM = 'Open'`` beside ``GRATING = '600l'`` is a
        spectrum.

    Examples
    --------
    >>> imaging_mode({'DISPERSR': 'f/2-Imaging'})
    True
    >>> imaging_mode({'DISPERSR': 'Gri-300-26.7'})
    False
    >>> imaging_mode({'OBJECT': 'M31'})
    False
    """
    vals = [header[k] for k in DISPERSER_KEYS if k in header]
    if not vals:
        return False
    for v in vals:
        words = set(re.findall(r'[a-z]+', str(v).lower()))
        if not words & _IMAGING_WORDS:
            return False
    return True


class Frame:
    """One raw exposure.

    The header is read at once; the pixels are read on first use of
    :attr:`data`.

    Parameters
    ----------
    path : str
        The FITS file.
    hdu : int, optional
        Image extension to use.  Default None (the first HDU with 2D
        data).

    Attributes
    ----------
    path : str
        The file path.
    name : str
        The file's base name.
    hdu : int
        Image extension used.
    header : astropy.io.fits.Header
        The primary header, extended with the image extension's header,
        without cards that cannot be parsed.
    bad_cards : list of str
        Keywords of the header cards left out because they could not be
        parsed (a corrupted card must not stop a reduction).
    shape : tuple
        Shape of the image.
    exptime : float or None
        Exposure time from the first numeric exposure keyword.
    header_type_raw : object or None
        The raw value of the first type keyword found.
    header_type : str or None
        Type suggested by the header (a hint), from :func:`header_type`;
        when the type keyword is missing or generic ('Object'), a
        calibration named in OBJECT (:func:`object_type`) is used; a
        frame taken without a disperser (:func:`imaging_mode`) is
        ``'image'``.
    date : str or None
        Observation date from the first date keyword found.
    object : str or None
        The OBJECT keyword.
    readnoise : float or None
        Read noise in ADU when it is known before the reduction starts
        (set for assembled multi-amplifier exposures); None otherwise.

    Raises
    ------
    ValueError
        If `hdu` is None and the file has no 2D image.
    """

    def __init__(self, path, hdu=None):
        """Read the header of a raw frame.

        Parameters
        ----------
        path : str
            The FITS file.
        hdu : int, optional
            Image extension to use.  Default None (the first HDU with 2D data).

        Raises
        ------
        ValueError
            If `hdu` is None and the file has no 2D image.
        """
        self.path = path
        self.name = os.path.basename(path)
        with fits.open(path, memmap=False) as hl:
            if hdu is None:
                hdu = next((i for i, h in enumerate(hl)
                            if h.data is not None and getattr(h.data, 'ndim', 0) == 2), None)
                if hdu is None:
                    raise ValueError('{:s}: no 2D image'.format(path))
            self.hdu = hdu
            self.header, self.bad_cards = _clean_header(hl[0].header)
            if hdu != 0:
                ext, bad = _clean_header(hl[hdu].header)
                self.header.extend(ext, unique=True)
                self.bad_cards += bad
            self.shape = hl[hdu].data.shape
        self._data = None
        h = self.header
        self.exptime = next((float(h[k]) for k in EXPTIME_KEYS
                             if k in h and _isnum(h[k])), None)
        raw = next((h[k] for k in TYPE_KEYS if k in h), None)
        self.header_type_raw = raw
        self.header_type = header_type(raw)
        # a generic 'Object' type with a calibration named in OBJECT
        if self.header_type in (None, 'science') and 'OBJECT' in h:
            ot = object_type(h['OBJECT'])
            if ot is not None:
                self.header_type = ot
        # no disperser in the beam: a direct image, whatever the type card says
        if imaging_mode(h):
            self.header_type = 'image'
        self.date = next((str(h[k]) for k in DATE_KEYS if k in h), None)
        self.object = str(h['OBJECT']) if 'OBJECT' in h else None
        self.readnoise = None

    @property
    def data(self):
        """Pixel values (float), read on first use.

        Returns
        -------
        numpy.ndarray
            The image as a float array.
        """
        if self._data is None:
            self._data = fits.getdata(self.path, self.hdu).astype(float)
        return self._data

    def release(self):
        """Forget the pixels (they are read again on demand)."""
        self._data = None

    def __repr__(self):
        """Return a short description of the frame.

        Returns
        -------
        str
            Name, shape, exposure time and header type.
        """
        return 'Frame({:s}, {}, exptime={}, header_type={})'.format(
            self.name, self.shape, self.exptime, self.header_type)


def _clean_header(header):
    """Copy a header, leaving out cards that cannot be parsed.

    Old raw files can carry a corrupted card (Magellan MIKE, 2012: an
    ``OBJECT`` card astropy refuses to read), and reading any such value
    raises an error; one bad card must not stop a reduction.

    Parameters
    ----------
    header : astropy.io.fits.Header
        The header as read.

    Returns
    -------
    header : astropy.io.fits.Header
        A copy with only the cards whose values can be read.
    bad : list of str
        Keywords of the cards left out.
    """
    out = fits.Header()
    bad = []
    for card in header.cards:
        try:
            card.value                      # parses the card, or raises
            out.append(card, end=True)
        except Exception:
            bad.append(card.keyword)
    return out, bad


def _isnum(v):
    """Check whether a value converts to float.

    Parameters
    ----------
    v : object
        The value.

    Returns
    -------
    bool
        True if ``float(v)`` succeeds.
    """
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def _dedupe(paths):
    """Drop compressed copies of files that are also present uncompressed.

    Archives and observers often keep ``obj1.fits`` next to ``obj1.fits.fz``
    (or ``.gz``); both would otherwise be read as separate exposures.

    Parameters
    ----------
    paths : list of str
        File paths.

    Returns
    -------
    list of str
        The paths with one file per stem, preferring the uncompressed one,
        in the original order.
    """
    def key(p):
        """Directory plus file name without a compression suffix."""
        b = p
        for ext in ('.gz', '.fz', '.bz2'):
            if b.lower().endswith(ext):
                return b[:-len(ext)], 1
        return b, 0
    best = {}
    for p in paths:
        k, rank = key(p)
        if k not in best or rank < best[k][1]:
            best[k] = (p, rank)
    keep = {v[0] for v in best.values()}
    return [p for p in paths if p in keep]


def read_frames(source, pattern=('*.fits', '*.fit', '*.fts', '*.fits.gz', '*.fits.fz')):
    """Read frames from a directory, a glob pattern, or a list of paths.

    Files that are not readable FITS images are skipped, and a compressed
    copy of a file that is also present uncompressed is ignored.  Frames
    are sorted by observation date (then name) when all have one,
    otherwise by name.

    Parameters
    ----------
    source : str or list of str
        A directory, a glob pattern, or a list (or tuple) of file paths.
    pattern : tuple of str, optional
        File patterns searched when `source` is a directory.  Default
        ``('*.fits', '*.fit', '*.fts', '*.fits.gz', '*.fits.fz')``.

    Returns
    -------
    list of Frame
        The frames, sorted.
    """
    if isinstance(source, (list, tuple)):
        paths = list(source)
    elif os.path.isdir(source):
        paths = sorted(set(p for pat in pattern for p in glob.glob(os.path.join(source, pat))))
    else:
        paths = sorted(glob.glob(source))
    paths = _dedupe(paths)
    frames = []
    for p in paths:
        try:
            frames.append(Frame(p))
        except (OSError, ValueError):
            continue
    if frames and all(f.date for f in frames):
        frames.sort(key=lambda f: (f.date, f.name))
    else:
        frames.sort(key=lambda f: f.name)
    return frames
