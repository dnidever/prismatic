"""Raw frames: pixels plus whatever the header says, read lazily.

Header keywords are hints, never requirements: `Frame` records what it can
find under the common names (EXPTIME/EXPOSURE/ITIME, IMAGETYP/OBSTYPE/...,
DATE-OBS/MJD-OBS) and leaves the rest as None.
"""

import os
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


def header_type(value):
    """Map a header type string to one of our frame types (or None)."""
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


class Frame:
    """One raw exposure.

    Attributes
    ----------
    path, name : str
    hdu : int           image extension used
    header : Header
    exptime : float or None
    header_type : str or None   type suggested by the header (a hint)
    date : str or None
    shape : tuple
    """

    def __init__(self, path, hdu=None):
        self.path = path
        self.name = os.path.basename(path)
        with fits.open(path, memmap=False) as hl:
            if hdu is None:
                hdu = next((i for i, h in enumerate(hl)
                            if h.data is not None and getattr(h.data, 'ndim', 0) == 2), None)
                if hdu is None:
                    raise ValueError('{:s}: no 2D image'.format(path))
            self.hdu = hdu
            self.header = hl[0].header.copy()
            if hdu != 0:
                self.header.extend(hl[hdu].header, unique=True)
            self.shape = hl[hdu].data.shape
        self._data = None
        h = self.header
        self.exptime = next((float(h[k]) for k in EXPTIME_KEYS
                             if k in h and _isnum(h[k])), None)
        raw = next((h[k] for k in TYPE_KEYS if k in h), None)
        self.header_type_raw = raw
        self.header_type = header_type(raw)
        self.date = next((str(h[k]) for k in DATE_KEYS if k in h), None)
        self.object = str(h['OBJECT']) if 'OBJECT' in h else None

    @property
    def data(self):
        """Pixel values (float), read on first use."""
        if self._data is None:
            self._data = fits.getdata(self.path, self.hdu).astype(float)
        return self._data

    def release(self):
        """Forget the pixels (they are read again on demand)."""
        self._data = None

    def __repr__(self):
        return 'Frame({:s}, {}, exptime={}, header_type={})'.format(
            self.name, self.shape, self.exptime, self.header_type)


def _isnum(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def read_frames(source, pattern=('*.fits', '*.fit', '*.fts', '*.fits.gz', '*.fits.fz')):
    """Frames from a directory, a glob pattern, or a list of paths.

    Files that are not readable FITS images are skipped.  Frames are sorted
    by observation date when all have one, otherwise by name.
    """
    if isinstance(source, (list, tuple)):
        paths = list(source)
    elif os.path.isdir(source):
        paths = sorted(set(p for pat in pattern for p in glob.glob(os.path.join(source, pat))))
    else:
        paths = sorted(glob.glob(source))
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
