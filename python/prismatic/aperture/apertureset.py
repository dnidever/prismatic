"""ApertureSet: every aperture on one detector."""

import json
import numpy as np

from .core import Aperture, Trace

__all__ = ['ApertureSet']

_FORMAT_VERSION = 1


class ApertureSet:
    """A list of apertures on one detector.

    Parameters
    ----------
    apertures : list of Aperture
    shape : tuple, optional
       Detector shape (ny, nx), used as the default for footprints.
    meta : dict, optional

    Apertures without an id are given their position in the list.
    """

    def __init__(self, apertures=None, shape=None, meta=None):
        self.apertures = list(apertures) if apertures is not None else []
        for i, ap in enumerate(self.apertures):
            if not isinstance(ap, Aperture):
                raise TypeError('item {:d} is not an Aperture'.format(i))
            if ap.id is None:
                ap.id = i
        self.shape = None if shape is None else tuple(shape)
        self.meta = {} if meta is None else dict(meta)
        self._cache = {}

    # --- container --------------------------------------------------------
    def __len__(self):
        return len(self.apertures)

    def __iter__(self):
        return iter(self.apertures)

    def __getitem__(self, item):
        if isinstance(item, (slice, list, np.ndarray)):
            if isinstance(item, slice):
                aps = self.apertures[item]
            else:
                aps = [self.apertures[i] for i in item]
            return ApertureSet(aps, shape=self.shape, meta=self.meta)
        return self.apertures[item]

    def append(self, ap):
        if ap.id is None:
            ap.id = len(self.apertures)
        self.apertures.append(ap)
        self._cache = {}

    @property
    def ids(self):
        return [ap.id for ap in self.apertures]

    def sort(self, key=None):
        """Sort in place.  Default key: y of the centreline midpoint."""
        if key is None:
            key = lambda ap: float(ap.centerline(ap.length/2)[1])
        self.apertures.sort(key=key)
        self._cache = {}
        return self

    def _shape(self, shape):
        shape = self.shape if shape is None else tuple(shape)
        if shape is None:
            raise ValueError('give an image shape (or set ApertureSet.shape)')
        return shape

    # --- footprints and overlaps -----------------------------------------
    def footprints(self, shape=None, pad=0.0):
        """Footprint of every aperture (cached per shape and pad)."""
        shape = self._shape(shape)
        key = ('fp', shape, float(pad))
        if key not in self._cache:
            self._cache[key] = [ap.footprint(shape, pad=pad) for ap in self.apertures]
        return self._cache[key]

    def _pixel_map(self, shape, pad):
        """Sorted flat pixel index -> aperture position, for every footprint."""
        key = ('map', shape, float(pad))
        if key not in self._cache:
            fps = self.footprints(shape, pad)
            idx = np.concatenate([fp.index for fp in fps]) if fps else np.zeros(0, int)
            who = np.concatenate([np.full(len(fp), i) for i, fp in enumerate(fps)]) \
                if fps else np.zeros(0, int)
            order = np.argsort(idx, kind='stable')
            self._cache[key] = (idx[order], who[order])
        return self._cache[key]

    def apertures_at(self, x, y, shape=None, pad=0.0):
        """Positions (in this set) of the apertures covering pixel (x, y)."""
        shape = self._shape(shape)
        idx, who = self._pixel_map(shape, pad)
        ix, iy = int(np.rint(x)), int(np.rint(y))
        if not (0 <= iy < shape[0] and 0 <= ix < shape[1]):
            return []
        flat = iy*shape[1] + ix
        lo, hi = np.searchsorted(idx, [flat, flat+1])
        return who[lo:hi].tolist()

    def labels(self, shape=None, pad=0.0):
        """Integer image: aperture position, -1 for no aperture, -2 for overlaps."""
        shape = self._shape(shape)
        idx, who = self._pixel_map(shape, pad)
        lab = np.full(shape[0]*shape[1], -1, int)
        if idx.size:
            uniq, first, counts = np.unique(idx, return_index=True, return_counts=True)
            lab[uniq] = np.where(counts > 1, -2, who[first])
        return lab.reshape(shape)

    def overlaps(self, shape=None, pad=0.0):
        """List of (i, j, npix) for every pair of apertures that share pixels."""
        shape = self._shape(shape)
        idx, who = self._pixel_map(shape, pad)
        if idx.size == 0:
            return []
        uniq, start, counts = np.unique(idx, return_index=True, return_counts=True)
        pairs = {}
        for st, c in zip(start[counts > 1], counts[counts > 1]):
            members = sorted(who[st:st+c].tolist())
            for a in range(len(members)):
                for b in range(a+1, len(members)):
                    p = (members[a], members[b])
                    pairs[p] = pairs.get(p, 0) + 1
        return [(i, j, n) for (i, j), n in sorted(pairs.items())]

    def render(self, shape=None, fluxes=1.0, oversample=5):
        """Sum of the rendered apertures.  `fluxes`: one value/function, or one per aperture."""
        shape = self._shape(shape)
        if callable(fluxes) or np.ndim(fluxes) == 0:
            fluxes = [fluxes]*len(self)
        im = np.zeros(shape)
        for ap, f in zip(self.apertures, fluxes):
            im += ap.render(shape, flux=f, oversample=oversample)
        return im

    # --- construction -----------------------------------------------------
    @classmethod
    def from_tracefinder(cls, tracelist, shape=None):
        """ApertureSet of Traces from the output of prismatic.trace.trace()."""
        aps = [Trace.from_tracefinder(tr, id=i) for i, tr in enumerate(tracelist)]
        return cls(aps, shape=shape)

    # --- serialization ----------------------------------------------------
    def to_dict(self):
        return {'format': 'prismatic.ApertureSet', 'version': _FORMAT_VERSION,
                'shape': None if self.shape is None else list(self.shape),
                'meta': self.meta,
                'apertures': [ap.to_dict() for ap in self.apertures]}

    @classmethod
    def from_dict(cls, d):
        if d.get('format') != 'prismatic.ApertureSet':
            raise ValueError('not a prismatic ApertureSet')
        aps = [Aperture.from_dict(a) for a in d['apertures']]
        return cls(aps, shape=d.get('shape'), meta=d.get('meta'))

    def write(self, filename, overwrite=False):
        """Write to JSON (.json) or FITS (anything else).

        The FITS file has a binary table with one row per aperture: summary
        columns (ID, KIND, LENGTH, XMIN, XMAX, YMIN, YMAX) and DEFINITION, the
        aperture as JSON text.  Read it back with `ApertureSet.read`.
        """
        import os
        if os.path.exists(filename) and not overwrite:
            raise FileExistsError(filename + ' exists (use overwrite=True)')
        if str(filename).endswith('.json'):
            with open(filename, 'w') as f:
                json.dump(self.to_dict(), f)
            return
        from astropy.io import fits
        defs = [json.dumps(ap.to_dict()) for ap in self.apertures]
        width = max([len(d) for d in defs] + [1])
        bounds = np.array([ap.centerline.bounds() for ap in self.apertures]).reshape(-1, 4)
        cols = [
            fits.Column('ID', 'A32', array=[str(ap.id) for ap in self.apertures]),
            fits.Column('KIND', 'A16', array=[str(ap.kind) for ap in self.apertures]),
            fits.Column('LENGTH', 'D', array=[ap.length for ap in self.apertures]),
            fits.Column('XMIN', 'D', array=bounds[:, 0]),
            fits.Column('XMAX', 'D', array=bounds[:, 1]),
            fits.Column('YMIN', 'D', array=bounds[:, 2]),
            fits.Column('YMAX', 'D', array=bounds[:, 3]),
            fits.Column('DEFINITION', 'A{:d}'.format(width), array=defs),
        ]
        table = fits.BinTableHDU.from_columns(cols, name='APERTURES')
        hdr = fits.Header()
        hdr['ORIGIN'] = 'prismatic'
        hdr['APFORMAT'] = (_FORMAT_VERSION, 'ApertureSet format version')
        hdr['NAPER'] = (len(self), 'number of apertures')
        if self.shape is not None:
            hdr['IMNY'], hdr['IMNX'] = self.shape
        hdr['META'] = json.dumps(self.meta)
        fits.HDUList([fits.PrimaryHDU(header=hdr), table]).writeto(filename, overwrite=overwrite)

    @classmethod
    def read(cls, filename):
        if str(filename).endswith('.json'):
            with open(filename) as f:
                return cls.from_dict(json.load(f))
        from astropy.io import fits
        with fits.open(filename) as hdul:
            hdr = hdul[0].header
            data = hdul['APERTURES'].data
            aps = [Aperture.from_dict(json.loads(d)) for d in data['DEFINITION']]
            shape = (hdr['IMNY'], hdr['IMNX']) if 'IMNY' in hdr else None
            meta = json.loads(hdr.get('META', '{}'))
        return cls(aps, shape=shape, meta=meta)

    def __repr__(self):
        return 'ApertureSet({:d} apertures{})'.format(
            len(self), '' if self.shape is None else ', shape=' + str(self.shape))
