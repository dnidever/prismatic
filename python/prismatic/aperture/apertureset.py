"""ApertureSet: every aperture on one detector."""

import json
import numpy as np

from .core import Aperture, Trace

__all__ = ['ApertureSet']

_FORMAT_VERSION = 1


class ApertureSet:
    """A list of apertures on one detector.

    Apertures without an id are given their position in the list (the
    Aperture objects themselves are modified).

    Parameters
    ----------
    apertures : list of Aperture, optional
       The apertures.  Default is an empty list.
    shape : tuple, optional
       Detector shape (ny, nx), used as the default for footprints.
    meta : dict, optional
       Anything else to carry along (copied).

    Attributes
    ----------
    apertures : list of Aperture
       The apertures, in order.
    shape : tuple or None
       Detector shape (ny, nx).
    meta : dict
       Extra information.

    Raises
    ------
    TypeError
       If an item is not an :class:`~prismatic.aperture.Aperture`.

    Notes
    -----
    Footprints and the pixel map are cached per (shape, pad).  The cache is
    cleared by `append` and `sort`, but not when an aperture is changed in
    place.
    """

    def __init__(self, apertures=None, shape=None, meta=None):
        """Initialize the set.

        Parameters
        ----------
        apertures, shape, meta
           See :class:`ApertureSet`.
        """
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
        """Number of apertures.

        Returns
        -------
        int
           The number of apertures.
        """
        return len(self.apertures)

    def __iter__(self):
        """Iterate over the apertures.

        Returns
        -------
        iterator
           Iterator over the Aperture objects.
        """
        return iter(self.apertures)

    def __getitem__(self, item):
        """One aperture, or a subset as a new ApertureSet.

        Parameters
        ----------
        item : int, slice, list or ndarray
           An integer position returns that aperture.  A slice, or a list or
           array of integer positions, returns a new ApertureSet with the
           same shape and meta, sharing the Aperture objects.

        Returns
        -------
        Aperture or ApertureSet
           The selected aperture(s).
        """
        if isinstance(item, (slice, list, np.ndarray)):
            if isinstance(item, slice):
                aps = self.apertures[item]
            else:
                arr = np.asarray(item)
                if arr.dtype == bool:
                    # a boolean mask, one entry per aperture
                    if arr.size != len(self.apertures):
                        raise IndexError('boolean mask has {:d} entries for {:d} apertures'.format(
                            arr.size, len(self.apertures)))
                    arr = np.nonzero(arr)[0]
                aps = [self.apertures[int(i)] for i in arr]
            return ApertureSet(aps, shape=self.shape, meta=self.meta)
        return self.apertures[item]

    def _ids(self):
        """Identity of the aperture objects in the set, for the cache keys.

        Returns
        -------
        tuple of int
           ``id`` of each aperture, in order.  Replacing an aperture with
           another object changes this; changing an aperture in place does
           not (see :meth:`clear_cache`).
        """
        return tuple(id(ap) for ap in self.apertures)

    def clear_cache(self):
        """Forget the cached footprints and pixel map.

        Call this after changing an aperture in place (for example its tilt,
        edges or centerline), since the cache cannot see such changes.
        Adding, removing, replacing or sorting apertures needs no call.
        """
        self._cache = {}

    def append(self, ap):
        """Add an aperture at the end.

        If it has no id, it is given its position in the list.  The cache
        is cleared.

        Parameters
        ----------
        ap : Aperture
           The aperture to add.
        """
        if ap.id is None:
            ap.id = len(self.apertures)
        self.apertures.append(ap)
        self._cache = {}

    @property
    def ids(self):
        """Ids of the apertures, in order.

        Returns
        -------
        list
           The `id` of every aperture.
        """
        return [ap.id for ap in self.apertures]

    def sort(self, key=None):
        """Sort in place.  Default key: y of the centerline midpoint.

        Parameters
        ----------
        key : callable, optional
           Function of an Aperture giving its sort key.

        Returns
        -------
        ApertureSet
           This set (sorted), for chaining.
        """
        if key is None:
            key = lambda ap: float(ap.centerline(ap.length/2)[1])
        self.apertures.sort(key=key)
        self._cache = {}
        return self

    def _shape(self, shape):
        """Image shape to use: the argument, or the set's own shape.

        Parameters
        ----------
        shape : tuple or None
           Image shape (ny, nx), or None to use `self.shape`.

        Returns
        -------
        tuple
           The image shape.

        Raises
        ------
        ValueError
           If both `shape` and `self.shape` are None.
        """
        shape = self.shape if shape is None else tuple(shape)
        if shape is None:
            raise ValueError('give an image shape (or set ApertureSet.shape)')
        return shape

    # --- footprints and overlaps -----------------------------------------
    def footprints(self, shape=None, pad=0.0):
        """Footprint of every aperture (cached per shape and pad).

        Parameters
        ----------
        shape : tuple, optional
           Image shape (ny, nx).  Default is `self.shape`.
        pad : float, optional
           Extra margin in u, in pixels.  Default is 0.

        Returns
        -------
        list of Footprint
           One :class:`~prismatic.aperture.Footprint` per aperture.
        """
        shape = self._shape(shape)
        key = ('fp', shape, float(pad), self._ids())
        if key not in self._cache:
            self._cache[key] = [ap.footprint(shape, pad=pad) for ap in self.apertures]
        return self._cache[key]

    def _pixel_map(self, shape, pad):
        """Sorted flat pixel index -> aperture position, for every footprint.

        Parameters
        ----------
        shape : tuple
           Image shape (ny, nx).
        pad : float
           Extra margin in u, in pixels.

        Returns
        -------
        idx : ndarray of int
           Flat pixel indices of all footprints, sorted (a pixel appears
           once for each aperture that covers it).
        who : ndarray of int
           Position in the set of the aperture for each entry of `idx`.
        """
        key = ('map', shape, float(pad), self._ids())
        if key not in self._cache:
            fps = self.footprints(shape, pad)
            idx = np.concatenate([fp.index for fp in fps]) if fps else np.zeros(0, int)
            who = np.concatenate([np.full(len(fp), i) for i, fp in enumerate(fps)]) \
                if fps else np.zeros(0, int)
            order = np.argsort(idx, kind='stable')
            self._cache[key] = (idx[order], who[order])
        return self._cache[key]

    def apertures_at(self, x, y, shape=None, pad=0.0):
        """Positions (in this set) of the apertures covering pixel (x, y).

        Parameters
        ----------
        x, y : float
           Pixel coordinates; rounded to the nearest pixel.
        shape : tuple, optional
           Image shape (ny, nx).  Default is `self.shape`.
        pad : float, optional
           Extra margin in u, in pixels.  Default is 0.

        Returns
        -------
        list of int
           Positions (not ids) of the covering apertures; empty if the pixel
           is outside the image or not covered.
        """
        shape = self._shape(shape)
        idx, who = self._pixel_map(shape, pad)
        ix, iy = int(np.rint(x)), int(np.rint(y))
        if not (0 <= iy < shape[0] and 0 <= ix < shape[1]):
            return []
        flat = iy*shape[1] + ix
        lo, hi = np.searchsorted(idx, [flat, flat+1])
        return who[lo:hi].tolist()

    def labels(self, shape=None, pad=0.0):
        """Integer image: aperture position, -1 for no aperture, -2 for overlaps.

        Parameters
        ----------
        shape : tuple, optional
           Image shape (ny, nx).  Default is `self.shape`.
        pad : float, optional
           Extra margin in u, in pixels.  Default is 0.

        Returns
        -------
        ndarray of int, shape (ny, nx)
           The label image.
        """
        shape = self._shape(shape)
        idx, who = self._pixel_map(shape, pad)
        lab = np.full(shape[0]*shape[1], -1, int)
        if idx.size:
            uniq, first, counts = np.unique(idx, return_index=True, return_counts=True)
            lab[uniq] = np.where(counts > 1, -2, who[first])
        return lab.reshape(shape)

    def overlaps(self, shape=None, pad=0.0):
        """List of (i, j, npix) for every pair of apertures that share pixels.

        Parameters
        ----------
        shape : tuple, optional
           Image shape (ny, nx).  Default is `self.shape`.
        pad : float, optional
           Extra margin in u, in pixels.  Default is 0.

        Returns
        -------
        list of tuple
           (i, j, npix) with positions i < j and the number of shared
           pixels, sorted by (i, j).
        """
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
        """Sum of the rendered apertures.  `fluxes`: one value/function, or one per aperture.

        Parameters
        ----------
        shape : tuple, optional
           Image shape (ny, nx).  Default is `self.shape`.
        fluxes : float, callable or sequence, optional
           Flux per unit s: one number or function of s used for every
           aperture, or a sequence with one per aperture.  Default is 1.0.
        oversample : int, optional
           Sub-pixels per pixel side.  Default is 5.

        Returns
        -------
        ndarray, shape (ny, nx)
           Sum of :meth:`Aperture.render <prismatic.aperture.Aperture.render>`
           over the apertures.
        """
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
        """ApertureSet of Traces from the output of prismatic.trace.trace().

        Parameters
        ----------
        tracelist : list of dict
           Trace entries; each is converted with
           :meth:`Trace.from_tracefinder <prismatic.aperture.Trace.from_tracefinder>`
           and given its list position as id.
        shape : tuple, optional
           Detector shape (ny, nx).

        Returns
        -------
        ApertureSet
           One Trace per entry.
        """
        aps = [Trace.from_tracefinder(tr, id=i) for i, tr in enumerate(tracelist)]
        return cls(aps, shape=shape)

    # --- serialization ----------------------------------------------------
    def to_dict(self):
        """Plain dictionary describing the set.

        Returns
        -------
        dict
           Keys 'format' ('prismatic.ApertureSet'), 'version', 'shape',
           'meta' and 'apertures' (a list of aperture dicts).
        """
        return {'format': 'prismatic.ApertureSet', 'version': _FORMAT_VERSION,
                'shape': None if self.shape is None else list(self.shape),
                'meta': self.meta,
                'apertures': [ap.to_dict() for ap in self.apertures]}

    @classmethod
    def from_dict(cls, d):
        """Rebuild a set written by `to_dict`.

        Parameters
        ----------
        d : dict
           Dictionary from `to_dict`.

        Returns
        -------
        ApertureSet
           The rebuilt set.

        Raises
        ------
        ValueError
           If 'format' is not 'prismatic.ApertureSet'.
        """
        if d.get('format') != 'prismatic.ApertureSet':
            raise ValueError('not a prismatic ApertureSet')
        aps = [Aperture.from_dict(a) for a in d['apertures']]
        return cls(aps, shape=d.get('shape'), meta=d.get('meta'))

    def write(self, filename, overwrite=False):
        """Write to JSON (.json) or FITS (anything else).

        The FITS file has a binary table with one row per aperture: summary
        columns (ID, KIND, LENGTH, XMIN, XMAX, YMIN, YMAX) and DEFINITION, the
        aperture as JSON text.  Read it back with `ApertureSet.read`.  The
        primary header holds the format version, the number of apertures,
        the image shape (IMNY, IMNX) and the meta dict as JSON.

        Parameters
        ----------
        filename : str or path-like
           Output file.  A name ending in '.json' gives JSON.
        overwrite : bool, optional
           Overwrite an existing file.  Default is False.

        Raises
        ------
        FileExistsError
           If the file exists and `overwrite` is False.
        """
        import os
        if os.path.exists(filename) and not overwrite:
            raise FileExistsError(str(filename) + ' exists (use overwrite=True)')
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
        """Read a file written by `write`.

        Parameters
        ----------
        filename : str or path-like
           Input file.  A name ending in '.json' is read as JSON, anything
           else as FITS.

        Returns
        -------
        ApertureSet
           The set, with shape and meta restored.
        """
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
        """Short description of the set.

        Returns
        -------
        str
           The number of apertures and the shape, if set.
        """
        return 'ApertureSet({:d} apertures{})'.format(
            len(self), '' if self.shape is None else ', shape=' + str(self.shape))
