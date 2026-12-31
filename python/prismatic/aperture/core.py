"""Aperture, Trace and Footprint.

An Aperture maps detector pixels to spectral coordinates for one slit,
slitlet, fiber or order:

    (x, y)  <->  (s, u)  <->  (wavelength, u)

- s is the trace coordinate: the arc length along the centerline of the point
  whose line of constant wavelength passes through (x, y).
- u is the offset from the centerline measured along that line.

With no tilt the lines of constant wavelength are perpendicular to the
centerline and (s, u) is just the closest point on the centerline and the
signed distance from it.  With a tilt angle theta(s), the line of constant
wavelength through C(s) runs along

    d(s) = cos(theta) n(s) + sin(theta) t(s)

where t and n are the unit tangent and normal.  So a point is

    (x, y) = C(s) + u d(s).

Pixel convention: image[iy, ix] has its center at (x, y) = (ix, iy).
"""

import copy as _copy
import numpy as np

from .centerline import Centerline
from .functions import SmoothFunction, as_function
from .profiles import GaussianProfile, BoxcarProfile, profile_from_dict

__all__ = ['Aperture', 'Trace', 'Footprint']


class Footprint:
    """Pixels covered by an aperture, with their trace coordinates.

    Parameters
    ----------
    iy, ix : array_like of int
       Pixel indices (row, column).
    s, u : array_like of float
       Trace coordinates of the pixel centers.
    shape : tuple
       Image shape (ny, nx).

    Attributes
    ----------
    iy, ix : ndarray of int
       Pixel indices.
    s, u : ndarray of float
       Trace coordinates of the pixel centers.
    shape : tuple
       Image shape.
    """

    def __init__(self, iy, ix, s, u, shape):
        """Initialize the footprint.

        Parameters
        ----------
        iy, ix, s, u, shape
           See :class:`Footprint`.
        """
        self.iy = np.asarray(iy, int)
        self.ix = np.asarray(ix, int)
        self.s = np.asarray(s, float)
        self.u = np.asarray(u, float)
        self.shape = tuple(shape)

    def __len__(self):
        """Number of pixels.

        Returns
        -------
        int
           The number of pixels in the footprint.
        """
        return self.iy.size

    @property
    def index(self):
        """Flat indices into the image.

        Returns
        -------
        ndarray of int
           ``iy*nx + ix`` for each pixel.
        """
        return np.ravel_multi_index((self.iy, self.ix), self.shape)

    def mask(self):
        """Boolean image of the footprint.

        Returns
        -------
        ndarray of bool, shape `shape`
           True for the pixels in the footprint.
        """
        m = np.zeros(self.shape, bool)
        m[self.iy, self.ix] = True
        return m

    def __repr__(self):
        """Short description of the footprint.

        Returns
        -------
        str
           The number of pixels.
        """
        return 'Footprint({:d} pixels)'.format(len(self))


def _flux_function(flux):
    """Turn a number or a function of s into a function of s.

    Parameters
    ----------
    flux : float or callable
       A constant flux, or a function of s.

    Returns
    -------
    callable
       `flux` itself if callable, otherwise a function returning the
       constant with the shape of s.

    Raises
    ------
    TypeError
       If `flux` is neither a scalar nor callable.
    """
    if callable(flux):
        return flux
    if np.ndim(flux) == 0:
        val = float(flux)
        return lambda s: np.full(np.shape(s), val)
    raise TypeError('flux must be a number or a function of s')


class Aperture:
    """Mapping between detector pixels and spectral coordinates.

    Parameters
    ----------
    centerline : Centerline
       The center of the aperture, parameterized by arc length s.
    profile : Profile, optional
       Profile across the aperture P(u; s).  Default: a boxcar between the
       edges if edges are given, otherwise a Gaussian with sigma 1 pixel.
    lower, upper : float or SmoothFunction, optional
       Edges of the aperture in u (slits).  Lower is normally negative.
       Give both or neither.  If not given, the profile's extent sets the
       size of the aperture.
    tilt : float or SmoothFunction, optional
       Angle theta(s) in radians of the lines of constant wavelength, measured
       from the normal toward the tangent.  Default 0 (perpendicular).  A
       tilt that is the constant 0 is stored as None.
    wavelength : SmoothFunction, optional
       Wavelength solution lambda(s).
    illumination : float or SmoothFunction, optional
       Relative throughput as a function of u (slit illumination).
    kind : str, optional
       Free label: 'fiber', 'slit', 'order', 'trace', ...  Default is
       'aperture'.
    id : int or str, optional
       Identifier.
    meta : dict, optional
       Anything else to carry along (written out if JSON-serializable).

    Attributes
    ----------
    centerline : Centerline
       The center of the aperture.
    profile : Profile
       Profile across the aperture.
    lower, upper, tilt, wavelength, illumination : SmoothFunction or None
       The functions given above (None if not set).
    kind : str
       Label.
    id : int, str or None
       Identifier.
    meta : dict
       Extra information.

    Raises
    ------
    TypeError
       If `centerline` is not a :class:`~prismatic.aperture.Centerline`.
    ValueError
       If only one of `lower` and `upper` is given.
    """

    def __init__(self, centerline, profile=None, lower=None, upper=None,
                 tilt=None, wavelength=None, illumination=None, kind='aperture',
                 id=None, meta=None):
        """Initialize the aperture.

        Parameters
        ----------
        centerline, profile, lower, upper, tilt, wavelength, illumination, kind, id, meta
           See :class:`Aperture`.
        """
        if not isinstance(centerline, Centerline):
            raise TypeError('centerline must be a Centerline')
        self.centerline = centerline
        self.lower = as_function(lower)
        self.upper = as_function(upper)
        if (self.lower is None) != (self.upper is None):
            raise ValueError('give both edges or neither')
        if profile is None:
            if self.lower is not None:
                profile = BoxcarProfile(self.lower, self.upper)
            else:
                profile = GaussianProfile(1.0)
        self.profile = profile
        self.tilt = as_function(tilt)
        if self.tilt is not None and self.tilt.is_zero:
            self.tilt = None
        self.wavelength = as_function(wavelength)
        self.illumination = as_function(illumination)
        self.kind = kind
        self.id = id
        self.meta = {} if meta is None else dict(meta)

    # --- basic properties -------------------------------------------------
    @property
    def length(self):
        """Arc length of the centerline.

        Returns
        -------
        float
           Length in pixels.
        """
        return self.centerline.length

    def extent(self, s):
        """(umin, umax) of the aperture at trace position s.

        The edges if they are set, otherwise the profile's extent.

        Parameters
        ----------
        s : float or array_like
           Trace position.

        Returns
        -------
        umin, umax : float or ndarray
           Lower and upper limits in u.
        """
        if self.lower is not None:
            return self.lower(s), self.upper(s)
        return self.profile.extent(s)

    def bounds(self):
        """(xmin, xmax, ymin, ymax) of the aperture including its width.

        Returns
        -------
        xmin, xmax, ymin, ymax : float
           Extremes of the aperture edges (its extent in u), sampled every
           pixel along the trace.
        """
        s, _, _ = self.centerline.sample(1.0)
        lo, hi = self.extent(s)
        x1, y1 = self.to_pixel(s, lo)
        x2, y2 = self.to_pixel(s, hi)
        x = np.concatenate([x1, x2])
        y = np.concatenate([y1, y2])
        return x.min(), x.max(), y.min(), y.max()

    # --- coordinate map ---------------------------------------------------
    def direction(self, s):
        """Unit vector (dx, dy) along the line of constant wavelength at s.

        Parameters
        ----------
        s : float or array_like
           Trace position.

        Returns
        -------
        dx, dy : ndarray
           ``cos(theta) n + sin(theta) t``; the normal if there is no tilt.
        """
        nx, ny = self.centerline.normal(s)
        if self.tilt is None:
            return nx, ny
        tx, ty = self.centerline.tangent(s)
        th = self.tilt(s)
        c, sn = np.cos(th), np.sin(th)
        return c*nx + sn*tx, c*ny + sn*ty

    def to_pixel(self, s, u):
        """Trace coordinates (s, u) -> pixel coordinates (x, y).

        Parameters
        ----------
        s, u : float or array_like
           Trace coordinates.

        Returns
        -------
        x, y : ndarray
           ``C(s) + u d(s)``.
        """
        s = np.asarray(s, float)
        u = np.asarray(u, float)
        cx, cy = self.centerline(s)
        dx, dy = self.direction(s)
        return cx + u*dx, cy + u*dy

    def to_trace(self, x, y, maxiter=30, tol=1e-8, s0=None):
        """Pixel coordinates (x, y) -> trace coordinates (s, u).

        Without a tilt this is :meth:`Centerline.project
        <prismatic.aperture.Centerline.project>`.  With a tilt, s is found by
        Newton iteration, starting from the perpendicular projection, so that
        the point lies on the line of constant wavelength through C(s).

        Parameters
        ----------
        x, y : float or array_like
           Pixel coordinates.
        maxiter : int, optional
           Maximum number of Newton iterations (tilted case).  Default is 30.
        tol : float, optional
           Convergence tolerance on the largest step in s (tilted case).
           Default is 1e-8.
        s0 : array_like, optional
           Starting values of s for the tilted case (broadcast with `x`),
           e.g. from a grid that was mapped to pixels.  Default None: the
           perpendicular projection.  Ignored without a tilt.

        Returns
        -------
        s, u : ndarray
           Trace coordinates.  s is < 0 or > length for points beyond the
           ends.

        Notes
        -----
        In the tilted case the first Newton step takes the derivative by
        central differences with step 1e-3; later steps use the secant
        through the last two iterates (one evaluation per step instead of
        three), falling back to the previous derivative when the last step
        was too small to give one.  Steps are limited to 2 pixels and s is
        kept within [-10, length+10].
        """
        if self.tilt is not None and s0 is not None:
            s = np.broadcast_to(np.asarray(s0, float),
                                np.broadcast(np.asarray(x), np.asarray(y)).shape)
        else:
            s, u = self.centerline.project(x, y)
            if self.tilt is None or s.size == 0:
                return s, u
        shape = s.shape
        px = np.broadcast_to(np.asarray(x, float), shape).ravel()
        py = np.broadcast_to(np.asarray(y, float), shape).ravel()
        s = s.ravel().copy()
        L = self.length

        def g(sv, idx):
            """Cross product of d(s) with the vector from C(s) to the point.

            Parameters
            ----------
            sv : ndarray
               Trial trace positions, one per point in `idx`.
            idx : ndarray of int
               Indices of the points.

            Returns
            -------
            ndarray
               Zero where the point lies on the line through C(sv) along
               d(sv).
            """
            cx, cy = self.centerline(sv)
            dx, dy = self.direction(sv)
            return dx*(py[idx]-cy) - dy*(px[idx]-cx)

        h = 1e-3
        act = np.arange(s.size)
        sprev = gprev = gp = None
        for it in range(maxiter):
            # iterate only the points not yet converged
            sa = s[act]
            gv = g(sa, act)
            if gp is None:
                gp = (g(sa+h, act) - g(sa-h, act))/(2*h)
            else:
                # secant through the last two iterates where it is defined
                dsv = sa - sprev
                ok = np.abs(dsv) > 1e-12
                sec = (gv - gprev)/np.where(ok, dsv, 1.0)
                gp = np.where(ok & (np.abs(sec) > 1e-12), sec, gp)
            gp = np.where(np.abs(gp) > 1e-12, gp, 1.0)
            step = np.clip(-gv/gp, -2.0, 2.0)
            s[act] = np.clip(sa+step, -10.0, L+10.0)
            keep = np.abs(step) >= tol
            act = act[keep]
            if act.size == 0:
                break
            sprev, gprev, gp = sa[keep], gv[keep], gp[keep]
        cx, cy = self.centerline(s)
        dx, dy = self.direction(s)
        u = (px-cx)*dx + (py-cy)*dy
        return s.reshape(shape), u.reshape(shape)

    def to_spectral(self, x, y):
        """Pixel coordinates -> (wavelength, u).  Needs a wavelength solution.

        Parameters
        ----------
        x, y : float or array_like
           Pixel coordinates.

        Returns
        -------
        wavelength, u : ndarray
           Wavelength lambda(s) and offset u.

        Raises
        ------
        ValueError
           If the aperture has no wavelength solution.
        """
        if self.wavelength is None:
            raise ValueError('this aperture has no wavelength solution; use to_trace()')
        s, u = self.to_trace(x, y)
        return self.wavelength(s), u

    def wave_to_s(self, wave):
        """Invert the wavelength solution: wavelength -> s.

        The solution is tabulated on a grid in s over [0, length] (four
        points per pixel, at least 100) and inverted by linear interpolation.

        Parameters
        ----------
        wave : float or array_like
           Wavelengths.

        Returns
        -------
        float or ndarray
           Trace positions s; NaN for wavelengths outside the range covered
           by the aperture.

        Raises
        ------
        ValueError
           If there is no wavelength solution, or it is not monotonic along
           the trace.
        """
        if self.wavelength is None:
            raise ValueError('this aperture has no wavelength solution')
        sg = np.linspace(0, self.length, max(int(self.length*4), 100))
        wg = self.wavelength(sg)
        dw = np.diff(wg)
        if not (np.all(dw > 0) or np.all(dw < 0)):
            raise ValueError('wavelength solution is not monotonic along the trace')
        if dw[0] < 0:
            sg, wg = sg[::-1], wg[::-1]
        return np.interp(wave, wg, sg, left=np.nan, right=np.nan)

    def from_spectral(self, wave, u):
        """(wavelength, u) -> pixel coordinates (x, y).

        Parameters
        ----------
        wave : float or array_like
           Wavelengths.
        u : float or array_like
           Offsets across the aperture.

        Returns
        -------
        x, y : ndarray
           Pixel coordinates (NaN where the wavelength is out of range).
        """
        return self.to_pixel(self.wave_to_s(wave), u)

    def jacobian(self, s, u, h=1e-3):
        """``|d(x,y)/d(s,u)|``: pixel area per unit s per unit u.

        Parameters
        ----------
        s, u : float or array_like
           Trace coordinates.
        h : float, optional
           Step in s for the central difference.  Default is 1e-3.

        Returns
        -------
        ndarray
           Absolute value of the Jacobian determinant.  d(x,y)/du is the
           unit vector d(s).
        """
        s = np.asarray(s, float)
        u = np.asarray(u, float)
        x1, y1 = self.to_pixel(s+h, u)
        x0, y0 = self.to_pixel(s-h, u)
        dxs, dys = (x1-x0)/(2*h), (y1-y0)/(2*h)
        dxu, dyu = self.direction(s)
        return np.abs(dxs*dyu - dys*dxu)

    # --- footprints -------------------------------------------------------
    def footprint(self, shape, pad=0.0, endpad=0.0):
        """Pixels whose centers lie inside the aperture.

        Candidate pixels are found by sampling (s, u) every half pixel over
        a region one pixel larger than the aperture; each candidate's center
        is then mapped back to (s, u) and kept if it is within the extent
        (plus `pad`) and within [-endpad, length+endpad].

        Parameters
        ----------
        shape : tuple
           Image shape (ny, nx).
        pad : float, optional
           Extra margin in u, in pixels, on both sides.  Default is 0.
        endpad : float, optional
           Extra margin in s, in pixels, beyond both ends.  Default is 0.

        Returns
        -------
        Footprint
           The pixels and their trace coordinates (empty if the aperture
           misses the image).
        """
        ny, nx = shape[0], shape[1]
        L = self.length + 2*endpad + 2.0
        s = np.linspace(-endpad-1.0, self.length+endpad+1.0, max(int(np.ceil(L/0.5))+1, 2))
        lo, hi = self.extent(np.clip(s, 0, self.length))
        lo = np.broadcast_to(lo, s.shape) - pad - 1.0
        hi = np.broadcast_to(hi, s.shape) + pad + 1.0
        nu = int(np.ceil(np.max(hi-lo)/0.5)) + 1
        frac = np.linspace(0, 1, nu)
        uu = lo[:, None] + (hi-lo)[:, None]*frac[None, :]
        ss = np.broadcast_to(s[:, None], uu.shape)
        x, y = self.to_pixel(ss, uu)
        ix = np.rint(x).astype(int).ravel()
        iy = np.rint(y).astype(int).ravel()
        good = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        if not np.any(good):
            return Footprint([], [], [], [], shape)
        flat, first = np.unique(iy[good]*nx + ix[good], return_index=True)
        iy, ix = np.divmod(flat, nx)
        # the grid point that first landed on each pixel is within a pixel
        # of the answer: a good start for the tilted inversion
        sguess = ss.ravel()[good][first]
        sp, up = self.to_trace(ix.astype(float), iy.astype(float), s0=sguess)
        lo, hi = self.extent(np.clip(sp, 0, self.length))
        keep = (sp >= -endpad) & (sp <= self.length+endpad) & (up >= lo-pad) & (up <= hi+pad)
        return Footprint(iy[keep], ix[keep], sp[keep], up[keep], shape)

    def mask(self, shape, pad=0.0):
        """Boolean image of the footprint.

        Parameters
        ----------
        shape : tuple
           Image shape (ny, nx).
        pad : float, optional
           Extra margin in u, in pixels.  Default is 0.

        Returns
        -------
        ndarray of bool, shape `shape`
           True for pixels in the footprint.
        """
        return self.footprint(shape, pad=pad).mask()

    def overlap(self, other, shape, pad=0.0):
        """Number of pixels shared with another aperture.

        Parameters
        ----------
        other : Aperture
           The other aperture.
        shape : tuple
           Image shape (ny, nx).
        pad : float, optional
           Extra margin in u, in pixels, for both footprints.  Default is 0.

        Returns
        -------
        int
           Number of pixels in both footprints.
        """
        a = self.footprint(shape, pad=pad).index
        b = other.footprint(shape, pad=pad).index
        return np.intersect1d(a, b, assume_unique=True).size

    # --- forward model ----------------------------------------------------
    def render(self, shape, flux=1.0, oversample=5, pad=1.0, footprint=None):
        """Image of this aperture for a spectrum flux(s).

        `flux` is the flux per unit s (per pixel of trace length).  The
        surface brightness is flux(s) P(u; s) illumination(u) / J(s, u), with
        J the Jacobian of the map, so the total in the image equals the
        integral of flux(s) ds (for a profile that is inside the image).
        Each pixel is averaged over oversample x oversample sub-pixels.
        `pad` (pixels) widens the footprint, in u and beyond the ends, so
        pixels only partly inside the aperture are included.

        Parameters
        ----------
        shape : tuple
           Image shape (ny, nx).
        flux : float or callable, optional
           Flux per unit s: a constant or a function of s.  Default is 1.0.
        oversample : int, optional
           Sub-pixels per pixel side.  Default is 5.
        pad : float, optional
           Margin, in pixels, added to the footprint in u and s.  Default is
           1.0.  Not used if `footprint` is given.
        footprint : Footprint, optional
           Pixels to render.  Default is ``self.footprint(shape, pad=pad,
           endpad=pad)``.

        Returns
        -------
        ndarray, shape `shape`
           The model image; zero outside the footprint and for sub-pixels
           beyond the ends of the trace.
        """
        f = _flux_function(flux)
        fp = self.footprint(shape, pad=pad, endpad=pad) if footprint is None else footprint
        im = np.zeros(shape)
        if len(fp) == 0:
            return im
        n = int(oversample)
        off = (np.arange(n)+0.5)/n - 0.5
        ox, oy = np.meshgrid(off, off)
        xs = fp.ix[:, None] + ox.ravel()[None, :]
        ys = fp.iy[:, None] + oy.ravel()[None, :]
        s, u = self.to_trace(xs, ys)
        sc = np.clip(s, 0, self.length)
        val = f(sc)*self.profile(u, sc)/self.jacobian(sc, u)
        if self.illumination is not None:
            val = val*self.illumination(u)
        val = np.where((s >= 0) & (s <= self.length), val, 0.0)
        im[fp.iy, fp.ix] = val.mean(axis=1)
        return im

    # --- copying and serialization ----------------------------------------
    def copy(self):
        """Deep copy of the aperture.

        Returns
        -------
        Aperture
           An independent copy (same class).
        """
        return _copy.deepcopy(self)

    def to_dict(self):
        """Plain dictionary describing the aperture.

        Returns
        -------
        dict
           Keys 'class', 'kind', 'id', 'centerline', 'profile', 'lower',
           'upper', 'tilt', 'wavelength', 'illumination' and 'meta'.
           Functions that are not set are None.
        """
        def fd(f):
            """Dictionary of a SmoothFunction, or None.

            Parameters
            ----------
            f : SmoothFunction or None
               The function.

            Returns
            -------
            dict or None
               ``f.to_dict()``, or None if `f` is None.
            """
            return None if f is None else f.to_dict()
        return {'class': self.__class__.__name__, 'kind': self.kind, 'id': self.id,
                'centerline': self.centerline.to_dict(),
                'profile': self.profile.to_dict(),
                'lower': fd(self.lower), 'upper': fd(self.upper),
                'tilt': fd(self.tilt), 'wavelength': fd(self.wavelength),
                'illumination': fd(self.illumination), 'meta': self.meta}

    @classmethod
    def from_dict(cls, d):
        """Rebuild an aperture written by `to_dict`.

        The 'class' entry picks Aperture or Trace (otherwise `cls`); the
        object is built with ``Aperture.__init__`` in all cases.

        Parameters
        ----------
        d : dict
           Dictionary from `to_dict`.

        Returns
        -------
        Aperture
           The rebuilt aperture (a Trace if 'class' is 'Trace').
        """
        def ff(v):
            """SmoothFunction from a dictionary, or None.

            Parameters
            ----------
            v : dict or None
               The function dictionary.

            Returns
            -------
            SmoothFunction or None
               The function, or None if `v` is None.
            """
            return None if v is None else SmoothFunction.from_dict(v)
        klass = {'Aperture': Aperture, 'Trace': Trace}.get(d.get('class'), cls)
        ap = Aperture.__new__(klass)
        Aperture.__init__(ap, Centerline.from_dict(d['centerline']),
                          profile=profile_from_dict(d['profile']),
                          lower=ff(d.get('lower')), upper=ff(d.get('upper')),
                          tilt=ff(d.get('tilt')), wavelength=ff(d.get('wavelength')),
                          illumination=ff(d.get('illumination')),
                          kind=d.get('kind', 'aperture'), id=d.get('id'),
                          meta=d.get('meta'))
        return ap

    def __repr__(self):
        """Short description of the aperture.

        Returns
        -------
        str
           Class, id, kind, length, centerline bounds and profile.
        """
        xmin, xmax, ymin, ymax = self.centerline.bounds()
        return '{}(id={!r}, kind={!r}, length={:.1f}, x=[{:.1f},{:.1f}], y=[{:.1f},{:.1f}], {!r})'.format(
            self.__class__.__name__, self.id, self.kind, self.length,
            xmin, xmax, ymin, ymax, self.profile)


class Trace(Aperture):
    """The narrow case of an Aperture: a fiber or point-source trace.

    Same as Aperture but with a Gaussian profile of width `sigma` by default
    and no hard edges (and no illumination function).

    Parameters
    ----------
    centerline : Centerline
       The center of the trace, parameterized by arc length s.
    sigma : float or SmoothFunction, optional
       Gaussian sigma in pixels.  Default is 1.0.  Not used if `profile` is
       given.
    profile : Profile, optional
       Profile across the trace.  Default is
       ``GaussianProfile(sigma, nsigma=nsigma)``.
    tilt : float or SmoothFunction, optional
       Tilt of the lines of constant wavelength, in radians.
    wavelength : SmoothFunction, optional
       Wavelength solution lambda(s).
    kind : str, optional
       Label.  Default is 'trace'.
    id : int or str, optional
       Identifier.
    meta : dict, optional
       Anything else to carry along.
    nsigma : float, optional
       Half-width of the Gaussian extent, in sigmas.  Default is 4.0.
    """

    def __init__(self, centerline, sigma=1.0, profile=None, tilt=None,
                 wavelength=None, kind='trace', id=None, meta=None, nsigma=4.0):
        """Initialize the trace.

        Parameters
        ----------
        centerline, sigma, profile, tilt, wavelength, kind, id, meta, nsigma
           See :class:`Trace`.
        """
        if profile is None:
            profile = GaussianProfile(sigma, nsigma=nsigma)
        super().__init__(centerline, profile=profile, tilt=tilt,
                         wavelength=wavelength, kind=kind, id=id, meta=meta)

    @property
    def sigma(self):
        """The Gaussian sigma as a SmoothFunction of s (Gaussian profiles only).

        Returns
        -------
        SmoothFunction or None
           The profile's sigma, or None if the profile has no `sigma`.
        """
        return getattr(self.profile, 'sigma', None)

    @classmethod
    def from_poly(cls, coef, xmin, xmax, sigma=1.0, axis='x', **kwargs):
        """Trace y = polyval(coef, x) (or x = polyval(coef, y) with axis='y').

        Parameters
        ----------
        coef : array_like
           Polynomial coefficients in numpy.polyval order.
        xmin, xmax : float
           Range of the independent coordinate.
        sigma : float or SmoothFunction, optional
           Gaussian sigma in pixels.  Default is 1.0.
        axis : {'x', 'y'}, optional
           The independent coordinate.  Default is 'x'.
        **kwargs
           Other arguments for :class:`Trace`.

        Returns
        -------
        Trace
           The trace.
        """
        return cls(Centerline.from_poly(coef, xmin, xmax, axis=axis), sigma=sigma, **kwargs)

    @classmethod
    def from_tracefinder(cls, tr, id=None):
        """Convert one entry of the list returned by prismatic.trace.trace().

        Uses the polynomial center (tcoef) and Gaussian width (sigcoef) fits,
        both functions of x, over xmin..xmax.  The width is resampled as a
        function of s and fitted with a Chebyshev series of degree
        ``min(len(sigcoef)+1, 8)``.  The values 'tstd', 'sigstd' and 'ymed',
        when present, are copied into `meta`.

        Parameters
        ----------
        tr : dict
           Trace entry with keys 'xmin', 'xmax', 'tcoef' and optionally
           'sigcoef', 'tstd', 'sigstd', 'ymed'.
        id : int or str, optional
           Identifier.

        Returns
        -------
        Trace
           The trace, with kind 'fiber'.  sigma is 1.0 if there is no
           'sigcoef'.
        """
        xmin, xmax = float(tr['xmin']), float(tr['xmax'])
        cl = Centerline.from_poly(tr['tcoef'], xmin, xmax, axis='x')
        sigma = 1.0
        if tr.get('sigcoef') is not None:
            xs = np.linspace(xmin, xmax, 200)
            s, _ = cl.project(xs, np.polyval(tr['tcoef'], xs))
            deg = min(len(tr['sigcoef'])+1, 8)
            sigma = SmoothFunction.fit(s, np.polyval(tr['sigcoef'], xs), kind='poly',
                                       deg=deg, domain=[0.0, cl.length])
        meta = {}
        for key in ['tstd', 'sigstd', 'ymed']:
            if key in tr and tr[key] is not None:
                meta[key] = float(tr[key])
        return cls(cl, sigma=sigma, kind='fiber', id=id, meta=meta)
