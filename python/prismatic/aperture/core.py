"""Aperture, Trace and Footprint.

An Aperture maps detector pixels to spectral coordinates for one slit,
slitlet, fibre or order:

    (x, y)  <->  (s, u)  <->  (wavelength, u)

- s is the trace coordinate: the arc length along the centreline of the point
  whose line of constant wavelength passes through (x, y).
- u is the offset from the centreline measured along that line.

With no tilt the lines of constant wavelength are perpendicular to the
centreline and (s, u) is just the closest point on the centreline and the
signed distance from it.  With a tilt angle theta(s), the line of constant
wavelength through C(s) runs along

    d(s) = cos(theta) n(s) + sin(theta) t(s)

where t and n are the unit tangent and normal.  So a point is

    (x, y) = C(s) + u d(s).

Pixel convention: image[iy, ix] has its centre at (x, y) = (ix, iy).
"""

import copy as _copy
import numpy as np

from .centerline import Centerline
from .functions import SmoothFunction, as_function
from .profiles import GaussianProfile, BoxcarProfile, profile_from_dict

__all__ = ['Aperture', 'Trace', 'Footprint']


class Footprint:
    """Pixels covered by an aperture, with their trace coordinates.

    Attributes
    ----------
    iy, ix : int arrays
       Pixel indices.
    s, u : float arrays
       Trace coordinates of the pixel centres.
    shape : tuple
       Image shape.
    """

    def __init__(self, iy, ix, s, u, shape):
        self.iy = np.asarray(iy, int)
        self.ix = np.asarray(ix, int)
        self.s = np.asarray(s, float)
        self.u = np.asarray(u, float)
        self.shape = tuple(shape)

    def __len__(self):
        return self.iy.size

    @property
    def index(self):
        """Flat indices into the image."""
        return np.ravel_multi_index((self.iy, self.ix), self.shape)

    def mask(self):
        m = np.zeros(self.shape, bool)
        m[self.iy, self.ix] = True
        return m

    def __repr__(self):
        return 'Footprint({:d} pixels)'.format(len(self))


def _flux_function(flux):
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
       The centre of the aperture, parameterized by arc length s.
    profile : Profile, optional
       Profile across the aperture P(u; s).  Default: a boxcar between the
       edges if edges are given, otherwise a Gaussian with sigma 1 pixel.
    lower, upper : float or SmoothFunction, optional
       Edges of the aperture in u (slits).  Lower is normally negative.
       If not given, the profile's extent sets the size of the aperture.
    tilt : float or SmoothFunction, optional
       Angle theta(s) in radians of the lines of constant wavelength, measured
       from the normal towards the tangent.  Default 0 (perpendicular).
    wavelength : SmoothFunction, optional
       Wavelength solution lambda(s).
    illumination : float or SmoothFunction, optional
       Relative throughput as a function of u (slit illumination).
    kind : str
       Free label: 'fiber', 'slit', 'order', 'trace', ...
    id : int or str, optional
       Identifier.
    meta : dict, optional
       Anything else to carry along (written out if JSON-serializable).
    """

    def __init__(self, centerline, profile=None, lower=None, upper=None,
                 tilt=None, wavelength=None, illumination=None, kind='aperture',
                 id=None, meta=None):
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
        return self.centerline.length

    def extent(self, s):
        """(umin, umax) of the aperture at trace position s."""
        if self.lower is not None:
            return self.lower(s), self.upper(s)
        return self.profile.extent(s)

    def bounds(self):
        """(xmin, xmax, ymin, ymax) of the aperture including its width."""
        s, _, _ = self.centerline.sample(1.0)
        lo, hi = self.extent(s)
        x1, y1 = self.to_pixel(s, lo)
        x2, y2 = self.to_pixel(s, hi)
        x = np.concatenate([x1, x2])
        y = np.concatenate([y1, y2])
        return x.min(), x.max(), y.min(), y.max()

    # --- coordinate map ---------------------------------------------------
    def direction(self, s):
        """Unit vector (dx, dy) along the line of constant wavelength at s."""
        nx, ny = self.centerline.normal(s)
        if self.tilt is None:
            return nx, ny
        tx, ty = self.centerline.tangent(s)
        th = self.tilt(s)
        c, sn = np.cos(th), np.sin(th)
        return c*nx + sn*tx, c*ny + sn*ty

    def to_pixel(self, s, u):
        """Trace coordinates (s, u) -> pixel coordinates (x, y)."""
        s = np.asarray(s, float)
        u = np.asarray(u, float)
        cx, cy = self.centerline(s)
        dx, dy = self.direction(s)
        return cx + u*dx, cy + u*dy

    def to_trace(self, x, y, maxiter=30, tol=1e-8):
        """Pixel coordinates (x, y) -> trace coordinates (s, u)."""
        s, u = self.centerline.project(x, y)
        if self.tilt is None or s.size == 0:
            return s, u
        shape = s.shape
        px = np.broadcast_to(np.asarray(x, float), shape).ravel()
        py = np.broadcast_to(np.asarray(y, float), shape).ravel()
        s = s.ravel().copy()
        L = self.length

        def g(sv):
            cx, cy = self.centerline(sv)
            dx, dy = self.direction(sv)
            return dx*(py-cy) - dy*(px-cx)

        h = 1e-3
        for it in range(maxiter):
            gv = g(s)
            gp = (g(s+h) - g(s-h))/(2*h)
            gp = np.where(np.abs(gp) > 1e-12, gp, 1.0)
            step = np.clip(-gv/gp, -2.0, 2.0)
            s = np.clip(s+step, -10.0, L+10.0)
            if np.max(np.abs(step)) < tol:
                break
        cx, cy = self.centerline(s)
        dx, dy = self.direction(s)
        u = (px-cx)*dx + (py-cy)*dy
        return s.reshape(shape), u.reshape(shape)

    def to_spectral(self, x, y):
        """Pixel coordinates -> (wavelength, u).  Needs a wavelength solution."""
        if self.wavelength is None:
            raise ValueError('this aperture has no wavelength solution; use to_trace()')
        s, u = self.to_trace(x, y)
        return self.wavelength(s), u

    def wave_to_s(self, wave):
        """Invert the wavelength solution: wavelength -> s."""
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
        """(wavelength, u) -> pixel coordinates (x, y)."""
        return self.to_pixel(self.wave_to_s(wave), u)

    def jacobian(self, s, u, h=1e-3):
        """``|d(x,y)/d(s,u)|``: pixel area per unit s per unit u."""
        s = np.asarray(s, float)
        u = np.asarray(u, float)
        x1, y1 = self.to_pixel(s+h, u)
        x0, y0 = self.to_pixel(s-h, u)
        dxs, dys = (x1-x0)/(2*h), (y1-y0)/(2*h)
        dxu, dyu = self.direction(s)
        return np.abs(dxs*dyu - dys*dxu)

    # --- footprints -------------------------------------------------------
    def footprint(self, shape, pad=0.0, endpad=0.0):
        """Pixels whose centres lie inside the aperture.

        Parameters
        ----------
        shape : tuple
           Image shape (ny, nx).
        pad : float
           Extra margin in u, in pixels, on both sides.
        endpad : float
           Extra margin in s, in pixels, beyond both ends.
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
        flat = np.unique(iy[good]*nx + ix[good])
        iy, ix = np.divmod(flat, nx)
        sp, up = self.to_trace(ix.astype(float), iy.astype(float))
        lo, hi = self.extent(np.clip(sp, 0, self.length))
        keep = (sp >= -endpad) & (sp <= self.length+endpad) & (up >= lo-pad) & (up <= hi+pad)
        return Footprint(iy[keep], ix[keep], sp[keep], up[keep], shape)

    def mask(self, shape, pad=0.0):
        return self.footprint(shape, pad=pad).mask()

    def overlap(self, other, shape, pad=0.0):
        """Number of pixels shared with another aperture."""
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
        return _copy.deepcopy(self)

    def to_dict(self):
        def fd(f):
            return None if f is None else f.to_dict()
        return {'class': self.__class__.__name__, 'kind': self.kind, 'id': self.id,
                'centerline': self.centerline.to_dict(),
                'profile': self.profile.to_dict(),
                'lower': fd(self.lower), 'upper': fd(self.upper),
                'tilt': fd(self.tilt), 'wavelength': fd(self.wavelength),
                'illumination': fd(self.illumination), 'meta': self.meta}

    @classmethod
    def from_dict(cls, d):
        def ff(v):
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
        xmin, xmax, ymin, ymax = self.centerline.bounds()
        return '{}(id={!r}, kind={!r}, length={:.1f}, x=[{:.1f},{:.1f}], y=[{:.1f},{:.1f}], {!r})'.format(
            self.__class__.__name__, self.id, self.kind, self.length,
            xmin, xmax, ymin, ymax, self.profile)


class Trace(Aperture):
    """The narrow case of an Aperture: a fibre or point-source trace.

    Same as Aperture but with a Gaussian profile of width `sigma` by default
    and no hard edges.
    """

    def __init__(self, centerline, sigma=1.0, profile=None, tilt=None,
                 wavelength=None, kind='trace', id=None, meta=None, nsigma=4.0):
        if profile is None:
            profile = GaussianProfile(sigma, nsigma=nsigma)
        super().__init__(centerline, profile=profile, tilt=tilt,
                         wavelength=wavelength, kind=kind, id=id, meta=meta)

    @property
    def sigma(self):
        """The Gaussian sigma as a SmoothFunction of s (Gaussian profiles only)."""
        return getattr(self.profile, 'sigma', None)

    @classmethod
    def from_poly(cls, coef, xmin, xmax, sigma=1.0, axis='x', **kwargs):
        """Trace y = polyval(coef, x) (or x = polyval(coef, y) with axis='y')."""
        return cls(Centerline.from_poly(coef, xmin, xmax, axis=axis), sigma=sigma, **kwargs)

    @classmethod
    def from_tracefinder(cls, tr, id=None):
        """Convert one entry of the list returned by prismatic.trace.trace().

        Uses the polynomial centre (tcoef) and Gaussian width (sigcoef) fits,
        both functions of x, over xmin..xmax.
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
