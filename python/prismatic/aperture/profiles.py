"""Cross-aperture profiles P(u; s).

Every profile is normalized so that the integral over u is 1 at each s.
`integrate(u0, u1, s)` gives the fraction of the light between u0 and u1,
and `extent(s)` gives the range (umin, umax) outside which the profile is
negligible (used for footprints).
"""

import numpy as np
from scipy.special import erf
from scipy.integrate import cumulative_trapezoid

from .functions import SmoothFunction, as_function

__all__ = ['Profile', 'GaussianProfile', 'BoxcarProfile', 'EmpiricalProfile',
           'profile_from_dict']

_SQRT2 = np.sqrt(2.0)
_SQRT2PI = np.sqrt(2*np.pi)


class Profile:
    """Base class.  Subclasses define __call__, integrate, extent, to_dict."""

    name = 'profile'

    def __call__(self, u, s):
        raise NotImplementedError

    def integrate(self, u0, u1, s):
        """Integral of P from u0 to u1 (numerical default, Simpson's rule)."""
        u0, u1, s = np.broadcast_arrays(np.asarray(u0, float), np.asarray(u1, float),
                                        np.asarray(s, float))
        um = 0.5*(u0+u1)
        return (u1-u0)/6*(self(u0, s) + 4*self(um, s) + self(u1, s))

    def extent(self, s):
        raise NotImplementedError

    def to_dict(self):
        raise NotImplementedError

    def __repr__(self):
        return self.__class__.__name__ + '()'


class GaussianProfile(Profile):
    """Gaussian profile with width sigma(s) and centre offset center(s).

    Parameters
    ----------
    sigma : float or SmoothFunction
       Gaussian sigma in pixels.
    center : float or SmoothFunction
       Offset of the profile centre from the centreline (default 0).
    nsigma : float
       Half-width of the extent, in sigmas.
    """

    name = 'gaussian'

    def __init__(self, sigma=1.0, center=0.0, nsigma=4.0):
        self.sigma = as_function(sigma)
        self.center = as_function(center)
        self.nsigma = float(nsigma)

    def __call__(self, u, s):
        sig = self.sigma(s)
        return np.exp(-0.5*((u-self.center(s))/sig)**2)/(_SQRT2PI*sig)

    def integrate(self, u0, u1, s):
        sig = self.sigma(s)*_SQRT2
        c = self.center(s)
        return 0.5*(erf((u1-c)/sig) - erf((u0-c)/sig))

    def extent(self, s):
        hw = self.nsigma*self.sigma(s)
        c = self.center(s)
        return c-hw, c+hw

    def to_dict(self):
        return {'name': self.name, 'sigma': self.sigma.to_dict(),
                'center': self.center.to_dict(), 'nsigma': self.nsigma}

    def __repr__(self):
        return 'GaussianProfile(sigma={!r})'.format(self.sigma)


class BoxcarProfile(Profile):
    """Flat profile between lower(s) and upper(s), e.g. a uniformly lit slit."""

    name = 'boxcar'

    def __init__(self, lower=-1.0, upper=1.0):
        self.lower = as_function(lower)
        self.upper = as_function(upper)

    def __call__(self, u, s):
        lo, hi = self.lower(s), self.upper(s)
        return np.where((u >= lo) & (u <= hi), 1.0/(hi-lo), 0.0)

    def integrate(self, u0, u1, s):
        lo, hi = self.lower(s), self.upper(s)
        a = np.clip(u0, lo, hi)
        b = np.clip(u1, lo, hi)
        return (b-a)/(hi-lo)

    def extent(self, s):
        return self.lower(s), self.upper(s)

    def to_dict(self):
        return {'name': self.name, 'lower': self.lower.to_dict(),
                'upper': self.upper.to_dict()}

    def __repr__(self):
        return 'BoxcarProfile(lower={!r}, upper={!r})'.format(self.lower, self.upper)


class EmpiricalProfile(Profile):
    """Tabulated profile: values on a u grid at a few nodes in s.

    Between s nodes the profile is interpolated linearly; in u it is
    piecewise linear.  Each node is normalized to unit integral.

    Parameters
    ----------
    u : array, shape (nu,)
       Increasing grid of offsets across the aperture.
    snodes : array, shape (ns,)
       Increasing positions along the trace (a single node is allowed).
    values : array, shape (ns, nu)
       Profile values (any normalization).
    """

    name = 'empirical'

    def __init__(self, u, snodes, values):
        self.u = np.asarray(u, float)
        self.snodes = np.atleast_1d(np.asarray(snodes, float))
        values = np.atleast_2d(np.asarray(values, float))
        if values.shape != (self.snodes.size, self.u.size):
            raise ValueError('values must have shape (len(snodes), len(u))')
        norm = np.trapezoid(values, self.u, axis=1) if hasattr(np, 'trapezoid') \
            else np.trapz(values, self.u, axis=1)
        self.values = values/norm[:, None]
        self.cdf = cumulative_trapezoid(self.values, self.u, axis=1, initial=0.0)

    def _mix(self, table, u, s):
        u, s = np.broadcast_arrays(np.asarray(u, float), np.asarray(s, float))
        rows = np.array([np.interp(u, self.u, t) for t in table])  # (ns, ...)
        if self.snodes.size == 1:
            return rows[0]
        i = np.clip(np.searchsorted(self.snodes, s)-1, 0, self.snodes.size-2)
        w = np.clip((s-self.snodes[i])/(self.snodes[i+1]-self.snodes[i]), 0, 1)
        lo = np.take_along_axis(rows, i[None, ...], 0)[0]
        hi = np.take_along_axis(rows, (i+1)[None, ...], 0)[0]
        return (1-w)*lo + w*hi

    def __call__(self, u, s):
        u = np.asarray(u, float)
        inside = (u >= self.u[0]) & (u <= self.u[-1])
        return np.where(inside, self._mix(self.values, u, s), 0.0)

    def integrate(self, u0, u1, s):
        return self._mix(self.cdf, u1, s) - self._mix(self.cdf, u0, s)

    def extent(self, s):
        s = np.asarray(s, float)
        return np.full(s.shape, self.u[0]), np.full(s.shape, self.u[-1])

    def to_dict(self):
        return {'name': self.name, 'u': self.u.tolist(),
                'snodes': self.snodes.tolist(), 'values': self.values.tolist()}

    def __repr__(self):
        return 'EmpiricalProfile(nu={:d}, ns={:d})'.format(self.u.size, self.snodes.size)


_PROFILES = {c.name: c for c in [GaussianProfile, BoxcarProfile, EmpiricalProfile]}


def profile_from_dict(d):
    """Rebuild a profile written by `Profile.to_dict`."""
    if d is None:
        return None
    d = dict(d)
    cls = _PROFILES[d.pop('name')]
    if cls is EmpiricalProfile:
        return cls(**d)
    return cls(**{k: (SmoothFunction.from_dict(v) if isinstance(v, dict) else v)
                  for k, v in d.items()})
