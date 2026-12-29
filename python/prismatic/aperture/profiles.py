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
    """Base class for profiles across an aperture.

    Subclasses define ``__call__``, `integrate`, `extent` and `to_dict`, and
    set the class attribute `name`, which `profile_from_dict` uses to pick
    the class.

    Attributes
    ----------
    name : str
       Name of the profile type, written by `to_dict`.
    """

    name = 'profile'

    def __call__(self, u, s):
        """Profile value P(u; s).

        Parameters
        ----------
        u : float or array_like
           Offset across the aperture, in pixels.
        s : float or array_like
           Position along the trace.

        Returns
        -------
        ndarray
           The profile value (per pixel of u).

        Raises
        ------
        NotImplementedError
           Always, in the base class.
        """
        raise NotImplementedError

    def integrate(self, u0, u1, s):
        """Integral of P from u0 to u1 (numerical default, Simpson's rule).

        Simpson's rule is applied once over the whole interval, using P at
        u0, the midpoint and u1.

        Parameters
        ----------
        u0, u1 : float or array_like
           Lower and upper limits in u.
        s : float or array_like
           Position along the trace.

        Returns
        -------
        ndarray
           The integral, broadcast over the inputs.
        """
        u0, u1, s = np.broadcast_arrays(np.asarray(u0, float), np.asarray(u1, float),
                                        np.asarray(s, float))
        um = 0.5*(u0+u1)
        return (u1-u0)/6*(self(u0, s) + 4*self(um, s) + self(u1, s))

    def extent(self, s):
        """Range (umin, umax) outside which the profile is negligible.

        Parameters
        ----------
        s : float or array_like
           Position along the trace.

        Returns
        -------
        umin, umax : ndarray
           Lower and upper limits in u.

        Raises
        ------
        NotImplementedError
           Always, in the base class.
        """
        raise NotImplementedError

    def to_dict(self):
        """Plain dictionary describing the profile.

        Returns
        -------
        dict
           Dictionary that `profile_from_dict` can read back.

        Raises
        ------
        NotImplementedError
           Always, in the base class.
        """
        raise NotImplementedError

    def __repr__(self):
        """Short description of the profile.

        Returns
        -------
        str
           The class name.
        """
        return self.__class__.__name__ + '()'


class GaussianProfile(Profile):
    """Gaussian profile with width sigma(s) and center offset center(s).

    Parameters
    ----------
    sigma : float or SmoothFunction, optional
       Gaussian sigma in pixels.  Default is 1.0.
    center : float or SmoothFunction, optional
       Offset of the profile center from the centerline.  Default is 0.
    nsigma : float, optional
       Half-width of the extent, in sigmas.  Default is 4.0.

    Attributes
    ----------
    sigma, center : SmoothFunction
       Width and center offset as functions of s.
    nsigma : float
       Half-width of the extent, in sigmas.
    """

    name = 'gaussian'

    def __init__(self, sigma=1.0, center=0.0, nsigma=4.0):
        """Initialize the profile.

        Parameters
        ----------
        sigma, center, nsigma
           See :class:`GaussianProfile`.
        """
        self.sigma = as_function(sigma)
        self.center = as_function(center)
        self.nsigma = float(nsigma)

    def __call__(self, u, s):
        """Normalized Gaussian value at offset u and trace position s.

        Parameters
        ----------
        u : float or array_like
           Offset across the aperture, in pixels.
        s : float or array_like
           Position along the trace.

        Returns
        -------
        ndarray
           P(u; s), with unit integral over u.
        """
        sig = self.sigma(s)
        return np.exp(-0.5*((u-self.center(s))/sig)**2)/(_SQRT2PI*sig)

    def integrate(self, u0, u1, s):
        """Exact integral of the Gaussian from u0 to u1 (error function).

        Parameters
        ----------
        u0, u1 : float or array_like
           Lower and upper limits in u.
        s : float or array_like
           Position along the trace.

        Returns
        -------
        ndarray
           Fraction of the light between u0 and u1.
        """
        sig = self.sigma(s)*_SQRT2
        c = self.center(s)
        return 0.5*(erf((u1-c)/sig) - erf((u0-c)/sig))

    def extent(self, s):
        """Range center(s) -/+ nsigma*sigma(s).

        Parameters
        ----------
        s : float or array_like
           Position along the trace.

        Returns
        -------
        umin, umax : float or ndarray
           Lower and upper limits in u.
        """
        hw = self.nsigma*self.sigma(s)
        c = self.center(s)
        return c-hw, c+hw

    def to_dict(self):
        """Plain dictionary describing the profile.

        Returns
        -------
        dict
           Keys 'name', 'sigma', 'center' (as SmoothFunction dicts) and
           'nsigma'.
        """
        return {'name': self.name, 'sigma': self.sigma.to_dict(),
                'center': self.center.to_dict(), 'nsigma': self.nsigma}

    def __repr__(self):
        """Short description of the profile.

        Returns
        -------
        str
           The class name and sigma.
        """
        return 'GaussianProfile(sigma={!r})'.format(self.sigma)


class BoxcarProfile(Profile):
    """Flat profile between lower(s) and upper(s), e.g. a uniformly lit slit.

    Parameters
    ----------
    lower : float or SmoothFunction, optional
       Lower edge in u.  Default is -1.0.
    upper : float or SmoothFunction, optional
       Upper edge in u.  Default is 1.0.

    Attributes
    ----------
    lower, upper : SmoothFunction
       The edges as functions of s.
    """

    name = 'boxcar'

    def __init__(self, lower=-1.0, upper=1.0):
        """Initialize the profile.

        Parameters
        ----------
        lower, upper
           See :class:`BoxcarProfile`.
        """
        self.lower = as_function(lower)
        self.upper = as_function(upper)

    def __call__(self, u, s):
        """Profile value: 1/(upper-lower) between the edges, 0 outside.

        Parameters
        ----------
        u : float or array_like
           Offset across the aperture, in pixels.
        s : float or array_like
           Position along the trace.

        Returns
        -------
        ndarray
           P(u; s).
        """
        lo, hi = self.lower(s), self.upper(s)
        return np.where((u >= lo) & (u <= hi), 1.0/(hi-lo), 0.0)

    def integrate(self, u0, u1, s):
        """Exact integral from u0 to u1.

        Parameters
        ----------
        u0, u1 : float or array_like
           Lower and upper limits in u.
        s : float or array_like
           Position along the trace.

        Returns
        -------
        ndarray
           Fraction of the light between u0 and u1.
        """
        lo, hi = self.lower(s), self.upper(s)
        a = np.clip(u0, lo, hi)
        b = np.clip(u1, lo, hi)
        return (b-a)/(hi-lo)

    def extent(self, s):
        """The edges (lower(s), upper(s)).

        Parameters
        ----------
        s : float or array_like
           Position along the trace.

        Returns
        -------
        umin, umax : float or ndarray
           Lower and upper edges in u.
        """
        return self.lower(s), self.upper(s)

    def to_dict(self):
        """Plain dictionary describing the profile.

        Returns
        -------
        dict
           Keys 'name', 'lower' and 'upper' (as SmoothFunction dicts).
        """
        return {'name': self.name, 'lower': self.lower.to_dict(),
                'upper': self.upper.to_dict()}

    def __repr__(self):
        """Short description of the profile.

        Returns
        -------
        str
           The class name and edges.
        """
        return 'BoxcarProfile(lower={!r}, upper={!r})'.format(self.lower, self.upper)


class EmpiricalProfile(Profile):
    """Tabulated profile: values on a u grid at a few nodes in s.

    Between s nodes the profile is interpolated linearly; in u it is
    piecewise linear.  Each node is normalized to unit integral.  Outside
    the s nodes the nearest node is used; outside the u grid the profile
    is 0.

    Parameters
    ----------
    u : array_like, shape (nu,)
       Increasing grid of offsets across the aperture.
    snodes : array_like, shape (ns,)
       Increasing positions along the trace (a single node is allowed).
    values : array_like, shape (ns, nu)
       Profile values (any normalization).

    Attributes
    ----------
    u : ndarray, shape (nu,)
       The u grid.
    snodes : ndarray, shape (ns,)
       The s nodes.
    values : ndarray, shape (ns, nu)
       Profile values, normalized to unit (trapezoid) integral at each node.
    cdf : ndarray, shape (ns, nu)
       Cumulative integral of `values` over u, starting at 0.

    Raises
    ------
    ValueError
       If `values` does not have shape (len(snodes), len(u)).
    """

    name = 'empirical'

    def __init__(self, u, snodes, values):
        """Initialize the profile.

        Parameters
        ----------
        u, snodes, values
           See :class:`EmpiricalProfile`.
        """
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
        """Interpolate a table in u, then linearly between s nodes.

        Parameters
        ----------
        table : ndarray, shape (ns, nu)
           Values on the u grid at each s node (`values` or `cdf`).
        u : float or array_like
           Offsets across the aperture.  Values beyond the grid take the
           end values (``np.interp``).
        s : float or array_like
           Positions along the trace.  Values beyond the nodes take the
           nearest node.

        Returns
        -------
        ndarray
           Interpolated values, with the broadcast shape of `u` and `s`.
        """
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
        """Interpolated profile value, 0 outside the u grid.

        Parameters
        ----------
        u : float or array_like
           Offset across the aperture, in pixels.
        s : float or array_like
           Position along the trace.

        Returns
        -------
        ndarray
           P(u; s).
        """
        u = np.asarray(u, float)
        inside = (u >= self.u[0]) & (u <= self.u[-1])
        return np.where(inside, self._mix(self.values, u, s), 0.0)

    def integrate(self, u0, u1, s):
        """Integral from u0 to u1, from the interpolated cumulative integral.

        Parameters
        ----------
        u0, u1 : float or array_like
           Lower and upper limits in u.
        s : float or array_like
           Position along the trace.

        Returns
        -------
        ndarray
           Fraction of the light between u0 and u1.
        """
        return self._mix(self.cdf, u1, s) - self._mix(self.cdf, u0, s)

    def extent(self, s):
        """The ends of the u grid, the same at every s.

        Parameters
        ----------
        s : float or array_like
           Position along the trace.

        Returns
        -------
        umin, umax : ndarray
           ``u[0]`` and ``u[-1]``, with the shape of `s`.
        """
        s = np.asarray(s, float)
        return np.full(s.shape, self.u[0]), np.full(s.shape, self.u[-1])

    def to_dict(self):
        """Plain dictionary describing the profile.

        Returns
        -------
        dict
           Keys 'name', 'u', 'snodes' and 'values' (normalized), as lists.
        """
        return {'name': self.name, 'u': self.u.tolist(),
                'snodes': self.snodes.tolist(), 'values': self.values.tolist()}

    def __repr__(self):
        """Short description of the profile.

        Returns
        -------
        str
           The class name and grid sizes.
        """
        return 'EmpiricalProfile(nu={:d}, ns={:d})'.format(self.u.size, self.snodes.size)


_PROFILES = {c.name: c for c in [GaussianProfile, BoxcarProfile, EmpiricalProfile]}


def profile_from_dict(d):
    """Rebuild a profile written by `Profile.to_dict`.

    Parameters
    ----------
    d : dict or None
       Dictionary with a 'name' key ('gaussian', 'boxcar' or 'empirical')
       and the constructor arguments.  Nested dicts are read as
       SmoothFunction dicts (except for the empirical profile).

    Returns
    -------
    Profile or None
       The rebuilt profile, or None if `d` is None.

    Raises
    ------
    KeyError
       If the name is not a known profile type.
    """
    if d is None:
        return None
    d = dict(d)
    cls = _PROFILES[d.pop('name')]
    if cls is EmpiricalProfile:
        return cls(**d)
    return cls(**{k: (SmoothFunction.from_dict(v) if isinstance(v, dict) else v)
                  for k, v in d.items()})
