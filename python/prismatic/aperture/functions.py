"""Smooth one-dimensional functions used by apertures.

An aperture has several quantities that vary slowly along the trace: the
profile width, the slit edges, the tilt of the lines of constant wavelength,
and the wavelength itself.  `SmoothFunction` holds any of these as a
constant, a Chebyshev series, or a B-spline, and can be written to and read
back from a plain dictionary.
"""

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.interpolate import BSpline, make_lsq_spline

__all__ = ['SmoothFunction', 'as_function']


class SmoothFunction:
    """A smooth function f(s) of one variable.

    Use the constructors `constant`, `poly`, `spline` or `fit` rather than
    calling this directly.

    Parameters
    ----------
    kind : {'constant', 'poly', 'spline'}, optional
       'constant', 'poly' (Chebyshev series) or 'spline' (B-spline).
       Default is 'constant'.
    value : float, optional
       The value, for kind='constant'.  Default is 0.0.
    coef : array_like, optional
       Chebyshev coefficients (kind='poly') or B-spline coefficients
       (kind='spline').  Required for those kinds.
    domain : sequence of 2 floats, optional
       Domain of the Chebyshev series, mapped to [-1, 1].  Required for
       kind='poly'.
    knots : array_like, optional
       Full B-spline knot vector (kind='spline').  Required for that kind.
    k : int, optional
       B-spline degree (kind='spline').  Default is 3.

    Attributes
    ----------
    kind : str
       The kind of function.
    value : float
       The constant value (kind='constant' only).

    Raises
    ------
    ValueError
       If `kind` is unknown, or the coefficients, domain or knots that the
       kind needs are missing.

    Notes
    -----
    Splines are built with ``extrapolate=True``, so they are evaluated
    beyond the knot range as well.  Chebyshev series are also evaluated
    outside their domain.

    Examples
    --------
    >>> f = SmoothFunction.poly([1.0, 0.5], domain=[0, 100])
    >>> f(np.array([0.0, 100.0]))
    array([0.5, 1.5])
    """

    def __init__(self, kind='constant', value=0.0, coef=None, domain=None,
                 knots=None, k=3):
        """Initialize the function.

        Parameters
        ----------
        kind, value, coef, domain, knots, k
           See :class:`SmoothFunction`.
        """
        self.kind = kind
        if kind == 'constant':
            self.value = float(value)
        elif kind == 'poly':
            if coef is None or domain is None:
                raise ValueError('poly needs coef and domain')
            self._cheb = Chebyshev(np.asarray(coef, float), domain=domain)
        elif kind == 'spline':
            if coef is None or knots is None:
                raise ValueError('spline needs knots and coef')
            self._spl = BSpline(np.asarray(knots, float), np.asarray(coef, float),
                                int(k), extrapolate=True)
        else:
            raise ValueError('kind must be constant, poly or spline, not ' + str(kind))

    # --- constructors -----------------------------------------------------
    @classmethod
    def constant(cls, value):
        """Constant function.

        Parameters
        ----------
        value : float
           The constant value.

        Returns
        -------
        SmoothFunction
           A function of kind 'constant'.
        """
        return cls('constant', value=value)

    @classmethod
    def poly(cls, coef, domain):
        """Chebyshev series with the given coefficients on `domain`.

        Parameters
        ----------
        coef : array_like
           Chebyshev coefficients, lowest order first.
        domain : sequence of 2 floats
           Range of s that is mapped to [-1, 1].

        Returns
        -------
        SmoothFunction
           A function of kind 'poly'.
        """
        return cls('poly', coef=coef, domain=domain)

    @classmethod
    def spline(cls, knots, coef, k=3):
        """B-spline with the given knots and coefficients.

        Parameters
        ----------
        knots : array_like
           Full knot vector.
        coef : array_like
           B-spline coefficients.
        k : int, optional
           Spline degree.  Default is 3.

        Returns
        -------
        SmoothFunction
           A function of kind 'spline'.
        """
        return cls('spline', knots=knots, coef=coef, k=k)

    @classmethod
    def fit(cls, s, values, kind='poly', deg=3, weights=None, nknots=None,
            domain=None):
        """Least-squares fit to samples.

        Non-finite samples, and samples with non-finite or non-positive
        weights, are dropped before the fit.

        Parameters
        ----------
        s, values : array_like
           The samples: positions and function values.
        kind : {'poly', 'constant', 'spline'}, optional
           'constant' (weighted mean), 'poly' (Chebyshev series of degree
           `deg`) or 'spline' (cubic B-spline with `nknots` uniform interior
           knots).  Default is 'poly'.
        deg : int, optional
           Degree of the Chebyshev series (kind='poly').  It is reduced to
           the number of samples minus one if needed.  Default is 3.
        weights : array_like, optional
           Weights (1/sigma, as in numpy's polynomial fits).  The constant
           fit uses ``weights**2`` in the mean.
        nknots : int, optional
           Number of uniform interior knots (kind='spline').  Default is
           ``max(1, len(s)//20)``.
        domain : sequence of 2 floats, optional
           Range the function is defined over.  Default is the range of s.
           If the domain is empty (upper <= lower), a constant is fitted
           whatever `kind` is.

        Returns
        -------
        SmoothFunction
           The fitted function.

        Raises
        ------
        ValueError
           If there are no finite samples, or `kind` is unknown.
        """
        s = np.asarray(s, float)
        values = np.asarray(values, float)
        good = np.isfinite(s) & np.isfinite(values)
        if weights is not None:
            weights = np.asarray(weights, float)
            good &= np.isfinite(weights) & (weights > 0)
            weights = weights[good]
        s, values = s[good], values[good]
        if s.size == 0:
            raise ValueError('no finite samples to fit')
        if domain is None:
            domain = [s.min(), s.max()]
        if domain[1] <= domain[0]:
            kind = 'constant'
        if kind == 'constant':
            w = np.ones_like(values) if weights is None else weights**2
            return cls.constant(np.sum(w*values)/np.sum(w))
        if kind == 'poly':
            deg = int(min(deg, s.size-1))
            ch = Chebyshev.fit(s, values, deg, w=weights, domain=domain)
            return cls.poly(ch.coef, domain)
        if kind == 'spline':
            k = 3
            if nknots is None:
                nknots = max(1, s.size//20)
            interior = np.linspace(domain[0], domain[1], int(nknots)+2)[1:-1]
            t = np.concatenate([[domain[0]]*(k+1), interior, [domain[1]]*(k+1)])
            order = np.argsort(s)
            spl = make_lsq_spline(s[order], values[order], t, k=k,
                                  w=None if weights is None else weights[order])
            return cls.spline(spl.t, spl.c, k)
        raise ValueError('kind must be constant, poly or spline')

    # --- evaluation -------------------------------------------------------
    def __call__(self, s):
        """Evaluate the function.

        Parameters
        ----------
        s : float or array_like
           Positions to evaluate at.

        Returns
        -------
        float or ndarray
           f(s), with the shape of `s`.  A constant evaluated at a scalar
           returns a Python float.
        """
        s = np.asarray(s, float)
        if self.kind == 'constant':
            return np.full(s.shape, self.value) if s.ndim else self.value
        if self.kind == 'poly':
            return self._cheb(s)
        return self._spl(s)

    def derivative(self, s):
        """First derivative df/ds.

        Parameters
        ----------
        s : float or array_like
           Positions to evaluate at.

        Returns
        -------
        float or ndarray
           df/ds at `s`, with the shape of `s` (zero for a constant).
        """
        s = np.asarray(s, float)
        if self.kind == 'constant':
            return np.zeros(s.shape) if s.ndim else 0.0
        if self.kind == 'poly':
            return self._cheb.deriv()(s)
        return self._spl.derivative()(s)

    @property
    def is_zero(self):
        """True if this is the constant 0.

        Returns
        -------
        bool
           True only for kind='constant' with value 0.0.
        """
        return self.kind == 'constant' and self.value == 0.0

    # --- serialization ----------------------------------------------------
    def to_dict(self):
        """Plain dictionary describing the function.

        Returns
        -------
        dict
           JSON-serializable dictionary with a 'kind' key and the arguments
           needed to rebuild the function with `from_dict`.
        """
        if self.kind == 'constant':
            return {'kind': 'constant', 'value': self.value}
        if self.kind == 'poly':
            return {'kind': 'poly', 'coef': self._cheb.coef.tolist(),
                    'domain': [float(d) for d in self._cheb.domain]}
        return {'kind': 'spline', 'knots': self._spl.t.tolist(),
                'coef': self._spl.c.tolist(), 'k': int(self._spl.k)}

    @classmethod
    def from_dict(cls, d):
        """Rebuild a function written by `to_dict`.

        Parameters
        ----------
        d : dict
           Dictionary with a 'kind' key and the constructor arguments.

        Returns
        -------
        SmoothFunction
           The rebuilt function.
        """
        d = dict(d)
        kind = d.pop('kind')
        return cls(kind, **d)

    def __repr__(self):
        """Short description of the function.

        Returns
        -------
        str
           The kind and its main settings.
        """
        if self.kind == 'constant':
            return 'SmoothFunction(constant={:g})'.format(self.value)
        if self.kind == 'poly':
            return 'SmoothFunction(poly, deg={:d}, domain=[{:g},{:g}])'.format(
                self._cheb.degree(), *self._cheb.domain)
        return 'SmoothFunction(spline, ncoef={:d})'.format(len(self._spl.c))


def as_function(value):
    """Turn a number, a SmoothFunction or None into a SmoothFunction (or None).

    Parameters
    ----------
    value : None, float, dict or SmoothFunction
       None and SmoothFunction instances are returned unchanged; a dict is
       passed to `SmoothFunction.from_dict`; a scalar becomes a constant.

    Returns
    -------
    SmoothFunction or None
       The function, or None if `value` is None.

    Raises
    ------
    TypeError
       If `value` is none of the above (for example an array).
    """
    if value is None or isinstance(value, SmoothFunction):
        return value
    if isinstance(value, dict):
        return SmoothFunction.from_dict(value)
    if np.ndim(value) == 0:
        return SmoothFunction.constant(float(value))
    raise TypeError('cannot make a SmoothFunction from ' + repr(type(value)))
