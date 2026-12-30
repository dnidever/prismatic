"""The centerline of an aperture: a curve parameterized by arc length.

Nothing here assumes the trace runs along x, along y, or is single-valued in
either.  The curve is a cubic B-spline (x(s), y(s)) in the distance s along
the curve, so ``|dC/ds| = 1`` to within a small tolerance.  Polynomial traces
y = p(x) or x = p(y) are built as special cases by sampling the polynomial.

Pixel convention used throughout Prismatic: pixel image[iy, ix] has its center
at (x, y) = (ix, iy).
"""

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline, make_lsq_spline
from scipy.integrate import cumulative_trapezoid
from scipy.spatial import cKDTree

__all__ = ['Centerline']


def _clean_points(x, y):
    """Drop non-finite points and consecutive duplicates.

    Parameters
    ----------
    x, y : array_like
       Point coordinates (flattened).

    Returns
    -------
    x, y : ndarray
       The remaining points, in the original order.  Points closer than
       1e-9 pixels to the previous point are dropped.
    """
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if x.size > 1:
        keep = np.concatenate([[True], np.hypot(np.diff(x), np.diff(y)) > 1e-9])
        x, y = x[keep], y[keep]
    return x, y


class Centerline:
    """A curve C(s) = (x(s), y(s)) with s the arc length, 0 <= s <= length.

    Build one with `from_points`, `from_poly`, `from_function` or `line`.

    Parameters
    ----------
    knots : array_like
       B-spline knot vector, in units of arc length.  The curve starts at
       ``knots[k]``, which must be 0.
    coef : array_like, shape (n, 2)
       B-spline coefficients for x and y.
    k : int, optional
       Spline degree.  Default is 3.

    Attributes
    ----------
    length : float
       Total arc length, ``knots[-k-1]``.

    Raises
    ------
    ValueError
       If the arc length does not start at s=0.

    Notes
    -----
    The constructor does not check that the spline is really parameterized
    by arc length; the class methods take care of that.  The spline
    extrapolates beyond 0 and `length`.
    """

    def __init__(self, knots, coef, k=3):
        """Initialize the curve.

        Parameters
        ----------
        knots, coef, k
           See :class:`Centerline`.
        """
        self._spl = BSpline(np.asarray(knots, float), np.asarray(coef, float),
                            int(k), extrapolate=True)
        self._d1 = self._spl.derivative(1)
        self._d2 = self._spl.derivative(2)
        k = self._spl.k
        if abs(self._spl.t[k]) > 1e-9:
            raise ValueError('arc length must start at s=0')
        self.length = float(self._spl.t[-k-1])
        self._tree = None
        self._tree_s = None

    # --- constructors -----------------------------------------------------
    @classmethod
    def from_points(cls, x, y, weights=None, nknots=None, tol=1e-5):
        """Curve through (or fitted to) points ordered along the trace.

        Parameters
        ----------
        x, y : array_like
           Points along the curve, in order.  Non-finite points and
           consecutive duplicates are dropped.
        weights : array_like, optional
           Weights for a least-squares fit (only used with nknots).
        nknots : int, optional
           If given, fit a smoothing least-squares spline with this many
           uniform interior knots (use this for noisy traced centers).
           Otherwise the curve passes through every point.
        tol : float, optional
           Accuracy, in pixels, of the arc-length reparameterization.
           Default is 1e-5.

        Returns
        -------
        Centerline
           The curve, parameterized by arc length.

        Raises
        ------
        ValueError
           If fewer than two distinct points remain.
        """
        x, y = _clean_points(x, y)
        if x.size < 2:
            raise ValueError('need at least two distinct points')
        pts = np.column_stack([x, y])
        t = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        if nknots is None:
            k = min(3, x.size-1)
            spl = make_interp_spline(t, pts, k=k)
        else:
            k = 3
            interior = np.linspace(0, t[-1], int(nknots)+2)[1:-1]
            knots = np.concatenate([[0.0]*(k+1), interior, [t[-1]]*(k+1)])
            spl = make_lsq_spline(t, pts, knots, k=k, w=weights)
        return cls._from_parametric(spl, 0.0, t[-1], tol=tol)

    @classmethod
    def from_function(cls, func, t0, t1, nsample=None, tol=1e-5):
        """Curve from a parametric function func(t) -> (x, y), t0 <= t <= t1.

        The function is sampled at `nsample` values of t, an interpolating
        cubic spline is put through the samples, and the result is
        reparameterized by arc length.

        Parameters
        ----------
        func : callable
           Function of an array t returning the arrays (x, y).
        t0, t1 : float
           Range of the parameter t.
        nsample : int, optional
           Number of samples in t.  Default is about two per pixel of curve
           length (estimated from 51 samples), clipped to 50..50000.
        tol : float, optional
           Accuracy, in pixels, of the arc-length reparameterization.
           Default is 1e-5.

        Returns
        -------
        Centerline
           The curve, parameterized by arc length.
        """
        if nsample is None:
            x0, y0 = func(np.linspace(t0, t1, 51))
            nsample = int(np.clip(2*np.sum(np.hypot(np.diff(x0), np.diff(y0))), 50, 50000))
        t = np.linspace(t0, t1, nsample)
        x, y = func(t)
        spl = make_interp_spline(t, np.column_stack([x, y]), k=3)
        return cls._from_parametric(spl, t0, t1, tol=tol)

    @classmethod
    def from_poly(cls, coef, vmin, vmax, axis='x', tol=1e-5):
        """Polynomial trace, the special case of the older code.

        axis='x': y = polyval(coef, x) for vmin <= x <= vmax.
        axis='y': x = polyval(coef, y) for vmin <= y <= vmax.

        Parameters
        ----------
        coef : array_like
           Polynomial coefficients in numpy.polyval order (highest power
           first).
        vmin, vmax : float
           Range of the independent coordinate.
        axis : {'x', 'y'}, optional
           The independent coordinate.  Default is 'x'.
        tol : float, optional
           Accuracy, in pixels, of the arc-length reparameterization.
           Default is 1e-5.

        Returns
        -------
        Centerline
           The curve, parameterized by arc length from the vmin end.

        Raises
        ------
        ValueError
           If `axis` is not 'x' or 'y'.
        """
        coef = np.asarray(coef, float)
        if axis == 'x':
            func = lambda t: (t, np.polyval(coef, t))
        elif axis == 'y':
            func = lambda t: (np.polyval(coef, t), t)
        else:
            raise ValueError("axis must be 'x' or 'y'")
        return cls.from_function(func, float(vmin), float(vmax), tol=tol)

    @classmethod
    def line(cls, x0, y0, x1, y1):
        """Straight segment from (x0, y0) to (x1, y1).

        Parameters
        ----------
        x0, y0 : float
           Start point (s=0).
        x1, y1 : float
           End point (s=length).

        Returns
        -------
        Centerline
           The segment, exactly linear in s.

        Raises
        ------
        ValueError
           If the two end points are the same.
        """
        L = float(np.hypot(x1-x0, y1-y0))
        if L <= 0:
            raise ValueError('the two end points are the same')
        # Cubic with equally spaced control points: exactly linear in s
        knots = [0.0]*4 + [L]*4
        f = np.linspace(0, 1, 4)[:, None]
        coef = (1-f)*np.array([x0, y0]) + f*np.array([x1, y1])
        return cls(knots, coef, k=3)

    @classmethod
    def _from_parametric(cls, spl, t0, t1, tol=1e-5):
        """Reparameterize a parametric spline C(t) by arc length.

        The curve is resampled at nodes equally spaced in arc length and an
        interpolating spline in s is put through them.  The node spacing is
        halved until the new curve is within tol/2 pixels of the original at
        five test points in every interval between nodes.

        Parameters
        ----------
        spl : scipy.interpolate.BSpline
           Spline C(t) with 2-column output (x, y).
        t0, t1 : float
           Range of the parameter t.
        tol : float, optional
           Accuracy in pixels.  Default is 1e-5.

        Returns
        -------
        Centerline
           The curve in arc length.

        Notes
        -----
        The arc length is computed by trapezoid integration of the speed on
        a fine grid in t.  The node spacing starts at min(8, length/4)
        pixels, and the loop also stops once there are more than 100000
        nodes, even if the tolerance is not met.
        """
        d1 = spl.derivative()
        nfine = int(np.clip(20*(t1-t0), 2000, 400000))
        tt = np.linspace(t0, t1, nfine)
        speed = np.hypot(*d1(tt).T)
        sfine = cumulative_trapezoid(speed, tt, initial=0.0)
        L = sfine[-1]
        spacing = min(8.0, L/4)
        while True:
            nnode = max(int(np.ceil(L/spacing))+1, 5)
            snode = np.linspace(0, L, nnode)
            pts = spl(np.interp(snode, sfine, tt))
            new = make_interp_spline(snode, pts, k=3)
            ds = np.diff(snode)
            stest = np.concatenate([snode[:-1]+f*ds for f in (0.15, 0.35, 0.5, 0.65, 0.85)])
            err = np.hypot(*(new(stest) - spl(np.interp(stest, sfine, tt))).T)
            if err.max() < 0.5*tol or nnode > 100000:
                break
            spacing /= 2
        return cls(new.t, new.c, new.k)

    # --- evaluation -------------------------------------------------------
    def __call__(self, s):
        """Position (x, y) at arc length s.

        Parameters
        ----------
        s : float or array_like
           Arc length.  Values outside [0, length] are extrapolated.

        Returns
        -------
        x, y : ndarray
           Coordinates, with the shape of `s`.
        """
        p = self._spl(np.asarray(s, float))
        return p[..., 0], p[..., 1]

    def tangent(self, s):
        """Unit tangent (tx, ty), pointing toward increasing s.

        Parameters
        ----------
        s : float or array_like
           Arc length.

        Returns
        -------
        tx, ty : ndarray
           Components of the unit tangent.
        """
        d = self._d1(np.asarray(s, float))
        n = np.hypot(d[..., 0], d[..., 1])
        return d[..., 0]/n, d[..., 1]/n

    def normal(self, s):
        """Unit normal (nx, ny): the tangent turned 90 degrees counterclockwise.

        For a trace running toward +x the normal points toward +y, so u
        (the offset across the aperture) increases with y.

        Parameters
        ----------
        s : float or array_like
           Arc length.

        Returns
        -------
        nx, ny : ndarray
           Components of the unit normal, (-ty, tx).
        """
        tx, ty = self.tangent(s)
        return -ty, tx

    def curvature(self, s):
        """Signed curvature (1/pixels); positive turns counterclockwise.

        Parameters
        ----------
        s : float or array_like
           Arc length.

        Returns
        -------
        ndarray
           Curvature ``(x' y'' - y' x'') / |C'|**3``.
        """
        s = np.asarray(s, float)
        d1, d2 = self._d1(s), self._d2(s)
        num = d1[..., 0]*d2[..., 1] - d1[..., 1]*d2[..., 0]
        return num/np.hypot(d1[..., 0], d1[..., 1])**3

    def sample(self, step=1.0):
        """Points every `step` pixels along the curve: (s, x, y).

        Parameters
        ----------
        step : float, optional
           Maximum spacing in arc length.  The points are spaced evenly from
           0 to `length`, so the actual spacing is at most `step`.
           Default is 1.0.

        Returns
        -------
        s, x, y : ndarray
           Arc lengths and positions of at least two points, including both
           ends.
        """
        n = max(int(np.ceil(self.length/step))+1, 2)
        s = np.linspace(0, self.length, n)
        x, y = self(s)
        return s, x, y

    def bounds(self):
        """(xmin, xmax, ymin, ymax) of the curve.

        Returns
        -------
        xmin, xmax, ymin, ymax : float
           Extremes of points sampled every 0.5 pixels along the curve.
        """
        s, x, y = self.sample(0.5)
        return x.min(), x.max(), y.min(), y.max()

    def project(self, x, y, maxiter=30, tol=1e-8):
        """Closest point on the curve: returns (s, u).

        u is the signed distance along the normal.  For points beyond an end
        of the curve, s is extended linearly along the end tangent, so it is
        < 0 or > length; s therefore tells whether a point lies off the ends.

        Parameters
        ----------
        x, y : float or array_like
           Pixel coordinates.  They are broadcast against each other.
        maxiter : int, optional
           Maximum number of Newton iterations.  Default is 30.
        tol : float, optional
           Convergence tolerance on the largest step in s.  Default is 1e-8.

        Returns
        -------
        s, u : ndarray
           Trace coordinates, with the broadcast shape of `x` and `y`.

        Notes
        -----
        The starting guess is the nearest of the points sampled every 0.5
        pixels (a KD-tree, built on the first call and cached).  Newton
        steps are limited to 2 pixels and s is kept within [0, length]
        during the iteration; each point stops iterating once its step is
        below `tol`.  For points off the ends, u is measured from
        the end point along the end normal.
        """
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        shape = np.broadcast(x, y).shape
        px = np.broadcast_to(x, shape).ravel()
        py = np.broadcast_to(y, shape).ravel()
        if px.size == 0:
            return np.zeros(shape), np.zeros(shape)
        if self._tree is None:
            self._tree_s, tx, ty = self.sample(0.5)
            self._tree = cKDTree(np.column_stack([tx, ty]))
        _, ind = self._tree.query(np.column_stack([px, py]))
        s = self._tree_s[ind].copy()
        L = self.length
        # Newton iterations on the points not yet converged only (most
        # converge in a few steps; iterating all of them until the slowest
        # one does was the main cost of building extraction matrices)
        act = np.arange(s.size)
        for it in range(maxiter):
            sa = s[act]
            c = self._spl(sa)
            d1 = self._d1(sa)
            d2 = self._d2(sa)
            rx, ry = px[act]-c[:, 0], py[act]-c[:, 1]
            f = rx*d1[:, 0] + ry*d1[:, 1]
            fp = -(d1[:, 0]**2 + d1[:, 1]**2) + rx*d2[:, 0] + ry*d2[:, 1]
            fp = np.where(fp < -1e-12, fp, -1.0)
            step = np.clip(-f/fp, -2.0, 2.0)
            snew = np.clip(sa+step, 0.0, L)
            moved = np.abs(snew-sa) >= tol
            s[act] = snew
            act = act[moved]
            if act.size == 0:
                break
        c = self._spl(s)
        tx, ty = self.tangent(s)
        rx, ry = px-c[:, 0], py-c[:, 1]
        u = -rx*ty + ry*tx
        along = rx*tx + ry*ty
        ends = (s <= 0.0) | (s >= L)
        s = np.where(ends, s+along, s)
        return s.reshape(shape), u.reshape(shape)

    # --- serialization ----------------------------------------------------
    def to_dict(self):
        """Plain dictionary describing the curve.

        Returns
        -------
        dict
           Keys 'knots', 'coef' (lists) and 'k'.
        """
        return {'knots': self._spl.t.tolist(), 'coef': self._spl.c.tolist(),
                'k': int(self._spl.k)}

    @classmethod
    def from_dict(cls, d):
        """Rebuild a curve written by `to_dict`.

        Parameters
        ----------
        d : dict
           Dictionary with keys 'knots', 'coef' and optionally 'k'
           (default 3).

        Returns
        -------
        Centerline
           The rebuilt curve.
        """
        return cls(d['knots'], d['coef'], d.get('k', 3))

    def __repr__(self):
        """Short description of the curve.

        Returns
        -------
        str
           The length and the two end points.
        """
        x0, y0 = self(0.0)
        x1, y1 = self(self.length)
        return 'Centerline(length={:.2f}, ({:.2f},{:.2f}) -> ({:.2f},{:.2f}))'.format(
            self.length, float(x0), float(y0), float(x1), float(y1))
