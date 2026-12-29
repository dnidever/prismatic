"""The centreline of an aperture: a curve parameterized by arc length.

Nothing here assumes the trace runs along x, along y, or is single-valued in
either.  The curve is a cubic B-spline (x(s), y(s)) in the distance s along
the curve, so ``|dC/ds| = 1`` to within a small tolerance.  Polynomial traces
y = p(x) or x = p(y) are built as special cases by sampling the polynomial.

Pixel convention used throughout Prismatic: pixel image[iy, ix] has its centre
at (x, y) = (ix, iy).
"""

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline, make_lsq_spline
from scipy.integrate import cumulative_trapezoid
from scipy.spatial import cKDTree

__all__ = ['Centerline']


def _clean_points(x, y):
    """Drop non-finite points and consecutive duplicates."""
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
    knots : array
       B-spline knot vector, in units of arc length.
    coef : array, shape (n, 2)
       B-spline coefficients for x and y.
    k : int
       Spline degree.
    """

    def __init__(self, knots, coef, k=3):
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
        x, y : arrays
           Points along the curve, in order.
        weights : array, optional
           Weights for a least-squares fit (only used with nknots).
        nknots : int, optional
           If given, fit a smoothing least-squares spline with this many
           uniform interior knots (use this for noisy traced centres).
           Otherwise the curve passes through every point.
        tol : float
           Accuracy, in pixels, of the arc-length reparameterization.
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
        """Curve from a parametric function func(t) -> (x, y), t0 <= t <= t1."""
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
        `coef` is in numpy.polyval order (highest power first).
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
        """Straight segment from (x0, y0) to (x1, y1)."""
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
        """Position (x, y) at arc length s."""
        p = self._spl(np.asarray(s, float))
        return p[..., 0], p[..., 1]

    def tangent(self, s):
        """Unit tangent (tx, ty), pointing towards increasing s."""
        d = self._d1(np.asarray(s, float))
        n = np.hypot(d[..., 0], d[..., 1])
        return d[..., 0]/n, d[..., 1]/n

    def normal(self, s):
        """Unit normal (nx, ny): the tangent turned 90 degrees anticlockwise.

        For a trace running towards +x the normal points towards +y, so u
        (the offset across the aperture) increases with y.
        """
        tx, ty = self.tangent(s)
        return -ty, tx

    def curvature(self, s):
        """Signed curvature (1/pixels); positive turns anticlockwise."""
        s = np.asarray(s, float)
        d1, d2 = self._d1(s), self._d2(s)
        num = d1[..., 0]*d2[..., 1] - d1[..., 1]*d2[..., 0]
        return num/np.hypot(d1[..., 0], d1[..., 1])**3

    def sample(self, step=1.0):
        """Points every `step` pixels along the curve: (s, x, y)."""
        n = max(int(np.ceil(self.length/step))+1, 2)
        s = np.linspace(0, self.length, n)
        x, y = self(s)
        return s, x, y

    def bounds(self):
        """(xmin, xmax, ymin, ymax) of the curve."""
        s, x, y = self.sample(0.5)
        return x.min(), x.max(), y.min(), y.max()

    def project(self, x, y, maxiter=30, tol=1e-8):
        """Closest point on the curve: returns (s, u).

        u is the signed distance along the normal.  For points beyond an end
        of the curve, s is extended linearly along the end tangent, so it is
        < 0 or > length; s therefore tells whether a point lies off the ends.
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
        for it in range(maxiter):
            c = self._spl(s)
            d1 = self._d1(s)
            d2 = self._d2(s)
            rx, ry = px-c[:, 0], py-c[:, 1]
            f = rx*d1[:, 0] + ry*d1[:, 1]
            fp = -(d1[:, 0]**2 + d1[:, 1]**2) + rx*d2[:, 0] + ry*d2[:, 1]
            fp = np.where(fp < -1e-12, fp, -1.0)
            step = np.clip(-f/fp, -2.0, 2.0)
            snew = np.clip(s+step, 0.0, L)
            done = np.max(np.abs(snew-s)) < tol
            s = snew
            if done:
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
        return {'knots': self._spl.t.tolist(), 'coef': self._spl.c.tolist(),
                'k': int(self._spl.k)}

    @classmethod
    def from_dict(cls, d):
        return cls(d['knots'], d['coef'], d.get('k', 3))

    def __repr__(self):
        x0, y0 = self(0.0)
        x1, y1 = self(self.length)
        return 'Centerline(length={:.2f}, ({:.2f},{:.2f}) -> ({:.2f},{:.2f}))'.format(
            self.length, float(x0), float(y0), float(x1), float(y1))
