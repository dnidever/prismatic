"""The fast code paths give the same answers as the direct ones they replace."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.special import erf

from prismatic.aperture import Centerline, Aperture, SmoothFunction
from prismatic.detector import cosmic_ray_mask
from prismatic.detector.basics import _median_candidates, local_median_at
from prismatic.extract.design import _box_shares, _trap_cdf, flux_component
from prismatic.extract.solve import aperture_groups
from prismatic.wavecal.lines import gauss_centroid, gauss_centroids, continuum


def _traces_image(seed=1):
    """Bright horizontal traces, noise and cosmic rays (300 x 400)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:300, :400]
    im = 1000*np.exp(-0.5*((y % 30 - 15)/2.0)**2) + rng.normal(0, 5, (300, 400))
    im[rng.integers(0, 300, 200), rng.integers(0, 400, 200)] += 3000
    return im, np.sqrt(25 + np.maximum(im, 0))


def test_median_screen_is_exact():
    im, err = _traces_image()
    med = median_filter(im, 5, mode='nearest')
    thresh = 6*err
    assert np.array_equal(_median_candidates(im, thresh), (im - med) > thresh)
    iy, ix = np.nonzero(np.ones(im.shape, bool))
    assert np.allclose(local_median_at(im, iy, ix, 5).reshape(im.shape), med)
    # the mask is the same with and without a precomputed median
    assert np.array_equal(cosmic_ray_mask(im, err), cosmic_ray_mask(im, err, median=med))


def test_box_shares_match_direct_cdf():
    rng = np.random.default_rng(2)
    edges = np.cumsum(np.concatenate([[0.0], rng.uniform(0.8, 1.3, 50)]))
    s = rng.uniform(-1, edges[-1]+1, 5000)
    sa, sb = rng.uniform(0, 0.2, 5000), rng.uniform(0, 0.2, 5000)
    k0 = np.searchsorted(edges, s, side='right')-1
    fprev, fmid, fnext = _box_shares(edges, k0, s, sa, sb)
    nsamp = edges.size-1
    for dk, got in ((-1, fprev), (0, fmid), (1, fnext)):
        kk = np.clip(k0+dk, 0, nsamp-1)
        ref = _trap_cdf(edges[kk+1]-s, sa, sb) - _trap_cdf(edges[kk]-s, sa, sb)
        ok = (k0+dk >= 0) & (k0+dk < nsamp)
        assert np.allclose(got[ok], ref[ok], atol=1e-12)


def test_batched_line_fits_match_single():
    rng = np.random.default_rng(3)
    n = 2048
    x = np.arange(n, dtype=float)
    cen = np.sort(np.concatenate([rng.uniform(-2, n+2, 110), [500, 503.0, 2, 2045]]))
    amp = 10**rng.uniform(1.5, 5, cen.size)
    sig = 1.3
    f = 50 + sum(a*0.5*(erf((x+0.5-c)/(np.sqrt(2)*sig)) - erf((x-0.5-c)/(np.sqrt(2)*sig)))
                 for a, c in zip(amp, cen))
    f = f + rng.normal(0, 1, n)*np.sqrt(f + 25)
    e = np.sqrt(np.maximum(f, 0) + 25)
    e[700:705] = np.inf
    q = f - continuum(f)
    i = np.arange(1, n-1)
    cand = i[(q[i] > q[i-1]) & (q[i] >= q[i+1]) & (q[i] > 5*e[i])]
    single = [gauss_centroid(q, e, c, 3.06) for c in cand]
    batch = gauss_centroids(q, e, cand, 3.06)
    assert len(batch) == len(single)
    for a, b in zip(single, batch):
        assert (a is None) == (b is None)
        if a is None:
            continue
        ea = np.sqrt(np.linalg.inv(a.jac.T @ a.jac)[1, 1])
        # centers agree far inside their errors
        assert abs(a.x[1]-b.x[1]) < 0.01*ea + 1e-6


def test_to_trace_start_guess_and_secant():
    cl = Centerline.from_poly([2e-5, 0.01, 35], 5, 295)
    ap = Aperture(cl, lower=-10, upper=10, tilt=SmoothFunction.poly([0.08, 0.04], [0, cl.length]))
    rng = np.random.default_rng(4)
    s0 = rng.uniform(5, cl.length-5, 3000)
    u0 = rng.uniform(-9, 9, 3000)
    x, y = ap.to_pixel(s0, u0)
    s1, u1 = ap.to_trace(x, y)
    s2, u2 = ap.to_trace(x, y, s0=s0 + rng.uniform(-0.7, 0.7, 3000))
    for s, u in ((s1, u1), (s2, u2)):
        assert np.max(np.abs(s-s0)) < 1e-6 and np.max(np.abs(u-u0)) < 1e-6
    # the footprint (which passes a start guess) and the design matrix
    # still cover the aperture
    comp = flux_component(ap, (70, 300))
    assert comp.vals.size > 0 and np.all(np.isfinite(comp.vals))


def test_aperture_groups_integer_keys():
    class C:
        """Stand-in component with an aperture number and its pixel rows."""

        def __init__(self, ap, rows):
            self.aperture = ap
            self.rows = np.asarray(rows)

    comps = [C(0, [1, 2, 3]), C(1, [3, 4]), C(2, [10, 11]), C(3, [11, 12, 4]),
             C(4, [50]), C(1, [60, 61])]
    groups, nb = aperture_groups(comps)
    assert sorted(groups) == [[0, 1, 2, 3], [4]]
    assert nb[1] == {0, 3} and nb[3] == {1, 2} and nb[4] == set()
