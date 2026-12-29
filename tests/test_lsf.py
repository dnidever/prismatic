"""Gauss-Hermite LSF: recovery of known profiles and the centre convention."""
import numpy as np
import pytest

from prismatic.wavecal import find_lines, fit_lsf, GaussHermiteLSF
from prismatic.wavecal.lsf import gh_profile, gaussian_centre, _tie_h1

NPIX = 2048


def make_arc(sigma_of_s, h, seed=0, nlines=70, level=3e4, bg=30.0):
    """Isolated lines on a grid with jitter; profile tied to Gaussian centre 0."""
    rng = np.random.default_rng(seed)
    x = np.arange(NPIX, dtype=float)
    pos = np.linspace(40, NPIX - 40, nlines) + rng.uniform(-5, 5, nlines)
    spec = np.full(NPIX, bg)
    for p in pos:
        s = sigma_of_s(p)
        hh = dict(h)
        hh[1] = _tie_h1(s, hh)
        k = gh_profile(x - p, s, hh)
        spec += level*rng.uniform(0.3, 1.0)*k/np.sum(k)
    spec = rng.poisson(spec).astype(float)
    return spec, np.sqrt(spec + 4.0), pos


def test_tie_puts_gaussian_centre_at_zero():
    rng = np.random.default_rng(2)
    for s in (0.9, 1.5, 3.0):
        h = {3: 0.1, 4: -0.03, 5: 0.02}
        h[1] = _tie_h1(s, h)
        assert abs(gaussian_centre(s, h)) < 2e-4
        # and find_lines measures bright lines with this profile there, on
        # average over sub-pixel phases (no noise)
        x = np.arange(NPIX, dtype=float)
        pos = np.linspace(60, NPIX - 60, 25) + rng.uniform(-0.5, 0.5, 25)
        spec = 100 + sum(1e6*gh_profile(x - p, s, h) for p in pos)
        t = find_lines(spec, err=np.sqrt(spec))
        d = np.array([t['x'][np.argmin(np.abs(t['x'] - p))] - p for p in pos])
        assert abs(np.mean(d)) < 3*np.std(d)/np.sqrt(d.size) + 1e-3
        # whereas with h1 = 0 the profile's Gaussian centre is off zero
        h0 = dict(h)
        h0[1] = 0.0
        assert abs(gaussian_centre(s, h0)) > 3e-3


def test_recovers_asymmetric_varying_lsf():
    sig = lambda p: 1.3 + 0.3*p/NPIX
    spec, err, pos = make_arc(sig, {3: 0.08, 4: 0.04}, seed=3)
    lsf = fit_lsf(spec, err=err)
    assert lsf.horder >= 4
    for s in (300.0, 1000.0, 1700.0):
        sg, h = lsf.params(s)
        assert abs(float(sg) - sig(s)) < 0.03
        assert abs(float(h[3]) - 0.08) < 0.02
        assert abs(float(h[4]) - 0.04) < 0.025
        hh = {n: float(v) for n, v in h.items()}
        assert abs(gaussian_centre(float(sg), hh)) < 2e-3
    dx, k = lsf.kernel(1000.0)
    assert abs(k.sum() - 1) < 1e-12 and k.size == dx.size


def test_symmetric_lsf_picks_gaussian():
    spec, err, pos = make_arc(lambda p: 1.6, {}, seed=4)
    lsf = fit_lsf(spec, err=err)
    sg, h = lsf.params(1000.0)
    assert abs(float(sg) - 1.6) < 0.03
    assert all(abs(float(v)) < 0.02 for v in h.values())
    assert abs(lsf.fwhm(1000.0) - 2.3548*1.6) < 0.08


def test_multi_aperture_and_io(tmp_path):
    specs, errs = [], []
    for j in range(6):
        sp, e, _ = make_arc(lambda p, j=j: 1.2 + 0.1*j, {3: 0.05}, seed=10 + j, nlines=30)
        specs.append(sp)
        errs.append(e)
    lsf = fit_lsf(specs, err=errs, horder=4)
    assert lsf.naper == 6 and lsf.horder == 4
    for j in (0, 5):
        assert abs(float(lsf.params(1000.0, j)[0]) - (1.2 + 0.1*j)) < 0.04
    p = str(tmp_path/'lsf.fits')
    lsf.write(p)
    back = GaussHermiteLSF.read(p)
    assert back.horder == 4
    np.testing.assert_allclose(back.kernel(500.0, 2)[1], lsf.kernel(500.0, 2)[1])


def test_too_few_lines_gives_gaussian():
    x = np.arange(500, dtype=float)
    spec = 50 + 5e4*gh_profile(x - 250.2, 1.4, {})
    lsf = fit_lsf(np.random.default_rng(0).poisson(spec).astype(float))
    assert lsf.horder == 0
    assert abs(float(lsf.params(250.0)[0]) - 1.4) < 0.15
