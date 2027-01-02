"""Tests of prismatic.wavecal.resolution: R from the LSF, and the sky-line check."""

import numpy as np
import pytest

from prismatic.wavecal.resolution import setup_resolution, arc_width_model, sky_line_check


class _Sol:
    """Linear wavelength solution lambda = w0 + d*s, with a reliable flag."""

    def __init__(self, w0, d, reliable=True):
        self.w0, self.d = w0, d
        self.meta = {'reliable': reliable}

    def __call__(self, s):
        return self.w0 + self.d*np.asarray(s, float)


class _LSF:
    """LSF stand-in with a constant FWHM (samples)."""

    def __init__(self, fwhm, npix=2000, naper=2):
        self.fw, self.npix, self.naper = fwhm, npix, naper

    def fwhm(self, s, aperture=0):
        return np.full(np.atleast_1d(s).shape, self.fw)


class _Sp:
    """Spectrum stand-in with ``flux`` and ``sky``."""

    def __init__(self, flux, sky=None):
        self.flux, self.sky = flux, sky


def _lines(fwhm, centers, n=2000, seed=0):
    """Gaussian emission lines on a flat background, with Poisson noise."""
    rng = np.random.default_rng(seed)
    x = np.arange(n)
    f = np.full(n, 50.0)
    for c in centers:
        f += 2000*np.exp(-0.5*((x - c)/(fwhm/2.3548))**2)
    return f + rng.normal(0, np.sqrt(f))


def test_setup_resolution_linear():
    """R = lambda / (FWHM x dispersion), over reliable apertures only."""
    lsf = _LSF(3.0)
    sols = {0: _Sol(5000.0, 0.5), 1: _Sol(5000.0, 0.5, reliable=False)}
    r = setup_resolution(lsf, sols)
    mid = 5000 + 0.5*0.5*(lsf.npix - 1)
    assert r['napertures'] == 1 and list(r['per_aperture']) == ['0']
    assert r['R_median'] == pytest.approx(mid/1.5, rel=1e-6)
    assert r['fwhm_A_median'] == pytest.approx(1.5)
    assert setup_resolution(lsf, {0: None}) is None


def test_sky_arc_ratio():
    """Sky lines of the arc's width give 1; 15% broader lines give 1.15."""
    rng = np.random.default_rng(3)
    arc = [_Sp(_lines(3.0, np.linspace(60, 1940, 30) + rng.uniform(-5, 5, 30), seed=1))]
    model = arc_width_model(arc)
    assert 0 in model
    for fac in (1.0, 1.15):
        sky = _lines(3.0*fac, np.linspace(80, 1920, 25) + rng.uniform(-5, 5, 25), seed=2)
        r = sky_line_check([_Sp(np.zeros(2000), sky)], model, resolution={'R_median': 5000.0})
        assert r['nlines'] >= 20
        assert r['ratio'] == pytest.approx(fac, abs=0.03)
        assert r['R_sky'] == pytest.approx(5000/r['ratio'])
    # fibers: the sky lines are in the extracted flux
    r = sky_line_check([_Sp(_lines(3.0, np.linspace(80, 1920, 25), seed=4))], model, kind='fiber')
    assert r['ratio'] == pytest.approx(1.0, abs=0.03)


def test_no_sky_lines():
    """No lines (or no sky) gives nlines 0 and a NaN ratio, not an error."""
    arc = [_Sp(_lines(3.0, np.linspace(60, 1940, 30), seed=1))]
    model = arc_width_model(arc)
    flat = np.random.default_rng(5).normal(100, 10, 2000)
    r = sky_line_check([_Sp(flat, flat)], model)
    assert r['nlines'] == 0 and np.isnan(r['ratio'])
    r = sky_line_check([_Sp(flat, None)], model)
    assert r['napertures'] == 0


def test_moonlit_sky_is_not_measured():
    """Bumps between absorption lines of a bright continuum are not sky lines."""
    rng = np.random.default_rng(8)
    x = np.arange(2000)
    arc = [_Sp(_lines(3.0, np.linspace(60, 1940, 30), seed=1))]
    model = arc_width_model(arc)
    cont = 20000*(1 - sum(0.25*np.exp(-0.5*((x - c)/6.0)**2) for c in rng.uniform(20, 1980, 120)))
    sky = cont + rng.normal(0, np.sqrt(cont))
    r = sky_line_check([_Sp(np.zeros(2000), sky)], model)
    assert np.isnan(r['ratio'])
