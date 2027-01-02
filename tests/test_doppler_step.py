"""Tests of the Doppler step's helpers that need no Doppler install."""

import numpy as np
import pytest
from scipy.optimize import curve_fit

from prismatic.analysis.doppler import barycentric_correction, _degrade

MIKE = {'SITELAT': -29.01423, 'SITELONG': -70.69242, 'SITEALT': 2400,
        'RA': ' 11:44:37.1', 'DEC': '-28:56:27.4', 'EXPTIME': 10.0}


def test_magellan_time_keywords():
    """Magellan headers give UT-DATE and UT-START, or UT-TIME in seconds."""
    a = barycentric_correction(dict(MIKE, **{'UT-DATE': '2012-09-12', 'UT-START': '16:59:23'}))
    b = barycentric_correction(dict(MIKE, **{'UT-DATE': '2012-09-12', 'UT-TIME': 61163}))
    c = barycentric_correction(dict(MIKE, **{'DATE-OBS': '2012-09-12T16:59:23'}))
    assert a is not None and np.isfinite(a)
    assert a == pytest.approx(b, abs=1e-6) and a == pytest.approx(c, abs=1e-6)
    assert abs(a) < 30.0
    # no time at all: no correction
    assert barycentric_correction(dict(MIKE, **{'UT-DATE': '2012-09-12'})) is None


def test_degrade_widens_lines_and_lsf_alike():
    """The smoothed, binned spectrum's lines and its LSF widen by the factor."""
    w = np.linspace(5000.0, 5050.0, 2000)
    sig = 1.2*(w[1] - w[0])
    f = 1 - 0.5*np.exp(-0.5*((w - 5025.0)/sig)**2)
    e = np.full(w.size, 0.01)
    m = np.zeros(w.size, bool)
    m[500:505] = True
    wb, fb, eb, mb, lp = _degrade(w, f, e, m, np.array([sig]), 2.6)
    assert wb.size == w.size//2
    assert lp[0] == pytest.approx(2.6*sig)

    def g(x, a, c, s):
        return 1 - a*np.exp(-0.5*((x - c)/s)**2)
    p, _ = curve_fit(g, wb, fb, p0=[0.3, 5025.0, 3*sig])
    # binning by 2 adds a little width on top of the smoothing
    assert p[2]/sig == pytest.approx(2.6, rel=0.03)
    assert p[1] == pytest.approx(5025.0, abs=0.01)
    # noise averages down, and the masked stretch stays masked
    assert np.median(eb[~mb]) < 0.01/2
    assert mb.any() and not mb[600:].any()


def test_a_corrupted_header_card_is_left_out(tmp_path):
    """A raw file with an unparsable card is read; the card is left out."""
    from astropy.io import fits
    from prismatic.io.frames import Frame
    p = tmp_path / 'b0081.fits'
    h = fits.Header()
    h['EXPTIME'] = 2.0
    h['EXPTYPE'] = 'Comp'
    fits.PrimaryHDU(np.zeros((10, 12), dtype=np.int16), header=h).writeto(p)
    raw = bytearray(p.read_bytes())
    # an OBJECT card with an unterminated string, as in Magellan MIKE 2012 files
    bad = "OBJECT  = 'ThAr            ".ljust(80).encode()
    i = raw.find(b'END' + b' '*77)
    raw[i:i+80] = bad
    raw[i+80:i+160] = b'END'.ljust(80)
    p.write_bytes(bytes(raw))
    f = Frame(str(p))
    assert f.exptime == 2.0 and f.shape == (10, 12)
    assert f.bad_cards == ['OBJECT'] and f.object is None


def test_sky_only_slit_frames_are_not_stacked_with_object_frames():
    """A frame whose slits hold only sky is not grouped with object frames."""
    from prismatic.extract.linear import Spectrum
    from prismatic.pipeline.stack import group_exposures
    rng = np.random.default_rng(3)
    lev = rng.uniform(1, 10, 8)

    def frame(sky):
        """Eight apertures with the same brightness pattern."""
        s = np.arange(100.0)
        return [Spectrum(k, s, np.full(100, lev[k]), np.ones(100), np.zeros(100, int),
                         np.ones(100), meta={'sky_fiber': sky}) for k in range(8)]
    fs = {'a.fits': frame(False), 'b.fits': frame(False), 'c.fits': frame(True)}
    assert group_exposures(fs) == [['a.fits', 'b.fits']]


def test_sky_lines_and_telluric_bands_are_masked():
    """Sky-line residuals and the O2 A band are left out of the fit."""
    from prismatic.analysis.doppler import _bad_sky_and_tellurics
    w = np.linspace(7500.0, 7800.0, 3000)
    sky = np.ones(w.size)
    sky[400] = 50.0                     # one sky line at ~7540 A
    bad = _bad_sky_and_tellurics(w, sky, np.full(w.size, 0.1))
    assert bad[398:403].all() and not bad[395] and not bad[405]
    assert bad[(w > 7600) & (w < 7700)].all()
    assert not bad[(w > 7720)].any()


def _drifting_star_slit(drift, seed=1):
    """A 600-column long slit with sky and a star whose trace drifts by `drift` px.

    Returns the image, its errors and the slit aperture (straight, 60 rows
    wide, centered on row 40).  The star has sigma 1.6 px and a flat
    spectrum of 4000 e- per column; the sky is 200 e- per pixel.
    """
    from prismatic.aperture import Centerline, Aperture
    rng = np.random.default_rng(seed)
    ny, nx = 80, 600
    y = np.arange(ny)[:, None]
    x = np.arange(nx)[None, :]
    yc = 40.0 - drift/2 + drift*x/(nx - 1)
    model = 200.0 + 4000.0/(np.sqrt(2*np.pi)*1.6)*np.exp(-0.5*((y - yc)/1.6)**2)
    im = rng.poisson(model).astype(float)
    err = np.sqrt(model)
    ap = Aperture(Centerline.line(0, 40, nx - 1, 40), lower=-30, upper=30, kind='slit')
    return im, err, ap


def test_slit_star_is_traced_along_the_slit():
    """A star drifting 6 px along a long slit is followed, and the optimal
    extraction is as good as a boxcar (it used to reject the star's core)."""
    from prismatic.pipeline.reduce import _extract_slits, _trace_slit_object
    from prismatic.pipeline import DecisionLog
    from prismatic.aperture import ApertureSet
    im, err, ap = _drifting_star_slit(6.0)
    tr = _trace_slit_object(im, ap, 0.0, 1.6, err=err)
    assert tr is not None and abs(tr['drift'] - 6.0) < 0.5
    assert 1.3 < tr['sigma_range'][0] and tr['sigma_range'][1] < 2.0
    ex = _extract_slits(im, err, ApertureSet([ap]), DecisionLog(), 'test')
    f = ex.spectra[0].flux[20:-20]
    # point-to-point scatter, relative: optimal must not be worse than a
    # +-4 px boxcar around the true trace
    def p2p(v):
        r = v[1:-1] - 0.5*(v[:-2] + v[2:])
        return 1.4826*np.median(np.abs(r))/np.median(v)
    y = np.arange(im.shape[0])[:, None]
    yc = 37.0 + 6.0*np.arange(im.shape[1])/(im.shape[1] - 1)
    box = np.sum(np.where(np.abs(y - yc[None, :]) <= 4, im - 200.0, 0), axis=0)[20:-20]
    assert p2p(f) <= 1.05*p2p(box)
    assert abs(np.median(f)/4000.0 - 1) < 0.01
    # no pixel of the star's core is rejected (the slit's edge rows may be:
    # the simulated image lights them fully, the model half)
    core = np.abs(y - yc[None, :]) <= 3
    assert ex.rejected[core].mean() < 0.001
    assert ex.spectra[0].meta['core_rejected'] < 0.001


def test_bright_non_gaussian_star_keeps_its_core():
    """A bright star whose profile is not Gaussian (a Moffat) keeps its core.

    At a peak S/N of ~1000 the Gaussian model's few-percent misfit is many
    times the noise; the slit extraction's model-error term must keep the
    outlier test from rejecting the core, which a plain 5-sigma test does.
    """
    from prismatic.aperture import Aperture, ApertureSet, Centerline, GaussianProfile
    from prismatic.extract import extract
    from prismatic.pipeline import DecisionLog
    from prismatic.pipeline.reduce import _extract_slits
    rng = np.random.default_rng(3)
    ny, nx = 80, 400
    y = np.arange(ny)[:, None]*np.ones((1, nx))
    # Moffat, beta 3, FWHM ~3.8 px
    alpha, beta = 2.5, 3.0
    prof = (1 + ((y - 40.0)/alpha)**2)**-beta
    prof /= prof.sum(axis=0, keepdims=True)
    truth = 200.0 + 5e5*prof
    im = rng.poisson(truth).astype(float)
    err = np.sqrt(truth)
    ap = Aperture(Centerline.line(0, 40, nx - 1, 40), lower=-30, upper=30, kind='slit')
    ex = _extract_slits(im, err, ApertureSet([ap]), DecisionLog(), 'test')
    assert ex.spectra[0].meta['core_rejected'] < 0.01
    # without the model-error term the same model loses much of the core
    o = Aperture(ap.centerline, profile=GaussianProfile(1.6, center=0.0), lower=-30, upper=30,
                 kind='object')
    plain = extract(im, ApertureSet([o]), err=err, method='optimal', sky=True)
    core = np.abs(y - 40.0) <= 2
    assert plain.rejected[core].mean() > 0.2
