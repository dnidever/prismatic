"""Regression tests for bugs found while documenting the code (2026-12-29).

Each test pins down one fixed behavior:

- a user override wins even when the pixels are unclear and the header is used;
- fiber throughputs are right when the wavelength falls along the trace;
- aperture sets accept boolean masks, ``pathlib.Path`` file names, and see
  replaced apertures without a manual cache reset;
- output file names drop ``.fits.gz`` the same way for every product;
- the LSF fit falls back to a Gaussian when every per-line fit fails;
- the legacy Gaussian helpers return the right amplitude and offset, and the
  one-column optimal extraction is no longer shadowed.
"""
import pathlib

import numpy as np
import pytest

from prismatic.aperture import ApertureSet, Trace, Centerline, SmoothFunction


def test_override_wins_when_pixels_unclear():
    """An override applies even when a low-confidence frame falls back to its header."""
    from prismatic.classify.frames import classify_frames
    rng = np.random.default_rng(1)
    im = rng.normal(0, 5, (64, 64))           # one unlit frame, no exposure time
    types, conf, _, _ = classify_frames([im], header_types=['dark'], names=['a.fits'],
                                        rn=5.0)
    assert types[0] == 'dark' and conf[0] == pytest.approx(0.6)   # header used
    types, conf, _, _ = classify_frames([im], header_types=['dark'], names=['a.fits'],
                                        rn=5.0, overrides={'a.fits': 'flat'})
    assert types[0] == 'flat' and conf[0] == 1.0


def _spectrum(i, wave, scale):
    """A flat-field fiber spectrum with throughput `scale` on wavelengths `wave`."""
    from prismatic.extract.linear import Spectrum
    n = wave.size
    s = np.arange(n, dtype=float)
    lamp = 1000*(1 + 0.5*np.sin((wave - 5000)/300))      # same lamp in wavelength
    disp = np.abs(np.gradient(wave, s))
    flux = scale*lamp*disp
    return Spectrum(i, s, flux, np.ones(n), np.zeros(n, bool), np.ones(n), wave=wave,
                    width=np.ones(n))


@pytest.mark.parametrize('sign', [1, -1])
def test_throughput_with_falling_wavelength(sign):
    """Throughputs are recovered whether the wavelength rises or falls along s."""
    from prismatic.calib.fiber import fiber_throughput
    scales = [0.8, 1.0, 1.2, 0.9, 1.1]
    sps = []
    for i, sc in enumerate(scales):
        w = 5000 + 2.0*i + 1.0*np.arange(400)
        sps.append(_spectrum(i, w[::sign] if sign < 0 else w, sc))
    thr = fiber_throughput(sps, smooth=21)
    got = np.array([np.nanmedian(t) for t in thr])
    want = np.array(scales)/np.median(scales)
    assert np.allclose(got, want, rtol=0.01)


def _aps():
    """Three straight traces for the aperture-set tests."""
    out = []
    for k in range(3):
        cl = Centerline.from_poly([0.0, 10.0 + 10*k], 0, 60)
        out.append(Trace(cl, sigma=SmoothFunction.poly([1.5], [0, cl.length])))
    return ApertureSet(out, shape=(40, 64))


def test_apertureset_boolean_mask():
    """A boolean mask selects apertures; a wrong-length mask is refused."""
    aps = _aps()
    sub = aps[np.array([True, False, True])]
    assert len(sub) == 2 and sub[0] is aps[0] and sub[1] is aps[2]
    with pytest.raises(IndexError):
        aps[np.array([True, False])]


def test_apertureset_write_path_exists(tmp_path):
    """Writing over an existing pathlib.Path without overwrite gives FileExistsError."""
    aps = _aps()
    f = pathlib.Path(tmp_path)/'aps.fits'
    aps.write(f)
    with pytest.raises(FileExistsError):
        aps.write(f)


def test_apertureset_cache_sees_replaced_aperture():
    """Replacing an aperture object changes the footprints without clear_cache."""
    aps = _aps()
    n0 = len(aps.footprints()[1])
    cl = Centerline.from_poly([0.0, 20.0], 0, 30)          # half as long
    aps.apertures[1] = Trace(cl, sigma=SmoothFunction.poly([1.5], [0, cl.length]))
    assert len(aps.footprints()[1]) < 0.7*n0


def test_frame_base_names():
    """The output stem drops compression and FITS extensions."""
    from prismatic.pipeline.reduce import _frame_base
    assert _frame_base('/data/obj1.fits.gz') == 'obj1'
    assert _frame_base('obj2.fits') == 'obj2'
    assert _frame_base('obj3.FIT') == 'obj3'
    assert _frame_base('obj4.fits.fz') == 'obj4'


def test_lsf_falls_back_when_line_fits_fail(monkeypatch):
    """If every per-line fit fails, fit_lsf returns a constant Gaussian, not an error."""
    from prismatic.wavecal import lsf as lsfmod
    rng = np.random.default_rng(2)
    x = np.arange(1000.0)
    f = np.full_like(x, 50.0)
    for c in np.linspace(60, 940, 15):
        f += 5000*np.exp(-0.5*((x - c)/1.3)**2)
    f = f + rng.normal(0, np.sqrt(f))
    monkeypatch.setattr(lsfmod, '_fit_line', lambda *a, **k: None)
    res = lsfmod.fit_lsf(f, horder=4)
    assert res.horder == 0
    assert 'constant Gaussian' in res.meta['note']


def test_gauss_amp_offset():
    """The polynomial Gaussian helpers give the amplitude and offset of a known profile."""
    from prismatic.gauss import gparsamppoly, gparspoly
    x = np.linspace(-1.5, 1.5, 41)
    y = 3.0*np.exp(-0.5*x**2) + 0.7
    for amp, off in (gparsamppoly(x**2, y), gparspoly(x, y)):
        assert amp == pytest.approx(3.0, rel=0.01)
        assert off == pytest.approx(0.7, abs=0.02)


def test_legacy_optimal_column_not_shadowed():
    """The one-column optimal extractor exists under its own name."""
    from prismatic.extract import legacy
    prof = np.exp(-0.5*((np.arange(11) - 5)/1.5)**2)
    prof /= prof.sum()
    flux, err = legacy.optimalcol(200*prof, np.ones(11), prof)
    assert flux == pytest.approx(200.0, rel=1e-6)
