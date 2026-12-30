"""Tests of the sky-fiber choice and the sky model (prismatic.calib.fiber)."""

import numpy as np

from prismatic.extract.linear import Spectrum
from prismatic.calib import find_sky_fibers, flatfield_and_sky

N = 600


def _sky(w):
    """Sky density (per unit s): a continuum plus a few emission lines.

    Parameters
    ----------
    w : array_like
        Wavelength (Angstrom).

    Returns
    -------
    ndarray
        Sky flux per sample.
    """
    w = np.asarray(w, float)
    out = 50 + 0.0*w
    for l0, a in ((5000.0, 400.0), (5200.0, 900.0), (5400.0, 300.0)):
        out = out + a*np.exp(-0.5*((w - l0)/1.5)**2)
    return out


def _fibers(nfib=30, seed=1, noise_seed=None):
    """Fibers: stars of various brightness, plain sky, and two odd fibers.

    Fiber 0 is broken (5% throughput, no wavelengths); fiber 1 has no
    wavelengths; fibers 2-9 are sky; fiber 10 is sky with a faint star
    (10% of the sky continuum); the rest are stars.

    Parameters
    ----------
    nfib : int, optional
        Number of fibers.  Default 30.
    seed : int, optional
        Random seed of the field (throughputs and star brightnesses), and of
        the noise if `noise_seed` is None.  Default 1.
    noise_seed : int, optional
        Random seed of the noise, for several exposures of one field.
        Default None.

    Returns
    -------
    spectra : list of Spectrum
        The extracted spectra.
    throughput : list of ndarray
        Relative throughputs.
    """
    rng = np.random.default_rng(seed)
    nrng = rng if noise_seed is None else np.random.default_rng(noise_seed)
    s = np.arange(N, dtype=float)
    spectra, tp = [], []
    for i in range(nfib):
        w = 4900.0 + 1.0*s + 0.2*i                  # each fiber slightly shifted
        t = 0.05 if i == 0 else rng.uniform(0.8, 1.2)
        obj = 0.0 if 2 <= i <= 9 else (5.0 if i == 10 else rng.uniform(100, 2000))
        true = t*(_sky(w) + obj)
        err = np.sqrt(true + 25)
        flux = true + nrng.normal(0, 1, N)*err
        spectra.append(Spectrum(i, s, flux, 1/err**2, np.zeros(N, int), np.ones(N),
                                wave=None if i in (0, 1) else w, width=np.ones(N)))
        tp.append(np.full(N, t))
    return spectra, tp


def test_sky_fibers_skip_broken_and_unwavelengthed():
    """The broken fiber and the fiber without wavelengths are never sky."""
    spectra, tp = _fibers()
    sky, lev = find_sky_fibers(spectra, tp)
    assert 0 not in sky and 1 not in sky
    assert np.isnan(lev[0]) and np.isnan(lev[1])
    assert set(range(2, 10)) <= set(sky)
    assert all(i <= 10 for i in sky)


def test_sky_subtraction_finite_and_unbiased():
    """Sky-subtracted fibers have finite errors and no sky left; a faint star is rejected."""
    spectra, tp = _fibers()
    out, sky = flatfield_and_sky(spectra, tp)
    for i in range(2, len(out)):
        sp = out[i]
        assert np.all(np.isfinite(sp.sky[10:-10]))
        assert np.mean(sp.ivar > 0) > 0.95
    # plain sky fibers come out at zero (the faint-star fiber did not bias the sky)
    resid = np.concatenate([out[i].flux[20:-20] for i in range(2, 10)])
    err = np.concatenate([1/np.sqrt(out[i].ivar[20:-20]) for i in range(2, 10)])
    assert abs(np.mean(resid/err)) < 0.1
    # fibers without wavelengths are not sky-subtracted
    assert out[1].sky is None


def test_stack_groups_and_combines():
    """Exposures of one field are grouped and stacked; noise drops as 1/sqrt(n)."""
    from prismatic.pipeline.stack import group_exposures, stack_science
    fs = {}
    for k in range(4):
        sp, tp = _fibers(seed=7, noise_seed=10 + k)
        out, _ = flatfield_and_sky(sp, tp)
        fs['r{:d}.fits'.format(k)] = out
    # a different field: same apertures, different brightness pattern
    other, tp = _fibers(seed=99)
    rng = np.random.default_rng(5)
    for sp in other:
        sp.flux = sp.flux*rng.uniform(0.01, 3.0)
    fs['x.fits'] = flatfield_and_sky(other, tp)[0]
    groups = group_exposures(fs)
    assert groups == [['r0.fits', 'r1.fits', 'r2.fits', 'r3.fits']]
    st = stack_science(fs)
    (name, d), = st.items()
    assert name == 'stack_r0+3' and d['frames'] == groups[0]
    sp1, spn = fs['r0.fits'][15], d['spectra'][15]
    assert np.median(spn.ivar[20:-20]/sp1.ivar[20:-20]) > 3.5
    assert spn.meta['nexp'] == 4
