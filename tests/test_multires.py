"""Tests of the multi-resolution blind search (prismatic.wavecal.multires)."""

import numpy as np

from prismatic.wavecal import find_lines, solve_blind, ReferenceIndex
from prismatic.wavecal.lines import line_width_x
from prismatic.wavecal.multires import blend_lines, bright_features


def _arc(seed, R, nlab=3000, npix=2048, fwhm_pix=3.3, w0=10000.0, missing=0.3, junk=15):
    """A dense laboratory list and an arc of it at resolving power R.

    Parameters
    ----------
    seed : int
        Random seed.
    R : float
        Resolving power of the arc.
    nlab : int, optional
        Lines in the list (8000-14000 A, strengths over 3.5 dex).
    npix : int, optional
        Arc length in pixels.
    fwhm_pix : float, optional
        Line FWHM in pixels (sets the dispersion: lambda/(R fwhm)).
    w0 : float, optional
        Central wavelength (A).
    missing : float, optional
        Fraction of the listed lines absent from the lamp.
    junk : int, optional
        Unlisted lines added to the arc.

    Returns
    -------
    x, flux, wave : ndarray
        Pixels, arc flux and true wavelengths.
    lw, ls : ndarray
        List wavelengths and strengths.
    """
    rng = np.random.default_rng(seed)
    lw = np.sort(rng.uniform(8000, 14000, nlab))
    ls = 10**rng.uniform(0, 3.5, nlab)
    disp = w0/(R*fwhm_pix)
    x = np.arange(npix, dtype=float)
    u = (x - npix/2)/npix
    wave = w0 + disp*(x - npix/2) + 2e-6*w0*u**2*npix
    lamp = ls*10**rng.normal(0, 0.3, nlab)*(rng.random(nlab) > missing)
    sig = wave/R/2.3548
    flux = np.zeros(npix)
    inr = (lw > wave.min() - 20) & (lw < wave.max() + 20)
    for w, s in zip(lw[inr], lamp[inr]):
        flux += s*np.exp(-0.5*((wave - w)/sig)**2)
    flux *= 2000/np.percentile(flux, 99.5)
    for p in rng.uniform(20, npix - 20, junk):
        flux += rng.uniform(50, 500)*np.exp(-0.5*((x - p)/(fwhm_pix/2.3548))**2)
    flux += 20 + rng.normal(0, np.sqrt(20 + np.clip(flux, 0, None)))
    return x, flux, wave, lw, ls


def test_blend_lines_merges_close_lines_and_keeps_separated_ones():
    """Lines closer than lambda/R merge at their center; distant ones stay apart."""
    w, h = blend_lines([5000.0, 5000.5], [1.0, 1.0], 2000)
    assert w.size == 1 and abs(w[0] - 5000.25) < 0.01
    w, h = blend_lines([5000.0, 5010.5], [1.0, 2.0], 2000)
    assert w.size == 2
    assert np.allclose(w, [5000.0, 5010.5], atol=0.01) and np.allclose(h, [1, 2], rtol=0.01)
    # a weak line next to a strong one pulls the blend toward it a little
    w, h = blend_lines([5000.0, 5001.0], [1.0, 0.2], 2000)
    assert w.size == 1 and 5000.0 < w[0] < 5000.5


def test_bright_features_keeps_the_brightest_per_bin():
    """Each bin keeps its own brightest features, so faint regions are kept too."""
    fw = np.linspace(5000, 5100, 101)
    fh = np.ones(101)
    fh[10] = 50.0
    fh[90] = 5.0
    keep = bright_features(fw, fh, 2000, 1, binres=30)
    assert 10 in keep and 90 in keep


def test_multires_solves_a_blended_arc_the_raw_list_cannot():
    """At R = 5000 the raw list fails and the resolution levels give the solution."""
    x, flux, wave, lw, ls = _arc(1, 5000)
    t = find_lines(flux, x=x)
    ref = ReferenceIndex(lw, ls)
    raw = solve_blind(t['x'], ref, flux=t['flux'], x_err=t['x_err'], domain=(0, x[-1]))
    assert raw is None or not raw.meta['reliable']
    sol = solve_blind(t['x'], ref, flux=t['flux'], x_err=t['x_err'], domain=(0, x[-1]),
                      fwhm=line_width_x(t))
    assert sol is not None and sol.meta['reliable']
    assert sol.meta['level'] is not None and sol.meta['nlevels'] > 1
    disp = np.median(np.diff(wave))
    assert np.median(np.abs(sol(x) - wave))/disp < 0.1


def test_multires_does_not_claim_a_solution_from_an_unrelated_list():
    """Against a list of other wavelengths no solution is called reliable."""
    x, flux, wave, lw, ls = _arc(2, 5000)
    rng = np.random.default_rng(9)
    other = np.sort(rng.uniform(8000, 14000, 3000))
    t = find_lines(flux, x=x)
    sol = solve_blind(t['x'], ReferenceIndex(other, 10**rng.uniform(0, 3.5, 3000)),
                      flux=t['flux'], x_err=t['x_err'], domain=(0, x[-1]), fwhm=line_width_x(t))
    assert sol is None or not sol.meta['reliable']


def test_without_strengths_the_search_is_unchanged():
    """A list without strengths runs the single raw-list search."""
    x, flux, wave, lw, ls = _arc(3, 20000)
    t = find_lines(flux, x=x)
    a = solve_blind(t['x'], ReferenceIndex(lw), flux=t['flux'], x_err=t['x_err'],
                    domain=(0, x[-1]), fwhm=line_width_x(t))
    b = solve_blind(t['x'], ReferenceIndex(lw), flux=t['flux'], x_err=t['x_err'],
                    domain=(0, x[-1]))
    assert (a is None) == (b is None)
    if a is not None:
        assert 'level' not in a.meta and np.allclose(a(x), b(x))


def test_significance_is_finite_when_lines_fall_outside_the_list():
    """A solution that predicts most lines outside the list is not called certain."""
    from prismatic.wavecal.match import _significance, WavelengthSolution
    from prismatic.aperture.functions import SmoothFunction
    from numpy.polynomial import Chebyshev
    rw = np.linspace(8000, 14000, 2000)
    xall = np.linspace(0, 2000, 60)
    dom = (0.0, 2000.0)
    # lambda runs 4000 -> 8100 A: only the last few lines fall inside the list
    f = SmoothFunction.poly(Chebyshev.fit([0, 2000], [4000, 8100], 1, domain=dom).coef, dom)
    xm = xall[-6:]
    sol = WavelengthSolution(f, xm, f(xm), nlines=60, tol=0.5, meta={'xall': xall})
    _significance(sol, 60, rw, dom, 0.5, 1000)
    assert np.isfinite(sol.meta['logp']) and not sol.meta['reliable']
