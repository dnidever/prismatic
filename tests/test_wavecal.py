"""Tests of arc line finding, blind wavelength solutions and tilt measurement."""

import os

import numpy as np
import pytest

from prismatic.aperture import Aperture, Centerline, SmoothFunction
from prismatic.wavecal import (find_lines, solve_blind, ReferenceIndex, quad_codes,
                               measure_tilt)

NPIX = 2048


@pytest.fixture(scope='module')
def reference():
    """A random 'lamp': 600 lines over 3500-9500 A with power-law strengths."""
    rng = np.random.default_rng(21)
    wave = np.sort(rng.uniform(3500, 9500, 600))
    strength = rng.pareto(1.2, 600) + 0.05
    return wave, strength, ReferenceIndex(wave, strength, nnear=12)


def make_arc(refw, refs, lam0, a, b, c, flip=False, missing=0.2, nspur=10, fwhm=2.5,
             seed=0):
    """Arc spectrum with a cubic dispersion; returns (spectrum, lambda(pixel))."""
    r = np.random.default_rng(seed)
    x = np.arange(NPIX, dtype=float)
    t = (x - NPIX/2)/(NPIX/2)
    lam = lam0 + (a*t + b*t**2 + c*t**3)*NPIX/2
    if flip:
        lam = lam[::-1]
    spec = np.zeros(NPIX) + 50
    sig = fwhm/2.355
    inlamp = r.random(refw.size) > missing
    for w, s, ok in zip(refw, refs, inlamp):
        if not ok or w < lam.min() or w > lam.max():
            continue
        xp = np.interp(w, lam, x) if lam[1] > lam[0] else np.interp(w, lam[::-1], x[::-1])
        spec += 2000*s*np.exp(-0.5*((x-xp)/sig)**2)
    for k in range(nspur):                        # lamp lines not in the list
        xp = r.uniform(0, NPIX)
        spec += 2000*r.pareto(1.2)*np.exp(-0.5*((x-xp)/sig)**2)
    spec = r.poisson(np.maximum(spec, 0)).astype(float) + r.normal(0, 5, NPIX)
    return spec, lam


def max_error_pix(sol, lam, lines):
    """Largest error of a solution, in pixels, over the range of the lines."""
    x = np.arange(NPIX)
    e = np.abs(sol(x) - lam)/np.abs(np.gradient(lam))
    lo, hi = int(np.min(lines['x'])), int(np.max(lines['x'])) + 1
    return e[lo:hi].max()


def test_find_lines_centroids():
    rng = np.random.default_rng(3)
    x = np.arange(1000, dtype=float)
    centers = np.sort(rng.uniform(20, 980, 30))
    centers = centers[np.concatenate([[True], np.diff(centers) > 8])]
    amps = rng.uniform(300, 5000, centers.size)
    sig = 1.2
    f = 100 + sum(a*np.exp(-0.5*((x-c)/sig)**2) for a, c in zip(amps, centers))
    f = rng.poisson(f).astype(float)
    t = find_lines(f, err=np.sqrt(f))
    assert len(t) == centers.size
    d = np.array([np.min(np.abs(c - t['x'])) for c in centers])
    # Poisson noise: centroid errors ~0.01-0.05 px
    assert np.max(d) < 0.1
    pull = np.array([(t['x'][np.argmin(np.abs(c - t['x']))] - c) for c in centers])/t['x_err']
    assert 0.5 < np.std(pull) < 1.6
    assert t.meta['fwhm'] == pytest.approx(2.355*sig, rel=0.1)


def test_find_lines_x_mapping():
    x = np.arange(300, dtype=float)
    f = 10 + 1000*np.exp(-0.5*((x-150.3)/1.0)**2)
    t = find_lines(f, err=np.sqrt(f), x=2*x + 5)
    assert t['x'][0] == pytest.approx(2*150.3 + 5, abs=0.02)


def test_quad_codes_affine_invariant():
    rng = np.random.default_rng(1)
    p = np.sort(rng.uniform(0, 100, 15))
    c1, i1 = quad_codes(p, 6)
    c2, i2 = quad_codes(3.7*p - 40, 6)
    assert np.allclose(c1, c2)
    assert np.array_equal(i1, i2)
    # reversed direction: codes map to (1 - t3, 1 - t2)
    c3, i3 = quad_codes(np.sort(-p), 6)
    assert len(c3) == len(c1)


@pytest.mark.parametrize('case', [
    dict(lam0=6000, a=0.6, b=-0.03, c=0.01),
    dict(lam0=4500, a=0.35, b=0.02, c=0.0, flip=True),
    dict(lam0=8200, a=1.2, b=-0.1, c=0.02),
    dict(lam0=6500, a=0.8, b=0.04, c=-0.01, missing=0.4, seed=3),
])
def test_blind_solution(reference, case):
    refw, refs, index = reference
    spec, lam = make_arc(refw, refs, **case)
    lines = find_lines(spec)
    sol = solve_blind(lines['x'], index, flux=lines['flux'], x_err=lines['x_err'],
                      domain=(0, NPIX-1), deg=4)
    assert sol is not None
    assert sol.meta['reliable']
    assert max_error_pix(sol, lam, lines) < 0.2
    assert sol.rms_pix < 0.1
    assert sol.nmatch > 0.4*len(lines)


def test_blind_success_rate(reference):
    """Random settings: almost all solved; wrong answers are flagged."""
    refw, refs, index = reference
    rng = np.random.default_rng(5)
    right = wrong = 0
    for k in range(8):
        a = rng.uniform(0.3, 1.5)
        lam0 = rng.uniform(4000 + a*1200, 9000 - a*1200)
        b = rng.uniform(-0.08, 0.08)*a
        c = rng.uniform(-0.02, 0.02)*a
        spec, lam = make_arc(refw, refs, lam0, a, b, c, flip=bool(k % 2), seed=k)
        lines = find_lines(spec)
        sol = solve_blind(lines['x'], index, flux=lines['flux'], x_err=lines['x_err'],
                          domain=(0, NPIX-1))
        if sol is None or not sol.meta['reliable']:
            continue
        if max_error_pix(sol, lam, lines) < 0.5:
            right += 1
        else:
            wrong += 1
    assert right >= 7
    assert wrong == 0


def test_blind_rejects_unrelated_lines(reference):
    """Lines that are not from the reference lamp give no reliable answer."""
    refw, refs, index = reference
    rng = np.random.default_rng(11)
    x = np.sort(rng.uniform(0, NPIX, 80))
    sol = solve_blind(x, index, domain=(0, NPIX-1))
    assert sol is None or not sol.meta['reliable']


def test_blind_with_priors(reference):
    refw, refs, index = reference
    spec, lam = make_arc(refw, refs, lam0=6000, a=0.6, b=-0.03, c=0.01)
    lines = find_lines(spec)
    sol = solve_blind(lines['x'], index, flux=lines['flux'], domain=(0, NPIX-1),
                      wave_range=(5000, 7000), disp_range=(0.4, 0.9))
    assert sol.meta['reliable'] and max_error_pix(sol, lam, lines) < 0.2
    # a prior that excludes the truth gives nothing reliable
    bad = solve_blind(lines['x'], index, flux=lines['flux'], domain=(0, NPIX-1),
                      disp_range=(2.0, 3.0))
    assert bad is None or not bad.meta['reliable'] or max_error_pix(bad, lam, lines) > 1


@pytest.fixture(scope='module')
def tilted_arc():
    rng = np.random.default_rng(1)
    shape = (60, 260)
    cl = Centerline.from_poly([2e-5, 0.01, 30], 5, 255)
    tilt = SmoothFunction.poly([0.08, 0.04], [0, cl.length])
    lc = np.sort(rng.uniform(10, cl.length-10, 18))
    la = rng.uniform(500, 8000, lc.size)

    def arcf(s):
        v = np.full(np.shape(s), 20.)
        for c, a in zip(lc, la):
            v = v + a*np.exp(-0.5*(s-c)**2)/np.sqrt(2*np.pi)
        return v*30

    slit = Aperture(cl, lower=-12, upper=12, tilt=tilt)
    im = slit.render(shape, flux=arcf, oversample=9)
    noise = np.sqrt(im + 25)
    return im + rng.normal(0, 1, shape)*noise, noise, cl, tilt


def test_measure_tilt(tilted_arc):
    img, noise, cl, tilt = tilted_arc
    guess = Aperture(cl, lower=-12, upper=12)
    res = measure_tilt(img, guess, err=noise)
    sg = np.linspace(0, cl.length, 50)
    assert np.max(np.abs(res['tilt'](sg) - tilt(sg))) < 3e-3
    # iterating from the measured tilt keeps it
    res2 = measure_tilt(img, res['aperture'], err=noise)
    assert np.max(np.abs(res2['tilt'](sg) - tilt(sg))) < 3e-3
    assert len(res['lines']) >= 10


def test_solve_arc_one_call(reference, tmp_path):
    from prismatic.wavecal import solve_arc, read_linelist
    refw, refs, ref = reference
    spec, lam = make_arc(refw, refs, 6000.0, 0.8, 0.03, -0.01, flip=True, seed=11)
    # line list as a file with a comment, a header word and strengths
    p = tmp_path/'lamp.txt'
    with open(p, 'w') as f:
        f.write('# wave strength\nwavelength strength\n')
        for w, s in zip(refw, refs):
            f.write('{:.4f} {:.3f}\n'.format(w, s))
    w, s = read_linelist(str(p))
    assert w.size == refw.size and s is not None
    sol = solve_arc(spec, str(p))
    assert sol is not None and sol.meta['reliable']
    x = np.arange(NPIX)
    lines = sol.meta['lines']
    lo, hi = int(lines['x'].min()), int(lines['x'].max())
    err = np.abs(sol(x) - lam)/np.abs(np.gradient(lam))
    assert err[lo:hi].max() < 0.1
    m = np.isfinite(lines['wave_lab'])
    assert m.sum() == sol.nmatch
    assert np.nanstd(lines['resid_pix']) < 0.1


def test_wavecal_command(reference, tmp_path):
    from prismatic.cli import main
    refw, refs, ref = reference
    spec, lam = make_arc(refw, refs, 5500.0, 1.1, 0.05, 0.0, seed=12)
    np.savetxt(str(tmp_path/'arc.txt'), spec)
    np.savetxt(str(tmp_path/'lamp.txt'), refw)
    out = str(tmp_path/'sol')
    assert main(['wavecal', str(tmp_path/'arc.txt'), '-l', str(tmp_path/'lamp.txt'), '-o', out,
                 '--json', '--lsf']) == 0
    assert os.path.exists(out + '_lsf.fits')
    d = np.loadtxt(out + '_wave.txt')
    assert d.shape == (NPIX, 2)
    assert np.max(np.abs(d[100:-100, 1] - lam[100:-100])/1.1) < 0.1
    # unrelated lines: no reliable solution, exit status 1
    rng = np.random.default_rng(1)
    np.savetxt(str(tmp_path/'other.txt'), np.sort(rng.uniform(3000, 10000, 600)))
    assert main(['wavecal', str(tmp_path/'arc.txt'), '-l', str(tmp_path/'other.txt'), '-q']) == 1
