"""Finding apertures in synthetic flats (prismatic.tracing)."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from prismatic.aperture import Centerline, Trace, Aperture, ApertureSet, SmoothFunction
from prismatic.tracing import find_apertures, dispersion_axis, classify_profile
from prismatic.extract import extract


def match(aps, truth_ap, transpose=False, tol=1.5):
    """The found aperture whose centreline passes through the true one's middle."""
    x, y = truth_ap.centerline(truth_ap.length/2)
    if transpose:
        x, y = y, x
    for a in aps:
        s, u = a.to_trace(x, y)
        if abs(float(u)) < tol and 0 <= float(s) <= a.length:
            return a
    return None


def centre_errors(a, t, transpose=False, trim=30):
    s = np.linspace(trim, t.length-trim, 100)
    x, y = t.centerline(s)
    if transpose:
        x, y = y, x
    sa, ua = a.to_trace(x, y)
    return sa, ua, s


@pytest.fixture(scope='module')
def fibre_flat():
    rng = np.random.default_rng(4)
    shape = (200, 400)
    truth = []
    for i in range(12):
        cl = Centerline.from_poly([5e-5*(1+0.03*i), -0.01, 18+14*i], 2, 397)
        truth.append(Trace(cl, sigma=SmoothFunction.poly([1.4+0.02*i, 0.12], [0, cl.length])))
    thru = rng.uniform(0.5, 1.0, len(truth))
    im = sum(t.render(shape, flux=lambda s, a=a: a*3000*(1+0.3*np.cos(s/150)), oversample=9)
             for t, a in zip(truth, thru))
    noise = np.sqrt(im + 25)
    return truth, im + rng.normal(0, 1, shape)*noise, noise, rng


@pytest.fixture(scope='module')
def found_fibres(fibre_flat):
    truth, flat, noise, rng = fibre_flat
    return find_apertures(flat, err=noise)


def test_fibre_flat_decisions(fibre_flat, found_fibres):
    truth, flat, noise, rng = fibre_flat
    assert dispersion_axis(flat)[0] == 'x'
    assert dispersion_axis(flat.T)[0] == 'y'
    assert found_fibres.meta['kind'] == 'fiber'
    assert found_fibres.meta['axis'] == 'x'
    assert len(found_fibres) == len(truth)


def test_fibre_centres_and_widths(fibre_flat, found_fibres):
    truth, flat, noise, rng = fibre_flat
    allu = []
    for t in truth:
        a = match(found_fibres, t)
        assert a is not None
        sa, ua, s = centre_errors(a, t)
        allu.append(ua)
        assert np.median(np.abs(a.sigma(sa)/t.sigma(s) - 1)) < 0.015
    allu = np.abs(np.concatenate(allu))
    assert np.median(allu) < 0.01
    assert np.percentile(allu, 95) < 0.06


def test_transposed_fibre_flat(fibre_flat):
    truth, flat, noise, rng = fibre_flat
    aps = find_apertures(flat.T, err=noise.T, refine=False)
    assert aps.meta['axis'] == 'y' and len(aps) == len(truth)
    for t in truth:
        a = match(aps, t, transpose=True)
        assert a is not None
        sa, ua, s = centre_errors(a, t, transpose=True)
        assert np.median(np.abs(ua)) < 0.05


def test_extraction_with_found_traces(fibre_flat, found_fibres):
    """Apertures found on the flat give unbiased science spectra with correct errors."""
    truth, flat, noise, rng = fibre_flat
    shape = flat.shape
    fs = [(lambda a, c: (lambda s: a*(1+0.2*np.sin(s/30)) + 3*a*np.exp(-0.5*((s-c)/1.2)**2)))(a, c)
          for a, c in zip(rng.uniform(200, 800, len(truth)), rng.uniform(80, 320, len(truth)))]
    sci = sum(t.render(shape, flux=f, oversample=9) for t, f in zip(truth, fs))
    sn = np.sqrt(sci + 25)
    ex = extract(sci + rng.normal(0, 1, shape)*sn, found_fibres, err=sn)
    zs = []
    for t, f in zip(truth, fs):
        a = match(found_fibres, t)
        sp = ex[found_fibres.apertures.index(a)]
        xs, ys = a.centerline(sp.s)
        st, _ = t.to_trace(xs, ys)
        lo, hi = st - sp.width/2, st + sp.width/2
        ss = np.linspace(-5, t.length+5, 100001)
        cf = np.concatenate([[0], np.cumsum(f(0.5*(ss[1:]+ss[:-1]))*np.diff(ss))])
        tru = np.interp(hi, ss, cf) - np.interp(lo, ss, cf)
        ok = (sp.mask == 0) & (st > 5) & (st < t.length-5)
        zs.append(((sp.flux - tru)/sp.err)[ok])
    z = np.concatenate(zs)
    assert abs(np.mean(z)) < 0.06
    assert 0.93 < np.std(z) < 1.07


def test_short_and_missing_fibres():
    rng = np.random.default_rng(9)
    shape = (150, 400)
    truth = []
    ranges = [(2, 397), (120, 397), (2, 250), (2, 397), (60, 340)]
    for i, (x0, x1) in enumerate(ranges):
        truth.append(Trace(Centerline.from_poly([2e-5, 0.02, 20+25*i], x0, x1), sigma=1.6))
    # the fourth fibre is dead
    thru = [1, 1, 1, 0, 1]
    im = sum(t.render(shape, flux=2000.*a, oversample=7) for t, a in zip(truth, thru))
    noise = np.sqrt(im + 25)
    aps = find_apertures(im + rng.normal(0, 1, shape)*noise, err=noise)
    assert len(aps) == 4
    for t, (x0, x1), a in zip(truth, ranges, thru):
        f = match(aps, t)
        if a == 0:
            assert f is None
            continue
        xa = float(f.centerline(0.0)[0])
        xb = float(f.centerline(f.length)[0])
        assert abs(xa - x0) < 1.0 and abs(xb - x1) < 1.0


def test_echelle_like_orders():
    """Strongly curved orders with growing separation and width."""
    rng = np.random.default_rng(12)
    shape = (300, 500)
    truth = []
    y0 = 25.0
    for i in range(8):
        cl = Centerline.from_poly([2.5e-4, -0.12, y0 + 0.12*250 - 2.5e-4*250**2 + 0], 2, 497)
        truth.append(Trace(cl, sigma=1.3 + 0.08*i))
        y0 += 22 + 4*i
    im = sum(t.render(shape, flux=lambda s: 1500*np.exp(-0.5*((s-250)/180)**2), oversample=7)
             for t in truth)
    noise = np.sqrt(im + 25)
    aps = find_apertures(im + rng.normal(0, 1, shape)*noise, err=noise)
    assert aps.meta['kind'] == 'fiber'
    assert len(aps) == len(truth)
    for t in truth:
        a = match(aps, t)
        assert a is not None
        sa, ua, s = centre_errors(a, t, trim=80)
        assert np.median(np.abs(ua)) < 0.03


# --- slits -----------------------------------------------------------------------

@pytest.fixture(scope='module')
def multislit_flat():
    rng = np.random.default_rng(8)
    shape = (400, 500)
    specs = [(30, 18, 0, 499), (60, 25, 20, 480), (100, 40, 0, 460), (150, 12, 40, 499),
             (175, 30, 0, 499), (240, 60, 10, 490)]
    truth = []
    for y0, h, x0, x1 in specs:
        cl = Centerline.from_poly([3e-5, 0.02, y0 + h/2], x0, x1)
        truth.append(Aperture(cl, lower=-h/2, upper=SmoothFunction.poly([h/2, 0.3], [0, cl.length])))
    im = sum(t.render(shape, flux=lambda s, t=t: 2000*(t.upper(s)-t.lower(s))*(1+0.2*np.sin(s/80)),
                      oversample=5) for t in truth)
    im = gaussian_filter(im, 1.0)
    noise = np.sqrt(im + 25)
    return truth, specs, im + rng.normal(0, 1, shape)*noise


@pytest.mark.parametrize('transpose', [False, True])
def test_multislit(multislit_flat, transpose):
    truth, specs, flat = multislit_flat
    aps = find_apertures(flat.T if transpose else flat)
    assert aps.meta['kind'] == 'slit'
    assert aps.meta['axis'] == ('y' if transpose else 'x')
    assert len(aps) == len(truth)
    for t, (y0, h, x0, x1) in zip(truth, specs):
        a = match(aps, t, transpose=transpose, tol=3)
        assert a is not None
        s = np.linspace(10, t.length-10, 40)
        for edge in (t.lower, t.upper):
            x, y = t.to_pixel(s, edge(s))
            if transpose:
                x, y = y, x
            sa, ua = a.to_trace(x, y)
            err = np.minimum(np.abs(ua - a.lower(sa)), np.abs(ua - a.upper(sa)))
            assert np.max(err) < 0.15
        width = np.median(a.upper(s) - a.lower(s))
        assert width == pytest.approx(np.median(t.upper(s)-t.lower(s)), abs=0.2)
        ends = sorted([float(a.centerline(0.0)[1 if transpose else 0]),
                       float(a.centerline(a.length)[1 if transpose else 0])])
        assert abs(ends[0] - x0) < 1.5 and abs(ends[1] - x1) < 1.5


def test_long_slit():
    rng = np.random.default_rng(1)
    shape = (300, 400)
    cl = Centerline.from_poly([1e-5, 0.01, 150], 0, 399)
    t = Aperture(cl, lower=-110, upper=110)
    im = gaussian_filter(t.render(shape, flux=lambda s: 220*1000*(1+0.5*np.sin(s/60)), oversample=3), 1.2)
    noise = np.sqrt(im + 25)
    flat = im + rng.normal(0, 1, shape)*noise
    kind, width = classify_profile(np.median(flat[:, 180:220], axis=1))
    assert kind == 'slit' and width > 200
    aps = find_apertures(flat)
    assert len(aps) == 1 and aps[0].kind == 'slit'
    s = np.linspace(20, t.length-20, 20)
    assert np.median(aps[0].upper(s) - aps[0].lower(s)) == pytest.approx(220, abs=0.3)
