"""Finding apertures in synthetic flats (prismatic.tracing)."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from prismatic.aperture import Centerline, Trace, Aperture, ApertureSet, SmoothFunction
from prismatic.tracing import find_apertures, dispersion_axis, classify_profile
from prismatic.extract import extract


def match(aps, truth_ap, transpose=False, tol=1.5):
    """The found aperture whose centerline passes through the true one's middle."""
    x, y = truth_ap.centerline(truth_ap.length/2)
    if transpose:
        x, y = y, x
    for a in aps:
        s, u = a.to_trace(x, y)
        if abs(float(u)) < tol and 0 <= float(s) <= a.length:
            return a
    return None


def center_errors(a, t, transpose=False, trim=30):
    s = np.linspace(trim, t.length-trim, 100)
    x, y = t.centerline(s)
    if transpose:
        x, y = y, x
    sa, ua = a.to_trace(x, y)
    return sa, ua, s


@pytest.fixture(scope='module')
def fiber_flat():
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
def found_fibers(fiber_flat):
    truth, flat, noise, rng = fiber_flat
    return find_apertures(flat, err=noise)


def test_fiber_flat_decisions(fiber_flat, found_fibers):
    truth, flat, noise, rng = fiber_flat
    assert dispersion_axis(flat)[0] == 'x'
    assert dispersion_axis(flat.T)[0] == 'y'
    assert found_fibers.meta['kind'] == 'fiber'
    assert found_fibers.meta['axis'] == 'x'
    assert len(found_fibers) == len(truth)


def test_fiber_centers_and_widths(fiber_flat, found_fibers):
    truth, flat, noise, rng = fiber_flat
    allu = []
    for t in truth:
        a = match(found_fibers, t)
        assert a is not None
        sa, ua, s = center_errors(a, t)
        allu.append(ua)
        assert np.median(np.abs(a.sigma(sa)/t.sigma(s) - 1)) < 0.015
    allu = np.abs(np.concatenate(allu))
    assert np.median(allu) < 0.01
    assert np.percentile(allu, 95) < 0.06


def test_transposed_fiber_flat(fiber_flat):
    truth, flat, noise, rng = fiber_flat
    aps = find_apertures(flat.T, err=noise.T, refine=False)
    assert aps.meta['axis'] == 'y' and len(aps) == len(truth)
    for t in truth:
        a = match(aps, t, transpose=True)
        assert a is not None
        sa, ua, s = center_errors(a, t, transpose=True)
        assert np.median(np.abs(ua)) < 0.05


def test_extraction_with_found_traces(fiber_flat, found_fibers):
    """Apertures found on the flat give unbiased science spectra with correct errors."""
    truth, flat, noise, rng = fiber_flat
    shape = flat.shape
    fs = [(lambda a, c: (lambda s: a*(1+0.2*np.sin(s/30)) + 3*a*np.exp(-0.5*((s-c)/1.2)**2)))(a, c)
          for a, c in zip(rng.uniform(200, 800, len(truth)), rng.uniform(80, 320, len(truth)))]
    sci = sum(t.render(shape, flux=f, oversample=9) for t, f in zip(truth, fs))
    sn = np.sqrt(sci + 25)
    ex = extract(sci + rng.normal(0, 1, shape)*sn, found_fibers, err=sn)
    zs = []
    for t, f in zip(truth, fs):
        a = match(found_fibers, t)
        sp = ex[found_fibers.apertures.index(a)]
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


def test_short_and_missing_fibers():
    rng = np.random.default_rng(9)
    shape = (150, 400)
    truth = []
    ranges = [(2, 397), (120, 397), (2, 250), (2, 397), (60, 340)]
    for i, (x0, x1) in enumerate(ranges):
        truth.append(Trace(Centerline.from_poly([2e-5, 0.02, 20+25*i], x0, x1), sigma=1.6))
    # the fourth fiber is dead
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
        sa, ua, s = center_errors(a, t, trim=80)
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


def test_echelle_orders_of_very_different_brightness():
    """Faint orders are kept and absorption bands inside an order are ignored.

    Real echelle flats (e.g. Magellan FIRE) have orders whose brightness
    differs by 10-100x (here 20x, which a threshold relative to the
    steepest edge of the whole profile failed on), and the lamp light can carry absorption bands
    (telluric water) that make 20-30% steps inside an order.  All orders
    must be found whole: no faint order dropped, no order broken in pieces.
    """
    rng = np.random.default_rng(11)
    ny, nx = 580, 1000
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    flat = np.zeros((ny, nx))
    norder = 8
    bright = np.geomspace(300.0, 6000.0, norder)      # a factor of 20
    cens = []
    for k in range(norder):
        # curved orders, 40 px tall, 22 px gaps
        yc = 50 + 62*k + 1.2e-4*(xx - 500)**2 - 0.03*(xx - 500)
        inside = (1/(1 + np.exp(np.clip(-(yy - (yc - 20))/0.7, -50, 50)))
                  / (1 + np.exp(np.clip((yy - (yc + 20))/0.7, -50, 50))))
        level = bright[k]*(0.5 + 0.5*np.exp(-0.5*((xx - 450)/400)**2))   # blaze-like
        if k == 5:
            # a band of slanted 25% absorption lines in the middle of the order
            dips = 1 - 0.25*((np.sin((xx + 0.8*(yy - yc))/3.0) > 0.3) & (np.abs(xx - 520) < 160))
            level = level*dips
        flat += inside*level
        cens.append(yc[0])
    flat = rng.poisson(np.clip(flat, 0, None) + 20.0).astype(float) - 20.0
    err = np.sqrt(np.clip(flat, 0, None) + 20.0)
    aps = find_apertures(flat, err=err, kind='slit', axis='x')
    assert len(aps) == norder
    for ap in aps:
        x, _ = ap.centerline(np.array([0.0, ap.length]))
        # each order is found across (nearly) the whole detector
        assert min(x) < 60 and max(x) > nx - 60


def test_packed_echelle_orders_with_one_pixel_gaps():
    """Packed, narrow echelle orders are slits, and every one is found whole.

    A binned Magellan MIKE flat has orders only ~10 px wide with gaps of 1 to
    3 px, and a brightness that falls 30x across the detector.  Such orders
    were called fibers (the width rule alone) and most edges were lost,
    because the level beside an edge was measured over a window wider than
    the gap.  Here the gaps shrink from 3 px to 1 px across the frame.
    """
    rng = np.random.default_rng(5)
    ny, nx = 400, 800
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    flat = np.zeros((ny, nx))
    y0, norder = 8.0, 0
    while True:
        gap = 3.0 - 2.0*y0/ny
        yc = y0 + 5 + 4e-5*(xx - 400)**2
        if yc.max() + 5 > ny - 4:
            break
        inside = (1/(1 + np.exp(np.clip(-(yy - (yc - 5))/0.35, -50, 50)))
                  / (1 + np.exp(np.clip((yy - (yc + 5))/0.35, -50, 50))))
        flat += inside*(600.0*30**(y0/ny))
        y0 += 10 + gap
        norder += 1
    flat = rng.poisson(np.clip(flat, 0, None) + 20.0).astype(float) - 20.0
    err = np.sqrt(np.clip(flat, 0, None) + 20.0)
    kind, width = classify_profile(np.median(flat[:, 380:420], axis=1))
    assert kind == 'slit' and 8 < width < 12
    aps = find_apertures(flat, err=err)
    assert aps.meta['kind'] == 'slit'
    assert len(aps) == norder
    for ap in aps:
        x, _ = ap.centerline(np.array([0.0, ap.length]))
        assert min(x) < 40 and max(x) > nx - 40


def test_slit_filling_the_readout_window():
    """A long slit lit from one detector edge to the other is one slit."""
    from prismatic.tracing import find_apertures
    rng = np.random.default_rng(11)
    ny, nx = 120, 600
    x = np.arange(nx)
    flat = np.tile(3000*(0.6 + 0.4*np.sin(np.pi*x/nx)), (ny, 1))
    flat *= (0.8 + 0.2*np.sin(np.pi*(np.arange(ny)[:, None] + 20)/(ny + 40)))   # vignetting
    flat += rng.normal(0, np.sqrt(flat) + 5)
    aps = find_apertures(flat, kind='slit', axis='x')
    assert len(aps) == 1 and aps.meta.get('detector_edges')
    ap = aps[0]
    lo, hi = ap.lower(ap.length/2), ap.upper(ap.length/2)
    assert hi - lo > 0.95*(ny - 1)
