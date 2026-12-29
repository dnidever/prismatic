"""Tests of the linear extraction (prismatic.extract.extract)."""

import numpy as np
import pytest

from prismatic.aperture import (Centerline, Trace, Aperture, ApertureSet,
                                GaussianProfile, SmoothFunction)
from prismatic.extract import extract, estimate_errors
from prismatic.extract.design import native_edges, _trap_cdf
from prismatic.extract.linear import NODATA


def truth_of(sp, f):
    """Integral of the flux density f(s) over each sample of a Spectrum."""
    lo = sp.s - sp.width/2
    hi = sp.s + sp.width/2
    ss = np.linspace(0, hi[-1], 200001)
    cf = np.concatenate([[0], np.cumsum(f(0.5*(ss[1:]+ss[:-1]))*np.diff(ss))])
    return np.interp(hi, ss, cf) - np.interp(lo, ss, cf)


def sinflux(s):
    return 1000*(1 + 0.3*np.sin(s/20))


def chi_stats(sp, f, trim=2):
    z = ((sp.flux - truth_of(sp, f))/sp.err)[trim:-trim]
    return np.mean(z), np.std(z)


# --- pieces -----------------------------------------------------------------

def test_trap_cdf():
    # a = b gives a triangle on [-a, a]
    a = 0.4
    t = np.array([-0.5, -0.4, -0.2, 0.0, 0.2, 0.4])
    expect = np.where(t < 0, (t+a)**2/(2*a*a), 1-(a-t)**2/(2*a*a))
    expect = np.clip(np.where(t <= -a, 0, expect), 0, 1)
    assert np.allclose(_trap_cdf(t, a, a), expect)
    # b = 0 gives a uniform
    assert np.allclose(_trap_cdf([-0.1, 0.0, 0.1], 0.4, 0.0), [0.25, 0.5, 0.75])
    rng = np.random.default_rng(0)
    smp = rng.uniform(-0.15, 0.15, 400000) + rng.uniform(-0.05, 0.05, 400000)
    ts = np.linspace(-0.25, 0.25, 11)
    assert np.allclose(_trap_cdf(ts, 0.3, 0.1), [(smp <= v).mean() for v in ts], atol=3e-3)


def test_native_edges():
    tr = Trace(Centerline.line(10, 20, 390, 20), sigma=1.5)
    e = native_edges(tr)
    w = np.diff(e)
    assert e[0] == 0 and e[-1] == pytest.approx(tr.length)
    assert np.allclose(w[1:-1], 1.0)
    # a 45-degree trace: one sample per column, sqrt(2) long in s
    tr = Trace(Centerline.line(10, 10, 150, 150), sigma=1.5)
    w = np.diff(native_edges(tr))
    assert np.median(w) == pytest.approx(np.sqrt(2), rel=1e-3)


# --- single traces ------------------------------------------------------------

GEOMETRIES = {
    'aligned': Centerline.line(10, 30, 290, 30),
    'halfpixel': Centerline.line(-0.5, 30.5, 299.5, 30.5),
    'sloped': Centerline.line(10, 15, 290, 15+0.3*280),
    'steep': Centerline.line(100, 5, 100+115/1.5, 120),
    'curved': Centerline.from_poly([4e-4, -0.1, 40], 5, 295),
}
SHAPE = (125, 300)


@pytest.fixture(scope='module')
def rendered():
    out = {}
    for name, cl in GEOMETRIES.items():
        tr = Trace(cl, sigma=1.7)
        out[name] = (tr, tr.render(SHAPE, flux=sinflux, oversample=15))
    return out


@pytest.mark.parametrize('name', list(GEOMETRIES))
@pytest.mark.parametrize('method', ['boxcar', 'optimal'])
def test_noiseless_flux(rendered, name, method):
    tr, im = rendered[name]
    sp = extract(im, tr, err=np.full(SHAPE, 5.0), method=method, reject=False)[0]
    rel = (sp.flux/truth_of(sp, sinflux) - 1)[2:-2]
    tol = 1e-3 if method == 'boxcar' else 2e-3
    assert np.max(np.abs(rel)) < tol


@pytest.mark.parametrize('name', ['aligned', 'halfpixel', 'sloped', 'steep'])
@pytest.mark.parametrize('method', ['boxcar', 'optimal'])
def test_errors_are_right(rendered, name, method):
    """Flux minus truth, in units of the reported error, has unit scatter."""
    tr, im = rendered[name]
    rng = np.random.default_rng(7)
    noise = np.sqrt(im + 25)
    zs = []
    for rep in range(3):
        sp = extract(im + rng.normal(0, 1, SHAPE)*noise, tr, err=noise, method=method)[0]
        zs.append(((sp.flux - truth_of(sp, sinflux))/sp.err)[2:-2])
    z = np.concatenate(zs)
    assert abs(np.mean(z)) < 0.12
    assert 0.9 < np.std(z) < 1.1


def test_optimal_beats_boxcar_for_aligned_trace(rendered):
    tr, im = rendered['aligned']
    noise = np.full(SHAPE, 5.0)
    eb = np.median(extract(im, tr, err=noise, method='boxcar')[0].err)
    eo = np.median(extract(im, tr, err=noise, method='optimal')[0].err)
    assert eo < 0.8*eb


# --- several apertures ----------------------------------------------------------

@pytest.fixture(scope='module')
def fibres():
    shape = (100, 300)
    rng = np.random.default_rng(2)
    fs = [(lambda a: (lambda s: a*(1 + 0.5*np.sin(s/(15 + a/200)))))(a)
          for a in [800, 1200, 500, 1500]]
    aps = ApertureSet([Trace(Centerline.from_poly([3e-5, 0.02, 30+4.0*i], 5, 295), sigma=1.6)
                       for i in range(4)], shape=shape)
    im = sum(ap.render(shape, flux=f, oversample=11) for ap, f in zip(aps, fs))
    noise = np.sqrt(im + 16)
    img = im + rng.normal(0, 1, shape)*noise
    return aps, fs, img, noise


def test_joint_extraction_of_overlapping_fibres(fibres):
    aps, fs, img, noise = fibres
    assert len(aps.overlaps()) >= 3
    ex = extract(img, aps, err=noise, method='joint')
    for sp, f in zip(ex, fs):
        m, s = chi_stats(sp, f, trim=3)
        assert abs(m) < 0.2 and 0.85 < s < 1.15
    assert ex.rejected.sum() == 0
    # one at a time (Horne-like) is biased by the neighbours' light
    ex1 = extract(img, aps, err=noise, method='optimal', reject=False)
    m, s = chi_stats(ex1[0], fs[0], trim=3)
    assert abs(m) > 1 or s > 1.5


def test_tiles_match_single_solve(fibres):
    aps, fs, img, noise = fibres
    a = extract(img, aps, err=noise, tile=40, margin=10, maxap=1)
    b = extract(img, aps, err=noise, tile=10000, maxap=100)
    assert a.settings['ntiles'] > b.settings['ntiles'] == 1
    for sa, sb in zip(a, b):
        assert np.nanmax(np.abs(sa.flux - sb.flux)/sb.err) < 1e-5
        assert np.allclose(sa.ivar, sb.ivar, rtol=1e-5)


def test_cosmic_rays_rejected(fibres):
    aps, fs, img, noise = fibres
    rng = np.random.default_rng(11)
    img2 = img.copy()
    ys = rng.integers(25, 50, 30)
    xs = rng.integers(10, 290, 30)
    img2[ys, xs] += 5000
    ex = extract(img2, aps, err=noise, method='joint')
    used = aps.labels(img.shape) != -1          # CRs on pixels that are modelled
    assert used[ys, xs].sum() > 20
    assert np.all(ex.rejected[ys, xs][used[ys, xs]])
    for sp, f in zip(ex, fs):
        z = ((sp.flux - truth_of(sp, f))/sp.err)[3:-3]
        assert np.max(np.abs(z)) < 5


def test_masked_pixels(fibres):
    aps, fs, img, noise = fibres
    mask = np.zeros(img.shape, bool)
    mask[:, 140:143] = True          # three dead columns
    ex = extract(img, aps, err=noise, mask=mask)
    for sp, f in zip(ex, fs):
        bad = (sp.mask & NODATA) > 0
        assert np.any(bad)
        assert np.all(np.isnan(sp.flux[bad])) and np.all(sp.ivar[bad] == 0)
        good = ~bad
        z = ((sp.flux - truth_of(sp, f))/sp.err)[good][3:-3]
        assert np.max(np.abs(z)) < 5


# --- slit with sky ----------------------------------------------------------------

@pytest.fixture(scope='module')
def tilted_slit():
    shape = (70, 300)
    rng = np.random.default_rng(5)
    cl = Centerline.from_poly([2e-5, 0.01, 35], 5, 295)
    tilt = SmoothFunction.poly([0.08, 0.04], [0, cl.length])
    lines = [(60, 800), (140, 2500), (141.5, 1200), (250, 4000)]

    def skyf(s):
        v = np.full(np.shape(s), 30.)
        for c, a in lines:
            v = v + a*np.exp(-0.5*((s-c)/0.8)**2)/(np.sqrt(2*np.pi)*0.8)
        return v

    def objf(s):
        return 300*(1 + 0.4*np.sin(s/25))

    slit = Aperture(cl, lower=-10, upper=10, tilt=tilt)
    obj = Aperture(cl, profile=GaussianProfile(1.8, center=2.5), lower=-10, upper=10, tilt=tilt)
    im = slit.render(shape, flux=lambda s: skyf(s)*20, oversample=11) + \
        obj.render(shape, flux=objf, oversample=11)
    noise = np.sqrt(im + 25)
    return obj, objf, im + rng.normal(0, 1, shape)*noise, noise, cl


def test_sky_in_tilted_slit(tilted_slit):
    obj, objf, img, noise, cl = tilted_slit
    ex = extract(img, obj, err=noise, method='optimal', sky=True, sky_bkspace=0.7)
    m, s = chi_stats(ex[0], objf)
    assert abs(m) < 0.15 and 0.85 < s < 1.15
    assert ex.rejected.sum() == 0
    chi = ex.chi()[obj.mask(img.shape)]
    assert 0.85 < np.std(chi) < 1.1
    assert ex[0].sky is not None


def test_ignoring_tilt_fails(tilted_slit):
    obj, objf, img, noise, cl = tilted_slit
    flat = Aperture(cl, profile=GaussianProfile(1.8, center=2.5), lower=-10, upper=10)
    ex = extract(img, flat, err=noise, method='optimal', sky=True, reject=False)
    m, s = chi_stats(ex[0], objf)
    assert s > 2


# --- end to end and I/O -----------------------------------------------------------

def test_tracefinder_to_extraction(traces_image, tracelist):
    im, err, truth = traces_image
    aps = ApertureSet.from_tracefinder(tracelist, shape=im.shape)
    for method, tol in [('boxcar', 0.01), ('joint', 0.03)]:
        ex = extract(im, aps, err=err, method=method)
        for sp, flux in zip(ex, truth['flux']):
            per_pixel = sp.flux/sp.width
            assert abs(np.nanmedian(per_pixel[20:-20])/flux - 1) < tol


def test_estimate_errors():
    rng = np.random.default_rng(3)
    shape = (60, 200)
    tr = Trace(Centerline.line(5, 30, 195, 30), sigma=1.5)
    im = tr.render(shape, flux=2000.)
    img = rng.poisson(im + 100).astype(float) - 100 + rng.normal(0, 4, shape)
    err = estimate_errors(img, [tr])
    # background pixels: the read noise estimate is the true sqrt(100 + 16)
    assert np.median(err[:10]) == pytest.approx(np.sqrt(116), rel=0.25)
    ex = extract(img, tr)          # no error image given
    assert np.all(np.isfinite(ex[0].flux[2:-2]))


def test_write(tmp_path, fibres):
    from astropy.io import fits
    aps, fs, img, noise = fibres
    ex = extract(img, aps, err=noise)
    fn = tmp_path / 'spec.fits'
    ex.write(str(fn))
    with fits.open(str(fn)) as h:
        assert h[0].header['NSPEC'] == len(aps)
        assert 'MODEL' in h and 'SPEC0' in h
        assert np.allclose(h['SPEC1'].data['flux'], ex[1].flux, equal_nan=True)
