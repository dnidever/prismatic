import numpy as np
import pytest

from prismatic.aperture import (SmoothFunction, Centerline, GaussianProfile,
                                BoxcarProfile, EmpiricalProfile, Aperture, Trace,
                                ApertureSet)

SHAPE = (200, 600)
rng = np.random.default_rng(42)
_trap = getattr(np, "trapezoid", None) or np.trapz


# --- SmoothFunction ---------------------------------------------------------

@pytest.mark.parametrize('kind', ['constant', 'poly', 'spline'])
def test_smoothfunction_fit_and_roundtrip(kind):
    s = np.linspace(0, 100, 300)
    v = np.full(s.size, 2.0) if kind == 'constant' else 2.0 + 0.01*s + 1e-4*(s-50)**2
    f = SmoothFunction.fit(s, v, kind=kind, deg=3, nknots=5)
    assert np.allclose(f(s), v, atol=1e-8)
    g = SmoothFunction.from_dict(f.to_dict())
    assert np.allclose(g(s), f(s))


# --- Centerline -------------------------------------------------------------

def quarter_circle(R=100.0):
    return Centerline.from_function(lambda t: (R*np.cos(t), R*np.sin(t)), 0, np.pi/2)


def test_centerline_arc_length():
    R = 100.0
    c = quarter_circle(R)
    assert abs(c.length - R*np.pi/2) < 1e-5
    s = np.linspace(0, c.length, 500)
    x, y = c(s)
    assert np.max(np.abs(np.hypot(x, y) - R)) < 1e-5
    # unit speed: |dC/ds| = 1
    assert np.max(np.abs(np.hypot(*c._d1(s).T) - 1)) < 1e-4
    assert np.allclose(c.curvature(s[5:-5]), 1/R, rtol=1e-3)


def test_centerline_line():
    c = Centerline.line(10, 20, 13, 24)
    assert c.length == pytest.approx(5.0)
    x, y = c(2.5)
    assert (float(x), float(y)) == pytest.approx((11.5, 22.0))
    assert c.normal(1.0) == pytest.approx((-0.8, 0.6))


def test_project_roundtrip_and_ends():
    c = quarter_circle()
    s0 = rng.uniform(0, c.length, 200)
    u0 = rng.uniform(-8, 8, 200)
    x, y = c(s0)
    nx, ny = c.normal(s0)
    s, u = c.project(x + u0*nx, y + u0*ny)
    assert np.max(np.abs(s-s0)) < 1e-6
    assert np.max(np.abs(u-u0)) < 1e-6
    # points beyond the ends get s < 0 or s > length
    s, u = c.project([100.0, -3.0], [-2.0, 100.0])
    assert s[0] == pytest.approx(-2.0, abs=1e-6)
    assert s[1] == pytest.approx(c.length + 3.0, abs=1e-6)


def test_vertical_and_multivalued_traces():
    # x = p(y): a near-vertical trace
    c = Centerline.from_poly([1e-3, 0.0, 300.0], 0, 190, axis='y')
    x, y = c(c.length/2)
    assert abs(float(x) - (300 + 1e-3*float(y)**2)) < 1e-4
    # S-shaped curve that is multi-valued in x and in y
    t = np.linspace(0, 1, 60)
    xs = 300 + 80*np.sin(2*np.pi*t)
    ys = 30 + 140*t + 30*np.sin(4*np.pi*t)
    c = Centerline.from_points(xs, ys)
    x, y = c(np.linspace(0, c.length, 50))
    s, u = c.project(x, y)
    assert np.max(np.abs(u)) < 1e-6
    assert np.all(np.diff(s) > 0)


def test_from_points_smoothing():
    x = np.linspace(0, 500, 400)
    ytrue = 100 + 0.05*x - 5e-5*x**2
    c = Centerline.from_points(x, ytrue + rng.normal(0, 0.1, x.size), nknots=6)
    s, u = c.project(x, ytrue)
    assert np.std(u) < 0.03


# --- Profiles ---------------------------------------------------------------

@pytest.mark.parametrize('prof', [
    GaussianProfile(SmoothFunction.poly([1.5, 0.3], [0, 100]), center=0.3),
    BoxcarProfile(-2.0, 3.0),
    EmpiricalProfile(np.linspace(-6, 6, 61), [0, 100],
                     [np.exp(-0.5*np.linspace(-6, 6, 61)**2),
                      np.exp(-np.abs(np.linspace(-6, 6, 61)))]),
])
def test_profiles_normalized(prof):
    u = np.linspace(-10, 10, 20001)
    for s in [0.0, 37.0, 100.0]:
        p = prof(u, np.full(u.size, s))
        assert _trap(p, u) == pytest.approx(1.0, abs=2e-3)
        assert float(prof.integrate(-10.0, 10.0, s)) == pytest.approx(1.0, abs=1e-6)
        a, b = -0.7, 1.9
        uu = np.linspace(a, b, 5001)
        num = _trap(prof(uu, np.full(uu.size, s)), uu)
        assert float(prof.integrate(a, b, s)) == pytest.approx(num, abs=2e-3)


# --- Aperture ---------------------------------------------------------------

def curved_trace(tilt=None, sigma=1.6):
    cl = Centerline.from_poly([2e-4, -0.1, 60.0], 20, 580)
    return Trace(cl, sigma=SmoothFunction.poly([sigma, 0.2], [0, cl.length]), tilt=tilt)


@pytest.mark.parametrize('tilt', [None, 0.1, SmoothFunction.poly([0.05, 0.1], [0, 600])])
def test_coordinate_roundtrip(tilt):
    ap = curved_trace(tilt=tilt)
    s0 = rng.uniform(0, ap.length, 500)
    u0 = rng.uniform(-6, 6, 500)
    x, y = ap.to_pixel(s0, u0)
    s, u = ap.to_trace(x, y)
    assert np.max(np.abs(s-s0)) < 1e-6
    assert np.max(np.abs(u-u0)) < 1e-6


def test_tilt_moves_iso_wavelength_line():
    cl = Centerline.line(0, 100, 500, 100)
    ap = Aperture(cl, lower=-5, upper=5, tilt=0.2)
    # a point 5 px above the centre at s=200 lies on the line through x=200+5 tan(0.2)
    x, y = ap.to_pixel(200.0, 5.0)
    assert float(x) == pytest.approx(200 + 5*np.sin(0.2))
    assert float(y) == pytest.approx(100 + 5*np.cos(0.2))


@pytest.mark.parametrize('tilt', [None, 0.15])
def test_render_conserves_flux_trace(tilt):
    ap = curved_trace(tilt=tilt)
    im = ap.render(SHAPE, flux=10.0)
    assert im.sum() == pytest.approx(10*ap.length, rel=2e-4)


@pytest.mark.parametrize('tilt', [None, 0.2])
def test_render_conserves_flux_slit(tilt):
    R = 80.0
    cl = Centerline.from_function(lambda t: (300+R*np.cos(t), 100+0.9*R*np.sin(t)), 0.3, 2.8)
    ap = Aperture(cl, lower=-3, upper=4, tilt=tilt)
    im = ap.render(SHAPE, flux=2.0, oversample=9)
    assert im.sum() == pytest.approx(2*ap.length, rel=2e-3)


def test_footprint_area_and_mask():
    cl = Centerline.line(50, 60, 550, 110)
    ap = Aperture(cl, lower=-4, upper=4)
    fp = ap.footprint(SHAPE)
    assert len(fp) == pytest.approx(8*ap.length, rel=0.02)
    assert np.all(np.abs(fp.u) <= 4) and np.all((fp.s >= 0) & (fp.s <= ap.length))
    assert ap.mask(SHAPE).sum() == len(fp)


def test_wavelength_solution():
    ap = curved_trace()
    ap.wavelength = SmoothFunction.poly([5000.0, 500.0, -3.0], [0, ap.length])
    w0 = np.array([4600.0, 5000.0, 5400.0])
    x, y = ap.from_spectral(w0, np.zeros(3))
    w, u = ap.to_spectral(x, y)
    assert np.allclose(w, w0, atol=1e-3)
    ap.wavelength = SmoothFunction.poly([0.0, 0.0, 1.0], [0, ap.length])
    with pytest.raises(ValueError):
        ap.wave_to_s(0.5)


def test_aperture_dict_roundtrip():
    ap = curved_trace(tilt=0.1)
    ap.wavelength = SmoothFunction.poly([5000.0, 500.0], [0, ap.length])
    ap2 = Aperture.from_dict(ap.to_dict())
    assert isinstance(ap2, Trace)
    s = np.linspace(0, ap.length, 20)
    assert np.allclose(ap2.to_pixel(s, 2.0), ap.to_pixel(s, 2.0))
    assert np.allclose(ap2.profile(1.0, s), ap.profile(1.0, s))
    assert np.allclose(ap2.wavelength(s), ap.wavelength(s))


# --- ApertureSet ------------------------------------------------------------

def test_from_tracefinder(tracelist, traces_image):
    im, err, truth = traces_image
    aps = ApertureSet.from_tracefinder(tracelist, shape=im.shape)
    assert len(aps) == 3
    x = truth['x'][100:-100].astype(float)
    for ap, yc, sig in zip(aps, truth['ycen'], truth['sigma']):
        s, u = ap.to_trace(x, yc[100:-100])
        assert np.max(np.abs(u)) < 0.05
        assert np.median(ap.sigma(s)) == pytest.approx(sig, rel=0.06)
    assert aps.overlaps() == []


def test_legacy_traces_conversion(tracelist):
    from prismatic import trace
    aps = trace.Traces(tracelist).to_apertureset(shape=SHAPE)
    assert len(aps) == 3 and aps.ids == [0, 1, 2]


def test_overlaps_labels_and_lookup():
    # extent is 4 sigma = 3.2 px: a and b overlap only near x=0
    a = Trace(Centerline.line(0, 100, 599, 100), sigma=0.8, id='a')
    b = Trace(Centerline.line(0, 104, 599, 110), sigma=0.8, id='b')
    c = Trace(Centerline.line(0, 160, 599, 160), sigma=0.8, id='c')
    aps = ApertureSet([c, a, b], shape=SHAPE)
    ov = aps.overlaps()
    assert len(ov) == 1 and ov[0][:2] == (1, 2) and ov[0][2] > 0
    lab = aps.labels()
    assert lab[160, 300] == 0 and lab[100, 5] == 1 and lab[30, 30] == -1
    assert lab[102, 5] == -2
    assert aps.apertures_at(5, 102) == [1, 2]
    aps.sort()
    assert aps.ids == ['a', 'b', 'c']


@pytest.mark.parametrize('ext', ['.fits', '.json'])
def test_apertureset_write_read(tmp_path, ext):
    aps = ApertureSet([curved_trace(tilt=0.1),
                       Aperture(Centerline.line(10, 150, 590, 160), lower=-3, upper=3,
                                kind='slit', meta={'name': 'slit 1'})],
                      shape=SHAPE, meta={'instrument': 'synthetic'})
    fn = tmp_path / ('aps' + ext)
    aps.write(str(fn))
    with pytest.raises(FileExistsError):
        aps.write(str(fn))
    new = ApertureSet.read(str(fn))
    assert len(new) == 2 and new.shape == SHAPE and new.meta == aps.meta
    assert new[1].kind == 'slit' and new[1].meta == {'name': 'slit 1'}
    for a, b in zip(aps, new):
        s = np.linspace(0, a.length, 30)
        assert np.allclose(a.to_pixel(s, 1.0), b.to_pixel(s, 1.0))
        assert np.array_equal(a.mask(SHAPE), b.mask(SHAPE))
