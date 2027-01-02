"""Tests for multi-amplifier assembly, file de-duplication, overscan hit rates and the Doppler step.

The synthetic detector imitates Magellan/M2FS: four amplifiers in a 2x2
mosaic, each read out from its outer corner (so three of the four files are
mirrored), each with its own bias, gain and overscan at the high-x and
high-y edges, written to ``<exposure>c1.fits`` ... ``c4.fits``.  Fibers are
tilted (so the left and right edges of a piece differ slightly), and there
is a dark gap between fiber bundles at the middle row, as on M2FS.
"""
import numpy as np
import pytest
from astropy.io import fits

from prismatic.io import read_frames, assemble_frames
from prismatic.io.frames import _dedupe

NY, NX = 120, 160          # light-sensitive pixels per amplifier
OS = 24                    # overscan width (columns and rows)
# amplifier -> (row, col) in the mosaic (row 0 at the bottom) and flip code
TRUE_POS = {1: (1, 0), 2: (1, 1), 3: (0, 1), 4: (0, 0)}
TRUE_FLIP = {1: 2, 2: 3, 3: 1, 4: 0}
GAIN = {1: 0.60, 2: 0.63, 3: 0.57, 4: 0.66}      # e-/ADU
BIAS = {1: 850.0, 2: 840.0, 3: 900.0, 4: 760.0}


def _scene(kind, rng):
    """A full-detector image in electrons: a flat, an arc or a science frame.

    Parameters
    ----------
    kind : {'flat', 'arc', 'science'}
        What to draw.
    rng : numpy.random.Generator
        Random numbers.

    Returns
    -------
    numpy.ndarray
        Image of shape (2*NY, 2*NX).
    """
    ny, nx = 2*NY, 2*NX
    y, x = np.mgrid[0:ny, 0:nx].astype(float)
    # fiber centers: bundles of 6, with a gap of 40 rows around the middle
    centers = [c for c in np.arange(8, ny - 8, 7.0) if abs(c - ny/2) > 20]
    im = np.zeros((ny, nx))
    tilt = 0.012                                  # rows per column
    for c in centers:
        yc = c + tilt*(x - nx/2) + 2e-5*(x - nx/2)**2
        prof = np.exp(-0.5*((y - yc)/1.2)**2)
        if kind == 'flat':
            spec = 4000*(1 + 0.3*np.sin(x/90.0))
        elif kind == 'arc':
            spec = 50 + sum(8000*np.exp(-0.5*((x - xl)/1.3)**2)
                            for xl in (23, 61, 97, 140, 158, 171, 204, 250, 287, 301))
        else:
            spec = 300 + 30*rng.normal(size=nx)
        im += prof*spec
    im += 20.0                                    # scattered light
    return rng.poisson(np.clip(im, 0, None)).astype(float)


def _write_exposure(tmp_path, base, kind, rng, exptime):
    """Split a scene into four amplifier files with overscans.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory to write to.
    base : str
        Exposure name, e.g. ``'r0001'``.
    kind : str
        Passed to :func:`_scene`.
    rng : numpy.random.Generator
        Random numbers.
    exptime : float
        Exposure time for the header.

    Returns
    -------
    numpy.ndarray
        The scene in electrons (the truth).
    """
    sc = _scene(kind, rng)
    for amp in (1, 2, 3, 4):
        r, c = TRUE_POS[amp]
        piece = sc[r*NY:(r + 1)*NY, c*NX:(c + 1)*NX]
        f = TRUE_FLIP[amp]
        # store the piece as read: undo the flip
        if f & 1:
            piece = piece[:, ::-1]
        if f & 2:
            piece = piece[::-1, :]
        raw = np.zeros((NY + OS, NX + OS))
        raw[:NY, :NX] = piece/GAIN[amp]
        raw += BIAS[amp] + rng.normal(0, 3.0, raw.shape)
        h = fits.Header()
        h['EXPTIME'] = exptime
        h['OBJECT'] = kind
        h['NOPAMPS'] = 4
        h['OPAMP'] = amp
        h['EGAIN'] = GAIN[amp]
        h['DATASEC'] = '[1:{:d},1:{:d}]'.format(NX, NY)
        h['CHOFFX'] = -1.0 if c == 0 else 1.0
        h['CHOFFY'] = -1.0 if r == 0 else 1.0
        # a few cosmic rays on the detector (none in the overscan)
        if exptime > 100:
            yy = rng.integers(0, NY, 60)
            xx = rng.integers(0, NX, 60)
            raw[yy, xx] += 5000
        fits.writeto(tmp_path/'{:s}c{:d}.fits'.format(base, amp), raw.astype(np.float32), h)
    return sc


@pytest.fixture(scope='module')
def night(tmp_path_factory):
    """A small night: flat, arc and four science exposures of four amplifiers each."""
    tmp = tmp_path_factory.mktemp('m2fs')
    rng = np.random.default_rng(7)
    truth = {}
    truth['r0001'] = _write_exposure(tmp, 'r0001', 'flat', rng, 20.0)
    truth['r0002'] = _write_exposure(tmp, 'r0002', 'arc', rng, 10.0)
    for k in range(3, 7):
        truth['r{:04d}'.format(k)] = _write_exposure(tmp, 'r{:04d}'.format(k), 'science', rng, 600.0)
    return tmp, truth


def test_layout_flips_and_gains(night):
    """The pieces are placed, flipped and gain-matched as on the detector."""
    from prismatic.pipeline.log import DecisionLog
    tmp, truth = night
    log = DecisionLog()
    frames, lay = assemble_frames(read_frames(str(tmp)), log=log)
    assert len(frames) == 6
    assert sorted(f.name for f in frames)[0] == 'r0001.fits'
    assert lay['grid'] == (2, 2)
    # the header orients the mosaic, so the layout is the true one
    assert [tuple(p) for p in lay['position']] == [TRUE_POS[a] for a in (1, 2, 3, 4)]
    assert lay['flip'] == [TRUE_FLIP[a] for a in (1, 2, 3, 4)]
    assert lay['oriented_by'] == 'header'
    assert lay['score'] > lay['next_score']
    # gains relative to amplifier 1 (counts are multiplied by g_k/g_1)
    want = np.array([GAIN[a]/GAIN[1] for a in (1, 2, 3, 4)])
    assert np.allclose(lay['gain_factor'], want, rtol=0.02)
    # the assembled flat matches the truth in units of amplifier 1
    flat = [f for f in frames if f.name == 'r0001.fits'][0]
    assert flat.shape == (2*NY, 2*NX)
    ratio = np.median(flat.data[truth['r0001'] > 1000]/truth['r0001'][truth['r0001'] > 1000])
    assert ratio == pytest.approx(1/GAIN[1], rel=0.02)
    assert flat.readnoise == pytest.approx(3.0, rel=0.3)
    assert any(e['subject'] == 'amplifiers' for e in log)


def test_no_header_hints_still_continuous(night, tmp_path):
    """Without CHOFFX/CHOFFY the mosaic may be mirrored, but it is still continuous."""
    tmp, truth = night
    for p in sorted(tmp.glob('r000[12]c*.fits')) + sorted(tmp.glob('r000[3-6]c*.fits')):
        d, h = fits.getdata(p, header=True)
        del h['CHOFFX'], h['CHOFFY']
        fits.writeto(tmp_path/p.name, d, h)
    frames, lay = assemble_frames(read_frames(str(tmp_path)))
    assert lay['oriented_by'] == 'default'
    assert lay['flip'][0] == 0                    # first amplifier left as stored
    flat = [f for f in frames if f.name == 'r0001.fits'][0].data
    t = truth['r0001']
    # equal to the truth up to a mirror image of the whole mosaic
    cands = [t, t[:, ::-1], t[::-1, :], t[::-1, ::-1]]
    best = max(np.corrcoef(flat.ravel(), c.ravel())[0, 1] for c in cands)
    assert best > 0.999


def test_single_files_untouched(tmp_path):
    """Frames without amplifier tokens pass through unchanged."""
    rng = np.random.default_rng(0)
    for name in ('obj1.fits', 'obj2.fits'):
        fits.writeto(tmp_path/name, rng.normal(100, 5, (40, 50)).astype(np.float32))
    frames = read_frames(str(tmp_path))
    out, lay = assemble_frames(frames)
    assert lay is None and [f.name for f in out] == ['obj1.fits', 'obj2.fits']


def test_dedupe_prefers_uncompressed():
    """A compressed copy next to the uncompressed file is dropped."""
    paths = ['/d/a.fits', '/d/a.fits.fz', '/d/b.fits.gz', '/d/c.fits']
    assert _dedupe(paths) == ['/d/a.fits', '/d/b.fits.gz', '/d/c.fits']


def test_parallel_overscan_with_some_hits():
    """An overscan strip with a few hits (charge trails) is still found."""
    from prismatic.detector import find_overscan
    rng = np.random.default_rng(3)
    ny, nx, os_ = 200, 220, 30

    def frame(level, crs):
        """One raw frame with overscan at the top and right."""
        im = rng.normal(800, 3, (ny + os_, nx + os_))
        im[:ny, :nx] += level
        yy, xx = rng.integers(0, ny, crs), rng.integers(0, nx, crs)
        im[yy, xx] += 3000
        # a few hits in the parallel overscan rows (far fewer than on the detector)
        im[ny + rng.integers(2, os_, 2), rng.integers(0, nx, 2)] += 3000
        return im
    bright = frame(5000, 0)
    others = [frame(50, 400) for _ in range(6)]
    sec = find_overscan(bright, others=others)
    ys, xs = sec['data']
    assert abs(ys.stop - ny) <= 3 and abs(xs.stop - nx) <= 3


def test_barycentric_from_header():
    """The barycentric correction is read from site, pointing and time keywords."""
    from prismatic.analysis import barycentric_correction
    h = fits.Header()
    h['SITELAT'], h['SITELONG'], h['SITEALT'] = -29.01423, -70.69242, 2450
    h['RA'], h['DEC'] = ' 14:01:13.7', '-42:56:24.8'
    h['MJD'] = 56715.33741
    h['EXPTIME'] = 600.0
    v = barycentric_correction(h)
    assert v == pytest.approx(24.16, abs=0.05)
    del h['SITELAT']
    assert barycentric_correction(h) is None


def test_fit_stars_feature_test(monkeypatch):
    """Spectra with lines are stars, featureless ones are not; low S/N is skipped."""
    from prismatic.analysis import doppler as D
    from prismatic.extract.linear import Spectrum

    def fake_fit(args):
        """Stand-in for Doppler: the 'model' is the true line pattern."""
        wave, flux, err, mask, lsfpars, bc, air, header = args
        norm = flux/np.median(flux)
        lines = 1 - 0.3*np.exp(-0.5*((wave - 5100)/1.5)**2) - 0.3*np.exp(-0.5*((wave - 5200)/1.5)**2)

        class S:
            """Minimal Spec1D-like container."""
            pass
        sm, md = S(), S()
        sm.flux, sm.err, sm.mask = norm, err/np.median(flux), mask
        md.flux = lines
        out = {'error': '', 'vrel': 12.0, 'vrelerr': 0.5, 'teff': 5000.0, 'tefferr': 50.0,
               'logg': 2.5, 'loggerr': 0.1, 'feh': -1.0, 'feherr': 0.05, 'chisq': 1.0}
        out['feature_sigma'], out['chi2_model'], out['chi2_flat'] = D._feature_sigma(sm, md)
        return out

    monkeypatch.setattr(D, '_fit_one', fake_fit)
    monkeypatch.setattr(D, 'doppler_available', lambda: True)
    rng = np.random.default_rng(5)
    wave = np.linspace(5000, 5300, 600)
    s = np.arange(600.0)
    star = 1000*(1 - 0.3*np.exp(-0.5*((wave - 5100)/1.5)**2) - 0.3*np.exp(-0.5*((wave - 5200)/1.5)**2))
    sky = np.full(600, 1000.0)
    specs = []
    for k, f in enumerate((star, sky, sky*0.001)):
        err = np.sqrt(np.maximum(f, 1))
        flux = f + rng.normal(0, 1, 600)*err
        specs.append(Spectrum(k, s, flux, 1/err**2, np.zeros(600, int), np.ones(600), wave=wave))
    specs.append(Spectrum(3, s, star, np.ones(600), np.zeros(600, int), np.ones(600)))   # no wave
    t = D.fit_stars(specs, header=None)
    assert list(t['status']) == ['star', 'no stellar features', 'low S/N', 'no wavelengths']
    assert t['is_star'][0] and not t['is_star'][1]
    assert np.isnan(t['vhelio'][0])           # no header, no barycentric correction


# --- classification fixes found on the M2FS data -------------------------------

def test_object_names_lamps_and_flats():
    """OBJECT strings that name a lamp or flat give a header hint; target names do not."""
    from prismatic.io.frames import object_type
    assert object_type('SMASH Field THAr') == 'arc'
    assert object_type('SMASH Field NeHgArXe') == 'arc'
    assert object_type('HD176047 ThArNe') == 'arc'
    assert object_type('SMASH Field Quartz') == 'flat'
    assert object_type('1x2 Bias (daytime)') == 'bias'
    for target in ('SMASH Field', 'Arcturus', 'Hearth', 'Neptune', 'Omega Cen EP9'):
        assert object_type(target) is None


def test_curved_arc_lines_are_arcs():
    """Arc lines that curve across a tall detector are still seen as lines."""
    from prismatic.classify import classify_frames
    from prismatic.classify.frames import _lineness
    rng = np.random.default_rng(2)
    ny, nx = 600, 800
    y, x = np.mgrid[0:ny, 0:nx].astype(float)
    centers = np.arange(10, ny - 10, 8.0)
    fib = sum(np.exp(-0.5*((y - c)/1.3)**2) for c in centers)
    # lines curve by 15 pixels between the middle and the ends of the slit
    shift = 15.0*((y - ny/2)/(ny/2))**2
    lines = sum(3000*np.exp(-0.5*((x - xl - shift)/1.4)**2) for xl in np.arange(30, nx - 30, 23.0))
    arc = rng.poisson(fib*(lines + 300) + 20).astype(float)
    flat = rng.poisson(fib*6000*(1 + 0.2*np.sin(x/150)) + 20).astype(float)
    sci = rng.poisson(fib*(40 + 0*x) + 20).astype(float)
    whole = np.mean(arc[fib.mean(axis=1) > 0.3], axis=0)
    from scipy.ndimage import median_filter
    q = whole - median_filter(whole, 31)
    L_whole = np.clip(q, 0, None).sum()/whole.sum()
    L_band = _lineness(arc, 20.0)[0]
    assert L_band > L_whole + 0.15
    types, conf, feats, axis = classify_frames([flat, arc, sci], exptimes=[20.0, 10.0, 600.0],
                                               names=['f', 'a', 's'], rn=3.0)
    assert types == ['flat', 'arc', 'science']


def test_header_biassec_confirms_an_overscan_strip():
    """With too few cosmic rays to tell, a strip matching BIASSEC is still found."""
    from prismatic.detector import find_overscan
    from prismatic.detector.basics import header_bias_section
    rng = np.random.default_rng(7)
    ny, nx, nos = 100, 400, 40
    def frame(level):
        im = np.full((ny, nx), 460.0) + rng.normal(0, 4.5, (ny, nx))
        im[:, :nx-nos] += level
        return im
    bright = frame(20000)
    others = [frame(300) for _ in range(4)]      # short exposures: no cosmic rays
    sec = find_overscan(bright, others=others)
    assert sec['data'][1].stop == nx            # cannot tell from the pixels
    hb = header_bias_section({'BIASSEC': '[{:d}:{:d},1:{:d}]'.format(nx-nos+11, nx, ny)})
    sec = find_overscan(bright, others=others, header_bias=hb)
    assert abs(sec['data'][1].stop - (nx - nos)) <= 3
    assert header_bias_section({'BIASSEC': 'none'}) is None


def test_barycentric_from_observatory_name():
    """A header with only OBSERVAT = 'CTIO' gets the site from astropy."""
    from prismatic.analysis import barycentric_correction
    from prismatic.analysis.doppler import site_from_name
    if site_from_name({'OBSERVAT': 'CTIO'}) is None:
        pytest.skip('astropy site registry not available (offline)')
    h = fits.Header()
    h['OBSERVAT'] = 'CTIO'
    h['RA'], h['DEC'] = '23:43:30.15', '-30:12:06.4'
    h['DATE-OBS'] = '2006-12-03T23:36:28.422'
    h['EXPTIME'] = 100.0
    v = barycentric_correction(h)
    assert v is not None and abs(v) < 30
    h2 = h.copy()
    h2['SITELAT'], h2['SITELONG'], h2['SITEALT'] = site_from_name({'OBSERVAT': 'CTIO'})
    assert v == pytest.approx(barycentric_correction(h2), abs=1e-6)
    assert site_from_name({'OBSERVAT': 'Las Campanas Observatory'}) is not None
    assert site_from_name({'OBSERVAT': 'Nowhere'}) is None
