"""Tests of the flat-versus-standard rule in frame classification.

A flat of packed, curved echelle orders (or a long slit) puts most of its
cross-dispersion light in one region, as a single star does, but it lights
much more of the detector.  Found on Magellan/FIRE data (2026-12-30), whose flats were called
standards.
"""
import numpy as np

from prismatic.classify.frames import classify_frames, frame_features


def _echelle_flat(level=3000.0, seed=0, n=400):
    """A flat of 12 packed, curved orders filling about 60% of the slit axis.

    Parameters
    ----------
    level : float, optional
        Order brightness in ADU.  Default 3000.
    seed : int, optional
        Noise seed.  Default 0.
    n : int, optional
        Image size in pixels.  Default 400.

    Returns
    -------
    ndarray
        The image (dispersion along x), with read noise of 5 ADU.
    """
    y, x = np.mgrid[:n, :n]
    im = np.zeros((n, n))
    for k in range(12):
        yc = 0.2*n + 0.05*n*k + 0.04*n*((x - n/2)/(n/2))**2
        im += level*(np.abs(y - yc) < 0.021*n)
    return im + np.random.default_rng(seed).normal(0, 5, im.shape)


def _star(level=5000.0, seed=0, n=400):
    """A single narrow stellar trace (sigma 1.5 pixels), as in a slit.

    Parameters
    ----------
    level : float, optional
        Peak in ADU.  Default 5000.
    seed : int, optional
        Noise seed.  Default 0.
    n : int, optional
        Image size in pixels.  Default 400.

    Returns
    -------
    ndarray
        The image (dispersion along x), with read noise of 5 ADU.
    """
    y, x = np.mgrid[:n, :n]
    im = level*np.exp(-0.5*((y - n/2 - 0.01*(x - n/2))/1.5)**2)
    return im + np.random.default_rng(seed).normal(0, 5, im.shape)


def test_dominant_region_and_lit_fraction():
    """Both frames have one dominant region; only the flat lights much of the
    detector."""
    f = frame_features(_echelle_flat(), 5.0)
    s = frame_features(_star(), 5.0)
    assert f['dominance'] > 0.5 and s['dominance'] > 0.5
    assert f['lit'] > 0.4 and s['lit'] < 0.1
    assert f['dom_width'] > 0.4 and s['dom_width'] < 0.05


def test_echelle_flats_are_flats_without_headers():
    """Packed-order flats are flats and a narrow trace is a standard, from the
    pixels alone (no header types)."""
    ims = [_echelle_flat(seed=1), _echelle_flat(seed=2), _star(seed=3)]
    types, conf, _, _ = classify_frames(ims, exptimes=[10.0, 10.0, 10.0],
                                        names=['f1', 'f2', 's1'], rn=5.0)
    assert types[:2] == ['flat', 'flat']
    assert types[2] == 'standard'


def test_dim_flat_joins_the_flats_by_profile():
    """A flat from a much dimmer lamp is still a flat: it is lit like the others."""
    from prismatic.classify import classify_frames
    rng = np.random.default_rng(12)
    ny, nx = 200, 300
    y = np.arange(ny)[:, None]
    # five slits across the detector, smooth along the dispersion (x)
    prof = sum(((y > 20 + 36*k) & (y < 46 + 36*k)).astype(float) for k in range(5))
    shape = prof*np.ones((1, nx))*(1 + 0.2*np.sin(np.arange(nx)/50.0))[None, :]
    bright = [shape*20000 + rng.normal(0, 5, (ny, nx)) for _ in range(3)]
    dim = shape*3000 + rng.normal(0, 5, (ny, nx))          # 15% of the flats
    star = np.exp(-0.5*((y - 100)/2.0)**2)*np.ones((1, nx))*8000 + rng.normal(0, 5, (ny, nx))
    ims = bright + [dim, star]
    types, conf, feats, axis = classify_frames(ims, exptimes=[10.0]*5, rn=5.0)
    assert types[:4] == ['flat']*4
    assert types[4] in ('standard', 'science')


def _slit_set(seed=21, ny=200, nx=400):
    """Flats, an arc with one bright wide box, a science frame and a direct image.

    Five slits across the detector (dispersion along x).  The arc has narrow
    lines in the slits plus one alignment box: a hole much brighter than the
    slits whose lines are 40 pixels wide along the dispersion (as in an
    IMACS slit mask).  The direct image is a field of round stars on a sky.

    Parameters
    ----------
    seed : int, optional
        Noise seed.  Default 21.
    ny, nx : int, optional
        Image size in pixels.  Defaults 200 and 400.

    Returns
    -------
    list of ndarray
        Two flats, the arc, the science frame and the image.
    """
    rng = np.random.default_rng(seed)
    y = np.arange(ny)[:, None]
    x = np.arange(nx)[None, :]
    prof = sum(((y > 20 + 36*k) & (y < 46 + 36*k)).astype(float) for k in range(5))
    flats = [prof*20000*np.ones((1, nx)) + rng.normal(0, 5, (ny, nx)) for _ in range(2)]
    lines = sum(np.exp(-0.5*((x - c)/1.5)**2) for c in np.linspace(20, 380, 25))
    arc = prof*3000*lines
    box = ((y >= 96) & (y < 100)).astype(float)
    wide = sum(((x > c - 20) & (x < c + 20)).astype(float) for c in (60, 200, 330))
    arc = arc + box*60000*wide + rng.normal(0, 5, (ny, nx))
    sky = sum(np.exp(-0.5*((x - c)/1.5)**2) for c in (50, 120, 250, 310))
    sci = prof*(200 + 400*sky) + np.exp(-0.5*((y - 33)/2.0)**2)*1500 + rng.normal(0, 5, (ny, nx))
    img = np.full((ny, nx), 300.0)
    for _ in range(60):
        yc, xc, a = rng.uniform(0, ny), rng.uniform(0, nx), rng.uniform(2000, 20000)
        img += a*np.exp(-0.5*((y - yc)**2 + (x - xc)**2)/2.0**2)
    img = img + rng.normal(0, 5, (ny, nx))
    return flats + [arc, sci, img]


def test_an_arc_with_a_bright_alignment_box_is_an_arc():
    """One feature much brighter than the slits does not hide the arc lines."""
    types, conf, feats, axis = classify_frames(_slit_set(), exptimes=[5.0, 5.0, 1.0, 1200.0, 10.0],
                                               rn=5.0)
    assert axis == 'x'
    assert types[2] == 'arc'
    assert feats[2]['lineness'] > 0.5


def test_a_direct_image_is_typed_from_the_header():
    """A frame taken without the disperser is 'image'; its pixels alone do not decide.

    A field of stars and the dots of an echelle arc look alike to the
    pixel features, so the header (DISPERSR = 'f/2-Imaging') makes the call.
    """
    ims = _slit_set()
    ex = [5.0, 5.0, 1.0, 1200.0, 10.0]
    types, conf, feats, axis = classify_frames(ims, exptimes=ex, rn=5.0)
    assert types[:2] == ['flat', 'flat']
    assert types[3] in ('science', 'standard')
    assert types[4] != 'image'                 # no header: not called an image
    assert feats[4]['along'] < 0.5 and feats[0]['along'] > 0.9
    types, conf, feats, axis = classify_frames(ims, exptimes=ex, rn=5.0,
                                               header_types=[None]*4 + ['image'])
    assert types[4] == 'image' and conf[4] >= 0.9


def test_imaging_mode_reads_the_disperser_card():
    """Only disperser cards that all name an imaging mode make a direct image."""
    from prismatic.io import imaging_mode
    assert imaging_mode({'DISPERSR': 'f/2-Imaging'})
    assert imaging_mode({'GRISM': 'Open'})
    assert not imaging_mode({'DISPERSR': 'Gri-300-26.7'})
    assert not imaging_mode({'GRISM': 'Open', 'GRATING': '600l/mm'})
    assert not imaging_mode({'OBJECT': 'HR6998', 'EXPTYPE': 'Object'})


def _long_slit_night(seed=5, ny=120, nx=600):
    """A long slit filling the detector, dispersion along x.

    Returns a projector flat, a twilight flat (with absorption lines), a
    HeAr-like arc (lines crossing the whole slit), a bias and a star.
    Everything is smoothest along the slit (y), which once made the
    dispersion-axis vote pick y.
    """
    rng = np.random.default_rng(seed)
    x = np.arange(nx)
    y = np.arange(ny)[:, None]
    sed = 3000*(0.6 + 0.4*np.sin(np.pi*x/nx))
    flat = np.tile(sed, (ny, 1))
    tw = flat*(1 - sum(0.3*np.exp(-0.5*((x - c)/2.0)**2) for c in rng.uniform(20, nx-20, 25)))
    arc = np.zeros((ny, nx))
    for c, a in zip(rng.uniform(10, nx-10, 40), 10**rng.uniform(2, 4.3, 40)):
        arc += a*np.exp(-0.5*((x - c)/1.3)**2)
    star = 20 + 4000*np.exp(-0.5*((y - ny/2)/2.0)**2)*np.ones(nx)*(0.6 + 0.4*np.sin(np.pi*x/nx))
    ims = [flat, tw, arc, np.zeros((ny, nx)), star]
    return [im + rng.normal(0, 5, im.shape) + rng.normal(0, np.sqrt(np.maximum(im, 0))) for im in ims]


def test_long_slit_arcs_set_the_dispersion_axis():
    """Long-slit arcs (header says arc) vote for their lined axis: x here."""
    ims = _long_slit_night()
    ht = ['flat', 'flat', 'arc', 'bias', 'science']
    types, conf, feats, axis = classify_frames(ims, exptimes=[5.0, 10.0, 30.0, 0.0, 300.0],
                                               header_types=ht, rn=5.0)
    assert axis == 'x'
    assert types[2] == 'arc' and types[4] in ('science', 'standard')
    # the same frames turned by 90 degrees give y
    types, conf, feats, axis = classify_frames([im.T for im in ims],
                                               exptimes=[5.0, 10.0, 30.0, 0.0, 300.0],
                                               header_types=ht, rn=5.0)
    assert axis == 'y'
