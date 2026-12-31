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
