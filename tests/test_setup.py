"""Tests of setup grouping (prismatic.classify.group_setups)."""
import numpy as np

from prismatic.classify import group_setups


def _profile(centers, n=400, width=6.0, amps=None):
    """A cross-dispersion profile with Gaussian apertures.

    Parameters
    ----------
    centers : sequence of float
        Aperture centers (pixels).
    n : int, optional
        Profile length.  Default 400.
    width : float, optional
        Gaussian sigma of each aperture.  Default 6.
    amps : sequence of float, optional
        Aperture amplitudes.  Default all 1.

    Returns
    -------
    ndarray
        The profile.
    """
    x = np.arange(n, dtype=float)
    amps = np.ones(len(centers)) if amps is None else amps
    return sum(a*np.exp(-0.5*((x - c)/width)**2) for a, c in zip(amps, centers))


def _feats(profiles):
    """Feature dicts holding only the cross profile."""
    return [{'cross': p} for p in profiles]


def test_two_real_setups_stay_apart():
    """Frames go with the flats whose apertures they share."""
    a = np.arange(30, 380, 40.0)
    b = a + 20
    prof = [_profile(a), _profile(a), _profile(b), _profile(b),
            _profile(a, width=3), _profile(b, width=3)]
    types = ['flat', 'flat', 'flat', 'flat', 'arc', 'arc']
    sets = group_setups(types, _feats(prof), [(400, 400)]*6)
    assert len(sets) == 2
    assert sets[0]['flat'] == [0, 1] and sets[0]['arc'] == [4]
    assert sets[1]['flat'] == [2, 3] and sets[1]['arc'] == [5]


def test_odd_flat_does_not_take_the_arcs():
    """One odd flat (another lamp color) makes its own group, but the arcs,
    which match no group clearly, join the main group, and the odd group is
    dropped."""
    rng = np.random.default_rng(0)
    c = np.arange(30, 380, 25.0)
    flat = _profile(c, width=9)
    odd = _profile(c, width=9, amps=np.linspace(0.1, 3, c.size))**2
    arc = rng.uniform(0, 1, 400)**20                   # sparse, unlike any flat
    prof = [flat, flat*1.01, flat*0.99, odd, arc, arc[::-1], flat*0.2 + 0.01]
    types = ['flat', 'flat', 'flat', 'flat', 'arc', 'arc', 'science']
    sets = group_setups(types, _feats(prof), [(400, 400)]*7)
    assert len(sets) == 1
    assert sets[0]['flat'] == [0, 1, 2]
    assert sets[0]['arc'] == [4, 5] and sets[0]['science'] == [6]


def test_instruments_of_the_same_shape_are_split():
    """Two arms with detectors of the same shape (Magellan MIKE blue and red)
    are two setups, and each arm's sparse arcs stay with its own flats, even
    though they match no flat clearly (they used to join the main group)."""
    rng = np.random.default_rng(1)
    a = np.arange(30, 380, 13.0)
    flat_b, flat_r = _profile(a, width=4), _profile(a + 6, width=4, amps=np.linspace(2, 0.2, a.size))
    arc_b, arc_r = rng.uniform(0, 1, 400)**20, rng.uniform(0, 1, 400)**20
    prof = [flat_b, flat_b, flat_b, flat_r, flat_r, arc_b, arc_r, flat_b*0]
    types = ['flat', 'flat', 'flat', 'flat', 'flat', 'arc', 'arc', 'bias']
    inst = ['MIKE-Blue']*3 + ['MIKE-Red']*2 + ['MIKE-Blue', 'MIKE-Red', None]
    sets = group_setups(types, _feats(prof), [(400, 400)]*8, instruments=inst)
    assert len(sets) == 2
    byflat = {tuple(s['flat']): s for s in sets}
    assert byflat[(0, 1, 2)]['arc'] == [5] and byflat[(3, 4)]['arc'] == [6]
    # a frame without an instrument name (the bias) goes to both
    assert all(s['bias'] == [7] for s in sets)
    # without names the red arc joins the main (blue) group, as before
    old = group_setups(types, _feats(prof), [(400, 400)]*8)
    assert sum(len(s['arc']) for s in old) == 2


def test_fully_lit_long_slit_flats_share_a_setup():
    """Lamp and twilight flats of a slit filling the window are one setup."""
    from prismatic.classify.setup import group_setups, _fully_lit
    ny = 120
    yy = np.arange(ny)
    lamp = 1000 + 4000*np.sin(np.pi*(yy + 20)/(ny + 40))      # vignetted
    sky = 20000 + 80*yy                                      # nearly flat
    assert _fully_lit(lamp) and _fully_lit(sky)
    fib = np.where((yy % 10) < 4, 3000.0, 5.0)               # fibers: dark gaps
    assert not _fully_lit(fib)
    feats = [{'cross': lamp}, {'cross': sky}, {'cross': lamp*0.5 + 5}]
    s = group_setups(['flat', 'flat', 'arc'], feats, [(ny, 600)]*3)
    assert len(s) == 1 and sorted(s[0]['flat']) == [0, 1]
