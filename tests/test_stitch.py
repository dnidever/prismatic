"""Tests of joining slit spectra split between two chips of a mosaic."""

import numpy as np
import pytest

from prismatic.aperture import Centerline, SmoothFunction, Trace
from prismatic.extract.linear import Spectrum
from prismatic.pipeline.stitch import (chip_position, edge_ends, match_chip_pair, join_spectra,
                                       _strip_chip)

NY, NX = 400, 200          # chip shape (dispersion along y)
DISP = 1.1                 # Angstrom per pixel
GAP = 50.0                 # pixels between the chips


def _trace(x0, y0, x1, y1, w0, id):
    """A straight trace with a linear wavelength solution starting at (x0, y0).

    Parameters
    ----------
    x0, y0, x1, y1 : float
        End points (s = 0 at the first).
    w0 : float
        Wavelength at s = 0 (Angstrom); it rises by DISP per pixel of s.
    id : object
        Aperture id.

    Returns
    -------
    Trace
    """
    cl = Centerline.line(x0, y0, x1, y1)
    L = cl.length
    wf = SmoothFunction.poly([w0 + DISP*L/2, DISP*L/2], [0.0, L])
    return Trace(cl, wavelength=wf, id=id)


def _chips():
    """Two chips like IMACS 4 and 7: B is turned by 180 degrees.

    On chip A the spectra run up (wavelength rising with y) and leave the
    chip at its top edge; on chip B (rotated) they come in at B's top edge
    and the wavelength rises as y falls.  Cross positions map as
    ``x_b = 199 - x_a``.

    Returns
    -------
    aps_a, aps_b : list of Trace
    truth : set of tuple
        The (id_a, id_b) pairs that are one slit.
    """
    aps_a, aps_b, truth = [], [], set()
    for k, (x, ystart) in enumerate([(20, 100), (55, 150), (90, 220), (130, 260), (170, 330)]):
        # piece on A from ystart to past the top edge
        a = _trace(x, ystart, x + 1.0, NY + 2, 5700.0 + 40*k, 'a%d' % k)
        wedge = float(a.wavelength(a.length))
        # piece on B: from B's top edge downward, continuing after the gap
        xb = 199 - (x + 1.0)
        b = _trace(xb, NY + 2, xb - 0.5, 200, wedge + DISP*GAP, 'b%d' % k)
        aps_a.append(a); aps_b.append(b); truth.add(('a%d' % k, 'b%d' % k))
    # slits wholly on one chip (no edge), and a decoy at B's bottom edge
    aps_a.append(_trace(110, 20, 110, 300, 5700.0, 'a_in'))
    aps_b.append(_trace(60, 350, 60, 50, 6000.0, 'b_in'))
    aps_b.append(_trace(75, 300, 75, -2, 9000.0, 'b_low'))
    return aps_a, aps_b, truth


def test_chip_position_reads_imacs_offsets_and_detsec():
    assert chip_position({'CHOFFX': 639.386, 'CHOFFY': -417.792, 'SCALE': 0.2}) == \
        pytest.approx((3196.93, -2088.96))
    assert chip_position({'DETSEC': '[2049:4096,1:4096]'}) == pytest.approx((3072.5, 2048.5))
    assert chip_position({'CHOFFX': 1.0, 'CHOFFY': 2.0}) is None       # no pixel scale
    assert chip_position({}) is None


def test_strip_chip_keeps_the_exposure_and_stack_names():
    assert _strip_chip('/d/ift1055c4.fits.gz', '4') == 'ift1055'
    assert _strip_chip('stack_ift1055c4+2', '4') == 'stack_ift1055+2'
    assert _strip_chip('r0012_chip07.fits', '7') == 'r0012'
    assert _strip_chip('r0012.fits', '7') == 'r0012'


def test_edge_ends_find_the_ends_at_the_dispersion_edges():
    aps_a, aps_b, _ = _chips()
    ea = edge_ends(aps_a, (NY, NX), 'y', {j: True for j in range(len(aps_a))})
    assert sorted(e['id'] for e in ea) == ['a%d' % k for k in range(5)]
    assert all(e['edge'] == 'high' and e['grad'] == pytest.approx(DISP, rel=1e-3) for e in ea)
    eb = edge_ends(aps_b, (NY, NX), 'y', {j: True for j in range(len(aps_b))})
    byid = {e['id']: e for e in eb}
    assert byid['b0']['edge'] == 'high' and byid['b0']['grad'] == pytest.approx(-DISP, rel=1e-3)
    assert byid['b_low']['edge'] == 'low'
    assert 'b_in' not in byid


def test_match_finds_rotation_edges_gap_and_slits():
    aps_a, aps_b, truth = _chips()
    rel_a = {j: True for j in range(len(aps_a))}
    rel_b = {j: True for j in range(len(aps_b))}
    rel_b[2] = False           # one piece without a reliable solution: paired by position
    ea = edge_ends(aps_a, (NY, NX), 'y', rel_a)
    eb = edge_ends(aps_b, (NY, NX), 'y', rel_b)
    m = match_chip_pair(ea, eb)
    assert m is not None
    assert (m['edge_a'], m['edge_b'], m['sign']) == ('high', 'high', -1)
    assert m['gap'] == pytest.approx(GAP, abs=1.0)
    assert m['nvote'] == 4 and m['runner_up'] < m['nvote']
    found = {(ea[i]['id'], eb[j]['id']) for i, j in m['pairs']}
    assert found == truth


def test_match_needs_enough_agreeing_slits():
    aps_a, aps_b, _ = _chips()
    ea = edge_ends(aps_a[:2], (NY, NX), 'y', {0: True, 1: True})
    eb = edge_ends(aps_b[:2], (NY, NX), 'y', {0: True, 1: True})
    assert match_chip_pair(ea, eb, minpairs=3) is None


def _spectrum(ap, id):
    """Fake extracted spectrum of a trace: one sample per pixel of s.

    Parameters
    ----------
    ap : Trace
    id : object

    Returns
    -------
    Spectrum
        Flux 100 on A-type pieces, with the wavelength from the trace.
    """
    s = np.arange(0.0, ap.length)
    n = s.size
    return Spectrum(id, s, np.full(n, 100.0), np.ones(n), np.zeros(n, int), np.ones(n),
                    wave=ap.wavelength(s))


def test_join_puts_blue_piece_first_and_keeps_every_sample():
    aps_a, aps_b, _ = _chips()
    ea = edge_ends(aps_a, (NY, NX), 'y', {j: True for j in range(len(aps_a))})
    eb = edge_ends(aps_b, (NY, NX), 'y', {j: True for j in range(len(aps_b))})
    a, b = aps_a[0], aps_b[0]
    end_a = [e for e in ea if e['id'] == 'a0'][0]
    end_b = [e for e in eb if e['id'] == 'b0'][0]
    spa, spb = _spectrum(a, 'a0'), _spectrum(b, 'b0')
    spb.flux[:] = 80.0
    # give the red piece first: the order must come from the gradients
    sp = join_spectra(spb, spa, end_b, end_a, GAP)
    assert len(sp) == len(spa) + len(spb)
    assert np.all(np.diff(sp.wave) > 0)
    assert [p['id'] for p in sp.meta['parts']] == ['a0', 'b0']
    assert sp.meta['parts'][0]['n'] == len(spa)
    # the jump in s across the gap matches the jump in wavelength
    k = len(spa)
    assert sp.s[k] - sp.s[k-1] == pytest.approx(GAP + 1, abs=1.5)
    assert (sp.wave[k] - sp.wave[k-1])/DISP == pytest.approx(GAP + 1, abs=1.5)
    assert sp.meta['edge_ratio'] == pytest.approx(0.8)
    assert sp.meta['reliable']


def test_edges_come_from_the_traces_when_the_image_has_extra_rows():
    """IMACS frames carry extra (bias) rows past the data: the edge is where the traces stop."""
    aps_a, aps_b, truth = _chips()
    shape = (NY + 30, NX)          # IMACS: 64 extra rows on 4096
    ea = edge_ends(aps_a, shape, 'y', {j: True for j in range(len(aps_a))})
    eb = edge_ends(aps_b, shape, 'y', {j: True for j in range(len(aps_b))})
    assert sorted(e['id'] for e in ea if e['edge'] == 'high') == ['a%d' % k for k in range(5)]
    m = match_chip_pair(ea, eb)
    assert m is not None
    assert {(ea[i]['id'], eb[j]['id']) for i, j in m['pairs']} == truth


def test_join_keeps_the_wavelengths_of_the_solved_piece():
    """One piece without a wavelength solution: NaN there, the other piece keeps its own."""
    aps_a, aps_b, _ = _chips()
    ea = edge_ends(aps_a, (NY, NX), 'y', {j: True for j in range(len(aps_a))})
    eb = edge_ends(aps_b, (NY, NX), 'y', {})
    end_a = [e for e in ea if e['id'] == 'a1'][0]
    end_b = [e for e in eb if e['id'] == 'b1'][0]
    end_b = dict(end_b, grad=np.nan, wave=np.nan)
    spa, spb = _spectrum(aps_a[1], 'a1'), _spectrum(aps_b[1], 'b1')
    spb.wave = None
    sp = join_spectra(spa, spb, end_a, end_b, GAP)
    n = len(spa)
    assert [p['id'] for p in sp.meta['parts']] == ['a1', 'b1']
    assert np.all(np.isfinite(sp.wave[:n])) and np.all(np.isnan(sp.wave[n:]))
    assert np.all(np.diff(sp.wave[:n]) > 0)
    assert not sp.meta['reliable']
