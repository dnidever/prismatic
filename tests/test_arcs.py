"""Tests of the multi-lamp wavelength solution (prismatic.pipeline.arcs)."""

from types import SimpleNamespace

import numpy as np
import pytest

from prismatic.wavecal import ReferenceIndex
from prismatic.pipeline.arcs import solve_lamps, check_consistency, group_lamps


NPIX = 1500


def _true_wave(s, j):
    """True wavelength (Angstrom) at position s of aperture j: 1 A/px, shifted per aperture.

    Parameters
    ----------
    s : array_like
        Positions along the aperture (pixels).
    j : int
        Aperture index.

    Returns
    -------
    ndarray
        Wavelengths.
    """
    s = np.asarray(s, float)
    return 4000.0 + 0.8*j + 1.0*s + 2e-5*(s - 750)**2


def _setup(nap=10, seed=0):
    """Synthetic arcs of two lamps for `nap` apertures, and their line lists.

    The sparse lamp has 45 lines over the range; the dense lamp has about
    one line per 1.5 A (like ThAr at low resolution).

    Parameters
    ----------
    nap : int, optional
        Number of apertures.  Default 10.
    seed : int, optional
        Random seed.  Default 0.

    Returns
    -------
    lamps : list of dict
        ``'name'`` and ``'aex'`` (list of spectra with s, flux, err).
    lists : dict
        ``'sparse'`` and ``'dense'`` reference wavelengths.
    aps : list
        Aperture stand-ins with ``length`` and ``wavelength``.
    """
    rng = np.random.default_rng(seed)
    lo, hi = 3900.0, 5600.0
    sparse = np.sort(rng.uniform(lo, hi, 45))
    dense = np.sort(rng.uniform(lo, hi, int((hi - lo)/1.5)))
    s = np.arange(NPIX, dtype=float)
    lamps = []
    for name, lines, amp in (('sparse.fits', sparse, (300, 3000)), ('dense.fits', dense, (50, 800))):
        strengths = rng.uniform(*amp, lines.size)
        aex = []
        for j in range(nap):
            w = _true_wave(s, j)
            disp = np.gradient(w)
            flux = np.zeros(NPIX)
            for l0, a in zip(lines, strengths):
                flux += a*np.exp(-0.5*((w - l0)/(1.2*disp))**2)
            flux = flux + 20
            err = np.sqrt(flux + 9)
            aex.append(SimpleNamespace(s=s, flux=flux + rng.normal(0, 1, NPIX)*err, err=err))
        lamps.append({'name': name, 'aex': aex})
    aps = [SimpleNamespace(length=float(NPIX - 1), wavelength=None) for _ in range(nap)]
    return lamps, {'sparse': sparse, 'dense': dense}, aps


@pytest.fixture(scope='module')
def solved():
    """Solve the synthetic two-lamp setup once (lists given dense first)."""
    lamps, lists, aps = _setup()
    refs = [ReferenceIndex(lists['dense'], nnear=12), ReferenceIndex(lists['sparse'], nnear=12)]
    sols, info = solve_lamps(lamps, refs, aps, nseed=3)
    return lamps, lists, aps, sols, info


def test_sparse_lamp_is_primary_and_lists_are_matched(solved):
    """The sparse lamp seeds the solution and each lamp gets its own list."""
    lamps, lists, aps, sols, info = solved
    assert lamps[info['primary']]['name'] == 'sparse.fits'
    assert info['assign'][0][0] == 1        # sparse lamp -> sparse list (given second)
    assert info['assign'][1][0] == 0        # dense lamp -> dense list


def test_all_apertures_solved_and_accurate(solved):
    """Every aperture is reliable, uses both lamps, and is accurate (median 0.05 px, 0.2 px at the ends)."""
    lamps, lists, aps, sols, info = solved
    s = np.linspace(0, NPIX - 1, 200)
    for j, sol in sols.items():
        assert sol is not None and sol.meta['reliable']
        assert set(sol.meta['lamps']) == {'sparse.fits', 'dense.fits'}
        assert sol.meta['lamps']['dense.fits'] >= 10
        err = np.abs(sol(s) - _true_wave(s, j))
        assert np.max(err) < 0.2 and np.median(err) < 0.05
        assert aps[j].wavelength is not None


def test_consistency_flags_an_outlier(solved):
    """A solution far from the trend of the other apertures is flagged."""
    lamps, lists, aps, sols, info = solved
    sols = dict(sols)
    bad = sols[4]

    class Shifted:
        """A copy of a solution shifted by 40 A."""

        def __init__(self, base):
            self.base = base
            self.meta = {'reliable': True}

        def __call__(self, x):
            return self.base(x) + 40.0

    sols[4] = Shifted(bad)
    flagged = check_consistency(sols, aps)
    assert flagged == [4]
    assert sols[4].meta['inconsistent'] and not sols[4].meta['reliable']


class _Linear:
    """A linear wavelength solution ``w0 + d*x`` with a ``meta`` dict.

    Parameters
    ----------
    w0 : float
        Wavelength at x = 0 (Angstrom).
    d : float
        Dispersion (Angstrom per pixel).
    """

    def __init__(self, w0, d):
        self.w0, self.d = w0, d
        self.meta = {'reliable': True}

    def __call__(self, x):
        return self.w0 + self.d*np.asarray(x, float)


def _echelle(nord=21, m0=11, npix=2048.0, blaze=1.7e5, rpix=1.0/40000.0):
    """Linear solutions of synthetic echelle orders.

    Order m is centered at ``blaze/m`` (Angstrom) with dispersion
    ``rpix*lambda_c`` per pixel, as for an echelle at fixed blaze angle.

    Returns
    -------
    sols : dict
        Aperture index -> solution (index 0 is the reddest order).
    aps : list
        Objects with a ``length`` of `npix`.
    """
    sols, aps = {}, []
    for j in range(nord):
        wc = blaze/(m0 + j)
        d = rpix*wc
        sols[j] = _Linear(wc - 0.5*npix*d, d)
        aps.append(SimpleNamespace(length=npix))
    return sols, aps


def test_consistency_accepts_echelle_orders():
    """Orders whose ranges and dispersions change by 3x are all consistent."""
    sols, aps = _echelle()
    assert check_consistency(sols, aps) == []


def test_consistency_flags_a_wrong_echelle_order():
    """An order solved at the wavelengths of the next order is flagged, and an
    order with the right range but a wrong dispersion too."""
    sols, aps = _echelle()
    w = sols[8]
    sols[8] = _Linear(sols[9].w0, sols[9].d)          # one order off
    sols[14] = _Linear(sols[14].w0, 1.3*sols[14].d)   # dispersion 30% off
    flagged = check_consistency(sols, aps)
    assert sorted(flagged) == [8, 14]
    assert w is not sols[8]


def test_group_lamps_by_spectrum():
    """Frames with correlated spectra are one lamp; different spectra are not."""
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 1, 500)**8
    b = rng.uniform(0, 1, 500)**8
    feats = [{'spec': a}, {'spec': b}, {'spec': a*2 + rng.normal(0, 0.001, 500)}]
    assert group_lamps([0, 1, 2], feats) == [[0, 2], [1]]
