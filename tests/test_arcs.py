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


def test_group_lamps_exposure_levels_and_saturation():
    """One lamp at four exposure levels (saturated long, noisy short) is one group."""
    rng = np.random.default_rng(8)
    x = np.arange(2000.0)

    def lamp(centers, amps):
        """Gaussian lines (sigma 1.3 samples) at `centers` with heights `amps`."""
        return sum(a*np.exp(-0.5*((x-c)/1.3)**2) for c, a in zip(centers, amps))

    c1, a1 = rng.uniform(20, 1980, 80), 10**rng.uniform(1, 4, 80)
    c2, a2 = rng.uniform(20, 1980, 80), 10**rng.uniform(1, 4, 80)
    spec = []
    for t in (10.6, 21.2, 31.8, 42.4):
        s = np.minimum(lamp(c1, a1)*t/10, 30000.0)          # long ones saturate
        spec.append(s + rng.normal(0, 30, x.size))
    spec.append(lamp(c2, a2)*3 + rng.normal(0, 30, x.size))  # another lamp
    feats = [{'spec': s} for s in spec]
    assert group_lamps(list(range(5)), feats) == [[0, 1, 2, 3], [4]]


def test_combine_exposures_adds_counts_and_rejects_cosmic_rays():
    """Frames of 10-40 s add up; cosmic rays go, saturated lines stay."""
    from prismatic.detector.basics import combine_exposures
    rng = np.random.default_rng(9)
    rate = np.full((60, 80), 2.0)
    rate[:, 40] = 3000.0                        # a bright line
    ts = [10.0, 20.0, 30.0, 40.0]
    ims = []
    for t in ts:
        im = rng.poisson(rate*t).astype(float)
        im = np.minimum(im, 60000.0)            # the 30 and 40 s lines saturate
        ims.append(im)
    ims[1][10, 10] += 5000.0                    # cosmic ray
    tot, nrej = combine_exposures(ims, ts, rn=3.0, gain=1.0)
    assert nrej >= 1 and abs(tot[10, 10] - 200) < 60
    assert abs(np.median(tot[:, :30]) - 200) < 10
    # the saturated line is kept as observed, not replaced
    assert np.allclose(tot[:, 40], sum(im[:, 40] for im in ims))


def _echelle_setup(seed=3, norder=10, npix=2000):
    """Synthetic echelle: orders with m*lambda(x) the same smooth function of x.

    Parameters
    ----------
    seed : int, optional
        Random seed.
    norder : int, optional
        Number of orders.
    npix : int, optional
        Order length in pixels (s = detector x).

    Returns
    -------
    truth : list of callable
        True lambda(s) of each aperture.
    lines : list of astropy.table.Table
        Detected lines (``x``, ``x_err``): 60% of the list lines in range
        plus 8 junk lines per order.
    ref : ReferenceIndex
        The line list.
    morder : list of int
        True order numbers (decreasing with the aperture index).
    """
    from astropy.table import Table
    from prismatic.wavecal import ReferenceIndex
    rng = np.random.default_rng(seed)
    morder = [29 - j for j in range(norder)]

    def mlam(x):
        """m*lambda (Angstrom) at detector column x."""
        u = np.asarray(x, float) - 1000.0
        return 260000.0 - 13.0*u - 1e-4*u**2

    truth = [(lambda s, m=m: mlam(s)/m) for m in morder]
    ref = np.sort(rng.uniform(8000, 14500, 450))
    xg = np.arange(npix, dtype=float)
    lines = []
    for j, m in enumerate(morder):
        wg = truth[j](xg)
        inr = ref[(ref > wg.min()) & (ref < wg.max())]
        xs = np.interp(inr, wg[::-1], xg[::-1])
        xs = xs[rng.random(xs.size) < 0.6]
        xs = np.sort(np.concatenate([xs + rng.normal(0, 0.03, xs.size),
                                     rng.uniform(10, npix - 10, 8)]))
        lines.append(Table({'x': xs, 'x_err': np.full(xs.size, 0.05)}))
    return truth, lines, ReferenceIndex(ref), morder


def test_echelle_chain_finds_order_numbers_and_solves_all_orders():
    """From one solved order the chain finds the order numbers and solves the rest."""
    from prismatic.pipeline.arcs import echelle_chain
    from prismatic.wavecal.match import refine_solution
    truth, lines, ref, morder = _echelle_setup()
    n = len(truth)
    npix = 2000
    j0 = 4
    seed = refine_solution(np.asarray(lines[j0]['x']), ref, truth[j0], (0.0, npix - 1.0),
                           x_err=np.asarray(lines[j0]['x_err']))
    assert seed is not None and seed.meta['p_false'] < 1e-3
    seed.meta['reliable'] = True
    sols = {j: None for j in range(n)}
    sols[j0] = seed
    xdisp = [(lambda s: np.asarray(s, float)) for _ in range(n)]
    new, mo = echelle_chain(sols, lines, xdisp, [npix - 1.0]*n, ref, pos=np.arange(n))
    assert [mo[j] for j in range(n)] == morder
    assert set(new) == set(range(n)) - {j0}
    s = np.linspace(0, npix - 1, 50)
    for j, sol in new.items():
        assert sol.meta['reliable']
        assert np.max(np.abs(sol(s) - truth[j](s))) < 0.05


def test_echelle_chain_leaves_unrelated_slits_alone():
    """Slits that are not echelle orders get no new solutions."""
    from prismatic.pipeline.arcs import echelle_chain
    from prismatic.wavecal.match import refine_solution
    truth, lines, ref, morder = _echelle_setup(seed=5)
    rng = np.random.default_rng(1)
    n = len(truth)
    # every slit but the seed sees unrelated lines
    from astropy.table import Table
    for j in range(n):
        if j != 4:
            xs = np.sort(rng.uniform(10, 1990, 40))
            lines[j] = Table({'x': xs, 'x_err': np.full(xs.size, 0.05)})
    seed = refine_solution(np.asarray(lines[4]['x']), ref, truth[4], (0.0, 1999.0),
                           x_err=np.asarray(lines[4]['x_err']))
    seed.meta['reliable'] = True
    sols = {j: None for j in range(n)}
    sols[4] = seed
    xdisp = [(lambda s: np.asarray(s, float)) for _ in range(n)]
    new, mo = echelle_chain(sols, lines, xdisp, [1999.0]*n, ref, pos=np.arange(n))
    assert new == {}
