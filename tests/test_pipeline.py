"""Tests of the automatic layer: detector basics, frame sorting, reduce()."""

import json
import os
import numpy as np
import pytest

from prismatic.simulate import simulate_night
from prismatic.io import read_frames
from prismatic.io.frames import header_type
from prismatic.detector import (find_overscan, subtract_overscan, read_noise, measure_gain,
                                combine, cosmic_ray_mask)
from prismatic.classify import classify_frames
from prismatic.pipeline import reduce, DecisionLog

SMALL = dict(shape=(128, 600), naper=4, nbias=3, ndark=2, nflat=2, narc=2, nsci=2, nstd=1,
             oversample=3)


@pytest.fixture(scope='module')
def fiber_night(tmp_path_factory):
    d = str(tmp_path_factory.mktemp('fiber'))
    truth = simulate_night(d, kind='fiber', seed=3, **SMALL)
    return d, truth


@pytest.fixture(scope='module')
def slit_night(tmp_path_factory):
    d = str(tmp_path_factory.mktemp('slit'))
    truth = simulate_night(d, kind='slit', seed=4, headers='none', **SMALL)
    return d, truth


def _prepared(d):
    fr = read_frames(d)
    bright = max(fr, key=lambda f: np.percentile(f.data, 99))
    sec = find_overscan(bright.data, others=[f.data for f in fr])
    return fr, sec, [subtract_overscan(f.data, sec) for f in fr]


def test_header_type_words():
    assert header_type('Bias') == 'bias'
    assert header_type('ZERO') == 'bias'
    assert header_type('LAMP FLAT') == 'flat'
    assert header_type('COMP') == 'arc'
    assert header_type('ThAr') == 'arc'
    assert header_type('OBJECT') == 'science'
    assert header_type('') is None
    assert header_type(None) is None


def test_read_frames(fiber_night):
    d, truth = fiber_night
    fr = read_frames(d)
    assert [f.name for f in fr] == truth['files']        # truth.json is skipped
    assert fr[0].exptime == 0.0 and fr[0].header_type == 'bias'
    assert fr[0].shape == (128, 600 + truth['overscan'])


def test_overscan_and_detector(fiber_night):
    d, truth = fiber_night
    fr, sec, ims = _prepared(d)
    nx = truth['shape'][1]
    cols = [sl for ax, sl in sec['overscan'] if ax == 1]
    assert len(cols) == 1 and cols[0].start >= nx and cols[0].stop == nx + truth['overscan']
    assert not [sl for ax, sl in sec['overscan'] if ax == 0]   # unlit rows are not overscan
    assert sec['level'] == pytest.approx(truth['bias_level'], abs=1)
    bias = [im for im, t in zip(ims, truth['types']) if t == 'bias']
    rn = read_noise(bias[0], bias[1])
    assert rn == pytest.approx(truth['readnoise']/truth['gain'], rel=0.05)
    mb = combine(bias)
    flats = [im - mb for im, t in zip(ims, truth['types']) if t == 'flat']
    g, n = measure_gain(flats[0], flats[1], rn=rn)
    assert g == pytest.approx(truth['gain'], rel=0.06)


def test_cosmic_ray_mask():
    rng = np.random.default_rng(2)
    y, x = np.mgrid[0:60, 0:200]
    im = 2000*np.exp(-0.5*((y - 30.3)/1.3)**2)                    # a trace along x
    im += 3000*np.exp(-0.5*((x - 100.4)/1.06)**2)*(np.abs(y - 15) < 8)   # a line in a 'slit'
    im = rng.poisson(im + 20).astype(float)
    hits = [(10, 40), (45, 150), (30, 60), (50, 10)]
    for yy, xx in hits:
        im[yy, xx] += 3000
    im[5, 170] += 2500                                           # a 2-pixel track
    im[5, 171] += 2500
    cr = cosmic_ray_mask(im, np.sqrt(np.maximum(im, 1)))
    for yy, xx in hits:
        assert cr[yy, xx]
    assert cr[5, 170] and cr[5, 171]
    assert cr.sum() <= len(hits) + 2 + 2


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_classify_sky_dominated_science(tmp_path, seed):
    # in some nights the faint object is swamped by sky lines and the science
    # frames pass the arc rule; they are told apart by their different lines
    # and their cosmic rays (slit night seed 3 failed before this was added)
    d = str(tmp_path/'n')
    truth = simulate_night(d, kind='slit', seed=seed, headers='none')
    fr, sec, ims = _prepared(d)
    types, conf, feats, axis = classify_frames(ims, names=[f.name for f in fr], rn=sec['noise'])
    assert types == truth['types']


@pytest.mark.parametrize('which', ['fiber', 'slit'])
def test_classify_without_headers(which, fiber_night, slit_night):
    d, truth = fiber_night if which == 'fiber' else slit_night
    fr, sec, ims = _prepared(d)
    log = DecisionLog()
    types, conf, feats, axis = classify_frames(ims, names=[f.name for f in fr],
                                               rn=sec['noise'], log=log)
    assert axis == 'x'
    assert types == truth['types']
    assert min(conf) >= 0.5
    assert len(log.find('classify')) == len(fr) + 1


def test_classify_transposed(fiber_night):
    d, truth = fiber_night
    fr, sec, ims = _prepared(d)
    types, conf, feats, axis = classify_frames([im.T for im in ims], rn=sec['noise'])
    assert axis == 'y'
    assert types == truth['types']


def test_wrong_header_is_caught(tmp_path):
    truth = simulate_night(str(tmp_path), kind='fiber', seed=5, wrong_header=9, **SMALL)
    fr, sec, ims = _prepared(str(tmp_path))
    log = DecisionLog()
    types, conf, feats, axis = classify_frames(
        ims, exptimes=[f.exptime for f in fr], header_types=[f.header_type for f in fr],
        names=[f.name for f in fr], rn=sec['noise'], log=log)
    assert types == truth['types']
    warns = [e for e in log if e['decision'] == 'warning']
    assert len(warns) == 1 and warns[0]['subject'] == truth['files'][9]
    # an override wins and is logged
    types2, _, _, _ = classify_frames(ims, names=[f.name for f in fr], rn=sec['noise'], log=log,
                                      overrides={truth['files'][0]: 'dark'})
    assert types2[0] == 'dark'
    assert log.find('classify', truth['files'][0])[-1]['source'] == 'override'


def _lam_truth(truth, x, k, x0=0):
    """True wavelength at data-section column x (x0: start of the data section)."""
    nx = truth['shape'][1]
    t = (x + x0 + truth['shifts'][k] - nx/2)/(nx/2)
    return truth['lam0'] + truth['disp']*(nx/2)*(t - 0.04*t**2 + 0.01*t**3)


def _match(truth, ap):
    xm, ym = ap.centerline(ap.length/2)
    return int(np.argmin(np.abs(np.array([a['y0'] for a in truth['apertures']]) - ym)))


def test_reduce_fiber_night(fiber_night, tmp_path):
    d, truth = fiber_night
    R = reduce(d, linelist=truth['linelist'], outdir=str(tmp_path))
    assert R.types == truth['types']
    assert R.detector['gain'] == pytest.approx(truth['gain'], rel=0.06)
    s = R.setups[0]
    assert s['kind'] == 'fiber' and len(s['apertures']) == truth['naper']
    for j, ap in enumerate(s['apertures']):
        assert s['solutions'][j].meta['reliable']
        sm = np.linspace(0, ap.length, 30)
        x, _ = ap.centerline(sm)
        err = np.abs(ap.wavelength(sm) - _lam_truth(truth, x, _match(truth, ap),
                                                    R.detector['origin'][1]))/truth['disp']
        assert err.max() < 0.1
    sci = [f for f, t in zip(truth['files'], truth['types']) if t in ('science', 'standard')]
    assert sorted(R.spectra) == sorted(sci)
    assert 'setup 1: fiber' in R.summary()
    # products
    assert os.path.exists(os.path.join(str(tmp_path), 'decisions.json'))
    assert os.path.exists(os.path.join(str(tmp_path), 'apertures_setup1.fits'))
    assert os.path.exists(os.path.join(str(tmp_path), 'spec_' + sci[0].replace('.fits', '') + '.fits'))
    log = DecisionLog.read(os.path.join(str(tmp_path), 'decisions.json'))
    assert len(log) == len(R.log)
    # the summary of main numbers, and the step times
    with open(os.path.join(str(tmp_path), 'summary.json')) as f:
        m = json.load(f)
    assert m['setups'][0]['napertures'] == truth['naper']
    assert m['setups'][0]['nreliable'] == truth['naper']
    assert sorted(m['types'].values()) == sorted(truth['types'])
    assert {'classify', 'apertures', 'extract'} <= set(m['timing'])
    assert m['time_total'] > 0


def test_parallel_extraction_matches_serial(fiber_night, slit_night):
    """Frames extracted by worker processes give the same spectra and log."""
    import sys
    if not sys.platform.startswith('linux'):
        pytest.skip('parallel extraction uses fork (Linux only)')
    for d, truth in (fiber_night, slit_night):
        R1 = reduce(d, linelist=truth['linelist'], nproc=1)
        R2 = reduce(d, linelist=truth['linelist'], nproc=2)
        assert sorted(R1.spectra) == sorted(R2.spectra)
        for name in R1.spectra:
            for a, b in zip(R1.spectra[name].spectra, R2.spectra[name].spectra):
                assert np.array_equal(a.flux, b.flux, equal_nan=True)
        strip = lambda log: [(e['step'], e['subject'], json.dumps(e['decision']))
                             for e in log if e['step'] != 'timing']
        assert strip(R1.log) == strip(R2.log)


def test_reduce_slit_night_without_headers(slit_night):
    d, truth = slit_night
    R = reduce(d, linelist=truth['linelist'])
    assert R.types == truth['types']
    s = R.setups[0]
    assert s['kind'] == 'slit' and len(s['apertures']) == truth['naper']
    assert R.detector['origin'] == (0, 0)          # no unlit columns cropped
    assert len(R.log.find('tilt')) == truth['naper']
    gain = truth['gain']
    ex = R.spectra[[f for f, t in zip(truth['files'], truth['types']) if t == 'science'][0]]
    assert ex.method == 'optimal' and len(ex) == truth['naper']
    for j, (sp, ap) in enumerate(zip(ex, s['apertures'])):
        k = _match(truth, ap)
        assert ap.wavelength is not None
        sm = np.linspace(0, ap.length, 30)
        x, _ = ap.centerline(sm)
        err = np.abs(ap.wavelength(sm) - _lam_truth(truth, x, k, R.detector['origin'][1]))/truth['disp']
        assert err.max() < 0.3            # includes extrapolation beyond the last arc line
        sol = s['solutions'].get(j)
        inner = (sm > sol.x.min()) & (sm < sol.x.max()) if sol is not None else slice(None)
        assert err[inner].max() < 0.1
        lam = ap.wavelength(sp.s)
        a = np.ones_like(lam)
        for w in (4861.3, 5175.0, 5892.9, 6562.8, 8542.1, 8662.1):
            a -= 0.4*np.exp(-0.5*((lam - w)/3.0)**2)
        expect = truth['objects'][k]*(lam/6000.)**-1*a*15/gain
        r = np.nanmedian((sp.flux/sp.width)[10:-10]/expect[10:-10])
        assert r == pytest.approx(1.0, abs=0.06)


def test_reduce_without_linelist(fiber_night):
    d, truth = fiber_night
    R = reduce(d, solve_wavelength=True)
    assert 'solutions' not in R.setups[0]
    assert R.log.find('wavecal', 'linelist')[0]['source'] == 'default'
    assert len(R.spectra) == 3


def test_fiber_flat_and_sky(fiber_night):
    d, truth = fiber_night
    R = reduce(d, linelist=truth['linelist'])
    s = R.setups[0]
    thr = np.array(truth['throughput'])
    order = [_match(truth, ap) for ap in s['apertures']]
    for j, k in enumerate(order):
        assert np.nanmedian(s['throughput'][j]) == pytest.approx(thr[k]/np.median(thr), rel=0.01)
    sci = [f for f, t in zip(truth['files'], truth['types']) if t == 'science'][0]
    cal = R.calibrated[sci]
    true_sky = sorted(j for j, k in enumerate(order) if truth['objects'][k] is None)
    assert sorted(sp_i for sp_i, sp in enumerate(cal) if sp.meta['sky_fiber']) == true_sky
    ratios = []
    for j, (sp, k) in enumerate(zip(cal, order)):
        f = sp.flux/sp.width
        if truth['objects'][k] is None:
            # sky fibers: nothing left but noise
            assert abs(np.nanmedian(f[20:-20])) < 1.0
            continue
        lam = sp.wave
        a = np.ones_like(lam)
        for w in (4861.3, 5175.0, 5892.9, 6562.8, 8542.1, 8662.1):
            a -= 0.4*np.exp(-0.5*((lam - w)/3.0)**2)
        expect = truth['objects'][k]*(lam/6000.)**-1*a*15/truth['gain']
        ratios.append(np.nanmedian(f[20:-20]/expect[20:-20]))
    # after flat-fielding all fibers share one throughput (the median)
    assert np.allclose(ratios, np.median(thr), rtol=0.05)


def test_cli(tmp_path, fiber_night, capsys):
    from prismatic.cli import main
    d, truth = fiber_night
    assert main(['version']) == 0
    assert main(['classify', d]) == 0
    assert main(['classify', d, '--json']) == 0
    lines = str(tmp_path/'lines.txt')
    np.savetxt(lines, truth['linelist'])
    out = str(tmp_path/'out')
    assert main(['run', d, '-o', out, '-l', lines, '-q']) == 0
    assert os.path.exists(os.path.join(out, 'decisions.json'))
    assert any(n.startswith('skysub_') for n in os.listdir(out))
    assert os.path.exists(os.path.join(out, 'lsf_setup1.fits'))
    # refuses to overwrite without --force; "reduce" is the same command
    assert main(['run', d, '-o', out, '-l', lines, '-q']) == 1
    assert main(['reduce', d, '-o', out, '-l', lines, '-q', '-f', '-t', truth['files'][0] + '=bias']) == 0
    capsys.readouterr()
    assert main(['log', out, '-s', 'classify']) == 0
    assert 'classify' in capsys.readouterr().out
    assert main(['log', out, '-w']) == 0
    # errors are one line and exit 1; usage errors exit 2
    assert main(['run', str(tmp_path/'missing'), '-q']) == 1
    with pytest.raises(SystemExit) as e:
        main(['run', d, '--type', 'r0001.fits=banana'])
    assert e.value.code == 2
