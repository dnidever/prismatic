"""Tests of the QA report (prismatic.qa) on a small synthetic night."""

import json
import os
import re
import shutil
import numpy as np
import pytest

from prismatic.simulate import simulate_night
from prismatic.pipeline import reduce
from prismatic.qa import make_report, write_qa_products, bin_image
from prismatic.qa.plots import decimate, robust_limits
from prismatic.qa.report import _disagree, _wave_from_log

SMALL = dict(shape=(128, 600), naper=4, nbias=3, ndark=2, nflat=2, narc=2, nsci=2, nstd=1,
             oversample=3)


@pytest.fixture(scope='module')
def reduced(tmp_path_factory):
    """A reduced fiber night with fake Doppler results for one frame."""
    from astropy.table import Table
    raw = str(tmp_path_factory.mktemp('raw'))
    out = str(tmp_path_factory.mktemp('out'))
    truth = simulate_night(raw, kind='fiber', seed=3, **SMALL)
    R = reduce(raw, linelist=truth['linelist'], outdir=out)
    # a fake Doppler step for the first science frame: a table and models
    name = R.frames[R.setups[0]['science'][0]].name
    sps = R.calibrated[name]
    rows, models = [], {}
    for k, sp in enumerate(sps):
        rows.append({'frame': name, 'id': str(sp.id), 'sky_fiber': False, 'snr': 20.0,
                     'status': 'star' if k < 2 else 'no stellar features', 'is_star': k < 2,
                     'feature_sigma': 30.0, 'vrel': 10.0 + k, 'vrelerr': 0.5, 'bc': 1.0,
                     'vhelio': 11.0 + k, 'teff': 5000.0, 'tefferr': 50.0, 'logg': 2.5,
                     'loggerr': 0.1, 'feh': -0.5, 'feherr': 0.05, 'chisq': 1.1,
                     'chi2_flat': 5.0, 'lsf_from': 'lsf', 'degrade': 1.0, 'error': ''})
        if k < 2:
            w = np.asarray(sp.wave, float)
            models[str(sp.id)] = {'wave': w.astype(np.float32),
                                  'flux': np.ones(w.size, np.float32),
                                  'err': np.full(w.size, 0.05, np.float32),
                                  'model': np.ones(w.size, np.float32)*0.99,
                                  'mask': np.zeros(w.size, bool)}
    t = Table(rows=rows, names=list(rows[0].keys()))
    base = os.path.splitext(name)[0]
    t.write(os.path.join(out, 'stars_{}.fits'.format(base)), overwrite=True)
    R.doppler_models = {name: models}
    return R, out, base


def _html(path):
    with open(path) as f:
        return f.read()


def test_qa_products(reduced):
    from astropy.io import fits
    R, out, base = reduced
    written = write_qa_products(R, out)
    names = sorted(os.path.basename(p) for p in written)
    assert names == ['qa_doppler_{}.fits'.format(base), 'qa_images_setup1.fits',
                     'qa_wave_setup1.fits']
    with fits.open(os.path.join(out, 'qa_images_setup1.fits')) as hl:
        assert hl['FLAT'].data.shape == R.setups[0]['master_flat'].shape
        assert hl['FLAT'].header['BINX'] == 1
    with fits.open(os.path.join(out, 'qa_wave_setup1.fits')) as hl:
        apt = hl['APERTURES'].data
        assert len(apt) == len(R.setups[0]['apertures'])
        assert np.all(apt['reliable'])
        lines = hl['LINES'].data
        # the residuals of the matched lines are small (simulated arcs)
        assert len(lines) > 20 and np.median(np.abs(lines['resid_pix'])) < 0.1
        assert hl['ARCS'].data.shape[0] == len(apt)


def test_make_report(reduced):
    R, out, base = reduced
    index = make_report(out, reduction=R, raise_errors=True)
    qa = os.path.dirname(index)
    assert index == os.path.join(out, 'qa', 'index.html')
    text = _html(index)
    for part in ('Night summary', 'Frames', 'Warnings', 'setup1.html'):
        assert part in text
    # self-contained: nothing from the internet
    for fn in os.listdir(qa):
        if fn.endswith('.html'):
            assert not re.search(r'(src|href)="https?://', _html(os.path.join(qa, fn))), fn
    naper = len(R.setups[0]['apertures'])
    for j in range(naper):
        assert os.path.exists(os.path.join(qa, 'setup1_ap{:d}.html'.format(j)))
    # previous/next navigation
    ap1 = _html(os.path.join(qa, 'setup1_ap1.html'))
    assert 'href="setup1_ap0.html" id="prev"' in ap1
    assert 'href="setup1_ap2.html" id="next"' in ap1
    last = _html(os.path.join(qa, 'setup1_ap{:d}.html'.format(naper - 1)))
    assert 'id="next"' not in last
    # the plots exist and images are lazily loaded
    img = os.path.join(qa, 'img')
    for fn in ('setup1_flat.png', 'setup1_flat_thumb.png', 'setup1_wave.png', 'setup1_lsf.png',
               'setup1_ap0_wave.png', 'setup1_ap0_spec.png', 'setup1_ap0_doppler.png',
               'setup1_f_{}_000.png'.format(base)):
        assert os.path.getsize(os.path.join(img, fn)) > 1000, fn
    assert 'loading="lazy"' in _html(os.path.join(qa, 'setup1.html'))
    # the Doppler fits are shown for the frame that has them, not the others
    assert 'Doppler fits' in ap1
    fp = _html(os.path.join(qa, 'setup1_f_{}.html'.format(base)))
    assert 'Doppler: 2 stars of' in fp and 'vhelio' in fp


def test_report_without_qa_products(reduced, tmp_path):
    """Older products (no qa_*.fits): the wavelength table comes from the log."""
    R, out, base = reduced
    d = str(tmp_path / 'old')
    shutil.copytree(out, d, ignore=shutil.ignore_patterns('qa_*', 'qa'))
    index = make_report(d, raise_errors=True)
    setup = _html(os.path.join(os.path.dirname(index), 'setup1.html'))
    assert 'From the decision log' in setup
    assert 'No master images' in setup
    with open(os.path.join(d, 'decisions.json')) as f:
        log = json.load(f)
    t = _wave_from_log(log, 1, len(R.setups[0]['apertures']))
    assert np.all(t['solved']) and np.all(t['reliable'])


def test_frame_highlights(reduced, tmp_path):
    """Header-vs-pixel disagreements and low confidences are marked in the frame table."""
    from astropy.table import Table
    R, out, base = reduced
    d = str(tmp_path / 'hl')
    shutil.copytree(out, d, ignore=shutil.ignore_patterns('qa'))
    ft = Table.read(os.path.join(d, 'frames.ecsv'))
    ft['header_type'] = ft['header_type'].astype('U16')
    ft['header_type'][0] = 'arc'
    ft['confidence'][1] = 0.3
    ft.write(os.path.join(d, 'frames.ecsv'), overwrite=True)
    text = _html(make_report(d))
    assert '<tr class="bad"><td>{}</td>'.format(ft['name'][0]) in text
    assert '<tr class="warn"><td>{}</td>'.format(ft['name'][1]) in text
    assert _disagree('science', 'standard') is False
    assert _disagree('flat', 'None') is False
    assert _disagree('flat', 'arc') is True


def test_mosaic_layout(reduced, tmp_path):
    """A mosaic: one card per chip, pages prefixed with the chip."""
    R, out, base = reduced
    d = str(tmp_path / 'mosaic')
    os.makedirs(d)
    for c in ('1', '2'):
        shutil.copytree(out, os.path.join(d, 'chip' + c), ignore=shutil.ignore_patterns('qa'))
    with open(os.path.join(out, 'summary.json')) as f:
        summ = json.load(f)
    summ['detectors'] = ['1', '2']
    summ['setups'] = [dict(s, detector=c) for c in ('1', '2') for s in summ['setups']]
    with open(os.path.join(d, 'summary.json'), 'w') as f:
        json.dump(summ, f)
    for fn in ('frames.ecsv', 'decisions.json'):
        shutil.copy(os.path.join(out, fn), d)
    index = make_report(d, raise_errors=True)
    text = _html(index)
    assert 'chip1_setup1.html' in text and 'chip2_setup1.html' in text
    assert os.path.exists(os.path.join(d, 'qa', 'chip2_setup1_ap0.html'))


def test_cli_qa(reduced, capsys):
    from prismatic.cli import main
    R, out, base = reduced
    assert main(['qa', out, '--max-apertures', '2', '-q']) == 0
    assert os.path.exists(os.path.join(out, 'qa', 'index.html'))
    assert main(['qa', os.path.join(out, 'qa')]) == 1      # not a product directory
    assert 'no summary.json' in capsys.readouterr().err


def test_decimate_and_limits():
    x = np.arange(100000, dtype=float)
    y = np.zeros_like(x)
    y[54321] = 100.0                      # a one-sample spike survives
    xd, yd, (ed,) = decimate(x, y, 2000, extra=[np.ones_like(x)])
    assert xd.size <= 2000 and yd.max() == 100.0 and np.allclose(ed, 1.0)
    xm, ym, _ = decimate(x, y, 1000, mode='mean')
    assert xm.size <= 1000 and ym.max() < 100.0
    xs, ys, _ = decimate(x[:10], y[:10], 2000)
    assert xs.size == 10
    lo, hi = robust_limits(np.r_[np.random.default_rng(1).normal(0, 1, 1000), 1e6])
    assert hi < 100


def test_bin_image():
    im = np.arange(5000*3000, dtype=float).reshape(5000, 3000)
    b, f = bin_image(im, maxsize=2048)
    assert f == 3 and b.shape == (1666, 1000) and b.dtype == np.float32
    assert np.isclose(b[0, 0], im[:3, :3].mean())
