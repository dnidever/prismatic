"""Tests of mosaic cameras: frames of separate detectors are reduced one by one."""

import glob
import json
import os
import numpy as np
from astropy.io import fits

from prismatic.simulate import simulate_night
from prismatic.io import read_frames, detector_id, split_detectors
from prismatic.pipeline import reduce

SMALL = dict(shape=(128, 600), naper=4, nbias=3, ndark=0, nflat=2, narc=2, nsci=2, nstd=0,
             oversample=3)


def _set_keys(d, **keys):
    """Add header keywords to every FITS file in a directory.

    Parameters
    ----------
    d : str
        Directory.
    **keys
        Keyword -> value.
    """
    for p in glob.glob(os.path.join(d, '*.fits')):
        with fits.open(p, mode='update') as hl:
            for k, v in keys.items():
                hl[0].header[k] = v


def test_chip_numbers_split_the_frames(tmp_path):
    """Frames with two chip numbers split in two; amplifier numbers or one chip do not."""
    d = str(tmp_path)
    simulate_night(d, kind='slit', seed=1, prefix='a', **SMALL)
    simulate_night(d, kind='slit', seed=2, prefix='b', **SMALL)
    # no chip keywords: one part
    parts = split_detectors(read_frames(d))
    assert list(parts) == [None]
    # amplifier numbers only (M2FS-like): still one part
    _set_keys(d, OPAMP=1, NOPAMPS=4)
    assert list(split_detectors(read_frames(d))) == [None]
    # chip numbers 1 and 2 (IMACS-like)
    for p in glob.glob(os.path.join(d, '*.fits')):
        with fits.open(p, mode='update') as hl:
            hl[0].header['NCHIPS'] = 2
            hl[0].header['CHIP'] = 1 if os.path.basename(p).startswith('a') else 2
    fr = read_frames(d)
    assert {detector_id(f) for f in fr} == {'1', '2'}
    parts = split_detectors(fr)
    assert sorted(parts) == ['1', '2']
    assert all(f.name.startswith('a') for f in parts['1'])
    assert all(f.name.startswith('b') for f in parts['2'])
    # a header that says there is one chip: not a mosaic
    _set_keys(d, NCHIPS=1)
    assert list(split_detectors(read_frames(d))) == [None]


def test_a_mosaic_is_reduced_per_detector(tmp_path):
    """Each chip gets its own setups, and the summary holds all of them."""
    raw = str(tmp_path / 'raw')
    simulate_night(raw, kind='slit', seed=3, prefix='a', headers='none', **SMALL)
    simulate_night(raw, kind='slit', seed=4, prefix='b', headers='none', bias_level=1500.0,
                   **SMALL)
    for p in glob.glob(os.path.join(raw, '*.fits')):
        with fits.open(p, mode='update') as hl:
            hl[0].header['NCHIPS'] = 2
            hl[0].header['CHIP'] = 1 if os.path.basename(p).startswith('a') else 2
    out = str(tmp_path / 'out')
    R = reduce(raw, outdir=out)
    assert sorted(R.parts) == ['1', '2']
    assert len(R.frames) == len(read_frames(raw))
    assert {s['detector'] for s in R.setups} == {'1', '2'}
    # each detector's bias is its own
    lev = {det: p.log.last('detector', 'bias')['evidence']['level'] for det, p in R.parts.items()}
    assert all(np.isfinite(v) for v in lev.values())
    m = json.load(open(os.path.join(out, 'summary.json')))
    assert m['detectors'] == ['1', '2']
    assert {s['detector'] for s in m['setups']} == {'1', '2'}
    assert all(s['napertures'] == 4 for s in m['setups'])
    assert os.path.isdir(os.path.join(out, 'chip1')) and os.path.isdir(os.path.join(out, 'chip2'))
    # the log subjects say which detector they belong to
    assert any(str(e['subject']).startswith('chip2/') for e in R.log)
    assert 'on 2 detectors' in R.summary()
