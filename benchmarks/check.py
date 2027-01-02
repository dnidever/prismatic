"""Check real-data reductions against what they must give.

Each night in ``nights.json`` lists the frame types it must find, what its
main setup must look like (kind, number of apertures, reliable wavelength
solutions and their range, which frames it holds), the most setups it may
have, and a time budget.  This script reads the ``summary.json`` that
:meth:`prismatic.pipeline.Reduction.write` puts in each night's output
directory and reports every check as PASS or FAIL.

Usage::

    python check.py nights.json --root /path/to/data [night ...]

The exit status is 1 if any check fails (or a night has no summary), so
the script can gate a change.

Expectation keys (all optional except ``raw``)
----------------------------------------------
raw : str
    Raw directory, relative to the data root.
out : str
    Output directory, relative to the data root.  Default: ``raw`` with
    its last part replaced by ``bench_out``.
linelists : list of str
    Line lists (relative to the data root), one ``-l`` each.
doppler : bool
    Run the Doppler step.
types : dict
    Regular expression on the frame name -> required type, or a list of
    allowed types.  Every frame whose name matches must have that type.
max_setups : int
    The most setups the night may have.
main : dict
    The setup with the most science frames must have: ``kind`` (str),
    ``napertures`` ([min, max]), ``nreliable_min`` (int),
    ``wave_within`` ([lo, hi]: all reliable wavelengths inside this range),
    ``max_core_rejected`` (float: the median share of object core pixels
    the slit extraction may reject; a profile that misses the star
    rejects most of them),
    ``min_frames`` (frame kind -> minimum number of frames, where the kind
    may join kinds with ``+``, e.g. ``"science+standard"``).
min_stars : dict
    Spectrum set name (a regular expression) -> minimum number of spectra
    called stars by the Doppler step.
min_stitched : int
    Mosaics: the fewest slits whose pieces on two chips must be joined
    (``summary['stitch']['nslits']``).
max_minutes : float
    Time budget for the whole reduction (from the step timings).
"""

import argparse
import json
import os
import re
import sys

__all__ = ['check_night', 'main_setup', 'load_nights']


def load_nights(path):
    """Read the expectations file.

    Parameters
    ----------
    path : str
        The JSON file; keys starting with ``_`` (comments) are skipped.

    Returns
    -------
    dict
        Night name -> expectation dict.
    """
    with open(path) as f:
        d = json.load(f)
    return {k: v for k, v in d.items() if not k.startswith('_')}


def out_dir(exp, root):
    """Return a night's output directory.

    Parameters
    ----------
    exp : dict
        The night's expectations.
    root : str
        The data root.

    Returns
    -------
    str
        Absolute path of the output directory.
    """
    if exp.get('out'):
        return os.path.join(root, exp['out'])
    return os.path.join(root, os.path.dirname(exp['raw'].rstrip('/')), 'bench_out')


def main_setup(summary):
    """Pick the main setup: the one with the most science and standard frames.

    Parameters
    ----------
    summary : dict
        The contents of ``summary.json``.

    Returns
    -------
    dict or None
        The setup's entry, or None if there are no setups.
    """
    setups = summary.get('setups', [])
    if not setups:
        return None
    return max(setups, key=lambda s: (len(s.get('science', [])) + len(s.get('standard', [])),
                                      s.get('napertures', 0)))


def _types_ok(want, got):
    """Tell whether a frame type is one of the allowed types.

    Parameters
    ----------
    want : str or list of str
        The required type, or the allowed types.
    got : str
        The type found.

    Returns
    -------
    bool
        True if `got` is allowed.
    """
    return got in (want if isinstance(want, list) else [want])


def check_night(exp, summary):
    """Compare one night's summary with its expectations.

    Parameters
    ----------
    exp : dict
        The night's expectations (see the module docstring).
    summary : dict
        The contents of the night's ``summary.json``.

    Returns
    -------
    list of tuple
        ``(check name, passed, detail)`` for each check made.
    """
    res = []
    stem = {n: re.sub(r'\.fits(\.gz|\.fz)?$', '', n) for n in summary.get('types', {})}
    # frame types
    for pat, want in exp.get('types', {}).items():
        rx = re.compile(pat + '$')
        hit = {n: t for n, t in summary['types'].items() if rx.match(stem[n])}
        bad = {n: t for n, t in hit.items() if not _types_ok(want, t)}
        res.append(('types {:s} = {}'.format(pat, want), bool(hit) and not bad,
                    '{:d} frames'.format(len(hit)) if not bad else
                    'wrong: ' + ', '.join('{:s}={:s}'.format(stem[n], t) for n, t in
                                          sorted(bad.items())[:6]) if hit else 'no frames match'))
    if 'max_setups' in exp:
        n = len(summary.get('setups', []))
        res.append(('setups <= {:d}'.format(exp['max_setups']), n <= exp['max_setups'],
                    '{:d} setups'.format(n)))
    m = exp.get('main')
    if m:
        s = main_setup(summary)
        if s is None:
            res.append(('main setup', False, 'no setups'))
        else:
            if 'kind' in m:
                res.append(('main kind = {:s}'.format(m['kind']), s['kind'] == m['kind'],
                            str(s['kind'])))
            if 'napertures' in m:
                lo, hi = m['napertures']
                res.append(('main apertures in [{:d}, {:d}]'.format(lo, hi),
                            lo <= s['napertures'] <= hi, str(s['napertures'])))
            if 'nreliable_min' in m:
                res.append(('main reliable >= {:d}'.format(m['nreliable_min']),
                            s['nreliable'] >= m['nreliable_min'],
                            '{:d}/{:d}'.format(s['nreliable'], s['napertures'])))
            if 'wave_within' in m:
                lo, hi = m['wave_within']
                wr = s.get('wave_range')
                res.append(('main wavelengths in [{:g}, {:g}]'.format(lo, hi),
                            wr is not None and lo <= wr[0] and wr[1] <= hi, str(wr)))
            if 'max_core_rejected' in m:
                cr = s.get('core_rejected')
                res.append(('main core rejected <= {:.0%}'.format(m['max_core_rejected']),
                            cr is not None and cr['median'] <= m['max_core_rejected'],
                            'none measured' if cr is None else
                            '{:.1%} (p90 {:.1%}, {:d} spectra)'.format(cr['median'], cr['p90'], cr['n'])))
            for kinds, nmin in m.get('min_frames', {}).items():
                n = sum(len(s.get(k, [])) for k in kinds.split('+'))
                res.append(('main {:s} >= {:d}'.format(kinds, nmin), n >= nmin, str(n)))
    for pat, nmin in exp.get('min_stars', {}).items():
        rx = re.compile(pat + '$')
        hit = {n: v for n, v in summary.get('stars', {}).items() if rx.match(n)}
        best = max((v[0] for v in hit.values()), default=0)
        res.append(('stars {:s} >= {:d}'.format(pat, nmin), best >= nmin, str(best)))
    if 'min_stitched' in exp:
        st = summary.get('stitch') or {}
        n = st.get('nslits', 0)
        res.append(('stitched slits >= {:d}'.format(exp['min_stitched']), n >= exp['min_stitched'],
                    '{:d} ({})'.format(n, st.get('pairs', {}))))
    if 'max_minutes' in exp:
        t = summary.get('time_total', 0)/60.0
        slow = sorted(summary.get('timing', {}).items(), key=lambda kv: -kv[1])[:3]
        res.append(('time <= {:g} min'.format(exp['max_minutes']), t <= exp['max_minutes'],
                    '{:.1f} min ({:s})'.format(t, ', '.join('{:s} {:.0f} s'.format(k, v)
                                                           for k, v in slow))))
    return res


def main(argv=None):
    """Check the named nights (default all) and print the results.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments.  Default None (``sys.argv``).

    Returns
    -------
    int
        0 if every check passed, else 1.
    """
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('nights_file')
    p.add_argument('nights', nargs='*', help='nights to check (default all)')
    p.add_argument('--root', required=True, help='data root that the paths are relative to')
    a = p.parse_args(argv)
    nights = load_nights(a.nights_file)
    ok = True
    for name in a.nights or list(nights):
        exp = nights[name]
        path = os.path.join(out_dir(exp, a.root), 'summary.json')
        print('== {:s}'.format(name))
        if not os.path.exists(path):
            print('  FAIL  no summary: {:s}'.format(path))
            ok = False
            continue
        with open(path) as f:
            summary = json.load(f)
        for chk, passed, detail in check_night(exp, summary):
            print('  {:s}  {:s}: {:s}'.format('PASS' if passed else 'FAIL', chk, detail))
            ok &= passed
    print('ALL PASSED' if ok else 'SOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
