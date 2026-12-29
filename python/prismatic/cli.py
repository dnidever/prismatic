"""Command-line tool.

    prismatic reduce RAWDIR [-o OUTDIR] [--linelist FILE] [--override NAME=TYPE ...]
    prismatic classify RAWDIR
    prismatic simulate OUTDIR [--kind fiber|slit]
"""

import argparse
import sys

__all__ = ['main']


def _overrides(items):
    out = {}
    for it in items or []:
        if '=' not in it:
            raise SystemExit('override must look like NAME=VALUE: {}'.format(it))
        k, v = it.split('=', 1)
        if k in ('gain', 'readnoise'):
            v = float(v)
        out[k] = v
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog='prismatic', description='Spectral reduction with no setup.')
    sub = p.add_subparsers(dest='cmd', required=True)

    r = sub.add_parser('reduce', help='reduce a directory of raw frames')
    r.add_argument('raw')
    r.add_argument('-o', '--outdir', default='prismatic_out')
    r.add_argument('--linelist', help='lamp line wavelengths, one per line (first column)')
    r.add_argument('--override', action='append', metavar='NAME=VALUE',
                   help='frame type (r0001.fits=arc), gain=1.5, readnoise=3, kind=slit')

    c = sub.add_parser('classify', help='only sort the frames and print what they are')
    c.add_argument('raw')
    c.add_argument('--override', action='append', metavar='NAME=TYPE')

    s = sub.add_parser('simulate', help='write a synthetic night of raw frames')
    s.add_argument('outdir')
    s.add_argument('--kind', default='fiber', choices=['fiber', 'slit'])
    s.add_argument('--seed', type=int, default=0)

    a = p.parse_args(argv)
    if a.cmd == 'reduce':
        from .pipeline import reduce
        R = reduce(a.raw, linelist=a.linelist, overrides=_overrides(a.override), outdir=a.outdir)
        print(R.summary())
        print('products written to', a.outdir)
    elif a.cmd == 'classify':
        import numpy as np
        from .io import read_frames
        from .detector import find_overscan, subtract_overscan
        from .classify import classify_frames
        from .pipeline import DecisionLog
        fr = read_frames(a.raw)
        if not fr:
            raise SystemExit('no FITS images in {}'.format(a.raw))
        p99 = [np.percentile(f.data[::4, ::4], 99) for f in fr]
        bright = fr[int(np.argmax(p99))]
        sec = find_overscan(bright.data, others=[f.data for f in fr if f.shape == bright.shape][:30])
        ims = [subtract_overscan(f.data, sec) if f.shape == bright.shape else f.data for f in fr]
        log = DecisionLog()
        types, conf, feats, axis = classify_frames(
            ims, exptimes=[f.exptime for f in fr], header_types=[f.header_type for f in fr],
            names=[f.name for f in fr], rn=sec['noise'], log=log, overrides=_overrides(a.override))
        print('dispersion axis:', axis)
        for f, t, c_ in zip(fr, types, conf):
            print('{:30s} {:9s} {:4.0%}   header: {}'.format(f.name, t, c_, f.header_type_raw))
        warns = [e for e in log if e['decision'] == 'warning']
        for e in warns:
            print('warning:', e['subject'], e.get('note', ''))
    elif a.cmd == 'simulate':
        from .simulate import simulate_night
        truth = simulate_night(a.outdir, kind=a.kind, seed=a.seed)
        import numpy as np
        np.savetxt(a.outdir.rstrip('/') + '_linelist.txt', truth['linelist'], fmt='%.4f')
        print('wrote {:d} frames to {:s}; line list in {:s}_linelist.txt'.format(
            len(truth['files']), a.outdir, a.outdir.rstrip('/')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
