"""Reduce one real-data benchmark night as ``nights.json`` describes it.

Usage::

    python run_night.py nights.json NIGHT --root /path/to/data [-j N]

The products go to the night's output directory (see
:func:`check.out_dir`), overwriting an earlier run, with ``summary.json``
for :mod:`check`.  Step times are printed as the reduction goes.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check import load_nights, out_dir  # noqa: E402


def main(argv=None):
    """Run the reduction of one night.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments.  Default None (``sys.argv``).

    Returns
    -------
    int
        Exit status, 0.
    """
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('nights_file')
    p.add_argument('night')
    p.add_argument('--root', required=True, help='data root that the paths are relative to')
    p.add_argument('-j', '--nproc', type=int, default=1, help='processes (default 1)')
    a = p.parse_args(argv)
    exp = load_nights(a.nights_file)[a.night]
    from prismatic.pipeline import reduce
    lls = [os.path.join(a.root, x) for x in exp.get('linelists', [])]
    R = reduce(os.path.join(a.root, exp['raw']), linelist=lls or None,
               outdir=out_dir(exp, a.root), doppler=bool(exp.get('doppler')),
               nproc=a.nproc, progress=True)
    print(R.summary())
    return 0


if __name__ == '__main__':
    sys.exit(main())
