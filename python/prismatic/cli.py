"""The ``prismatic`` command.

Usage follows the common ``tool <command> [options]`` style::

    prismatic run RAWDIR [-o OUTDIR] [-l LINELIST] [options]
    prismatic classify RAWDIR [options]
    prismatic wavecal SPECTRUM -l LINELIST [options]
    prismatic log OUTDIR [--step STEP] [--warnings]
    prismatic qa OUTDIR [--max-apertures N] [-j N]
    prismatic simulate OUTDIR [--kind fiber|slit] [--seed N] [--no-headers]
    prismatic version

``prismatic <command> --help`` describes each command.  ``reduce`` is kept as
another name for ``run``.  Exit status: 0 on success, 1 on an error or (for
``wavecal``) no reliable solution, 2 for a usage error.
"""

import argparse
import os
import sys

__all__ = ['main', 'build_parser']

TYPES = ('bias', 'dark', 'flat', 'arc', 'science', 'standard')


class CLIError(Exception):
    """An error to report as one line, without a traceback.

    Raised by the command functions for problems the user can fix (a
    missing file, an output directory that already holds a reduction, an
    unreadable spectrum).  :func:`main` prints the message and returns
    exit status 1.
    """


# --------------------------------------------------------------------------
# argument types
def _type_pair(text):
    """Parse a ``FILE=TYPE`` argument for ``--type``.

    Parameters
    ----------
    text : str
        The argument, e.g. ``"r0042.fits=arc"``.

    Returns
    -------
    name : str
        The base name of the file (any directory is dropped).
    typ : str
        The frame type, in lower case; one of :data:`TYPES`.

    Raises
    ------
    argparse.ArgumentTypeError
        If there is no ``=`` or the type is not one of :data:`TYPES`.
    """
    if '=' not in text:
        raise argparse.ArgumentTypeError('expected FILE=TYPE, got {!r}'.format(text))
    name, typ = text.split('=', 1)
    typ = typ.strip().lower()
    if typ not in TYPES:
        raise argparse.ArgumentTypeError('unknown frame type {!r} (choose from {})'.format(
            typ, ', '.join(TYPES)))
    return os.path.basename(name.strip()), typ


def _int_list(text):
    """Parse a comma-separated list of integers, e.g. ``"3,17,29"``.

    Spaces and empty items are ignored.

    Parameters
    ----------
    text : str
        The argument.

    Returns
    -------
    list of int
        The integers, in the order given.

    Raises
    ------
    argparse.ArgumentTypeError
        If an item is not an integer.
    """
    try:
        return [int(v) for v in text.replace(' ', '').split(',') if v != '']
    except ValueError:
        raise argparse.ArgumentTypeError('expected comma-separated integers, got {!r}'.format(text))


def _range(text):
    """Parse a ``MIN,MAX`` pair of numbers.

    Parameters
    ----------
    text : str
        The argument, e.g. ``"4000,7000"``.  The two values may be given
        in either order.

    Returns
    -------
    tuple of float
        ``(low, high)``, sorted so that ``low <= high``.

    Raises
    ------
    argparse.ArgumentTypeError
        If the text is not two comma-separated numbers.
    """
    try:
        lo, hi = [float(v) for v in text.replace(' ', '').split(',')]
    except ValueError:
        raise argparse.ArgumentTypeError('expected MIN,MAX, got {!r}'.format(text))
    return (min(lo, hi), max(lo, hi))


def _generic_pair(text):
    """Parse a ``NAME=VALUE`` argument for ``--override``.

    Parameters
    ----------
    text : str
        The argument.  It is split at the first ``=``.

    Returns
    -------
    name : str
        The name, with surrounding spaces removed.
    value : str
        The value, with surrounding spaces removed (not converted).

    Raises
    ------
    argparse.ArgumentTypeError
        If there is no ``=``.
    """
    if '=' not in text:
        raise argparse.ArgumentTypeError('expected NAME=VALUE, got {!r}'.format(text))
    k, v = text.split('=', 1)
    return k.strip(), v.strip()


def _overrides(a):
    """Collect the override options into the dict that :func:`~prismatic.reduce` takes.

    Generic ``--override NAME=VALUE`` pairs go in first (``gain`` and
    ``readnoise`` converted to float, ``sky_fibers`` to a list of int),
    then the ``--type`` pairs (keyed by file name), then the dedicated
    options ``--gain``, ``--readnoise``, ``--kind`` and ``--sky-fibers``,
    which win over a generic override of the same name.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed arguments.  Missing attributes are treated as not set.

    Returns
    -------
    dict
        Override name (or frame file name) -> value.
    """
    out = {}
    for k, v in getattr(a, 'override', None) or []:
        if k in ('gain', 'readnoise'):
            v = float(v)
        elif k == 'sky_fibers':
            v = _int_list(v)
        out[k] = v
    for name, typ in getattr(a, 'type', None) or []:
        out[name] = typ
    for key in ('gain', 'readnoise', 'kind'):
        v = getattr(a, key, None)
        if v is not None:
            out[key] = v
    if getattr(a, 'sky_fibers', None) is not None:
        out['sky_fibers'] = a.sky_fibers
    return out


def _check_exists(path):
    """Raise a :class:`CLIError` if a path does not exist.

    Parameters
    ----------
    path : str
        File or directory that must exist.

    Raises
    ------
    CLIError
        If `path` does not exist.
    """
    if not os.path.exists(path):
        raise CLIError('{}: no such file or directory'.format(path))


def _read_spectrum(path, ext=None, column=None):
    """Read a 1D spectrum: a FITS image or table, or a text file.

    For a FITS file, the HDU `ext` is used if given, otherwise the first
    HDU with data.  A table HDU gives its `column` (default ``"flux"``,
    matched without regard to case); an image HDU must be 1D or 2D with
    one row or column.  A text file is read with ``#`` and ``%`` comments;
    the flux is column `column` if given, otherwise the last column.

    Parameters
    ----------
    path : str
        The file.  FITS is recognized by the extension (``.fits``,
        ``.fit``, ``.fts``, ``.fits.gz``, ``.fit.gz``).
    ext : int, optional
        FITS HDU to read.  Default None (the first HDU with data).
    column : str or int, optional
        Table column name (FITS) or column index (text).  Default None.

    Returns
    -------
    numpy.ndarray
        The flux, as a 1D float array.

    Raises
    ------
    CLIError
        If the file is missing, has no such column, has no data, holds
        data of more than one dimension, or cannot be read as text.
    """
    import numpy as np
    _check_exists(path)
    low = path.lower()
    if low.endswith(('.fits', '.fit', '.fts', '.fits.gz', '.fit.gz')):
        from astropy.io import fits
        with fits.open(path) as hl:
            hdus = [hl[ext]] if ext is not None else [h for h in hl if h.data is not None]
            for h in hdus:
                d = h.data
                if d is None:
                    continue
                if getattr(d, 'names', None):                      # table
                    names = [n.lower() for n in d.names]
                    want = (column or 'flux').lower()
                    if want not in names:
                        raise CLIError('{}: no column {!r} (columns: {})'.format(
                            path, want, ', '.join(d.names)))
                    return np.asarray(d[d.names[names.index(want)]], float).ravel()
                d = np.asarray(d, float)
                if d.ndim == 1:
                    return d
                if d.ndim == 2 and min(d.shape) == 1:
                    return d.ravel()
                raise CLIError('{}: the data are {}-dimensional; give a 1D spectrum '
                               '(or --ext for another HDU)'.format(path, d.ndim))
        raise CLIError('{}: no data found'.format(path))
    try:
        arr = np.loadtxt(path, comments=('#', '%'), ndmin=2)
    except ValueError as e:
        raise CLIError('{}: could not read as text ({})'.format(path, e))
    if column is not None:
        return arr[:, int(column)]
    return arr[:, -1]           # one column: flux; two or more: the last is the flux


def _add_override_options(p, detector=True):
    """Add the "overrides" option group to a subcommand parser.

    Parameters
    ----------
    p : argparse.ArgumentParser
        The subcommand parser.
    detector : bool, optional
        If True (default), also add ``--gain``, ``--readnoise``, ``--kind``
        and ``--sky-fibers``.  ``--type`` and the hidden ``--override`` are
        always added.
    """
    g = p.add_argument_group('overrides (each replaces an automatic decision)')
    g.add_argument('-t', '--type', action='append', type=_type_pair, metavar='FILE=TYPE',
                   help="set a frame's type, e.g. r0042.fits=arc (repeatable)")
    if detector:
        g.add_argument('--gain', type=float, metavar='E_PER_ADU', help='detector gain')
        g.add_argument('--readnoise', type=float, metavar='ADU', help='read noise')
        g.add_argument('--kind', choices=['fiber', 'slit'], help='aperture kind')
        g.add_argument('--sky-fibers', type=_int_list, metavar='I,J,...',
                       help='indices of the sky fibers, e.g. 3,17,29')
    g.add_argument('--override', action='append', type=_generic_pair, metavar='NAME=VALUE',
                   help=argparse.SUPPRESS)


def _add_output_options(p):
    """Add the mutually exclusive ``--verbose`` / ``--quiet`` options.

    Parameters
    ----------
    p : argparse.ArgumentParser
        The subcommand parser.
    """
    g = p.add_argument_group('output')
    v = g.add_mutually_exclusive_group()
    v.add_argument('-v', '--verbose', action='store_true',
                   help='more detail, and tracebacks on errors')
    v.add_argument('-q', '--quiet', action='store_true', help='print only errors')


# --------------------------------------------------------------------------
def build_parser():
    """Build the argument parser for the ``prismatic`` command.

    Returns
    -------
    argparse.ArgumentParser
        The parser, with the subcommands ``run`` (alias ``reduce``),
        ``classify``, ``wavecal``, ``log``, ``qa``, ``simulate`` and
        ``version``.
        The chosen subcommand is stored in the ``command`` attribute.
    """
    from . import __version__
    p = argparse.ArgumentParser(
        prog='prismatic',
        description='Automated reduction of astronomical spectra: point it at a directory '
                    'of raw frames, with no setup file.',
        epilog='Run "prismatic <command> --help" for the options of a command.')
    p.add_argument('-V', '--version', action='version', version='prismatic ' + __version__)
    sub = p.add_subparsers(dest='command', metavar='<command>')
    sub.required = True

    r = sub.add_parser('run', aliases=['reduce'], help='reduce a directory of raw frames',
                       description='Reduce a directory of raw frames: classify them, calibrate '
                                   'the detector, trace the apertures, solve the wavelengths and '
                                   'extract the spectra.  Every decision is written to '
                                   'OUTDIR/decisions.json.')
    r.add_argument('raw', metavar='RAWDIR', help='directory (or glob) of raw FITS frames')
    r.add_argument('-o', '--outdir', default='prismatic_out', metavar='OUTDIR',
                   help='where to write the products (default: %(default)s)')
    r.add_argument('-l', '--linelist', metavar='FILE', action='append',
                   help='lamp line wavelengths, one per line (first column; optional strengths '
                        'second).  Give -l once per arc lamp (e.g. -l thar.txt -l nehgarxe.txt), '
                        'in any order: each lamp is matched to its list from the arcs')
    r.add_argument('--no-wavelength', action='store_true', help='skip the wavelength solution')
    r.add_argument('-f', '--force', action='store_true',
                   help='write into OUTDIR even if it already holds products')
    r.add_argument('--doppler', action='store_true',
                   help='fit the science spectra with Doppler: star or not, radial velocity, '
                        'Teff, log g, [Fe/H] (needs the doppler package); writes stars.fits')
    r.add_argument('--vacuum', action='store_true',
                   help='the line list is in vacuum wavelengths (default: air)')
    r.add_argument('-j', '--nproc', type=int, default=1, metavar='N',
                   help='processes for extracting the science frames (Linux) and for the Doppler step (default: %(default)s)')
    r.add_argument('--qa', action='store_true',
                   help='also write the HTML QA report, OUTDIR/qa/index.html (see "prismatic qa")')
    _add_override_options(r)
    _add_output_options(r)

    c = sub.add_parser('classify', help='sort the frames and print what each one is',
                       description='Classify the frames only (no reduction) and print a table '
                                   'of types and confidences, with any disagreements with the '
                                   'headers.')
    c.add_argument('raw', metavar='RAWDIR')
    c.add_argument('--json', action='store_true', help='print the table as JSON')
    _add_override_options(c, detector=False)
    _add_output_options(c)

    w = sub.add_parser('wavecal', help='blind wavelength solution of one arc spectrum',
                       description='Solve the wavelength scale of a 1D arc (or sky emission) '
                                   'spectrum against a line list, with no prior on the range, '
                                   'dispersion or direction ("astrometry.net for arcs").  '
                                   'Reports the solution, the matched lines and a false-alarm '
                                   'probability.')
    w.add_argument('spectrum', metavar='SPECTRUM',
                   help='1D spectrum: FITS image or table (column "flux"), or a text file '
                        '(last column is the flux)')
    w.add_argument('-l', '--linelist', required=True, metavar='FILE',
                   help='laboratory wavelengths in the first column (strengths optional, second)')
    w.add_argument('-o', '--output', metavar='PREFIX',
                   help='write PREFIX_wave.txt (pixel, wavelength) and PREFIX_lines.ecsv')
    w.add_argument('--deg', type=int, default=4, help='highest polynomial degree (default 4)')
    w.add_argument('--wave-range', type=_range, metavar='MIN,MAX',
                   help='prior: wavelength range covered (only narrows the search)')
    w.add_argument('--disp-range', type=_range, metavar='MIN,MAX',
                   help='prior: |dispersion| in wavelength per pixel')
    w.add_argument('--nsigma', type=float, default=5.0, help='line detection threshold (default 5)')
    w.add_argument('--ext', type=int, help='FITS HDU to read')
    w.add_argument('--column', help='table column (FITS name or text column index)')
    w.add_argument('--lsf', action='store_true',
                   help='also fit the line spread function (Gauss-Hermite, Gaussian center zero); '
                        'with -o writes PREFIX_lsf.fits')
    w.add_argument('--json', action='store_true', help='print the result as JSON')
    _add_output_options(w)

    lg = sub.add_parser('log', help='show the decision log of a reduction',
                        description='Print the decision log written by "prismatic run".')
    lg.add_argument('path', metavar='OUTDIR', help='product directory or decisions.json file')
    lg.add_argument('-s', '--step', action='append', metavar='STEP',
                    help='only these steps, e.g. classify, detector, wavecal (repeatable)')
    lg.add_argument('-w', '--warnings', action='store_true', help='only warnings')

    q = sub.add_parser('qa', help='write an HTML report for checking a reduction by eye',
                       description='Write a static HTML report of a reduction to OUTDIR/qa/: the '
                                   'frame table, warnings, apertures on the master flat, '
                                   'wavelength solutions, LSF, the spectra of every frame and '
                                   'stack, and the Doppler fits.  Open OUTDIR/qa/index.html in a '
                                   'browser; no server is needed.')
    q.add_argument('outdir', metavar='OUTDIR', help='product directory of "prismatic run"')
    q.add_argument('-o', '--qadir', metavar='DIR', help='where to write the report '
                   '(default: OUTDIR/qa)')
    q.add_argument('--max-apertures', type=int, metavar='N',
                   help='pages for at most N apertures per setup (default: all)')
    q.add_argument('--per-image', type=int, default=24, metavar='N',
                   help='spectra per grid image on the frame pages (default: %(default)s)')
    q.add_argument('-j', '--nproc', type=int, default=1, metavar='N',
                   help='processes for making the plots (default: %(default)s)')
    _add_output_options(q)

    sm = sub.add_parser('simulate', help='write a synthetic night of raw frames',
                        description='Write a synthetic night (biases, darks, flats, arcs, '
                                    'science frames and a standard) with a known answer in '
                                    'OUTDIR/truth.json, and its lamp line list.')
    sm.add_argument('outdir', metavar='OUTDIR')
    sm.add_argument('--kind', default='fiber', choices=['fiber', 'slit'],
                    help='fibers or a slit mask (default: %(default)s)')
    sm.add_argument('--seed', type=int, default=0, help='random seed (default: %(default)s)')
    sm.add_argument('--no-headers', action='store_true', help='write no header keywords')

    sub.add_parser('version', help='print the version')
    return p


# --------------------------------------------------------------------------
def cmd_run(a):
    """Run ``prismatic run``: reduce a directory of raw frames.

    Calls :func:`~prismatic.reduce` with the line list (unless
    ``--no-wavelength``), the overrides and, with ``--doppler``, the
    Doppler step, then prints the summary and the number of warnings
    unless ``--quiet``.  With ``--qa``, also writes the HTML QA report
    (:func:`prismatic.qa.make_report`) from the reduction in memory.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        Exit status, 0.

    Raises
    ------
    CLIError
        If the raw directory or line list is missing, the output directory
        already holds a reduction and ``--force`` was not given, or
        ``--doppler`` is given without the doppler package.
    """
    from .pipeline import reduce
    _check_exists(a.raw)
    for ll in a.linelist or []:
        if not os.path.isfile(ll):
            raise CLIError('{}: line list not found'.format(ll))
    if os.path.exists(os.path.join(a.outdir, 'decisions.json')) and not a.force:
        raise CLIError('{} already holds a reduction; use --force to overwrite'.format(a.outdir))
    if a.linelist is None and not a.no_wavelength and not a.quiet:
        print('note: no line list given (-l), so wavelengths will not be solved', file=sys.stderr)
    if a.doppler:
        from .analysis import doppler_available
        if not doppler_available():
            raise CLIError('--doppler needs the doppler package (pip install thedoppler)')
    R = reduce(a.raw, linelist=None if a.no_wavelength else a.linelist,
               overrides=_overrides(a), outdir=a.outdir,
               solve_wavelength=not a.no_wavelength, doppler=a.doppler, air=not a.vacuum,
               nproc=a.nproc, verbose=a.verbose, progress=not a.quiet)
    if not a.quiet:
        print(R.summary())
        nwarn = sum(1 for e in R.log if e['decision'] == 'warning')
        print('products written to {}/  ({} warning{}; see "prismatic log {} -w")'.format(
            a.outdir.rstrip('/'), nwarn, '' if nwarn == 1 else 's', a.outdir))
    if a.qa:
        from .qa import make_report
        index = make_report(a.outdir, reduction=R, nproc=a.nproc, verbose=a.verbose)
        if not a.quiet:
            print('QA report: {}'.format(index))
    return 0


def cmd_qa(a):
    """Run ``prismatic qa``: write the HTML QA report of a product directory.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        Exit status, 0.

    Raises
    ------
    CLIError
        If OUTDIR does not hold a reduction (no ``summary.json``).
    """
    from .qa import make_report
    _check_exists(a.outdir)
    if not os.path.exists(os.path.join(a.outdir, 'summary.json')):
        raise CLIError('{}: no summary.json (not a "prismatic run" product directory)'.format(
            a.outdir))
    index = make_report(a.outdir, qadir=a.qadir, max_apertures=a.max_apertures,
                        per_image=a.per_image, nproc=a.nproc, verbose=a.verbose)
    if not a.quiet:
        print('QA report: {}  (open it in a browser)'.format(index))
    return 0


def cmd_classify(a):
    """Run ``prismatic classify``: classify the frames and print a table.

    The overscan is found from the brightest frame (by its 99th
    percentile) and subtracted from every frame of the same shape before
    classification.  Prints the dispersion axis and, for each frame, the
    type, confidence and header type (or JSON with ``--json``).  Warnings
    go to standard error.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        Exit status, 0.

    Raises
    ------
    CLIError
        If the directory is missing or holds no FITS images.
    """
    import json
    import numpy as np
    from .io import read_frames, assemble_frames
    from .detector import find_overscan, subtract_overscan
    from .classify import classify_frames
    from .pipeline import DecisionLog
    _check_exists(a.raw)
    fr = read_frames(a.raw)
    if not fr:
        raise CLIError('no FITS images in {}'.format(a.raw))
    log = DecisionLog()
    fr, _ = assemble_frames(fr, log=log)
    p99 = [np.percentile(f.data[::4, ::4], 99) for f in fr]
    bright = fr[int(np.argmax(p99))]
    same = [f for f in fr if f.shape == bright.shape]
    sec = find_overscan(bright.data, others=[f.data for f in same][:30])
    ims = [subtract_overscan(f.data, sec) if f.shape == bright.shape else f.data for f in fr]
    rn = sec['noise'] or next((f.readnoise for f in fr if getattr(f, 'readnoise', None)), None)
    types, conf, feats, axis = classify_frames(
        ims, exptimes=[f.exptime for f in fr], header_types=[f.header_type for f in fr],
        names=[f.name for f in fr], rn=rn, log=log, overrides=_overrides(a))
    warns = [e for e in log if e['decision'] == 'warning']
    if a.json:
        print(json.dumps({'dispersion_axis': axis,
                          'frames': [{'name': f.name, 'type': t, 'confidence': round(c, 3),
                                      'header_type': f.header_type}
                                     for f, t, c in zip(fr, types, conf)],
                          'warnings': [{'frame': e['subject'], 'note': e.get('note', '')}
                                       for e in warns]}, indent=1))
        return 0
    if not a.quiet:
        w = max(len(f.name) for f in fr)
        print('dispersion axis: {}'.format(axis))
        print('{:{w}s}  {:9s} {:>5s}  {}'.format('frame', 'type', 'conf', 'header', w=w))
        for f, t, c in zip(fr, types, conf):
            print('{:{w}s}  {:9s} {:5.0%}  {}'.format(f.name, t, c, f.header_type or '-', w=w))
    for e in warns:
        print('warning: {}: {}'.format(e['subject'], e.get('note', '')), file=sys.stderr)
    return 0


def cmd_wavecal(a):
    """Run ``prismatic wavecal``: blind wavelength solution of one spectrum.

    Reads the spectrum, solves it with
    :func:`~prismatic.wavecal.solve_arc`, prints the solution (or JSON
    with ``--json``) and, with ``--output``, writes ``PREFIX_wave.txt``,
    ``PREFIX_lines.ecsv`` and, with ``--lsf``, ``PREFIX_lsf.fits``.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        Exit status: 0 for a reliable solution, 1 if no solution was found
        or it is not reliable.

    Raises
    ------
    CLIError
        If the spectrum cannot be read or the line list is missing.
    """
    import json
    import numpy as np
    from .wavecal import solve_arc
    flux = _read_spectrum(a.spectrum, ext=a.ext, column=a.column)
    if not os.path.isfile(a.linelist):
        raise CLIError('{}: line list not found'.format(a.linelist))
    sol = solve_arc(flux, a.linelist, deg=a.deg, wave_range=a.wave_range,
                    disp_range=a.disp_range, nsigma=a.nsigma, lsf=a.lsf, verbose=a.verbose)
    if sol is None:
        if a.json:
            print(json.dumps({'solved': False}))
        elif not a.quiet:
            print('no solution found', file=sys.stderr)
        return 1
    x = np.arange(flux.size, dtype=float)
    wave = sol(x)
    lines = sol.meta['lines']
    m = sol.meta
    info = {'solved': True, 'reliable': bool(m.get('reliable')), 'p_false': float(m.get('p_false', 1)),
            'wave_start': float(wave[0]), 'wave_end': float(wave[-1]),
            'dispersion_mid': float(sol.dispersion(x[x.size//2])),
            'nlines': int(sol.nlines), 'nmatch': int(sol.nmatch), 'rms_pix': float(sol.rms_pix),
            'degree': int(m.get('deg', -1))}
    lsf = m.get('lsf')
    if lsf is not None:
        mid = x[x.size//2]
        sig, h = lsf.params(mid)
        info['lsf'] = {'horder': lsf.horder, 'nlines': int(lsf.meta.get('nlines', 0)),
                       'fwhm_pix_mid': float(lsf.fwhm(mid)),
                       'resolution_mid': float(lsf.resolution(mid, sol)),
                       'sigma_mid': float(sig),
                       'h_mid': {str(n): float(v) for n, v in h.items()}}
    if a.output:
        if lsf is not None:
            lsf.write(a.output + '_lsf.fits')
        np.savetxt(a.output + '_wave.txt', np.column_stack([x, wave]), fmt=['%d', '%.6f'],
                   header='pixel wavelength  (prismatic wavecal, p_false={:.2g})'.format(info['p_false']))
        lines.write(a.output + '_lines.ecsv', overwrite=True)
    if a.json:
        print(json.dumps(info, indent=1))
    elif not a.quiet:
        print('wavelength  {:.3f} -> {:.3f}   dispersion {:+.5f} per pixel (center)'.format(
            info['wave_start'], info['wave_end'], info['dispersion_mid']))
        print('matched     {:d} of {:d} lines   rms {:.3f} px   degree {:d}'.format(
            info['nmatch'], info['nlines'], info['rms_pix'], info['degree']))
        print('p_false     {:.2g}   {}'.format(
            info['p_false'], 'RELIABLE' if info['reliable'] else 'NOT RELIABLE (treat with care)'))
        if lsf is not None:
            L = info['lsf']
            hs = '  '.join('h{}={:+.3f}'.format(n, v) for n, v in L['h_mid'].items() if n != '1')
            print('LSF         {}, FWHM {:.2f} px, R = {:.0f} (center); {}'.format(
                'Gauss-Hermite order {}'.format(L['horder']) if L['horder'] else 'Gaussian',
                L['fwhm_pix_mid'], L['resolution_mid'], hs or 'symmetric'))
        if a.verbose:
            print('\n{:>10s} {:>12s} {:>12s} {:>8s}'.format('pixel', 'lab', 'fit', 'resid px'))
            for r in lines:
                if np.isfinite(r['wave_lab']):
                    print('{:10.3f} {:12.4f} {:12.4f} {:8.3f}'.format(
                        r['x'], r['wave_lab'], r['wave_fit'], r['resid_pix']))
        if a.output:
            print('wrote {0}_wave.txt and {0}_lines.ecsv{1}'.format(
                a.output, ' and {}_lsf.fits'.format(a.output) if lsf is not None else ''))
    return 0 if info['reliable'] else 1


def cmd_log(a):
    """Run ``prismatic log``: print the decision log of a reduction.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed arguments.  ``a.path`` is a product directory (its
        ``decisions.json`` is read) or the log file itself.

    Returns
    -------
    int
        Exit status, 0.

    Raises
    ------
    CLIError
        If no decision log is found.
    """
    from .pipeline import DecisionLog
    path = a.path
    if os.path.isdir(path):
        path = os.path.join(path, 'decisions.json')
    if not os.path.isfile(path):
        raise CLIError('{}: no decision log found'.format(path))
    log = DecisionLog.read(path)
    if a.warnings:
        ws = [e for e in log if e['decision'] == 'warning' and (not a.step or e['step'] in a.step)]
        for e in ws:
            print('[{}] {}: {}'.format(e['step'], e['subject'], e.get('note', '')))
        if not ws:
            print('no warnings')
        return 0
    print(log.summary(steps=a.step))
    return 0


def cmd_simulate(a):
    """Run ``prismatic simulate``: write a synthetic night of raw frames.

    Writes the frames and ``truth.json`` with
    :func:`~prismatic.simulate.simulate_night`, plus the lamp line list
    as ``OUTDIR/linelist.txt``.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        Exit status, 0.
    """
    import numpy as np
    from .simulate import simulate_night
    truth = simulate_night(a.outdir, kind=a.kind, seed=a.seed,
                           headers='none' if a.no_headers else 'full')
    lines = os.path.join(a.outdir, 'linelist.txt')
    np.savetxt(lines, truth['linelist'], fmt='%.4f')
    print('wrote {:d} frames to {}/ (truth in truth.json, lamp lines in linelist.txt)'.format(
        len(truth['files']), a.outdir.rstrip('/')))
    print('reduce them with:  prismatic run {} -l {}'.format(a.outdir, lines))
    return 0


def cmd_version(a):
    """Run ``prismatic version``: print the version.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed arguments (not used).

    Returns
    -------
    int
        Exit status, 0.
    """
    from . import __version__
    print('prismatic ' + __version__)
    return 0


COMMANDS = {'run': cmd_run, 'reduce': cmd_run, 'classify': cmd_classify, 'wavecal': cmd_wavecal,
            'log': cmd_log, 'qa': cmd_qa, 'simulate': cmd_simulate, 'version': cmd_version}


def main(argv=None):
    """Entry point of the ``prismatic`` command.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments, without the program name.  Default None
        (use ``sys.argv[1:]``).

    Returns
    -------
    int
        Exit status: 0 on success, 1 on an error (reported as one line;
        with ``--verbose`` other exceptions are raised with a traceback),
        130 if interrupted.  Usage errors exit with status 2 from argparse.
    """
    p = build_parser()
    a = p.parse_args(argv)
    try:
        return COMMANDS[a.command](a)
    except CLIError as e:
        print('prismatic {}: error: {}'.format(a.command, e), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('interrupted', file=sys.stderr)
        return 130
    except Exception as e:                     # report, with a traceback only if asked
        if getattr(a, 'verbose', False):
            raise
        print('prismatic {}: error: {}: {}  (use -v for the traceback)'.format(
            a.command, type(e).__name__, e), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
