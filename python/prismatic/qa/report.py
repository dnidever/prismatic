"""The QA report: static HTML pages for a by-eye check of a reduction.

:func:`make_report` reads a product directory written by
:meth:`prismatic.pipeline.Reduction.write` and writes ``<outdir>/qa/``:

``index.html``
    The night: the summary (``summary.json``), the frame table
    (``frames.ecsv``) with low-confidence types and header-vs-pixel
    disagreements highlighted, the warnings of the decision log, and one
    card per setup (per chip of a mosaic), plus the stitched spectra of a
    mosaic.
``<setup>.html``
    One setup: the apertures drawn on the master flat (and arc), the
    wavelength solutions (table and overview plot), the LSF, and links to
    the frames.
``<setup>_f_<frame>.html``
    One science frame or stack: a grid of all its spectra, with the
    Doppler results when there are any.
``<setup>_ap<j>.html``
    One aperture: its arc spectrum with the matched lines and their
    residuals, its spectrum in every frame and stack, and the Doppler
    fits.  Previous / next links (and the arrow keys) step through the
    apertures.

All pages are static, with the style and a few lines of script (sortable
tables, a filter box, keyboard navigation) inline: no server and nothing
from the internet, so ``qa/`` can be copied and opened anywhere.  Plots
are PNGs in ``qa/img/``, loaded lazily; long spectra are reduced to a few
thousand points before plotting.

The master images, the arc lines behind the wavelength solutions and
Doppler's models are not among the science products; they come from the
``qa_*.fits`` files of :func:`prismatic.qa.write_qa_products`.  Without
them (products written before these existed) the report still works: no
image under the apertures, the wavelength table from the decision log,
and no Doppler model curves.
"""

import os
import json
import time
import numpy as np

from . import plots
from .html import page, table, image, esc, fmt

__all__ = ['make_report']

# frame-type confidence below which a frame is highlighted
LOW_CONFIDENCE = 0.7


# ------------------------------------------------------------------ reading
def _read_json(path, default=None):
    """Read a JSON file, or return `default` if it does not exist.

    Parameters
    ----------
    path : str
        The file.
    default : object, optional
        Returned when the file is missing.  Default None.

    Returns
    -------
    object
        The parsed content.
    """
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def _frame_base(name):
    """Output stem of a frame or stack name (as the products use it).

    Parameters
    ----------
    name : str
        Frame file name or stack name.

    Returns
    -------
    str
        The stem, e.g. ``'r1142'`` for ``'r1142.fits'``.
    """
    from ..pipeline.reduce import _frame_base as fb
    if str(name).startswith('stack_'):
        return str(name)
    return fb(name)


def _read_spectra(path, nmax=4000):
    """Read every spectrum of a product file (``spec_``, ``skysub_``, stack, stitched).

    Parameters
    ----------
    path : str
        The FITS file.
    nmax : int, optional
        Spectra longer than this are reduced (:func:`plots.decimate`)
        right away, to bound the memory.  Default 4000.

    Returns
    -------
    dict
        Spectrum id (str) -> dict with ``x`` (wavelength, or sample s when
        there is no wavelength), ``xlabel``, ``flux``, ``err``, ``sky`` (or
        None), ``snr`` (median flux/error), ``sky_fiber`` (bool), ``has_wave``
        and ``header`` (dict of the HDU's header cards PARTS, GAP, EDGERAT,
        WRELIAB, NREJ where present).
    """
    from astropy.io import fits
    out = {}
    with fits.open(path, memmap=True) as hl:
        for h in hl[1:]:
            if not isinstance(h, fits.BinTableHDU):
                continue
            d = h.data
            names = d.columns.names
            sid = str(h.header.get('APID', h.name[4:] if h.name.startswith('SPEC') else h.name))
            has_wave = 'wave' in names
            x = np.array(d['wave'] if has_wave else d['s'], float)
            f = np.array(d['flux'], float)
            e = np.array(d['err'], float) if 'err' in names else np.full_like(f, np.nan)
            sky = np.array(d['sky'], float) if 'sky' in names else None
            good = np.isfinite(f) & np.isfinite(e) & (e > 0) & (e < 1e20) & np.isfinite(x)
            snr = float(np.median(f[good]/e[good])) if good.sum() > 10 else np.nan
            if x.size > nmax:
                order = np.argsort(x)
                extra = [e[order]] + ([sky[order]] if sky is not None else [])
                x, f, ex = plots.decimate(x[order], f[order], nmax, extra=extra)
                e = ex[0]
                sky = ex[1] if sky is not None else None
            hdr = {k: h.header[k] for k in ('PARTS', 'GAP', 'EDGERAT', 'WRELIAB', 'NREJ', 'NBLUE')
                   if k in h.header}
            out[sid] = {'x': x, 'flux': f, 'err': e, 'sky': sky, 'snr': snr,
                        'xlabel': 'wavelength (A)' if has_wave else 'sample s',
                        'sky_fiber': bool(h.header.get('SKYFIB', False)), 'has_wave': has_wave,
                        'header': hdr}
    return out


def _read_stars(path):
    """Read a Doppler table (``stars_<frame>.fits``) keyed by spectrum id.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    dict
        Spectrum id (str) -> dict of the row; empty if the file is missing.
    """
    if not os.path.exists(path):
        return {}
    from astropy.table import Table
    t = Table.read(path)
    out = {}
    for r in t:
        out[str(r['id']).strip()] = {c: r[c] for c in t.colnames}
    return out


def _read_models(path):
    """Read the Doppler models (``qa_doppler_<frame>.fits``) keyed by spectrum id.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    dict
        Spectrum id (str) -> dict of arrays wave, flux, err, model, mask;
        empty if the file is missing.
    """
    if not os.path.exists(path):
        return {}
    from astropy.io import fits
    out = {}
    with fits.open(path) as hl:
        for h in hl[1:]:
            d = h.data
            out[str(h.header.get('APID', h.name[5:]))] = {
                k: np.array(d[k]) for k in ('wave', 'flux', 'err', 'model', 'mask')}
    return out


def _wave_from_log(log, k, naper, prefix=''):
    """The per-aperture wavelength table of a setup, from the decision log.

    Used when ``qa_wave_setup<k>.fits`` does not exist.

    Parameters
    ----------
    log : list of dict
        The decision-log entries.
    k : int
        Setup number (1-based).
    naper : int
        Number of apertures.
    prefix : str, optional
        Subject prefix (``'chip<id>/'`` in the log of a whole mosaic).
        Default none.

    Returns
    -------
    astropy.table.Table
        Columns index, solved, reliable, p_false, nmatch, nlines, rms_pix,
        method, wmin, wmax.
    """
    from astropy.table import Table
    rows = {j: {'index': j, 'solved': False, 'reliable': False, 'p_false': np.nan, 'nmatch': 0,
                'nlines': 0, 'rms_pix': np.nan, 'method': '', 'wmin': np.nan, 'wmax': np.nan}
            for j in range(naper)}
    unrel = set()
    head = '{}setup{:d}/ap'.format(prefix, k)
    for e in log:
        subj = str(e.get('subject', ''))
        if e.get('step') != 'wavecal' or not subj.startswith(head):
            continue
        try:
            j = int(subj[len(head):])
        except ValueError:
            continue
        if j not in rows:
            continue
        if e.get('decision') == 'warning':
            if 'not reliable' in str(e.get('note', '')):
                unrel.add(j)
            continue
        dec = e.get('decision')
        if isinstance(dec, list) and len(dec) == 2:
            ev = e.get('evidence', {}) or {}
            pf = ev.get('p_false')
            rows[j].update(solved=True, p_false=np.nan if pf is None else float(pf),
                           nmatch=int(ev.get('nmatch') or 0), nlines=int(ev.get('nlines') or 0),
                           rms_pix=float(ev.get('rms_pix') if ev.get('rms_pix') is not None
                                         else np.nan),
                           method=str(ev.get('method') or ''), wmin=float(min(dec)),
                           wmax=float(max(dec)))
    for j, r in rows.items():
        r['reliable'] = bool(r['solved'] and j not in unrel and
                             (not np.isfinite(r['p_false']) or r['p_false'] < 1e-3))
    return Table(rows=[rows[j] for j in range(naper)], names=list(rows[0].keys())) if naper \
        else Table()


def _wave_info(pdir, k, aps, log, prefix=''):
    """The wavelength-solution information of one setup.

    Parameters
    ----------
    pdir : str
        Product directory (of one detector).
    k : int
        Setup number (1-based).
    aps : ApertureSet or None
        The setup's apertures.
    log : list of dict
        Decision-log entries.
    prefix : str, optional
        Subject prefix of the log entries.  Default none.

    Returns
    -------
    apt : astropy.table.Table
        One row per aperture.
    lines : astropy.table.Table or None
        Matched lines, or None if not known.
    arcs : tuple or None
        ``(S, FLUX)`` 2-D arrays of the arc spectra (row = aperture index),
        or None.
    source : str
        ``'qa'`` (from ``qa_wave_setup<k>.fits``) or ``'log'``.
    """
    from astropy.table import Table
    path = os.path.join(pdir, 'qa_wave_setup{:d}.fits'.format(k))
    if os.path.exists(path):
        from astropy.io import fits
        apt = Table.read(path, hdu='APERTURES')
        lines = Table.read(path, hdu='LINES')
        arcs = None
        with fits.open(path) as hl:
            if 'ARCS' in hl:
                arcs = (np.array(hl['ARCS_S'].data, float), np.array(hl['ARCS'].data, float))
        return apt, lines, arcs, 'qa'
    n = 0 if aps is None else len(aps)
    return _wave_from_log(log, k, n, prefix), None, None, 'log'


def _disagree(t, h):
    """Whether a frame's pixel type and header type disagree.

    Parameters
    ----------
    t : str
        Type from the pixels.
    h : str
        Type from the header (``'None'`` when the header says nothing
        recognizable).

    Returns
    -------
    bool
        True if the header names a different type; science and standard
        count as the same.
    """
    h = str(h).strip()
    if h in ('', 'None', 'none', 'nan'):
        return False
    same = {'science': 'science', 'standard': 'science'}
    return same.get(h, h) != same.get(t, t)


# ------------------------------------------------------------------ plotting jobs
def _do_plot(job):
    """Make one queued plot (worker of :func:`_run_jobs`).

    Parameters
    ----------
    job : tuple
        ``(name, args, kwargs)`` of a function of :mod:`prismatic.qa.plots`.

    Returns
    -------
    str or None
        An error message, or None on success.
    """
    name, args, kwargs = job
    try:
        getattr(plots, name)(*args, **kwargs)
        return None
    except Exception as e:
        path = next((a for a in args if isinstance(a, str) and a.endswith('.png')), '')
        return '{} {}: {}: {}'.format(name, os.path.basename(path), type(e).__name__, e)


def _run_jobs(jobs, nproc=1, raise_errors=False):
    """Make the queued plots, in parallel if `nproc` > 1.

    Parameters
    ----------
    jobs : list of tuple
        ``(name, args, kwargs)`` per plot.
    nproc : int, optional
        Number of processes.  Default 1.
    raise_errors : bool, optional
        Raise the first error instead of returning it.  Default False.

    Returns
    -------
    list of str
        Error messages of the plots that failed.

    Raises
    ------
    RuntimeError
        If a plot failed and `raise_errors` is True.
    """
    if not jobs:
        return []
    nproc = max(1, int(nproc or 1))
    if nproc > 1 and len(jobs) > 1:
        from multiprocessing import get_context
        import sys
        ctx = get_context('fork' if sys.platform.startswith('linux') else 'spawn')
        with ctx.Pool(min(nproc, len(jobs))) as pool:
            res = pool.map(_do_plot, jobs, chunksize=max(1, len(jobs)//(4*nproc)))
    else:
        res = [_do_plot(j) for j in jobs]
    errors = [r for r in res if r]
    if errors and raise_errors:
        raise RuntimeError(errors[0])
    return errors


# ------------------------------------------------------------------ one setup
class _SetupReport:
    """Pages and plots of one setup of one detector.

    Parameters
    ----------
    pdir : str
        Product directory of the detector.
    k : int
        Setup number (1-based).
    summ : dict
        The setup's entry of ``summary.json``.
    stacks : dict
        Stack name -> frame names, from ``summary.json``.
    log : list of dict
        Decision-log entries of the detector.
    qadir : str
        The report directory.
    tag : str
        Prefix of this setup's file names, e.g. ``'setup1'`` or
        ``'chip3_setup1'``.
    label : str
        Human-readable name, e.g. ``'chip 3, setup 1'``.
    opts : dict
        Report options (see :func:`make_report`).
    """

    def __init__(self, pdir, k, summ, stacks, log, qadir, tag, label, opts):
        """Store the inputs and read the setup's apertures; see the class docstring."""
        from ..aperture import ApertureSet
        self.pdir, self.k, self.summ, self.log = pdir, k, summ, log
        self.qadir, self.tag, self.label, self.opts = qadir, tag, label, opts
        self.img = os.path.join(qadir, 'img')
        apf = os.path.join(pdir, 'apertures_setup{:d}.fits'.format(k))
        self.aps = ApertureSet.read(apf) if os.path.exists(apf) else None
        frames = list(summ.get('science', [])) + list(summ.get('standard', []))
        self.frames = [f for f in frames if self._spec_file(f)]
        mine = set(frames)
        self.stacks = [n for n, fr in stacks.items() if fr and fr[0] in mine
                       and os.path.exists(os.path.join(pdir, n + '.fits'))]
        self.rel = os.path.relpath(pdir, qadir)
        self.jobs = []          # plots to make, run together at the end (in parallel)

    # -- helpers
    def _plot(self, name, *args, **kwargs):
        """Queue a plot (a function of :mod:`prismatic.qa.plots`) for later.

        Parameters
        ----------
        name : str
            Name of the plot function.
        *args, **kwargs
            Its arguments.
        """
        self.jobs.append((name, args, kwargs))

    def _spec_file(self, name):
        """The spectra file of a frame or stack (sky-subtracted if there is one).

        Parameters
        ----------
        name : str
            Frame or stack name.

        Returns
        -------
        str or None
            The path, or None if there is none.
        """
        base = _frame_base(name)
        cands = ([base + '.fits'] if base.startswith('stack_') else
                 ['skysub_' + base + '.fits', 'spec_' + base + '.fits'])
        for c in cands:
            p = os.path.join(self.pdir, c)
            if os.path.exists(p):
                return p
        return None

    def _png(self, name):
        """Path of a plot of this setup in ``qa/img/``.

        Parameters
        ----------
        name : str
            Suffix of the file name, without ``.png``.

        Returns
        -------
        path : str
            Absolute path.
        rel : str
            Path relative to the report pages.
        """
        fn = '{}_{}.png'.format(self.tag, name)
        return os.path.join(self.img, fn), 'img/' + fn

    def _product_link(self, fn):
        """A link from a report page to a product file.

        Parameters
        ----------
        fn : str
            Product path (absolute or in the product directory).

        Returns
        -------
        str
            HTML link.
        """
        b = os.path.basename(fn)
        return '<a href="{}">{}</a>'.format(esc(self.rel + '/' + b), esc(b))

    # -- the work
    def build(self):
        """Write the setup's pages and plots.

        Returns
        -------
        dict
            The card for the index page: ``label``, ``href``, ``thumb``
            (relative path or None) and ``nums`` (HTML).
        """
        t0 = time.time()
        aps = self.aps
        naper = 0 if aps is None else len(aps)
        prefix = ''
        self.apt, self.lines, self.arcs, self.wsource = _wave_info(
            self.pdir, self.k, aps, self.log, prefix)
        self.rows = {int(r['index']): r for r in self.apt} if len(self.apt) else {}
        body = []
        s = self.summ
        nrel = int(s.get('nreliable', 0))
        nsol = int(s.get('nsolutions', 0))
        wr = s.get('wave_range')
        body.append('<h2>Summary</h2><p>{kind}, {na:d} apertures; wavelengths {nr:d} of {ns:d} '
                    'reliable{wr}; {nf:d} science/standard frames, {nst:d} stacks.</p>'.format(
                        kind=esc(s.get('kind') or '?'), na=naper, nr=nrel, ns=nsol,
                        wr=' ({:.1f}-{:.1f} A)'.format(*wr) if wr else '',
                        nf=len(self.frames), nst=len(self.stacks)))
        # apertures on the master images
        thumb = None
        body.append('<h2>Apertures</h2>')
        qim = os.path.join(self.pdir, 'qa_images_setup{:d}.fits'.format(self.k))
        unrel = [j for j, r in self.rows.items() if not r['reliable']]
        if aps is not None and os.path.exists(qim):
            from astropy.io import fits
            with fits.open(qim) as hl:
                ims = [(h.name, np.array(h.data, float), int(h.header.get('BINX', 1)))
                       for h in hl[1:] if h.data is not None]
            figs = []
            for name, im, b in ims:
                full, frel = self._png(name.lower())
                th, trel = self._png(name.lower() + '_thumb')
                self._plot('plot_apertures', im, aps, full, binning=b, thumb=th,
                                     title='{} master {}, {:d} apertures'.format(
                                         self.label, name.lower(), naper),
                                     highlight=unrel)
                figs.append('<div class="card"><h3>master {}</h3>{}<div class="legend">click for '
                            'full size{}</div></div>'.format(
                                esc(name.lower()), image(trel, frel), ', binned {:d}x{:d}'.format(b, b)
                                if b > 1 else ''))
                if thumb is None:
                    thumb = trel
            body.append('<div class="cards">' + ''.join(figs) + '</div>')
            body.append('<p class="legend">Cyan: aperture edges; orange: apertures without a '
                        'reliable wavelength solution.</p>')
        elif aps is not None:
            body.append('<p class="legend">No master images (<code>qa_images_setup{:d}.fits</code>) '
                        'in the products: written by <code>write_qa_products</code>.</p>'.format(self.k))
        else:
            body.append('<p>No apertures.</p>')
        # wavelength solutions
        body.append(self._wave_section())
        # LSF
        lsff = os.path.join(self.pdir, 'lsf_setup{:d}.fits'.format(self.k))
        if os.path.exists(lsff):
            try:
                from ..wavecal import GaussHermiteLSF
                lsf = GaussHermiteLSF.read(lsff)
                p, r = self._png('lsf')
                self._plot('plot_lsf', lsf, p, title='{} LSF ({})'.format(
                    self.label, 'Gauss-Hermite order {:d}'.format(lsf.horder) if lsf.horder
                    else 'Gaussian'))
                body.append('<h2>LSF</h2>' + image(r) + '<p class="legend">{:d} lines, median FWHM '
                            '{} samples. {}</p>'.format(int(lsf.meta.get('nlines', 0)),
                                                        fmt(lsf.meta.get('fwhm_median'), '{:.2f}'),
                                                        self._product_link(lsff)))
                body.append(self._resolution_section(lsf.meta.get('resolution')))
            except Exception as e:
                if self.opts.get('raise_errors'):
                    raise
                body.append('<h2>LSF</h2><p>LSF plot failed: {}</p>'.format(esc(e)))
        # frames and stacks
        self.frame_pages = self._frame_pages()
        rows = []
        for name, href, n, nstar, ntot in self.frame_pages:
            rows.append(['<a href="{}">{}</a>'.format(esc(href), esc(name)), str(n),
                         '' if ntot is None else '{:d} / {:d}'.format(nstar, ntot)])
        body.append('<h2>Science frames and stacks</h2>')
        body.append(table(['frame', 'spectra', 'Doppler stars / fitted'], rows,
                          '{}_frames'.format(self.tag), numeric=(1,)) if rows
                    else '<p>None.</p>')
        # aperture pages
        self._aperture_pages()
        errors = _run_jobs(self.jobs, self.opts.get('nproc', 1), self.opts.get('raise_errors'))
        self.jobs = []
        if errors:
            body.append('<h2>Plot errors</h2><pre>{}</pre>'.format(esc('\n'.join(errors[:50]))))
        nav = [('index', 'index.html', 'up')]
        with open(os.path.join(self.qadir, self.tag + '.html'), 'w') as f:
            f.write(page('Prismatic QA: ' + self.label, ''.join(body), nav=nav,
                         subtitle=esc(os.path.abspath(self.pdir))))
        nums = ('{} · {:d} apertures · wave {:d}/{:d} reliable{} · {:d} frames, {:d} stacks'.format(
            esc(s.get('kind') or '?'), naper, nrel, nsol,
            ' · {:.0f}-{:.0f} A'.format(*wr) if wr else '', len(self.frames), len(self.stacks)))
        rs = self.summ.get('resolution') or {}
        if rs.get('R_median'):
            nums += ' · R {:.0f}'.format(rs['R_median'])
        if self.opts.get('verbose'):
            print('qa: {} done in {:.1f} s'.format(self.label, time.time() - t0))
        return {'label': self.label, 'href': self.tag + '.html', 'thumb': thumb, 'nums': nums,
                'bad': nsol > 0 and nrel < nsol}

    def _wave_section(self):
        """The wavelength-solution section of the setup page (and its plot).

        Returns
        -------
        str
            HTML.
        """
        out = ['<h2>Wavelength solutions</h2>']
        apt = self.apt
        if not len(apt) or not np.any(np.asarray(apt['solved'], bool)):
            out.append('<p>No wavelength solutions.</p>')
            return ''.join(out)
        p, r = self._png('wave')
        self._plot('plot_wave_summary', apt, self.lines, p, title=self.label + ' wavelength solutions')
        out.append(image(r))
        if self.wsource == 'log':
            out.append('<p class="legend">From the decision log (no <code>qa_wave_setup{:d}.fits</code>'
                       ': matched lines not available).</p>'.format(self.k))
        rows, cls = [], []
        ids = [str(ap.id) for ap in self.aps] if self.aps is not None else []
        for rr in apt:
            j = int(rr['index'])
            apid = ids[j] if j < len(ids) else str(j)
            order = int(rr['order']) if 'order' in apt.colnames and rr['order'] >= 0 else None
            rows.append(['<a href="{}_ap{:d}.html" data-v="{:d}">{:d}</a>'.format(self.tag, j, j, j),
                         esc(apid), '' if order is None else str(order),
                         fmt(bool(rr['solved'])), fmt(bool(rr['reliable'])),
                         fmt(rr['p_false'], '{:.2g}'), '{:d}/{:d}'.format(int(rr['nmatch']),
                                                                          int(rr['nlines'])),
                         fmt(rr['rms_pix'], '{:.3f}'), fmt(rr['wmin'], '{:.2f}'),
                         fmt(rr['wmax'], '{:.2f}'), esc(rr['method'])])
            cls.append('' if rr['reliable'] else ('bad' if rr['solved'] else 'warn'))
        out.append(table(['index', 'id', 'order', 'solved', 'reliable', 'p_false',
                          'lines matched/detected', 'rms (samples)', 'wave min', 'wave max',
                          'method'], rows, self.tag + '_wave', row_classes=cls,
                         numeric=(0, 2, 5, 7, 8, 9)))
        out.append('<p class="legend">Red: solved but not reliable (p_false &ge; 1e-3 or '
                   'inconsistent); yellow: no solution.</p>')
        return ''.join(out)

    def _frame_list(self):
        """Science frames then stacks of this setup.

        Returns
        -------
        list of tuple
            ``(name, spectra file)``.
        """
        out = [(f, self._spec_file(f)) for f in self.frames]
        out += [(n, os.path.join(self.pdir, n + '.fits')) for n in self.stacks]
        return out

    def _resolution_section(self, res):
        """HTML of the resolving power and the sky-line check of this setup.

        Parameters
        ----------
        res : dict or None
            The setup's resolution (``meta['resolution']`` of its LSF, from
            :func:`prismatic.wavecal.resolution.setup_resolution`).

        Returns
        -------
        str
            A heading, a line with R, and a table with one row per science
            frame from ``resolution.json`` (sky/arc line-width ratio, its
            error, the ratio in the first and last third of the spectrum,
            and the resolving power the sky lines imply).  Ratios more than
            10% from 1 are marked.
        """
        out = ['<h2>Resolution</h2>']
        if res:
            out.append('<p>Resolving power from the arc LSF: R = {} (16-84%: {}-{}; range {}-{}), '
                       'FWHM {} A, over {:d} apertures with reliable wavelengths.</p>'.format(
                           fmt(res.get('R_median'), '{:.0f}'), fmt(res.get('R_p16'), '{:.0f}'),
                           fmt(res.get('R_p84'), '{:.0f}'), fmt(res.get('R_min'), '{:.0f}'),
                           fmt(res.get('R_max'), '{:.0f}'), fmt(res.get('fwhm_A_median'), '{:.2f}'),
                           int(res.get('napertures', 0))))
        else:
            out.append('<p>No resolving power (no LSF or no reliable wavelength solution).</p>')
        sky = (_read_json(os.path.join(self.pdir, 'resolution.json'), {}) or {}).get('sky_lsf', {})
        rows, cls = [], []
        for name in self.frames:
            v = sky.get(name)
            if not v:
                continue
            ratio = v.get('ratio')
            rows.append([esc(name), str(int(v.get('nlines', 0))), fmt(ratio, '{:.3f}'),
                         fmt(v.get('ratio_err'), '{:.3f}'), fmt(v.get('ratio_first'), '{:.3f}'),
                         fmt(v.get('ratio_last'), '{:.3f}'), fmt(v.get('R_sky'), '{:.0f}')])
            bad = (ratio is not None and np.isfinite(ratio) and v.get('nlines', 0) >= 10
                   and abs(ratio - 1) > 0.10)
            cls.append('bad' if bad else '')
        if rows:
            out.append(table(['frame', 'sky lines', 'sky/arc FWHM', 'error', 'blue third',
                              'red third', 'R from sky'], rows, '{}_sky'.format(self.tag),
                             row_classes=cls, numeric=(1, 2, 3, 4, 5, 6)))
            out.append('<p class="legend">Widths of the night-sky emission lines in each exposure '
                       'over those of the arc lines in the same aperture and at the same place '
                       'along the spectrum (same Gaussian fits). About 1 means the arcs describe '
                       'the science frames; red rows differ by more than 10%.</p>')
        return ''.join(out)

    def _frame_pages(self):
        """Write one page per science frame and stack, and keep their spectra.

        Returns
        -------
        list of tuple
            ``(name, page file, number of spectra, number of stars, number
            fitted or None)`` per frame.
        """
        self.spectra = {}       # frame -> id -> spectrum dict
        self.stars = {}         # frame -> id -> Doppler row
        self.models = {}        # frame -> id -> Doppler model
        per = int(self.opts.get('per_image', 24))
        ncol = int(self.opts.get('ncol', 4))
        flist = self._frame_list()
        out = []
        ids = [str(ap.id) for ap in self.aps] if self.aps is not None else []
        index = {a: j for j, a in enumerate(ids)}
        for fi, (name, path) in enumerate(flist):
            base = _frame_base(name)
            sps = _read_spectra(path, nmax=int(self.opts.get('nmax_read', 4000)))
            self.spectra[name] = sps
            st = _read_stars(os.path.join(self.pdir, 'stars_' + base + '.fits'))
            self.stars[name] = st
            self.models[name] = _read_models(os.path.join(self.pdir, 'qa_doppler_' + base + '.fits'))
            href = '{}_f_{}.html'.format(self.tag, base)
            keys = list(sps.keys())
            panels = []
            for sid in keys:
                sp = sps[sid]
                lab = '{} S/N {}'.format(sid, fmt(sp['snr'], '{:.0f}', '?'))
                r = st.get(sid)
                if r is not None and r['status'] == 'star':
                    lab += ' v={:.1f}'.format(float(r['vhelio'] if np.isfinite(r['vhelio'])
                                                    else r['vrel']))
                elif r is not None and r['status']:
                    lab += ' [{}]'.format(r['status'])
                if sp['sky_fiber']:
                    lab += ' sky'
                panels.append(dict(sp, label=lab, color=plots.C_MUTED if sp['sky_fiber']
                                   else plots.C_DATA))
            imgs = []
            for c in range(0, len(panels), per):
                p, r = self._png('f_{}_{:03d}'.format(base, c//per))
                self._plot('plot_spectrum_grid', panels[c:c+per], p, ncol=ncol,
                                         title='{} {}: spectra {:d}-{:d} of {:d}'.format(
                                             self.label, name, c+1, min(c+per, len(panels)),
                                             len(panels)))
                imgs.append(image(r, alt='{} spectra {:d}'.format(name, c+1)))
            # the table of spectra
            rows, cls = [], []
            for sid in keys:
                sp = sps[sid]
                r = st.get(sid, {})
                j = index.get(sid)
                link = ('<a href="{}_ap{:d}.html">{}</a>'.format(self.tag, j, esc(sid))
                        if j is not None else esc(sid))
                rows.append([link, fmt(sp['snr'], '{:.1f}'), fmt(sp['sky_fiber']),
                             esc(r.get('status', '')), fmt(r.get('feature_sigma'), '{:.1f}'),
                             fmt(r.get('vhelio'), '{:.2f}'), fmt(r.get('vrelerr'), '{:.2f}'),
                             fmt(r.get('teff'), '{:.0f}'), fmt(r.get('logg'), '{:.2f}'),
                             fmt(r.get('feh'), '{:.2f}'), fmt(r.get('chisq'), '{:.2f}'),
                             esc(r.get('error', ''))[:80]])
                cls.append('muted' if sp['sky_fiber'] else
                           ('bad' if r.get('status') == 'failed' else ''))
            nstar = sum(1 for r in st.values() if r.get('is_star'))
            prev = '{}_f_{}.html'.format(self.tag, _frame_base(flist[fi-1][0])) if fi > 0 else ''
            nxt = ('{}_f_{}.html'.format(self.tag, _frame_base(flist[fi+1][0]))
                   if fi + 1 < len(flist) else '')
            body = ['<p>{:d} spectra from {}{}.</p>'.format(
                len(keys), self._product_link(path),
                '; Doppler: {:d} stars of {:d}'.format(nstar, len(st)) if st else '')]
            body.append('<h2>Spectra</h2><p class="legend">Black: flux; gray: its error (sky '
                        'fibers all gray); the axis is wavelength where the aperture has a '
                        'reliable solution, else the sample along the trace.  Click a grid for '
                        'full size.</p><div class="grid">' + ''.join(imgs) + '</div>')
            cols = ['id', 'S/N', 'sky fiber', 'Doppler status', 'feature sigma', 'vhelio',
                    'verr', 'Teff', 'log g', '[Fe/H]', 'chi2', 'error']
            if not st:
                # no Doppler step: leave out its empty columns
                cols, rows = cols[:3], [r[:3] for r in rows]
            body.append('<h2>Table</h2>' + table(
                cols, rows, 'spectab', row_classes=cls, numeric=(1, 4, 5, 6, 7, 8, 9, 10)))
            nav = [('index', 'index.html', None), (self.label, self.tag + '.html', 'up'),
                   ('previous frame', prev, 'prev'), ('next frame', nxt, 'next')]
            with open(os.path.join(self.qadir, href), 'w') as f:
                f.write(page('{}: {}'.format(self.label, name), ''.join(body), nav=nav))
            out.append((name, href, len(keys), nstar, len(st) if st else None))
        return out

    def _aperture_pages(self):
        """Write one page per aperture, with previous/next links."""
        if self.aps is None:
            return
        naper = len(self.aps)
        nmax = self.opts.get('max_apertures')
        nmake = naper if nmax is None else min(naper, int(nmax))
        flist = self._frame_list()
        for j in range(nmake):
            ap = self.aps[j]
            sid = str(ap.id)
            body = []
            row = self.rows.get(j)
            # arc and wavelength residuals
            if row is not None:
                s = f = None
                if self.arcs is not None and j < self.arcs[0].shape[0]:
                    s, f = self.arcs[0][j], self.arcs[1][j]
                    g = np.isfinite(s)
                    s, f = s[g], f[g]
                lines = None
                if self.lines is not None:
                    lines = self.lines[np.asarray(self.lines['index'], int) == j]
                if s is not None or (lines is not None and len(lines)):
                    p, r = self._png('ap{:d}_wave'.format(j))
                    wave = None
                    if row['reliable'] and ap.wavelength is not None and s is not None:
                        wave = np.asarray(ap.wavelength(s), float)
                    self._plot('plot_aperture_wave',
                               dict({c: rr for c, rr in zip(row.colnames, row)}, id=sid),
                               s, f, lines, p, wave=wave)
                    body.append('<h2>Arc and wavelength solution</h2>' + image(r))
                body.append('<p>Wavelength solution: {}{}.</p>'.format(
                    '<span class="tag ok">reliable</span>' if row['reliable'] else
                    '<span class="tag bad">{}</span>'.format('not reliable' if row['solved']
                                                             else 'none'),
                    '' if not row['solved'] else
                    ', {:.2f}-{:.2f} A, {:d}/{:d} lines, rms {:.3f} samples, p_false {:.2g}'.format(
                        float(row['wmin']), float(row['wmax']), int(row['nmatch']),
                        int(row['nlines']), float(row['rms_pix']), float(row['p_false']))))
            # spectra in every frame
            sp_list, fits_, srows = [], [], []
            for name, _ in flist:
                sp = self.spectra.get(name, {}).get(sid)
                if sp is None:
                    continue
                r = self.stars.get(name, {}).get(sid)
                lab = '{}  S/N {}'.format(name, fmt(sp['snr'], '{:.1f}', '?'))
                sp_list.append(dict(sp, label=lab))
                if r is not None:
                    srows.append([esc(name), esc(r['status']), fmt(r['snr'], '{:.1f}'),
                                  fmt(r['feature_sigma'], '{:.1f}'), fmt(r['vhelio'], '{:.2f}'),
                                  fmt(r['vrel'], '{:.2f}'), fmt(r['vrelerr'], '{:.2f}'),
                                  fmt(r['teff'], '{:.0f}'), fmt(r['logg'], '{:.2f}'),
                                  fmt(r['feh'], '{:.2f}'), fmt(r['chisq'], '{:.2f}'),
                                  fmt(r.get('degrade'), '{:.2f}')])
                m = self.models.get(name, {}).get(sid)
                if m is not None:
                    lab = '{}: {}  v={} km/s  Teff {}  log g {}  [Fe/H] {}'.format(
                        name, r['status'] if r is not None else '',
                        fmt(r['vhelio'] if r is not None and np.isfinite(r['vhelio'])
                            else (r['vrel'] if r is not None else None), '{:.1f}'),
                        fmt(r['teff'] if r is not None else None, '{:.0f}'),
                        fmt(r['logg'] if r is not None else None, '{:.2f}'),
                        fmt(r['feh'] if r is not None else None, '{:.2f}'))
                    fits_.append(dict(m, label=lab))
            maxp = int(self.opts.get('max_panels', 12))
            if sp_list:
                p, r = self._png('ap{:d}_spec'.format(j))
                self._plot('plot_aperture_spectra', sp_list[:maxp], p, title='{} aperture {}'.format(
                    self.label, sid))
                body.append('<h2>Spectra</h2>' + image(r) + (
                    '<p class="legend">First {:d} of {:d} frames shown.</p>'.format(maxp, len(sp_list))
                    if len(sp_list) > maxp else '') +
                    '<p class="legend">Black: flux; gray: error; blue (right, no scale): the '
                    'subtracted sky.</p>')
            else:
                body.append('<h2>Spectra</h2><p>No spectrum of this aperture in any science frame '
                            '(for slits: no object found).</p>')
            if fits_:
                p, r = self._png('ap{:d}_doppler'.format(j))
                self._plot('plot_doppler', fits_[:maxp], p, title='{} aperture {}: Doppler fits'.format(
                    self.label, sid))
                body.append('<h2>Doppler fits</h2>' + image(r) + '<p class="legend">Black: the '
                            'continuum-normalized spectrum as Doppler fitted it; red: the best '
                            'model; below, the residuals.</p>')
            if srows:
                body.append('<h2>Doppler results</h2>' + table(
                    ['frame', 'status', 'S/N', 'feature sigma', 'vhelio', 'vrel', 'verr', 'Teff',
                     'log g', '[Fe/H]', 'chi2', 'degrade'], srows, 'dop', filter_box=False,
                    numeric=tuple(range(2, 12))))
            prev = '{}_ap{:d}.html'.format(self.tag, j-1) if j > 0 else ''
            nxt = '{}_ap{:d}.html'.format(self.tag, j+1) if j + 1 < nmake else ''
            nav = [('index', 'index.html', None), (self.label, self.tag + '.html', 'up'),
                   ('previous aperture', prev, 'prev'), ('next aperture', nxt, 'next'),
                   ('aperture {:d} of {:d}'.format(j+1, naper), '', None)]
            kind = ap.kind + (' (order {})'.format(ap.meta['order']) if 'order' in ap.meta else '')
            with open(os.path.join(self.qadir, '{}_ap{:d}.html'.format(self.tag, j)), 'w') as fh:
                fh.write(page('{}: aperture {} (index {:d})'.format(self.label, sid, j),
                              ''.join(body), nav=nav, subtitle=esc(kind) +
                              ' · keys: &larr;/&rarr; previous/next, u up'))


# ------------------------------------------------------------------ one detector
def _detector_setups(pdir, qadir, chip, opts):
    """Make the pages of every setup of one detector's product directory.

    Parameters
    ----------
    pdir : str
        Product directory of the detector.
    qadir : str
        The report directory.
    chip : str or None
        Detector id of a mosaic, None for a single detector.
    opts : dict
        Report options.

    Returns
    -------
    list of dict
        The setup cards (see :meth:`_SetupReport.build`).
    """
    summ = _read_json(os.path.join(pdir, 'summary.json'), {}) or {}
    log = _read_json(os.path.join(pdir, 'decisions.json'), []) or []
    cards = []
    for k, s in enumerate(summ.get('setups', []), start=1):
        tag = ('chip{}_'.format(chip) if chip is not None else '') + 'setup{:d}'.format(k)
        label = ('chip {}, '.format(chip) if chip is not None else '') + 'setup {:d}'.format(k)
        try:
            cards.append(_SetupReport(pdir, k, s, summ.get('stacks', {}), log, qadir, tag, label,
                                      opts).build())
        except Exception as e:      # one bad setup must not stop the report
            if opts.get('raise_errors'):
                raise
            cards.append({'label': label, 'href': None, 'thumb': None,
                          'nums': 'report failed: {}: {}'.format(esc(type(e).__name__), esc(e)),
                          'bad': True})
    return cards


def _stitched_page(outdir, qadir, opts):
    """Write the page of a mosaic's stitched spectra.

    Parameters
    ----------
    outdir : str
        The product directory.
    qadir : str
        The report directory.
    opts : dict
        Report options.

    Returns
    -------
    str or None
        The page file name, or None if there are no stitched spectra.
    """
    files = sorted(f for f in os.listdir(outdir) if f.startswith('stitched_') and f.endswith('.fits'))
    if not files:
        return None
    per = int(opts.get('per_image', 24))
    ncol = int(opts.get('ncol', 4))
    body = ['<p>Spectra of slits that run from one chip onto the next, with the pieces '
            'joined.</p>']
    jobs = []
    for fn in files:
        base = fn[len('stitched_'):-len('.fits')]
        sps = _read_spectra(os.path.join(outdir, fn))
        panels, rows, cls = [], [], []
        for sid, sp in sps.items():
            h = sp['header']
            panels.append(dict(sp, label='{} {} S/N {}'.format(sid, h.get('PARTS', ''),
                                                                fmt(sp['snr'], '{:.0f}', '?'))))
            rows.append([esc(sid), esc(h.get('PARTS', '')), fmt(h.get('GAP'), '{:.1f}'),
                         fmt(h.get('EDGERAT'), '{:.2f}'), fmt(h.get('WRELIAB')),
                         fmt(sp['snr'], '{:.1f}')])
            cls.append('' if h.get('WRELIAB', True) else 'warn')
        body.append('<h2>{}</h2>'.format(esc(base)))
        for c in range(0, len(panels), per):
            p = os.path.join(qadir, 'img', 'stitched_{}_{:03d}.png'.format(base, c//per))
            jobs.append(('plot_spectrum_grid', (panels[c:c+per], p),
                         dict(ncol=ncol, title='stitched {}: {:d}-{:d} of {:d}'.format(
                             base, c+1, min(c+per, len(panels)), len(panels)))))
            body.append('<div class="grid">' + image('img/' + os.path.basename(p)) + '</div>')
        body.append(table(['spectrum', 'parts', 'gap (pixels)', 'edge ratio', 'wavelengths reliable',
                           'S/N'], rows, 'st_' + base, row_classes=cls, numeric=(2, 3, 5)))
    errors = _run_jobs(jobs, opts.get('nproc', 1), opts.get('raise_errors'))
    if errors:
        body.append('<h2>Plot errors</h2><pre>{}</pre>'.format(esc('\n'.join(errors[:50]))))
    with open(os.path.join(qadir, 'stitched.html'), 'w') as f:
        f.write(page('Prismatic QA: stitched spectra', ''.join(body),
                     nav=[('index', 'index.html', 'up')]))
    return 'stitched.html'


# ------------------------------------------------------------------ the index
def _index_body(outdir, qadir, summ, cards, stitched):
    """The content of ``index.html``.

    Parameters
    ----------
    outdir : str
        The product directory.
    qadir : str
        The report directory.
    summ : dict
        ``summary.json``.
    cards : list of dict
        The setup cards.
    stitched : str or None
        The stitched-spectra page, if any.

    Returns
    -------
    str
        HTML.
    """
    out = []
    # summary
    types = summ.get('types', {})
    counts = {}
    for t in types.values():
        counts[t] = counts.get(t, 0) + 1
    out.append('<h2>Night summary</h2><table class="qa">')
    items = [('frames', '{:d} ({})'.format(int(summ.get('nframes', len(types))), ', '.join(
        '{} {:d}'.format(k, v) for k, v in sorted(counts.items())))),
        ('warnings', str(summ.get('nwarnings', ''))),
        ('total time', '{} s'.format(fmt(summ.get('time_total'), '{:.0f}')))]
    if summ.get('detectors'):
        items.insert(1, ('detectors', ', '.join(summ['detectors'])))
    if summ.get('stars'):
        ns = sum(v[0] for v in summ['stars'].values())
        nt = sum(v[1] for v in summ['stars'].values())
        items.append(('Doppler', '{:d} stars of {:d} spectra in {:d} frames/stacks'.format(
            ns, nt, len(summ['stars']))))
    if summ.get('stitch'):
        st = summ['stitch']
        items.append(('stitched', '{} slits ({} with reliable wavelengths on both chips) in {} '
                      'exposures/stacks; pairs {}'.format(
                          st.get('nslits'), st.get('nreliable'), st.get('nexposures'),
                          ', '.join('{}: {}'.format(k, v) for k, v in st.get('pairs', {}).items()))))
    for k, v in items:
        out.append('<tr><th>{}</th><td>{}</td></tr>'.format(esc(k), esc(v)))
    out.append('</table>')
    # setups
    rows, cls = [], []
    for k, s in enumerate(summ.get('setups', [])):
        wr = s.get('wave_range')
        tagname = ('chip{}_'.format(s['detector']) if s.get('detector') is not None else '')
        # setup numbers restart on each detector
        nsame = sum(1 for q in summ['setups'][:k] if q.get('detector') == s.get('detector'))
        href = '{}setup{:d}.html'.format(tagname, nsame + 1)
        rows.append(['<a href="{}">{}</a>'.format(href, esc(href[:-5])),
                     esc(s.get('detector', '')), esc(s.get('kind') or '?'),
                     str(s.get('napertures', 0)),
                     '{:d}/{:d}'.format(int(s.get('nreliable', 0)), int(s.get('nsolutions', 0))),
                     '' if not wr else '{:.1f}-{:.1f}'.format(*wr),
                     str(len(s.get('flat', []))), str(len(s.get('arc', []))),
                     str(len(s.get('science', []))), str(len(s.get('standard', [])))])
        cls.append('warn' if s.get('nsolutions') and s.get('nreliable', 0) < s['nsolutions'] else '')
    out.append('<h2>Setups</h2>' + table(
        ['setup', 'detector', 'kind', 'apertures', 'reliable wavelengths', 'wavelength range (A)',
         'flats', 'arcs', 'science', 'standards'], rows, 'setups', row_classes=cls,
        filter_box=len(rows) > 10, numeric=(3, 6, 7, 8, 9)))
    if summ.get('stacks'):
        out.append('<h3>Stacks</h3>' + table(
            ['stack', 'exposures'], [[esc(n), esc(', '.join(fr))] for n, fr in summ['stacks'].items()],
            'stacks', filter_box=len(summ['stacks']) > 10))
    # setup cards
    out.append('<h2>Setups at a glance</h2><div class="cards">')
    for c in cards:
        img = image(c['thumb'], c['href']) if c.get('thumb') else ''
        title = ('<a href="{}">{}</a>'.format(esc(c['href']), esc(c['label'])) if c.get('href')
                 else esc(c['label']))
        out.append('<div class="card"><h3>{}{}</h3>{}<div class="nums">{}</div></div>'.format(
            title, ' <span class="tag warn">check</span>' if c.get('bad') else '', img, c['nums']))
    out.append('</div>')
    if stitched:
        out.append('<h2>Stitched spectra</h2><p><a href="{}">Spectra of the slits split between '
                   'chips, joined</a>.</p>'.format(stitched))
    # frames
    fpath = os.path.join(outdir, 'frames.ecsv')
    if os.path.exists(fpath):
        from astropy.table import Table
        ft = Table.read(fpath, format='ascii.ecsv')
        rows, cls = [], []
        nlow = ndis = 0
        for r in ft:
            dis = _disagree(r['type'], r['header_type'])
            low = float(r['confidence']) < LOW_CONFIDENCE
            nlow += low
            ndis += dis
            rows.append([esc(r['name']), esc(r['type']), fmt(r['confidence'], '{:.2f}'),
                         esc(r['header_type']), fmt(r['exptime'], '{:.1f}'),
                         ('header says {}'.format(esc(r['header_type'])) if dis else '') +
                         ('; ' if dis and low else '') + ('low confidence' if low else '')])
            cls.append('bad' if dis else ('warn' if low else ''))
        out.append('<h2>Frames</h2><p class="legend">{:d} frames; red: the header type disagrees '
                   'with the pixels ({:d}); yellow: type confidence below {:.1f} ({:d}).</p>'.format(
                       len(ft), ndis, LOW_CONFIDENCE, nlow))
        out.append(table(['name', 'type', 'confidence', 'header type', 'exptime (s)', 'note'],
                         rows, 'frames', row_classes=cls, numeric=(2, 4)))
    # warnings
    log = _read_json(os.path.join(outdir, 'decisions.json'), []) or []
    warns = [e for e in log if e.get('decision') == 'warning']
    out.append('<h2>Warnings ({:d})</h2>'.format(len(warns)))
    if warns:
        out.append(table(['step', 'subject', 'warning'],
                         [[esc(e.get('step', '')), esc(e.get('subject', '')), esc(e.get('note', ''))]
                          for e in warns], 'warnings'))
    else:
        out.append('<p>No warnings.</p>')
    rel = os.path.relpath(outdir, qadir)
    out.append('<h2>Products</h2><p class="legend">Product directory: <code>{}</code>. '.format(
        esc(os.path.abspath(outdir))) + ' · '.join(
            '<a href="{}/{}">{}</a>'.format(esc(rel), f, f)
            for f in ('summary.json', 'decisions.json', 'frames.ecsv')) + '</p>')
    return ''.join(out)


def make_report(outdir, reduction=None, qadir=None, max_apertures=None, per_image=24, ncol=4,
                max_panels=12, nproc=1, verbose=False, raise_errors=False):
    """Write the static HTML QA report of a reduction.

    Parameters
    ----------
    outdir : str
        Product directory written by :meth:`Reduction.write` (it must hold
        ``summary.json``).
    reduction : Reduction, optional
        The reduction still in memory.  If given, the extra QA files
        (:func:`prismatic.qa.write_qa_products`: master images, arc lines,
        Doppler models) are written to `outdir` first.  Default None (use
        only what is on disk).
    qadir : str, optional
        Where to write the report.  Default ``<outdir>/qa``.
    max_apertures : int, optional
        Make pages for at most this many apertures per setup.  Default
        None (all).
    per_image : int, optional
        Spectra per grid image on the frame pages.  Default 24.
    ncol : int, optional
        Columns of the spectrum grids.  Default 4.
    max_panels : int, optional
        Frames shown on an aperture page.  Default 12.
    nproc : int, optional
        Processes for making the plots.  Default 1.
    verbose : bool, optional
        Print progress.  Default False.
    raise_errors : bool, optional
        Raise errors in a setup's pages instead of noting them on the index
        page (for debugging).  Default False.

    Returns
    -------
    str
        Path of ``index.html``.

    Raises
    ------
    FileNotFoundError
        If `outdir` has no ``summary.json``.

    Examples
    --------
    ::

        R = prismatic.reduce('night/', linelist='thar.txt', outdir='out/')
        prismatic.qa.make_report('out/', reduction=R)   # out/qa/index.html
    """
    if not isinstance(outdir, (str, os.PathLike)) and hasattr(outdir, 'setups'):
        # make_report(R, outdir) also works
        outdir, reduction = reduction, outdir
    outdir = str(outdir)
    t0 = time.time()
    spath = os.path.join(outdir, 'summary.json')
    if not os.path.exists(spath):
        raise FileNotFoundError('{}: no summary.json (not a Prismatic product directory?)'.format(
            outdir))
    if reduction is not None:
        from .products import write_qa_products
        write_qa_products(reduction, outdir)
    qadir = qadir or os.path.join(outdir, 'qa')
    os.makedirs(os.path.join(qadir, 'img'), exist_ok=True)
    opts = {'max_apertures': max_apertures, 'per_image': per_image, 'ncol': ncol,
            'max_panels': max_panels, 'nproc': nproc, 'verbose': verbose,
            'raise_errors': raise_errors}
    summ = _read_json(spath, {})
    cards = []
    if summ.get('detectors'):
        for det in summ['detectors']:
            pdir = os.path.join(outdir, 'chip{}'.format(det))
            if os.path.isdir(pdir):
                cards += _detector_setups(pdir, qadir, det, opts)
    else:
        cards = _detector_setups(outdir, qadir, None, opts)
    stitched = _stitched_page(outdir, qadir, opts) if summ.get('detectors') else None
    from .. import __version__
    body = _index_body(outdir, qadir, summ, cards, stitched)
    sub = 'made {} by prismatic {} in {:.0f} s · {}'.format(
        time.strftime('%Y-%m-%d %H:%M'), __version__, time.time() - t0,
        esc(os.path.abspath(outdir)))
    index = os.path.join(qadir, 'index.html')
    with open(index, 'w') as f:
        # the last two path parts name the night better than 'out' or 'bench_out' alone
        name = '/'.join(os.path.abspath(outdir).rstrip('/').split('/')[-2:])
        f.write(page('Prismatic QA: ' + name, body, subtitle=sub))
    if verbose:
        print('qa: report in {} ({:.0f} s)'.format(index, time.time() - t0))
    return index
