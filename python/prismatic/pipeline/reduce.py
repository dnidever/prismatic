""":func:`reduce`: from a directory of raw frames to extracted, wavelength-calibrated spectra.

::

    result = prismatic.reduce('night/', linelist=wavelengths)
    print(result.summary())
    result.write('products/')

The steps, each recorded in the decision log:

1. Read every frame.  Exposures written as one file per amplifier are
   assembled (:func:`prismatic.io.assemble_frames`).  Find the overscan
   from the pixels and subtract it.
2. Classify the frames (bias, dark, flat, arc, science, standard, or a
   direct image taken without the disperser, which is not reduced) from
   pixel features.  The headers are only a cross-check.
3. Detector basics: master bias, read noise from bias pairs, dark rate,
   and gain from flat pairs (photon transfer).  Header values are used only
   when the data cannot give them.
4. Group the frames by setup, using where their light falls.
5. For each setup:

   - combine the flats and find the apertures (fibers or slits);
   - combine the arcs, measure slit tilts, and extract arc spectra;
   - solve the wavelengths blind, if a line list is given.  The first
     reliable aperture gives priors for the rest.

6. Extract the science and standard frames.  Fibers use the joint
   extraction.  Slits use an object found in each slit, extracted
   optimally with the sky fitted inside the slit.
7. Stack the exposures of each field (same apertures, same pattern of
   fiber brightness) per aperture.
8. Optionally (``doppler=True``), fit every wavelength-calibrated science
   spectrum, and every stack, with Doppler: is it a star, and its radial
   velocity, Teff, log g and [Fe/H].
"""

import os
import re
import sys
import time
import json
import numpy as np
from scipy.optimize import curve_fit

from ..io import read_frames, Frame, assemble_frames, split_detectors
from ..detector import (find_overscan, subtract_overscan, read_noise, measure_gain,
                        combine)
from ..classify import classify_frames, group_setups
from ..tracing import find_apertures
from ..extract import extract
from ..aperture import Aperture, ApertureSet, GaussianProfile
from .log import DecisionLog, _plain

__all__ = ['reduce', 'Reduction']


class Reduction:
    """Everything :func:`reduce` found and made.

    The constructor takes no arguments and makes an empty result;
    :func:`reduce` fills it in.

    Attributes
    ----------
    frames : list of Frame
        The raw frames, in the order read.
    types : list of str
        Type of each frame.
    confidence : list of float
        Confidence of each frame's type, from 0 to 1.
    log : DecisionLog
        Every decision made.
    detector : dict
        Read noise, gain, dark rate, sections, axis and origin.  All
        positions (apertures, spectra) are relative to the data section;
        ``origin`` is ``(y0, x0)`` of that section in the raw frame.
    setups : list of dict
        One per setup: frame indices by type, plus apertures, master
        flat/arc, arc spectra, wavelength solutions, LSF and throughputs
        where they were made.
    spectra : dict
        Frame name -> Extraction.
    calibrated : dict
        Frame name -> list of Spectrum (fibers: throughput corrected and
        sky subtracted; ``sky`` holds the subtracted sky).
    stacks : dict
        Stack name -> dict with ``'frames'`` (names of the exposures
        combined), ``'spectra'`` (list of Spectrum), ``'header'`` and
        ``'setup'``: the exposures of one field combined per aperture
        (:mod:`prismatic.pipeline.stack`).
    stars : dict
        Frame or stack name -> astropy Table from the Doppler step
        (:func:`prismatic.analysis.fit_stars`): star or not, radial
        velocity, Teff, log g and [Fe/H] for every spectrum.  Empty unless
        ``reduce(..., doppler=True)``.
    parts : dict
        For a mosaic of separate detectors (:func:`prismatic.io.split_detectors`):
        detector id -> the Reduction of that detector alone.  The other
        attributes then hold everything of all detectors together (each
        setup with a ``'detector'`` key, each log subject prefixed with
        ``'chip<id>/'``).  Empty for a single detector.
    stitch : list of dict
        For a mosaic: one entry per pair of neighboring chips that share
        split slits (:func:`prismatic.pipeline.stitch.stitch_mosaic`), with
        the facing edges, orientation, gap and the slit pairs.
    stitched : dict
        For a mosaic: exposure or stack name without the chip number ->
        list of Spectrum, every slit once, with the pieces of slits split
        between two chips joined.  Empty when nothing was joined.
    """

    def __init__(self):
        """Make an empty result."""
        self.frames = []
        self.types = []
        self.confidence = []
        self.log = DecisionLog()
        self.detector = {}
        self.setups = []
        self.spectra = {}
        self.calibrated = {}
        self.stacks = {}
        self.stars = {}
        self.parts = {}
        self.stitch = []
        self.stitched = {}
        # sky-line widths against the arc lines, per science frame
        # (:func:`prismatic.wavecal.resolution.sky_line_check`)
        self.sky_lsf = {}
        # Doppler's normalized spectra and models (for the QA report)
        self.doppler_models = {}

    def frame_table(self):
        """Make a table of the frames.

        Returns
        -------
        astropy.table.Table
            Columns name, type, confidence, header_type and exptime (NaN when
            unknown), one row per frame.
        """
        from astropy.table import Table
        return Table({'name': [f.name for f in self.frames],
                      'type': self.types,
                      'confidence': self.confidence,
                      'header_type': [str(f.header_type) for f in self.frames],
                      'exptime': [np.nan if f.exptime is None else f.exptime
                                  for f in self.frames]})

    def summary(self):
        """Make a short text summary of the reduction.

        Lists the frame types, the detector read noise and gain, each setup
        (kind, number of apertures, reliable wavelength solutions, science
        frames, LSF) and the number of warnings with the first ten.

        Returns
        -------
        str
            The summary.
        """
        if self.parts:
            out = ['Prismatic reduction: {:d} frames on {:d} detectors'.format(
                len(self.frames), len(self.parts))]
            for det, p in self.parts.items():
                out.append('detector {}:'.format(det))
                out.extend('  ' + line for line in p.summary().split('\n'))
            if self.stitch:
                out.append('stitched: ' + ', '.join(
                    'chips {}+{} {:d} slits'.format(p['detectors'][0], p['detectors'][1],
                                                     len(p['slits'])) for p in self.stitch)
                    + ' ({:d} exposures/stacks)'.format(len(self.stitched)))
            return '\n'.join(out)
        out = ['Prismatic reduction: {:d} frames'.format(len(self.frames))]
        counts = {}
        for t in self.types:
            counts[t] = counts.get(t, 0) + 1
        out.append('  types: ' + ', '.join('{:s} {:d}'.format(k, v) for k, v in sorted(counts.items())))
        d = self.detector
        if d:
            out.append('  detector: read noise {:.2f} ADU, gain {} e/ADU'.format(
                d.get('readnoise', np.nan), 'n/a' if d.get('gain') is None else '{:.3f}'.format(d['gain'])))
        for k, s in enumerate(self.setups):
            aps = s.get('apertures')
            na = 0 if aps is None else len(aps)
            sols = s.get('solutions', {})
            nrel = sum(1 for v in sols.values() if v is not None and v.meta.get('reliable'))
            out.append('  setup {:d}: {:s}, {:d} apertures, wavelengths {:d}/{:d} reliable, '
                       '{:d} science frames'.format(k+1, s.get('kind', '?'), na, nrel, len(sols),
                                                    len(s.get('science', [])) + len(s.get('standard', []))))
            lsf = s.get('lsf')
            if lsf is not None:
                out.append('           LSF: {:s}, median FWHM {:.2f} samples from {:d} lines'.format(
                    'Gauss-Hermite order {:d}'.format(lsf.horder) if lsf.horder else 'Gaussian',
                    lsf.meta.get('fwhm_median', np.nan), lsf.meta.get('nlines', 0)))
            res = s.get('resolution')
            if res:
                out.append('           resolving power R = {:.0f} (16-84%: {:.0f}-{:.0f}), '
                           'FWHM {:.2f} A, {:d} apertures'.format(
                               res['R_median'], res['R_p16'], res['R_p84'], res['fwhm_A_median'],
                               res['napertures']))
            names = [f.name for f in self.frames]
            cr = [sp.meta.get('core_rejected') for i in s.get('science', []) + s.get('standard', [])
                  if i < len(names) for sp in getattr(self.spectra.get(names[i]), 'spectra', [])]
            cr = np.array([v for v in cr if v is not None and np.isfinite(v)])
            if cr.size:
                out.append('           extraction: {:.1%} of object core pixels rejected '
                           '(median; 90th percentile {:.1%}, {:d} spectra)'.format(
                               np.median(cr), np.percentile(cr, 90), cr.size))
            sk = [v for v in self.sky_lsf.values() if v.get('setup') == k and v['nlines'] > 0]
            if sk:
                rr = np.array([v['ratio'] for v in sk])
                out.append('           sky lines: width / arc width {:.3f} (range {:.3f}-{:.3f}) '
                           'in {:d} frames'.format(np.median(rr), rr.min(), rr.max(), len(sk)))
        for name, d in self.stacks.items():
            out.append('  stack {:s}: {:d} exposures'.format(name, len(d['frames'])))
        if self.stars:
            fr = [t for n, t in self.stars.items() if n not in self.stacks]
            stk = [t for n, t in self.stars.items() if n in self.stacks]
            if fr:
                out.append('  doppler: {:d} of {:d} spectra are stars ({:d} frames)'.format(
                    sum(int(np.sum(t['is_star'])) for t in fr), sum(len(t) for t in fr), len(fr)))
            if stk:
                out.append('  doppler: {:d} of {:d} stacked spectra are stars ({:d} stacks)'.format(
                    sum(int(np.sum(t['is_star'])) for t in stk), sum(len(t) for t in stk), len(stk)))
        tm = self.log.timings()
        if tm:
            tot = sum(t for t, n in tm.values())
            out.append('  time: {:.0f} s ('.format(tot) + ', '.join(
                '{:s} {:.0f} s'.format(k, t) + (' x{:d}'.format(n) if n > 1 else '')
                for k, (t, n) in list(tm.items())[:5]) + ')')
        warns = [e for e in self.log if e['decision'] == 'warning']
        if warns:
            out.append('  warnings: {:d}'.format(len(warns)))
            for e in warns[:10]:
                out.append('    {:s} {:s}: {:s}'.format(e['step'], str(e['subject']), e.get('note', '')))
        return '\n'.join(out)

    def metrics(self):
        """Collect the main numbers of the reduction in one plain dict.

        Meant for checking a reduction against expectations (the real-data
        benchmarks in ``benchmarks/``) and for quick comparisons between
        runs, without reading the FITS products.

        Returns
        -------
        dict
            ``'nframes'``; ``'types'`` (frame name -> type); ``'setups'``, a
            list with one dict per setup: ``kind``, ``napertures``,
            ``nsolutions``, ``nreliable``, ``wave_range`` (smallest and
            largest wavelength of the reliable solutions, or None) and the
            frame names of its ``flat``, ``arc``, ``science`` and
            ``standard`` frames; ``'stacks'`` (stack name -> frames);
            ``'stars'`` (spectrum set name -> number of stars, number of
            spectra); ``'nwarnings'``; ``'timing'`` (step -> total seconds)
            and ``'time_total'`` (seconds).
        """
        if self.parts:
            return self._mosaic_metrics()
        names = [f.name for f in self.frames]
        m = {'nframes': len(self.frames),
             'types': {n: t for n, t in zip(names, self.types)}, 'setups': []}
        for k, s in enumerate(self.setups):
            aps = s.get('apertures')
            sols = s.get('solutions', {}) or {}
            rel = [j for j, v in sols.items() if v is not None and v.meta.get('reliable')]
            # wavelength range of each reliable aperture, from the log
            tag = 'setup{:d}'.format(k+1)
            lo, hi = [], []
            for j in rel:
                e = self.log.last('wavecal', '{:s}/ap{}'.format(tag, j))
                if e is not None and isinstance(e['decision'], list) and len(e['decision']) == 2:
                    lo.append(min(e['decision']))
                    hi.append(max(e['decision']))
            # extraction quality: rejected share of the objects' cores
            cr = [sp.meta.get('core_rejected') for i in s.get('science', []) + s.get('standard', [])
                  for sp in getattr(self.spectra.get(names[i]), 'spectra', [])]
            cr = [v for v in cr if v is not None and np.isfinite(v)]
            m['setups'].append({
                'kind': s.get('kind'), 'napertures': 0 if aps is None else len(aps),
                'core_rejected': None if not cr else
                {'median': float(np.median(cr)), 'p90': float(np.percentile(cr, 90)), 'n': len(cr)},
                'nsolutions': len(sols), 'nreliable': len(rel),
                'wave_range': [float(min(lo)), float(max(hi))] if lo else None,
                'resolution': None if not s.get('resolution') else
                {key: s['resolution'][key] for key in ('R_median', 'R_p16', 'R_p84', 'fwhm_A_median')},
                **{key: [names[i] for i in s.get(key, [])]
                   for key in ('flat', 'arc', 'science', 'standard')}})
        m['stacks'] = {n: list(d['frames']) for n, d in self.stacks.items()}
        m['stars'] = {n: [int(np.sum(t['is_star'])), len(t)] for n, t in self.stars.items()
                      if len(t)}
        m['sky_lsf'] = {n: {key: v[key] for key in ('setup', 'nlines', 'ratio', 'ratio_err')}
                        for n, v in self.sky_lsf.items()}
        m['nwarnings'] = sum(1 for e in self.log if e['decision'] == 'warning')
        tm = self.log.timings()
        m['timing'] = {k: round(t, 1) for k, (t, n) in tm.items()}
        m['time_total'] = round(sum(t for t, n in tm.values()), 1)
        return m

    def _mosaic_metrics(self):
        """The :meth:`metrics` of a mosaic: those of every detector together.

        Returns
        -------
        dict
            As :meth:`metrics`, with the setups of all detectors in one list
            (each with a ``'detector'`` key), the frame types, stacks and
            stars of all detectors, the warnings and step times summed, and
            ``'detectors'``: the detector ids.
        """
        m = {'nframes': len(self.frames), 'types': {}, 'setups': [], 'stacks': {}, 'stars': {},
             'nwarnings': sum(1 for e in self.log if e['decision'] == 'warning'
                              and not str(e['subject']).startswith('chip')),
             'timing': {}, 'detectors': [str(d) for d in self.parts]}
        for det, p in self.parts.items():
            pm = p.metrics()
            m['types'].update(pm['types'])
            m['setups'].extend(dict(st, detector=str(det)) for st in pm['setups'])
            m['stacks'].update(pm['stacks'])
            m['stars'].update(pm['stars'])
            m.setdefault('sky_lsf', {}).update(pm.get('sky_lsf', {}))
            m['nwarnings'] += pm['nwarnings']
            for k, t in pm['timing'].items():
                m['timing'][k] = round(m['timing'].get(k, 0.0) + t, 1)
        m['time_total'] = round(sum(m['timing'].values()), 1)
        m['stitch'] = {'pairs': {'+'.join(str(d) for d in p['detectors']): len(p['slits'])
                                 for p in self.stitch},
                       'nslits': sum(len(p['slits']) for p in self.stitch),
                       'nreliable': sum(sum(1 for ea, eb in zip(*p['ends'])
                                            if ea['reliable'] and eb['reliable'])
                                        for p in self.stitch),
                       'gaps': [round(p['gap'], 1) for p in self.stitch],
                       'nexposures': len(self.stitched)}
        return m

    def write(self, outdir, overwrite=True):
        """Write the decision log, the frame table, apertures and spectra.

        Files written to `outdir`: ``decisions.json``, ``summary.json``
        (:meth:`metrics`), ``frames.ecsv``,
        ``apertures_setup<k>.fits`` and ``lsf_setup<k>.fits`` per setup,
        ``skysub_<frame>.fits`` for each calibrated (fiber) frame,
        ``spec_<frame>.fits`` for each extracted frame,
        ``stack_<first>+<n>.fits`` for each stack of exposures, and
        ``stars_<frame>.fits`` (the Doppler results, also for stacks) plus
        ``stars.fits`` (all of them) when the Doppler step was run.  For a
        mosaic of separate detectors, each detector's products go to
        ``chip<id>/`` and the log, summary, frame table and ``stars.fits``
        of all detectors to `outdir` itself, with ``stitched_<exposure>.fits``
        for every exposure or stack whose split slits were joined (one
        table per slit; ``PARTS`` in its header names the pieces,
        ``GAP`` the gap in pixels).

        Parameters
        ----------
        outdir : str
            Output directory (created if needed).
        overwrite : bool, optional
            Overwrite existing files.  Default True.
        """
        os.makedirs(outdir, exist_ok=True)
        if self.parts:
            # a mosaic: each detector's products in its own directory,
            # and the log, summary, frame table and stars of all of them here
            for det, p in self.parts.items():
                p.write(os.path.join(outdir, 'chip{}'.format(det)), overwrite=overwrite)
            self.log.write(os.path.join(outdir, 'decisions.json'))
            with open(os.path.join(outdir, 'summary.json'), 'w') as f:
                json.dump(_plain(self.metrics()), f, indent=1)
            self.frame_table().write(os.path.join(outdir, 'frames.ecsv'), overwrite=overwrite)
            if self.stars:
                from astropy.table import vstack
                vstack(list(self.stars.values())).write(os.path.join(outdir, 'stars.fits'),
                                                        overwrite=overwrite)
            for base, sps in self.stitched.items():
                from astropy.io import fits
                hl = [fits.PrimaryHDU()]
                hl[0].header['NSPEC'] = len(sps)
                for k, sp in enumerate(sps):
                    h = fits.BinTableHDU(sp.to_table(), name='SPEC{:d}'.format(k))
                    h.header['PARTS'] = ','.join('chip{}:{}'.format(q['detector'], q['id'])
                                                 for q in sp.meta.get('parts', []))
                    if 'gap' in sp.meta:
                        h.header['GAP'] = (round(float(sp.meta['gap']), 2), 'pixels between the chips')
                        h.header['EDGERAT'] = (float(np.nan_to_num(sp.meta['edge_ratio'])),
                                               'red/blue median flux at the gap')
                        h.header['NBLUE'] = (int(sp.meta['parts'][0]['n']), 'samples of the blue piece')
                        h.header['WRELIAB'] = bool(sp.meta.get('reliable'))
                    hl.append(h)
                fits.HDUList(hl).writeto(os.path.join(outdir, 'stitched_' + base + '.fits'),
                                         overwrite=overwrite)
            return
        self.log.write(os.path.join(outdir, 'decisions.json'))
        with open(os.path.join(outdir, 'summary.json'), 'w') as f:
            json.dump(_plain(self.metrics()), f, indent=1)
        self.frame_table().write(os.path.join(outdir, 'frames.ecsv'), overwrite=overwrite)
        with open(os.path.join(outdir, 'resolution.json'), 'w') as f:
            json.dump(_plain({'setups': [s.get('resolution') for s in self.setups],
                              'sky_lsf': self.sky_lsf}), f, indent=1)
        for k, s in enumerate(self.setups):
            aps = s.get('apertures')
            if aps is not None:
                aps.write(os.path.join(outdir, 'apertures_setup{:d}.fits'.format(k+1)),
                          overwrite=overwrite)
            if s.get('lsf') is not None:
                s['lsf'].write(os.path.join(outdir, 'lsf_setup{:d}.fits'.format(k+1)),
                               overwrite=overwrite)
        for name, sps in self.calibrated.items():
            from astropy.io import fits
            base = _frame_base(name)
            hl = [fits.PrimaryHDU()]
            for sp in sps:
                tb = sp.to_table()
                if sp.sky is not None:
                    tb['sky'] = sp.sky
                h = fits.BinTableHDU(tb, name='SPEC{}'.format(sp.id))
                h.header['SKYFIB'] = bool(sp.meta.get('sky_fiber'))
                hl.append(h)
            fits.HDUList(hl).writeto(os.path.join(outdir, 'skysub_' + base + '.fits'),
                                     overwrite=overwrite)
        for name, ex in self.spectra.items():
            base = _frame_base(name)
            ex.write(os.path.join(outdir, 'spec_' + base + '.fits'), overwrite=overwrite)
        for name, d in self.stacks.items():
            from astropy.io import fits
            hl = [fits.PrimaryHDU()]
            hl[0].header['NEXP'] = len(d['frames'])
            for j, fr in enumerate(d['frames']):
                hl[0].header['FRAME{:d}'.format(j+1)] = fr
            for sp in d['spectra']:
                tb = sp.to_table()
                h = fits.BinTableHDU(tb, name='SPEC{}'.format(sp.id))
                h.header['SKYFIB'] = bool(sp.meta.get('sky_fiber'))
                h.header['NREJ'] = int(sp.meta.get('nrejected', 0))
                hl.append(h)
            fits.HDUList(hl).writeto(os.path.join(outdir, name + '.fits'), overwrite=overwrite)
        if self.stars:
            from astropy.table import vstack
            for name, tb in self.stars.items():
                tb.write(os.path.join(outdir, 'stars_' + _frame_base(name) + '.fits'),
                         overwrite=overwrite)
            vstack(list(self.stars.values())).write(os.path.join(outdir, 'stars.fits'),
                                                    overwrite=overwrite)
        # small extras for the QA report: master images, arc lines, Doppler models
        from ..qa import write_qa_products
        write_qa_products(self, outdir, overwrite=overwrite)


def _header_gain(frames):
    """Gain from the first frame header that has one.

    Parameters
    ----------
    frames : list of Frame
        The frames.

    Returns
    -------
    float or None
        The value of GAIN, EGAIN or CCDGAIN (e-/ADU), or None.
    """
    for f in frames:
        for k in ('GAIN', 'EGAIN', 'CCDGAIN'):
            v = f.header.get(k)
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    continue
    return None


def _err(im, rn, gain):
    """Per-pixel error from read noise and photon noise.

    Parameters
    ----------
    im : numpy.ndarray
        Image in ADU (negative values count as zero for the photon noise).
    rn : float
        Read noise in ADU.
    gain : float
        Gain in electrons per ADU.

    Returns
    -------
    numpy.ndarray
        ``sqrt(rn**2 + max(im, 0)/gain)``, in ADU.
    """
    return np.sqrt(rn**2 + np.maximum(im, 0)/gain)


def _tracing_flats(ims, idx, names, log, tag, frac=0.5):
    """Pick the flats that show the apertures sharply.

    Some instruments take flats through a diffuser as well ("milky" flats,
    e.g. Magellan MIKE), which blur the orders into each other; averaged
    with the ordinary flats they fill the gaps between packed orders.  Each
    flat is scored by how much sharper its profile is across the
    dispersion than along it (:func:`prismatic.tracing.dispersion_axis`),
    and flats scoring below `frac` of the best are left out.

    Parameters
    ----------
    ims : list of numpy.ndarray
        All images (bias subtracted).
    idx : list of int
        Indices of the setup's flats in `ims`.
    names : list of str
        Frame names, for the log.
    log : ReductionLog
        Log for the decision.
    tag : str
        Setup tag for the log.
    frac : float, optional
        Smallest score kept, relative to the best.  Default 0.5.

    Returns
    -------
    list of int
        The indices of the flats to trace on (at least one).
    """
    from ..tracing import dispersion_axis
    if len(idx) < 2:
        return list(idx)
    score = np.array([dispersion_axis(ims[i])[1] for i in idx])
    keep = [i for i, sc in zip(idx, score) if sc >= frac*score.max()]
    drop = [i for i in idx if i not in keep]
    if drop:
        log.add('apertures', tag + ' flats',
                'traced on {:d} of {:d} flats; {:d} diffuse ones left out'.format(
                    len(keep), len(idx), len(drop)),
                evidence={'left_out': [names[i] for i in drop],
                          'sharpness': {names[i]: round(float(sc), 2) for i, sc in zip(idx, score)}})
    return keep


def reduce(source, linelist=None, overrides=None, outdir=None, solve_wavelength=True,
           max_overscan_frames=12, doppler=False, air=True, nproc=1, verbose=False,
           progress=None):
    """Reduce a directory (or list) of raw frames with no configuration.

    Parameters
    ----------
    source : str or list
        Directory, glob pattern, or list of FITS files.
    linelist : str, array_like or list, optional
        Lamp line wavelengths (or a file with one wavelength per line,
        first column, optional strengths second), or a list of them, one
        per arc lamp (e.g. ThAr and NeHgArXe) in any order: which list goes
        with which lamp is found from the arcs (:mod:`prismatic.pipeline.arcs`).
        Without one, wavelengths are not solved (logged).  Default None.
    overrides : dict, optional
        Frame name -> type, and/or ``{'gain': g, 'readnoise': r,
        'kind': 'fiber'|'slit', 'sky_fibers': [indices]}``.  Each replaces
        an automatic decision.  Default None.
    outdir : str, optional
        If given, write the products there with :meth:`Reduction.write`.
        Default None.
    solve_wavelength : bool, optional
        Solve the wavelengths when a line list is given.  Default True.
    max_overscan_frames : int, optional
        Number of frames, longest exposures first (brightest first if no
        frame has an exposure time), used with the brightest frame to find
        the overscan.  Default 12.
    doppler : bool, optional
        Run the Doppler step on the wavelength-calibrated science spectra
        (:func:`prismatic.analysis.fit_stars`): decide which spectra are
        stars and measure radial velocity, Teff, log g and [Fe/H].  Needs
        the ``doppler`` package.  Default False.
    air : bool, optional
        The line list wavelengths are in air (used by the Doppler step).
        Default True.
    nproc : int, optional
        Processes for the extraction of the science frames (Linux only;
        elsewhere they are extracted in turn) and for the Doppler step.
        Default 1.
    verbose : bool, optional
        Print the summary at the end.  Default False.
    progress : bool, optional
        Print each step's time to standard error as it ends.  Default None
        (the same as `verbose`).  The times are always kept in the log
        (step ``'timing'``; totals from ``R.log.timings()``).

    Returns
    -------
    Reduction
        The frames, types, detector properties, setups, spectra and the
        decision log.

    Raises
    ------
    ValueError
        If no FITS images are found in `source`.

    Notes
    -----
    A failed extraction of one science frame is logged as a warning and
    the reduction goes on.
    """
    R = Reduction()
    log = R.log
    log.progress = verbose if progress is None else bool(progress)
    overrides = dict(overrides or {})
    frames = read_frames(source)
    if not frames:
        raise ValueError('no FITS images found in {}'.format(source))
    for f in frames:
        if getattr(f, 'bad_cards', None):
            log.warn('ingest', f.name, 'unparsable header cards left out: {}'.format(
                ', '.join(f.bad_cards)))
    # a mosaic of separate detectors (e.g. IMACS): each chip on its own
    parts = split_detectors(frames, log=log)
    if len(parts) > 1:
        return _reduce_detectors(parts, R, linelist=linelist, overrides=overrides, outdir=outdir,
                                 solve_wavelength=solve_wavelength,
                                 max_overscan_frames=max_overscan_frames, doppler=doppler,
                                 air=air, nproc=nproc, verbose=verbose, progress=progress)
    # exposures written as one file per amplifier are put together first
    frames, amp_layout = assemble_frames(frames, log=log)
    R.frames = frames
    names = [f.name for f in frames]
    log.add('ingest', 'frames', len(frames), evidence={'names': names})
    shapes = [f.shape for f in frames]

    # --- 1. overscan -------------------------------------------------------
    p99 = [np.percentile(f.data[::4, ::4], 99) for f in frames]
    bright = frames[int(np.argmax(p99))]
    if all(f.exptime is None for f in frames):
        # no exposure times: take the brightest frames instead of the longest
        order = np.argsort([-p for p in p99])
    else:
        order = np.argsort([-(f.exptime or 0) for f in frames])
    others = [frames[i].data for i in order[:max_overscan_frames]]
    from ..detector.basics import header_bias_section
    sec = find_overscan(bright.data, others=[o for o in others if o.shape == bright.shape],
                        header_bias=header_bias_section(bright.header))
    log.add('detector', 'overscan', [list(map(list, [(ax, sl.start, sl.stop)])) for ax, sl in sec['overscan']],
            evidence={'data': [[sec['data'][0].start, sec['data'][0].stop],
                               [sec['data'][1].start, sec['data'][1].stop]],
                      'level': sec['level'], 'noise': sec['noise'], 'reference': bright.name})
    ims = []
    for f in frames:
        ims.append(subtract_overscan(f.data, sec) if f.shape == bright.shape else f.data.copy())
        f.release()
    log.lap('ingest', 'all')
    rn0 = sec['noise'] if sec['noise'] else None
    if rn0 is None:
        # assembled exposures: their overscans were removed per amplifier
        rn_frames = [f.readnoise for f in frames if getattr(f, 'readnoise', None)]
        if rn_frames:
            rn0 = float(np.median(rn_frames))

    # --- 2. classification ---------------------------------------------------
    ftypes = {k: v for k, v in overrides.items() if k in names}
    types, conf, feats, axis = classify_frames(
        ims, exptimes=[f.exptime for f in frames], header_types=[f.header_type for f in frames],
        names=names, rn=rn0, log=log, overrides=ftypes)
    R.types, R.confidence = types, conf
    log.lap('classify', 'all')
    idx = {t: [i for i, x in enumerate(types) if x == t] for t in
           ('bias', 'dark', 'flat', 'arc', 'science', 'standard', 'image')}
    if idx['image']:
        # direct images (no disperser) are recognized but not reduced
        log.add('classify', 'images', '{:d} direct images: not reduced'.format(len(idx['image'])),
                evidence={'names': [names[i] for i in idx['image']]})

    # --- 3. detector basics ----------------------------------------------------
    # pixel coordinates of all products are relative to the data section
    det = {'sections': sec, 'axis': axis,
           'origin': (int(sec['data'][0].start or 0), int(sec['data'][1].start or 0))}
    if idx['bias']:
        mbias = combine([ims[i] for i in idx['bias']], method='median')
        log.add('detector', 'bias', 'master of {:d}'.format(len(idx['bias'])),
                evidence={'level': float(np.median(mbias))})
    else:
        mbias = np.zeros_like(ims[0])
        log.add('detector', 'bias', 'none (overscan only)', source='default')
    if 'readnoise' in overrides:
        rn = float(overrides['readnoise'])
        log.add('detector', 'readnoise', rn, source='override')
    elif len(idx['bias']) >= 2:
        rn = read_noise(ims[idx['bias'][0]], ims[idx['bias'][1]])
        log.add('detector', 'readnoise', rn, confidence=0.9, evidence={'from': 'bias pair'})
    elif rn0:
        rn = rn0
        log.add('detector', 'readnoise', rn, confidence=0.7, evidence={'from': 'overscan scatter'})
    else:
        rn = 5.0
        log.add('detector', 'readnoise', rn, source='default')
    ims = [im - mbias if im.shape == mbias.shape else im for im in ims]
    dark_rate = None
    if idx['dark']:
        dt = [frames[i].exptime for i in idx['dark']]
        if all(t for t in dt):
            raw_rate = combine([ims[i]/frames[i].exptime for i in idx['dark']], method='median')
            dark_rate, nhot = _dark_model(raw_rate, rn, [frames[i].exptime for i in idx['dark']])
            log.add('detector', 'dark', 'rate from {:d} darks'.format(len(dt)),
                    evidence={'median_rate': float(np.median(dark_rate)), 'hot_pixels': nhot})
            for i, f in enumerate(frames):
                if types[i] not in ('bias', 'dark') and f.exptime and ims[i].shape == dark_rate.shape:
                    ims[i] = ims[i] - dark_rate*f.exptime
        else:
            log.add('detector', 'dark', 'not subtracted (no exposure times)', source='default')
    gain = None
    if 'gain' in overrides:
        gain = float(overrides['gain'])
        log.add('detector', 'gain', gain, source='override')
    elif len(idx['flat']) >= 2:
        g, npix = measure_gain(ims[idx['flat'][0]], ims[idx['flat'][1]], rn=rn)
        hg0 = _header_gain(frames)
        if g is not None and hg0 is not None and not (hg0/3 < g < 3*hg0):
            # two 'flats' that are not a matched pair (e.g. different lamps
            # or exposure levels) give a meaningless photon transfer
            log.warn('detector', 'gain', 'flat-pair gain {:.3g} is far from the header gain {:.3g}: '
                     'header used'.format(g, hg0))
        elif g is not None:
            gain = g
            log.add('detector', 'gain', g, confidence=0.8,
                    evidence={'from': 'flat pair photon transfer', 'pixels': npix})
    if gain is None:
        hg = next((f.header.get(k) for f in frames for k in ('GAIN', 'EGAIN', 'CCDGAIN')
                   if f.header.get(k) is not None), None)
        try:
            gain = float(hg)
            log.add('detector', 'gain', gain, source='header')
        except (TypeError, ValueError):
            gain = 1.0
            log.add('detector', 'gain', gain, source='default',
                    note='no flat pair and no header gain; errors are approximate')
    det.update({'readnoise': rn, 'gain': gain, 'dark_rate': dark_rate})
    R.detector = det
    log.lap('detector', 'all')

    # --- 4. setups -----------------------------------------------------------------
    insts = [(str(f.header.get('INSTRUME')).strip() or None) if f.header.get('INSTRUME') is not None
             else None for f in frames]
    setups = group_setups(types, feats, [im.shape for im in ims], log=log, names=names,
                          instruments=insts)

    refs = []
    if linelist is not None and solve_wavelength:
        from ..wavecal import ReferenceIndex, read_linelist
        for k, ll in enumerate(_linelists(linelist)):
            wl, ws = read_linelist(ll)
            refs.append(ReferenceIndex(wl, ws, nnear=12))
            log.add('wavecal', 'linelist' if k == 0 else 'linelist{:d}'.format(k+1),
                    '{:d} lines'.format(len(wl)),
                    evidence={'range': [float(wl.min()), float(wl.max())],
                              'source': ll if isinstance(ll, str) else 'array'})
    elif solve_wavelength:
        log.add('wavecal', 'linelist', 'none given: wavelengths not solved', source='default')
    log.lap('setups', 'all')

    # --- 5. per setup ----------------------------------------------------------------
    for k, s in enumerate(setups):
        tag = 'setup{:d}'.format(k+1)
        if not s['flat']:
            log.warn('apertures', tag, 'no flat: cannot find apertures')
            R.setups.append(s)
            continue
        use = _tracing_flats(ims, s['flat'], names, log, tag)
        flat = combine([ims[i] for i in use], method='mean', scale=True)
        ferr = _err(flat, rn, gain)/np.sqrt(len(use))
        kind = overrides.get('kind', 'auto')
        aps = find_apertures(flat, err=ferr, kind=kind, axis=axis)
        s['kind'] = aps.meta.get('kind', kind)
        aps.meta['origin'] = list(det['origin'])
        s['apertures'] = aps
        s['master_flat'] = flat
        log.lap('apertures', tag)
        log.add('apertures', tag, '{:d} {:s}s'.format(len(aps), s['kind']),
                evidence={k2: v for k2, v in aps.meta.items() if np.isscalar(v)})
        if len(aps) == 0:
            log.warn('apertures', tag, 'no apertures found in the flat')
            R.setups.append(s)
            continue
        # the flat extracted like the science frames (for throughputs)
        s['master_flat_err'] = ferr
        # arcs
        if s['arc']:
            # arcs of different lamps are combined per lamp, never together
            from .arcs import group_lamps, solve_lamps
            groups = group_lamps(s['arc'], feats)
            lamps = []
            for g in groups:
                tg = [frames[i].exptime for i in g]
                if len(g) > 1 and all(t and t > 0 for t in tg) and max(tg) > 1.2*min(tg):
                    # one lamp at different exposures: add the counts
                    from ..detector.basics import combine_exposures
                    arc, nrej = combine_exposures([ims[i] for i in g], tg, rn=rn, gain=gain)
                    aerr = _err(arc, rn*np.sqrt(len(g)), gain)
                    log.add('arc_combine', names[g[0]], 'sum of {:d} exposures'.format(len(g)),
                            evidence={'exptimes': [float(t) for t in tg], 'rejected': nrej})
                else:
                    arc = combine([ims[i] for i in g], method='median' if len(g) > 2 else 'mean')
                    aerr = _err(arc, rn, gain)/np.sqrt(len(g))
                lamps.append({'name': names[g[0]] + ('+{:d}'.format(len(g)-1) if len(g) > 1 else ''),
                              'frames': [names[i] for i in g], 'image': arc,
                              'err': aerr,
                              'lineness': float(np.mean([feats[i]['lineness'] for i in g]))})
            if s['kind'] == 'slit':
                # tilts from the lamp with the cleanest (most line-like) spectrum
                lt = max(lamps, key=lambda L: L['lineness'])
                log.lap('arc_combine', tag)
                _measure_tilts(lt['image'], lt['err'], aps, log, tag)
                log.lap('tilts', tag)
            wcomps = None
            for lamp in lamps:
                # the boxcar windows depend only on the apertures: build once
                lamp['aex'] = extract(lamp['image'], aps, err=lamp['err'], method='boxcar',
                                      components=wcomps)
                wcomps = lamp['aex'].components
            log.lap('arc_extract', tag)
            prim = int(np.argmax([L['lineness'] for L in lamps]))
            if refs:
                # several slit apertures in one setup: echelle orders (or a slit mask,
                # where the order chain finds nothing reliable and changes nothing)
                sols, info = solve_lamps(lamps, refs, aps, log=log, tag=tag,
                                         echelle=(s['kind'] == 'slit' and len(aps) >= 4))
                s['solutions'] = sols
                if info['primary'] is not None:
                    prim = info['primary']
                log.lap('wavecal', tag)
            s['lamps'] = [{k: v for k, v in L.items() if k in ('name', 'frames')} for L in lamps]
            s['arc_used'] = [names.index(n) for n in lamps[prim]['frames']]
            s['master_arc'] = lamps[prim]['image']
            aex = lamps[prim]['aex']
            s['arc_spectra'] = aex
            try:
                from ..wavecal import fit_lsf
                s['lsf'] = fit_lsf(aex, log=log, name=tag)
            except Exception as e:
                log.warn('lsf', tag, 'LSF not measured: {}'.format(e))
            _measure_resolution(s, aex, log, tag)
            log.lap('lsf', tag)
        else:
            log.warn('wavecal', tag, 'no arc frames')
        # fiber throughputs from the flat, now that wavelengths are known
        if s['kind'] == 'fiber':
            from ..calib import fiber_throughput
            fex = extract(flat, aps, err=ferr, method='joint')
            s['flat_spectra'] = fex
            # the design depends only on the apertures: reuse it for every
            # science frame of the setup
            s['components'] = fex.components
            s['throughput'] = fiber_throughput(fex)
            log.add('flat', tag, 'fiber throughputs',
                    evidence={'median': [float(np.nanmedian(x)) for x in s['throughput']]})
            log.lap('flat', tag)
        # science and standards: each frame is independent, so they are
        # extracted in parallel when nproc > 1 (see _extract_frames)
        jobs = list(s['science'] + s['standard'])
        comps = s.get('components')
        # the flat's profile across each slit: how the slit is lit (the sky
        # fills a slit the same way), divided out before objects are found
        illum = _slit_illumination(flat, aps) if s['kind'] == 'slit' else None
        work = {'ims': ims, 'names': names, 'types': types, 'aps': aps, 'kind': s['kind'],
                'flat_shape': flat.shape, 'components': comps, 'rn': rn, 'gain': gain,
                'throughput': s.get('throughput'), 'sky_idx': overrides.get('sky_fibers'),
                'illum': illum}
        for i, ex, cal, entries, dt in _extract_frames(work, jobs, nproc):
            log.entries.extend(entries)
            if ex is not None:
                R.spectra[names[i]] = ex
            if cal is not None:
                R.calibrated[names[i]] = cal
            log._record('extract', names[i], dt)
        log._tlap = time.perf_counter()
        _check_sky_lines(R, s, k, jobs, names, log)
        log.lap('sky_lsf', tag)
        R.setups.append(s)
    # --- 7. stacks: exposures of one field combined ------------------------------
    _make_stacks(R)
    log.lap('stack', 'all')
    # --- 8. Doppler: stars, velocities and stellar parameters -------------------
    if doppler:
        _run_doppler(R, air=air, nproc=nproc)
        log.lap('doppler', 'all')
    if outdir is not None:
        R.write(outdir)
    if verbose:
        print(R.summary())
    return R


def _measure_resolution(s, aex, log, tag):
    """Resolving power of a setup and its arc line widths (for the sky check).

    Fills ``s['resolution']`` (:func:`~prismatic.wavecal.resolution.setup_resolution`,
    also kept in the LSF's ``meta`` so that it is written with it) and
    ``s['arc_widths']`` (:func:`~prismatic.wavecal.resolution.arc_width_model`).

    Parameters
    ----------
    s : dict
        The setup, with ``lsf`` and ``solutions`` when they were found.
    aex : Extraction
        The extracted master arc.
    log : DecisionLog
        Where the result (or a warning) is recorded.
    tag : str
        The setup's name in the log.
    """
    from ..wavecal.resolution import setup_resolution, arc_width_model
    s['resolution'] = None
    s['arc_widths'] = {}
    try:
        res = setup_resolution(s.get('lsf'), s.get('solutions'))
        s['resolution'] = res
        if res is not None:
            s['lsf'].meta['resolution'] = res
            log.add('resolution', tag, 'R = {:.0f}'.format(res['R_median']),
                    evidence={k: v for k, v in res.items() if k != 'per_aperture'})
        s['arc_widths'] = arc_width_model(aex)
    except Exception as e:      # never stop the reduction for this
        log.warn('resolution', tag, 'resolution not measured: {}'.format(e))


#: At most this many science frames per setup get the sky-line check,
#: spread evenly through the night (the check takes ~25 s a frame on
#: line-rich infrared spectra such as FIRE's, and a sample is enough).
SKY_MAXFRAMES = 10
#: Fractional profile-model error allowed in the outlier test of slit
#: objects: a Gaussian is close to a star but not exact (see _extract_slits).
SLIT_MODEL_ERROR = 0.05


def _check_sky_lines(R, s, k, jobs, names, log, maxframes=SKY_MAXFRAMES):
    """Compare sky-line widths in the science frames with the arc lines.

    Fills ``R.sky_lsf[name]`` (:func:`~prismatic.wavecal.resolution.sky_line_check`
    plus ``setup``, the setup index) for up to ``maxframes`` extracted science
    or standard frames, spread evenly through the setup's list, and warns when the sky lines are more than
    :data:`~prismatic.wavecal.resolution.SKY_RATIO_WARN` wider or narrower
    than the arc lines (with at least 10 lines).

    Parameters
    ----------
    R : Reduction
        The reduction (``spectra`` of the frames already filled).
    s : dict
        The setup, with ``arc_widths``, ``kind`` and ``resolution``.
    k : int
        Index of the setup.
    jobs : list of int
        Indices of the setup's science and standard frames.
    names : list of str
        Frame names.
    log : DecisionLog
        Where the results are recorded.
    maxframes : int, optional
        Most frames to check (default :data:`SKY_MAXFRAMES`).
    """
    from ..wavecal.resolution import sky_line_check, SKY_RATIO_WARN
    model = s.get('arc_widths') or {}
    if not model:
        return
    done = [i for i in jobs if R.spectra.get(names[i]) is not None]
    if len(done) > maxframes:
        # an even sample through the night, first and last frames included
        pick = np.unique(np.round(np.linspace(0, len(done) - 1, maxframes)).astype(int))
        log.add('sky_lsf', 'setup{}'.format(k + 1),
                'sky-line check on {} of {} frames'.format(len(pick), len(done)))
        done = [done[j] for j in pick]
    for i in done:
        name = names[i]
        ex = R.spectra.get(name)
        if ex is None:
            continue
        try:
            r = sky_line_check(ex, model, kind=s['kind'], resolution=s.get('resolution'))
        except Exception as e:      # a failed check must not stop the night
            log.warn('sky_lsf', name, 'sky-line check failed: {}'.format(e))
            continue
        r['setup'] = k
        R.sky_lsf[name] = r
        if r['nlines'] == 0:
            log.add('sky_lsf', name, 'no usable sky lines', evidence=r)
            continue
        log.add('sky_lsf', name, 'sky/arc width {:.3f}'.format(r['ratio']), evidence=r)
        if r['nlines'] >= 10 and abs(r['ratio'] - 1) > SKY_RATIO_WARN:
            log.warn('sky_lsf', name, 'sky lines are {:.0f}% {} than the arc lines ({:d} lines): '
                     'focus or resolution changed since the arcs?'.format(
                         100*abs(r['ratio'] - 1), 'wider' if r['ratio'] > 1 else 'narrower',
                         r['nlines']))


def _reduce_detectors(parts, R, outdir=None, verbose=False, **kwargs):
    """Reduce each detector of a mosaic on its own and gather the results.

    Parameters
    ----------
    parts : dict
        Detector id -> list of Frame (from :func:`prismatic.io.split_detectors`).
    R : Reduction
        The result to fill in; its log already has the ingest entries.
    outdir : str, optional
        If given, write the products there (:meth:`Reduction.write`: one
        directory per detector).  Default None.
    verbose : bool, optional
        Print the summary at the end.  Default False.
    **kwargs
        The other arguments of :func:`reduce`, used for every detector.

    Returns
    -------
    Reduction
        `R`, with ``parts`` (detector id -> Reduction) and everything of all
        detectors together in its other attributes.

    Notes
    -----
    The detectors are reduced one after the other, so that only one
    detector's images are in memory at a time.  Their frame types are found
    on each detector separately; disagreements between the detectors about
    one exposure are logged as warnings.
    """
    for det, frs in parts.items():
        sub = reduce([f.path for f in frs], outdir=None, verbose=False, **kwargs)
        R.parts[det] = sub
        R.frames += sub.frames
        R.types += sub.types
        R.confidence += sub.confidence
        R.spectra.update(sub.spectra)
        R.calibrated.update(sub.calibrated)
        R.stacks.update(sub.stacks)
        R.stars.update(sub.stars)
        R.sky_lsf.update(sub.sky_lsf)
        R.doppler_models.update(sub.doppler_models)
        for s in sub.setups:
            s['detector'] = det
            R.setups.append(s)
        for e in sub.log.entries:
            R.log.entries.append(dict(e, subject='chip{}/{}'.format(det, e['subject'])))
    R.detector = {det: p.detector for det, p in R.parts.items()}
    # one exposure should get one type on every detector
    from ..io.assemble import _stem
    bytype = {}
    for f, t in zip(R.frames, R.types):
        m = re.match(r'^(.*?)[_\-.]?(?:c|chip|ccd)?\d+$', _stem(f.name), re.IGNORECASE)
        bytype.setdefault(m.group(1) if m else _stem(f.name), []).append(t)
    for base, ts in bytype.items():
        if len(set(ts)) > 1:
            R.log.warn('classify', base, 'detectors disagree about the type',
                       evidence={'types': ts})
    # slits whose spectrum runs from one chip onto the next: join the pieces
    from .stitch import stitch_mosaic
    try:
        stitch_mosaic(R)
    except Exception as e:      # an extra: never stop the night
        R.log.warn('stitch', 'mosaic', 'stitching failed: {}'.format(e))
    if outdir is not None:
        R.write(outdir)
    if verbose:
        print(R.summary())
    return R


def _science_spectra(R, s):
    """Calibrated (or extracted) spectra of a setup's science frames.

    Parameters
    ----------
    R : Reduction
        The reduction so far.
    s : dict
        The setup.

    Returns
    -------
    dict
        Frame name -> list of Spectrum, for frames that have spectra.
    """
    out = {}
    for i in s.get('science', []):
        name = R.frames[i].name
        sps = R.calibrated.get(name)
        if sps is None and name in R.spectra:
            sps = R.spectra[name].spectra
        if sps:
            out[name] = sps
    return out


def _make_stacks(R):
    """Stack the science exposures of each field (see :mod:`prismatic.pipeline.stack`).

    Results go to :attr:`Reduction.stacks`.

    Parameters
    ----------
    R : Reduction
        The reduction so far.
    """
    from .stack import stack_science
    byname = {f.name: f for f in R.frames}
    for k, s in enumerate(R.setups):
        fs = _science_spectra(R, s)
        if len(fs) < 2:
            continue
        try:
            st = stack_science(fs, headers={n: byname[n].header for n in fs}, log=R.log,
                               tag='setup{:d}'.format(k+1))
        except Exception as e:      # stacking is an extra: never stop the night
            R.log.warn('stack', 'setup{:d}'.format(k+1), 'stacking failed: {}'.format(e))
            continue
        for name, d in st.items():
            d['setup'] = k
            R.stacks[name] = d


def _run_doppler(R, air=True, nproc=1):
    """Run the Doppler step on every wavelength-calibrated science and standard frame.

    Fiber frames use the sky-subtracted spectra (:attr:`Reduction.calibrated`),
    slit frames the extracted object spectra.  The stacks of several
    exposures (:attr:`Reduction.stacks`) are fitted too.  Results go to
    :attr:`Reduction.stars`, keyed by frame or stack name.

    Parameters
    ----------
    R : Reduction
        The reduction so far.
    air : bool, optional
        The wavelengths are in air.  Default True.
    nproc : int, optional
        Number of processes.  Default 1.
    """
    from ..analysis import fit_stars, doppler_available
    log = R.log
    if not doppler_available():
        log.warn('doppler', 'all', 'doppler package not installed: step skipped')
        return
    byname = {f.name: f for f in R.frames}
    for k, s in enumerate(R.setups):
        lsf = s.get('lsf')
        # standards are stars too (on an echelle often the brightest)
        for i in list(s.get('science', [])) + list(s.get('standard', [])):
            name = R.frames[i].name
            sps = R.calibrated.get(name)
            if sps is None and name in R.spectra:
                sps = R.spectra[name].spectra
            if not sps:
                continue
            if all(sp.wave is None for sp in sps):
                log.warn('doppler', name, 'no wavelengths: not fitted')
                continue
            try:
                R.stars[name] = fit_stars(sps, lsf=lsf, header=byname[name].header, frame=name,
                                          air=air, nproc=nproc, log=log,
                                          models=R.doppler_models.setdefault(name, {}))
            except Exception as e:     # one frame must not stop the night
                log.warn('doppler', name, 'Doppler step failed: {}'.format(e))
    # the stacks of several exposures (higher S/N)
    for name, d in R.stacks.items():
        sps = d['spectra']
        if all(sp.wave is None for sp in sps):
            continue
        try:
            R.stars[name] = fit_stars(sps, lsf=R.setups[d['setup']].get('lsf'), header=d['header'],
                                      frame=name, air=air, nproc=nproc, log=log,
                                      models=R.doppler_models.setdefault(name, {}))
        except Exception as e:
            log.warn('doppler', name, 'Doppler step failed: {}'.format(e))


def _dark_model(rate, rn, exptimes, size=15, nsig=5.0):
    """Model the dark rate as smooth dark current plus significant hot pixels.

    Subtracting the raw dark (scaled to a long exposure) would add the dark
    frames' noise to every pixel; the smooth part and the hot pixels carry
    all the signal.

    Parameters
    ----------
    rate : numpy.ndarray
        Combined dark rate image (ADU per second).
    rn : float
        Read noise in ADU.
    exptimes : sequence of float
        Exposure times of the darks.
    size : int, optional
        Size of the median filter for the smooth part.  Default 15.
    nsig : float, optional
        Detection threshold for hot pixels, in sigma.  Default 5.0.

    Returns
    -------
    model : numpy.ndarray
        The smooth rate, with the raw rate at hot pixels.
    nhot : int
        Number of hot pixels.
    """
    from scipy.ndimage import median_filter
    smooth = median_filter(rate, size, mode='nearest')
    # noise of the combined rate in a pixel: read noise of the darks
    t = np.asarray(exptimes, float)
    sig = rn/np.mean(t)/np.sqrt(len(t))*1.2533
    resid = rate - smooth
    hot = resid > nsig*np.sqrt(sig**2 + np.maximum(resid, 0)/np.mean(t))
    return np.where(hot, rate, smooth), int(hot.sum())


def _frame_base(name):
    """Output name stem of a raw frame: its file name without extensions.

    Strips a compression suffix (``.gz``, ``.fz``, ``.bz2``) and then
    ``.fits``/``.fit``/``.fts``, so ``obj1.fits.gz`` gives ``obj1``.

    Parameters
    ----------
    name : str
        Path or file name of the frame.

    Returns
    -------
    base : str
        The stem used for ``skysub_<base>.fits`` and ``spec_<base>.fits``.
    """
    base = os.path.basename(str(name))
    for ext in ('.gz', '.fz', '.bz2'):
        if base.lower().endswith(ext):
            base = base[:-len(ext)]
            break
    for ext in ('.fits', '.fit', '.fts'):
        if base.lower().endswith(ext):
            return base[:-len(ext)]
    return os.path.splitext(base)[0]


def _measure_tilts(arc, aerr, aps, log, tag):
    """Measure the line tilt of each slit from the arc and store it.

    Sets ``ap.tilt`` for each aperture that succeeds, logs each result or
    failure, and clears the aperture set's footprint cache.

    Parameters
    ----------
    arc : numpy.ndarray
        Master arc image.
    aerr : numpy.ndarray
        Its error image.
    aps : ApertureSet
        The slit apertures; modified in place.
    log : DecisionLog
        The log.
    tag : str
        Setup name for the log, e.g. ``'setup1'``.
    """
    from ..wavecal import measure_tilt
    for j, ap in enumerate(aps):
        try:
            res = measure_tilt(arc, ap, err=aerr)
            ap.tilt = res['tilt']
            log.add('tilt', '{:s}/ap{:d}'.format(tag, j), 'measured',
                    evidence={'nlines': len(res['lines']), 'rms_s': res['rms'],
                              'theta_mid': float(res['tilt'](ap.length/2))})
        except Exception as e:
            log.warn('tilt', '{:s}/ap{:d}'.format(tag, j), 'tilt not measured: {}'.format(e))
    aps.clear_cache()        # footprints change with the tilt


def _linelists(linelist):
    """Normalize the `linelist` argument of :func:`reduce` to a list of line lists.

    Parameters
    ----------
    linelist : str, array_like or list
        A file name, an array of wavelengths, or a list of either (one per
        lamp).

    Returns
    -------
    list
        The line lists (file names or arrays).
    """
    if isinstance(linelist, str):
        return [linelist]
    if isinstance(linelist, (list, tuple)) and len(linelist) and \
            (isinstance(linelist[0], str) or np.ndim(linelist[0]) > 0):
        return list(linelist)
    return [linelist]


_WORK = {}


def _extract_one(i):
    """Extract one science or standard frame (the work of one process).

    Reads what it needs from the module-level ``_WORK`` dict that
    :func:`_extract_frames` fills in before the worker processes start (with
    the ``fork`` start method the images are shared, not copied).

    Parameters
    ----------
    i : int
        Index of the frame.

    Returns
    -------
    tuple
        ``(i, extraction, calibrated, log entries, seconds)``.  The
        extraction is None if it failed (the entries then hold the
        warning) and ``calibrated`` is the flat-fielded, sky-subtracted
        spectra of a fiber science frame, else None.
    """
    w = _WORK
    t0 = time.perf_counter()
    log = DecisionLog()
    name = w['names'][i]
    im = w['ims'][i]
    rn, gain = w['rn'], w['gain']
    err = _err(im, rn, gain)
    ex = cal = None
    try:
        if w['kind'] == 'slit':
            ex = _extract_slits(im, err, w['aps'], log, name,
                                illum=w.get('illum') if im.shape == w['flat_shape'] else None)
        else:
            comps = w['components'] if im.shape == w['flat_shape'] else None
            ex = extract(im, w['aps'], err=err, method='joint', components=comps)
            # second pass with errors from the model: errors from the
            # data weight low pixels up and bias faint fluxes low
            model = ex.model + np.where(ex.model != 0, 0.0, np.median(im))
            ex = extract(im, w['aps'], err=_err(model, rn, gain), method='joint',
                         components=ex.components)
        log.add('extract', name, ex.method,
                evidence={'napertures': len(ex), 'rejected_pixels': int(ex.rejected.sum())})
        if w['kind'] == 'fiber' and w['types'][i] == 'science' and len(w['aps']) >= 3:
            from ..calib import flatfield_and_sky
            cal, used = flatfield_and_sky(ex.spectra, w['throughput'], sky_idx=w['sky_idx'],
                                          log=log, name=name)
    except Exception as e:      # keep going: one bad frame must not stop the night
        log.warn('extract', name, 'extraction failed: {}'.format(e))
        ex = cal = None
    return i, ex, cal, log.entries, time.perf_counter() - t0


def _one_thread():
    """Limit a worker process to one BLAS/OpenMP thread.

    Each worker of the extraction pool would otherwise start as many
    linear-algebra threads as there are cores, so ``nproc`` workers fight
    over ``nproc**2`` threads.  Uses :mod:`threadpoolctl` when it is
    installed and does nothing otherwise.

    Notes
    -----
    The limit is kept in a module global so it lasts for the life of the
    worker (the context manager would end it at once).
    """
    global _THREAD_LIMIT
    try:
        from threadpoolctl import threadpool_limits
        _THREAD_LIMIT = threadpool_limits(1)
    except Exception:       # threadpoolctl is optional
        _THREAD_LIMIT = None


_THREAD_LIMIT = None


def _extract_frames(work, jobs, nproc=1):
    """Extract several frames, in parallel if asked and possible.

    Parallel extraction uses worker processes started with ``fork`` (so
    the images are not copied); where ``fork`` is not available (macOS
    and Windows default to ``spawn``) or with one frame or one process,
    the frames are extracted in turn.  Results come back in the order of
    `jobs` either way, so the log is the same.

    Parameters
    ----------
    work : dict
        Everything the extraction needs: ``ims``, ``names``, ``types``,
        ``aps``, ``kind``, ``flat_shape``, ``components``, ``rn``,
        ``gain``, ``throughput`` and ``sky_idx``.
    jobs : list of int
        Indices of the frames to extract.
    nproc : int, optional
        Number of processes.  Default 1.

    Returns
    -------
    list of tuple
        The :func:`_extract_one` results, in the order of `jobs`.
    """
    import multiprocessing as mp
    _WORK.clear()
    _WORK.update(work)
    try:
        if nproc > 1 and len(jobs) > 1 and 'fork' in mp.get_all_start_methods() \
                and sys.platform.startswith('linux'):
            with mp.get_context('fork').Pool(min(nproc, len(jobs)),
                                             initializer=_one_thread) as pool:
                return pool.map(_extract_one, jobs, chunksize=1)
        return [_extract_one(i) for i in jobs]
    finally:
        _WORK.clear()


def _slit_illumination(flat, aps):
    """How each slit is lit across its width, from the flat.

    Parameters
    ----------
    flat : numpy.ndarray
        The tracing flat of the setup.
    aps : ApertureSet
        The slit apertures.

    Returns
    -------
    dict
        Aperture index -> ``(u, level)``: the flat's median profile across
        the slit, normalized to a median of 1.  Slits whose profile cannot
        be measured, or is not positive, are left out.
    """
    out = {}
    for j, ap in enumerate(aps):
        prof = _slit_profile(flat, ap)
        if prof is None:
            continue
        u, p, _ = prof
        m = np.median(p)
        if not m > 0 or np.any(p <= 0.05*m):
            continue
        out[j] = (u, p/m)
    return out


def _extract_slits(im, err, aps, log, name, nsig=5.0, illum=None, floor=0.02):
    """Find the object in each slit and extract it optimally with sky.

    Each slit's median profile across its width is first divided by the
    flat's profile (`illum`), so that a slit holding only sky is flat.  The
    sky level is the profile's median, or in a short profile (fewer than
    20 bins, such as an echelle order ~10 px wide that a bright star
    fills) its 20th percentile.  The object is the highest peak above the
    sky if it stands `nsig` noise units above it; in long profiles, peaks
    within max(6, 3% of the width) pixels of the slit's ends are ignored,
    and in profiles of 60 or more pixels the star is found after a running
    median over 31 pixels is subtracted (what the flat leaves near the
    ends of a long slit is broad, a star is narrow).  The noise is the
    largest of the pixel errors of the profile's bins, a systematic floor
    of `floor` times the sky level (what is left of the slit illumination
    and of flat-field errors), and, in long profiles, the profile's
    scatter.  The center and width come from the moments near the peak.
    When the slits are the numbered orders of one echelle slit
    (``meta['order']`` set on four or more), the star sits at the same
    place in every order: the profiles of all orders are stacked to find
    it, and orders where it is too faint to find alone use the stacked
    center and width.  If no slit has an object, all slits are boxcar
    extracted and their spectra marked as sky (``meta['sky_fiber']``).

    Parameters
    ----------
    im : numpy.ndarray
        Science image.
    err : numpy.ndarray
        Its error image.
    aps : ApertureSet
        The slit apertures.
    log : DecisionLog
        The log.
    name : str
        Frame name for the log.
    nsig : float, optional
        Detection threshold in noise units.  Default 5.0.
    illum : dict, optional
        The slits' illumination profiles, from :func:`_slit_illumination`.
        Default None (profiles used as they are).
    floor : float, optional
        Systematic noise floor, as a fraction of the sky level.  Default
        0.02.

    Returns
    -------
    Extraction
        Optimal extraction with sky of the objects found, or a boxcar
        extraction of the slits (marked as sky).
    """
    profs = {}
    for j, ap in enumerate(aps):
        prof = _slit_profile(im, ap, err=err)
        if prof is None:
            continue
        u, p, e = prof
        if illum is not None and j in illum:
            ui, li = illum[j]
            lv = np.interp(u, ui, li)
            p, e = p/lv, e/lv
        profs[j] = (u, p, e)

    def detect(u, q, sig, width, margin=0.0):
        """Center and sigma of the highest peak, or None below threshold.

        Peaks within `margin` of either end of the profile are ignored.
        """
        inner = (u >= u.min() + margin) & (u <= u.max() - margin)
        if not inner.any():
            return None, 0.0
        k = int(np.where(inner)[0][np.argmax(q[inner])])
        if not sig > 0 or q[k] < nsig*sig:
            return None, float(q[k]/max(sig, 1e-9))
        # Gaussian center and width from the moments near the peak
        w = (np.abs(u - u[k]) < 6) & (q > 0)
        c = float(np.sum(u[w]*q[w])/np.sum(q[w]))
        sg = float(np.sqrt(max(np.sum((u[w] - c)**2*q[w])/np.sum(q[w]) - 1/12, 0.3)))
        return (c, min(max(sg, 0.6), 0.25*width)), float(q[k]/sig)

    found, snr, width, qs, skies = {}, {}, {}, {}, {}
    for j, (u, p, e) in profs.items():
        ap = aps[j]
        width[j] = float(ap.upper(0.0) - ap.lower(0.0))
        long_ = len(p) >= 20
        sky = float(np.median(p) if long_ else np.percentile(p, 20))
        q = p - sky
        if len(p) >= 60:
            # a long slit: find the star on the profile with its broad
            # shape removed (a running median over 31 pixels).  What the
            # flat leaves along a long slit is broad (a ramp of 35 counts
            # on a sky of 140 on SMARTS) and can be brighter than a faint
            # star, and it would inflate the profile's scatter used as the
            # noise below; the star itself is narrow
            from scipy.ndimage import median_filter
            q = q - median_filter(q, size=31, mode='nearest')
        sig = max(float(np.median(e)), floor*abs(sky))
        if long_:
            sig = max(sig, 1.4826*float(np.median(np.abs(q - np.median(q)))))
        qs[j] = (u, q, sig)
        skies[j] = sky
        # a long slit's last few pixels: the flat and the night sky light
        # them differently, so dividing by the flat leaves spikes there
        # that can outshine a faint star (SMARTS: the 'star' was found
        # 4 px from the slit's end in 24 of 80 frames)
        found[j], snr[j] = detect(u, q, sig, width[j],
                                  margin=max(6.0, 0.03*width[j]) if long_ else 0.0)
    # echelle: one star, the same place along the slit in every order
    orders = [getattr(aps[j], 'meta', None) or {} for j in profs]
    stacked = None
    if sum(o.get('order') is not None for o in orders) >= 4 and profs:
        grid = np.arange(np.floor(min(u.min() for u, _, _ in qs.values())),
                         np.ceil(max(u.max() for u, _, _ in qs.values())) + 1.0, 1.0)
        num = np.zeros(grid.size)
        var = np.zeros(grid.size)
        skyw = []
        for j, (u, q, sig) in qs.items():
            # inverse-variance weights (each profile in units of its noise)
            qi = np.interp(grid, u, q, left=np.nan, right=np.nan)
            ok = np.isfinite(qi)
            num[ok] += qi[ok]/sig**2
            var[ok] += 1.0/sig**2
            skyw.append((abs(skies[j]), 1.0/sig**2))
        good = var > 0
        if good.sum() >= 5:
            qst = np.where(good, num/np.where(good, var, 1.0), 0.0)
            # the systematic floor does not average down over the orders
            sw = np.array(skyw)
            sst = max(float(np.median(1.0/np.sqrt(var[good]))),
                      floor*float(np.sum(sw[:, 0]*sw[:, 1])/np.sum(sw[:, 1])))
            stacked, ssnr = detect(grid[good], qst[good], sst, float(np.median(list(width.values()))))
            log.add('objects', '{:s}/stack'.format(name), 'none' if stacked is None else
                    {'u': stacked[0], 'sigma': stacked[1]},
                    evidence={'peak_snr': ssnr, 'orders': len(qs)})
    objs = []
    for j in profs:
        ap = aps[j]
        obj, src = found[j], 'slit'
        if obj is None and stacked is not None:
            obj, src = stacked, 'orders stacked'
        if obj is None:
            log.add('objects', '{:s}/ap{:d}'.format(name, j), 'none', evidence={'peak_snr': snr[j]})
            continue
        c, sg = obj
        center, sigma, tr = c, sg, None
        if src == 'slit':
            # a star's trace drifts along a long slit (and its width changes
            # with wavelength): follow it, or the fixed profile misses the
            # core and the outlier rejection throws the core away
            tr = _trace_slit_object(im, ap, c, sg, err=err)
            if tr is not None:
                center, sigma = tr['center'], tr['sigma']
        o = Aperture(ap.centerline, profile=GaussianProfile(sigma, center=center), lower=ap.lower,
                     upper=ap.upper, tilt=ap.tilt, wavelength=ap.wavelength, id=ap.id, kind='object')
        objs.append(o)
        ev = {'peak_snr': snr[j], 'from': src}
        if tr is not None:
            ev.update({k: v for k, v in tr.items() if k not in ('center', 'sigma')})
        log.add('objects', '{:s}/ap{:d}'.format(name, j), {'u': c, 'sigma': sg}, evidence=ev)
    if not objs:
        # no object anywhere: the boxcar spectra are of the sky (the moon's
        # solar spectrum on a bright night), marked so no one takes them
        # for stars
        ex = extract(im, aps, err=err, method='boxcar')
        for sp in ex.spectra:
            sp.meta['sky_fiber'] = True
        log.add('objects', name, 'no object in any slit: sky spectra', evidence={'slits': len(profs)})
        return ex
    # a Gaussian is close to a real star's profile but not exact: allow 5%
    # model error in the outlier test, or bright stars lose their cores
    # (SMARTS standards at peak S/N ~10^4 had 25-47% rejected)
    ex = extract(im, objs, err=err, method='optimal', sky=True, model_error=SLIT_MODEL_ERROR)
    for sp, o in zip(ex.spectra, objs):
        sp.meta['core_rejected'] = _core_rejected(ex.rejected, o, im.shape)
    return ex


def _core_rejected(rejected, ap, shape):
    """Fraction of an object's core pixels that the extraction rejected.

    The core is the pixels within two profile sigmas of the object's
    center.  Cosmic rays reject a few; a profile that misses the star (a
    trace that drifts along the slit, a wrong width) rejects most of them,
    and the spectrum becomes far noisier than a boxcar sum.

    Parameters
    ----------
    rejected : numpy.ndarray of bool
        The extraction's rejected-pixel image.
    ap : Aperture
        The object aperture (with a GaussianProfile).
    shape : tuple of int
        Image shape.

    Returns
    -------
    float
        The fraction (NaN if the aperture has no core pixels).
    """
    fp = ap.footprint(shape)
    if len(fp) == 0:
        return float('nan')
    prof = ap.profile
    c = np.asarray(prof.center(fp.s), float)
    sg = np.asarray(prof.sigma(fp.s), float)
    core = np.abs(fp.u - c) <= 2*sg
    if not core.any():
        return float('nan')
    return float(np.mean(rejected[fp.iy[core], fp.ix[core]]))


def _trace_slit_object(im, ap, c, sg, err=None, nblock=16, snrmin=5.0, deg=3):
    """Follow a star's position and width along a slit.

    Along a long slit the star's trace is seldom parallel to the slit
    (distortion, atmospheric dispersion), and the seeing width changes with
    wavelength.  The median profile over the whole slit gives only their
    averages, which can miss the core by a few pixels at the spectrum's
    ends.  Here the profile is measured in blocks along the slit and smooth
    functions are fitted to the blocks' centers and widths.

    Parameters
    ----------
    im : numpy.ndarray
        The image.
    ap : Aperture
        The slit.
    c, sg : float
        Center (u) and Gaussian sigma (pixels) of the star from the median
        profile.
    err : numpy.ndarray, optional
        Error image (for the blocks' noise).  Default None: the scatter of
        the profile's sky.
    nblock : int, optional
        Number of blocks along the slit.  Default 16.
    snrmin : float, optional
        Peak signal-to-noise a block needs to be used.  Default 5.
    deg : int, optional
        Polynomial degree of the fitted center; the width gets at most 2.
        Default 3.

    Returns
    -------
    dict or None
        ``center`` and ``sigma`` (SmoothFunction of s), ``drift`` (range of
        the center, pixels), ``sigma_range`` and ``nblocks``; None when
        fewer than 4 blocks are bright enough (then the constant profile is
        kept).
    """
    from ..aperture.functions import SmoothFunction
    fp = ap.footprint(im.shape)
    if len(fp) == 0:
        return None
    lo, hi = ap.extent(fp.s)
    inside = (fp.u > lo + 1) & (fp.u < hi - 1) & (fp.s > 0) & (fp.s < ap.length)
    if inside.sum() < 50:
        return None
    u, s = fp.u[inside], fp.s[inside]
    v = im[fp.iy[inside], fp.ix[inside]]
    ev = None if err is None else np.asarray(err)[fp.iy[inside], fp.ix[inside]]
    width = float(ap.upper(0.0) - ap.lower(0.0))
    reach = max(4*sg, 4.0) + 8.0          # room for a drift of several pixels
    edges = np.linspace(0.0, ap.length, nblock + 1)
    sb, cb, gb, wb = [], [], [], []
    for b in range(nblock):
        sel = (s >= edges[b]) & (s < edges[b+1])
        if sel.sum() < 50:
            continue
        ub, vb = u[sel], v[sel]
        bins = np.arange(np.floor(ub.min()) - 0.5, np.ceil(ub.max()) + 1.5, 1.0)  # as _slit_profile
        k = np.digitize(ub, bins) - 1
        uc, pc = [], []
        for i in range(bins.size - 1):
            m = k == i
            if m.sum() >= 3:
                uc.append(float(np.mean(ub[m])))      # mean pixel u (see _slit_profile)
                pc.append(np.median(vb[m]))
        if len(uc) < 5:
            continue
        uc, pc = np.array(uc), np.array(pc)
        far = np.abs(uc - c) > reach
        sky = np.median(pc[far]) if far.sum() >= 3 else np.percentile(pc, 20)
        q = pc - sky
        if ev is not None:
            ee = ev[sel]
            ee = ee[np.isfinite(ee) & (ee > 0)]
            npb = sel.sum()/max(len(uc), 1)          # pixels per u bin
            noise = 1.2533*np.median(ee)/np.sqrt(npb) if ee.size else np.inf
        else:
            noise = 1.4826*np.median(np.abs(q[far] - np.median(q[far]))) if far.sum() >= 3 else np.inf
        near = np.abs(uc - c) <= reach
        if not near.any():
            continue
        kp = np.where(near)[0][np.argmax(q[near])]
        if not np.isfinite(noise) or q[kp] < snrmin*noise or q[kp] <= 0:
            continue
        noise = max(noise, 1e-9*q[kp])            # a noise-free image
        # moments around the peak, twice (the second around the first centroid)
        cc = uc[kp]
        for _ in range(2):
            w = (np.abs(uc - cc) <= max(4*sg, 3.0)) & (q > 0)
            if w.sum() < 2:
                break
            cc = float(np.sum(uc[w]*q[w])/np.sum(q[w]))
        if w.sum() < 2:
            continue
        sgb = float(np.sqrt(max(np.sum((uc[w] - cc)**2*q[w])/np.sum(q[w]) - 1/12, 0.3)))
        # refine with a least-squares Gaussian: the moments keep only the
        # positive noise in the wings, which widens faint stars
        fw = np.abs(uc - cc) <= max(5*sgb, 4.0)
        if fw.sum() >= 5:
            try:
                pg, _ = curve_fit(lambda x, a, m, s: a*np.exp(-0.5*((x - m)/s)**2),
                                  uc[fw], q[fw], p0=(q[kp], cc, sgb), maxfev=200)
                if abs(pg[1] - cc) < 2*sgb and 0.3 < abs(pg[2]) < 3*sgb:
                    # a pixel-integrated Gaussian is wider by 1/12 in variance
                    cc, sgb = float(pg[1]), float(np.sqrt(max(pg[2]**2 - 1/12, 0.09)))
            except (RuntimeError, ValueError):
                pass
        sb.append(0.5*(edges[b] + edges[b+1]))
        cb.append(cc)
        gb.append(sgb)
        wb.append(q[kp]/noise)
    if len(sb) < 4:
        return None
    sb, cb, gb, wb = map(np.asarray, (sb, cb, gb, wb))
    dom = (0.0, float(ap.length))
    keep = np.ones(sb.size, bool)
    for _ in range(2):       # fit, drop blocks far off the curve, refit
        fc = SmoothFunction.fit(sb[keep], cb[keep], deg=min(deg, keep.sum() - 2), domain=dom)
        r = cb - fc(sb)
        mad = 1.4826*np.median(np.abs(r[keep]))
        keep = np.abs(r) <= max(4*mad, 0.3)
        if keep.sum() < 4:
            return None
    fc = SmoothFunction.fit(sb[keep], cb[keep], deg=min(deg, keep.sum() - 2), domain=dom)
    # the width: a straight line in s (seeing changes slowly with
    # wavelength), after dropping blocks far from the median; a profile
    # that is too wide biases the optimal flux high (10% for 2.0 against
    # a true 1.6), so outlying blocks must not pull it
    gk = np.clip(gb[keep], 0.6, 0.25*width)
    sk_ = sb[keep]
    gmed = float(np.median(gk))
    gmad = max(1.4826*float(np.median(np.abs(gk - gmed))), 0.03*gmed)
    ok = np.abs(gk - gmed) <= 3*gmad
    if ok.sum() < 4:
        ok = np.ones(gk.size, bool)
    fs = SmoothFunction.fit(sk_[ok], gk[ok], deg=min(1, ok.sum() - 2), domain=dom)
    # keep the fitted width near the measured values (no wild extrapolation)
    sg_grid = fs(np.linspace(0, ap.length, 50))
    if np.any(sg_grid < 0.8*gk[ok].min()) or np.any(sg_grid > 1.2*gk[ok].max()):
        fs = SmoothFunction.constant(float(np.median(gk[ok])))
    gfit = gk[ok]
    cg = fc(np.linspace(0, ap.length, 50))
    return {'center': fc, 'sigma': fs, 'drift': float(cg.max() - cg.min()),
            'sigma_range': [float(gfit.min()), float(gfit.max())], 'nblocks': int(keep.sum())}


def _slit_profile(im, ap, du=1.0, err=None):
    """Median profile across a slit (in u), from the pixels inside it.

    Pixels more than 1 pixel inside the slit edges are binned in `u`;
    bins with fewer than 10 pixels are dropped.  Each bin's position is the
    mean u of its pixels.

    Parameters
    ----------
    im : numpy.ndarray
        The image.
    ap : Aperture
        The slit.
    du : float, optional
        Bin width in u.  Default 1.0.
    err : numpy.ndarray, optional
        Error image.  With it, the error of each bin's median is
        ``1.2533*median(err)/sqrt(n)`` (the pixel noise alone); without
        it, the scatter of the bin's pixels, which also holds the
        spectrum's changes along the slit.  Default None.

    Returns
    -------
    tuple of numpy.ndarray or None
        ``(u, profile, error)`` at the bin centers, or None if the slit has
        fewer than 50 pixels inside or fewer than 5 bins.
    """
    fp = ap.footprint(im.shape)
    if len(fp) == 0:
        return None
    lo, hi = ap.extent(fp.s)
    inside = (fp.u > lo + 1) & (fp.u < hi - 1) & (fp.s > 0) & (fp.s < ap.length)
    if inside.sum() < 50:
        return None
    u = fp.u[inside]
    v = im[fp.iy[inside], fp.ix[inside]]
    ev = None if err is None else np.asarray(err)[fp.iy[inside], fp.ix[inside]]
    # bin edges half a bin off the whole numbers: pixel u values are whole
    # numbers up to rounding (-1e-14, 0, 1e-14), which edges on the whole
    # numbers would split between two bins
    bins = np.arange(np.floor(u.min()) - 0.5*du, np.ceil(u.max()) + 1.5*du, du)
    k = np.digitize(u, bins) - 1
    uc, pc, ec = [], [], []
    for b in range(bins.size - 1):
        sel = k == b
        if sel.sum() < 10:
            continue
        # the bin's position is the mean u of its pixels, not the bin's
        # middle: pixels sit at whole-number u, so the middle is half a
        # pixel off for du = 1
        uc.append(float(np.mean(u[sel])))
        pc.append(np.median(v[sel]))
        if ev is not None:
            ee = ev[sel]
            ee = ee[np.isfinite(ee) & (ee > 0)]
            ec.append(1.2533*np.median(ee)/np.sqrt(sel.sum()) if ee.size else np.inf)
        else:
            ec.append(1.2533*np.std(v[sel])/np.sqrt(sel.sum()))
    if len(uc) < 5:
        return None
    return np.array(uc), np.array(pc), np.array(ec)
