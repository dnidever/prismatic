""":func:`reduce`: from a directory of raw frames to extracted, wavelength-calibrated spectra.

::

    result = prismatic.reduce('night/', linelist=wavelengths)
    print(result.summary())
    result.write('products/')

The steps, each recorded in the decision log:

1. Read every frame.  Exposures written as one file per amplifier are
   assembled (:func:`prismatic.io.assemble_frames`).  Find the overscan
   from the pixels and subtract it.
2. Classify the frames (bias, dark, flat, arc, science, standard) from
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
7. Optionally (``doppler=True``), fit every wavelength-calibrated science
   spectrum with Doppler: is it a star, and its radial velocity, Teff,
   log g and [Fe/H].
"""

import os
import json
import numpy as np

from ..io import read_frames, Frame, assemble_frames
from ..detector import (find_overscan, subtract_overscan, read_noise, measure_gain,
                        combine)
from ..classify import classify_frames, group_setups
from ..tracing import find_apertures
from ..extract import extract
from ..aperture import Aperture, ApertureSet, GaussianProfile
from .log import DecisionLog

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
    stars : dict
        Frame name -> astropy Table from the Doppler step
        (:func:`prismatic.analysis.fit_stars`): star or not, radial
        velocity, Teff, log g and [Fe/H] for every spectrum.  Empty unless
        ``reduce(..., doppler=True)``.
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
        self.stars = {}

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
        if self.stars:
            nst = sum(int(np.sum(t['is_star'])) for t in self.stars.values())
            nsp = sum(len(t) for t in self.stars.values())
            out.append('  doppler: {:d} of {:d} spectra are stars ({:d} frames)'.format(
                nst, nsp, len(self.stars)))
        warns = [e for e in self.log if e['decision'] == 'warning']
        if warns:
            out.append('  warnings: {:d}'.format(len(warns)))
            for e in warns[:10]:
                out.append('    {:s} {:s}: {:s}'.format(e['step'], str(e['subject']), e.get('note', '')))
        return '\n'.join(out)

    def write(self, outdir, overwrite=True):
        """Write the decision log, the frame table, apertures and spectra.

        Files written to `outdir`: ``decisions.json``, ``frames.ecsv``,
        ``apertures_setup<k>.fits`` and ``lsf_setup<k>.fits`` per setup,
        ``skysub_<frame>.fits`` for each calibrated (fiber) frame,
        ``spec_<frame>.fits`` for each extracted frame, and
        ``stars_<frame>.fits`` (the Doppler results) plus ``stars.fits``
        (all frames) when the Doppler step was run.

        Parameters
        ----------
        outdir : str
            Output directory (created if needed).
        overwrite : bool, optional
            Overwrite existing files.  Default True.
        """
        os.makedirs(outdir, exist_ok=True)
        self.log.write(os.path.join(outdir, 'decisions.json'))
        self.frame_table().write(os.path.join(outdir, 'frames.ecsv'), overwrite=overwrite)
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
        if self.stars:
            from astropy.table import vstack
            for name, tb in self.stars.items():
                tb.write(os.path.join(outdir, 'stars_' + _frame_base(name) + '.fits'),
                         overwrite=overwrite)
            vstack(list(self.stars.values())).write(os.path.join(outdir, 'stars.fits'),
                                                    overwrite=overwrite)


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


def reduce(source, linelist=None, overrides=None, outdir=None, solve_wavelength=True,
           max_overscan_frames=12, doppler=False, air=True, nproc=1, verbose=False):
    """Reduce a directory (or list) of raw frames with no configuration.

    Parameters
    ----------
    source : str or list
        Directory, glob pattern, or list of FITS files.
    linelist : array_like or str, optional
        Lamp line wavelengths (or a file with one wavelength per line,
        first column).  Without one, wavelengths are not solved (logged).
        Default None.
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
        Processes for the Doppler step.  Default 1.
    verbose : bool, optional
        Print the summary at the end.  Default False.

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
    overrides = dict(overrides or {})
    frames = read_frames(source)
    if not frames:
        raise ValueError('no FITS images found in {}'.format(source))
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
    sec = find_overscan(bright.data, others=[o for o in others if o.shape == bright.shape])
    log.add('detector', 'overscan', [list(map(list, [(ax, sl.start, sl.stop)])) for ax, sl in sec['overscan']],
            evidence={'data': [[sec['data'][0].start, sec['data'][0].stop],
                               [sec['data'][1].start, sec['data'][1].stop]],
                      'level': sec['level'], 'noise': sec['noise'], 'reference': bright.name})
    ims = []
    for f in frames:
        ims.append(subtract_overscan(f.data, sec) if f.shape == bright.shape else f.data.copy())
        f.release()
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
    idx = {t: [i for i, x in enumerate(types) if x == t] for t in
           ('bias', 'dark', 'flat', 'arc', 'science', 'standard')}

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

    # --- 4. setups -----------------------------------------------------------------
    setups = group_setups(types, feats, [im.shape for im in ims], log=log, names=names)

    ref = None
    if linelist is not None and solve_wavelength:
        from ..wavecal import ReferenceIndex, read_linelist
        wl, ws = read_linelist(linelist)
        ref = ReferenceIndex(wl, ws, nnear=12)
        log.add('wavecal', 'linelist', '{:d} lines'.format(len(wl)),
                evidence={'range': [float(wl.min()), float(wl.max())]})
    elif solve_wavelength:
        log.add('wavecal', 'linelist', 'none given: wavelengths not solved', source='default')

    # --- 5. per setup ----------------------------------------------------------------
    for k, s in enumerate(setups):
        tag = 'setup{:d}'.format(k+1)
        if not s['flat']:
            log.warn('apertures', tag, 'no flat: cannot find apertures')
            R.setups.append(s)
            continue
        flat = combine([ims[i] for i in s['flat']], method='mean', scale=True)
        ferr = _err(flat, rn, gain)/np.sqrt(len(s['flat']))
        kind = overrides.get('kind', 'auto')
        aps = find_apertures(flat, err=ferr, kind=kind, axis=axis)
        s['kind'] = aps.meta.get('kind', kind)
        aps.meta['origin'] = list(det['origin'])
        s['apertures'] = aps
        s['master_flat'] = flat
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
            # arcs of different lamps are not combined: the lamp whose lines
            # match the line list is used
            arc_ids = _pick_arc_lamp(s['arc'], ims, feats, aps, ref, rn, gain, log, tag, names)
            s['arc_used'] = arc_ids
            arc = combine([ims[i] for i in arc_ids], method='median' if len(arc_ids) > 2 else 'mean')
            aerr = _err(arc, rn, gain)/np.sqrt(len(arc_ids))
            s['master_arc'] = arc
            if s['kind'] == 'slit':
                _measure_tilts(arc, aerr, aps, log, tag)
            aex = extract(arc, aps, err=aerr, method='boxcar')
            s['arc_spectra'] = aex
            if ref is not None:
                s['solutions'] = _solve_all(aex, aps, ref, log, tag)
            try:
                from ..wavecal import fit_lsf
                s['lsf'] = fit_lsf(aex, log=log, name=tag)
            except Exception as e:
                log.warn('lsf', tag, 'LSF not measured: {}'.format(e))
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
        # science and standards
        for i in s['science'] + s['standard']:
            im = ims[i]
            err = _err(im, rn, gain)
            try:
                if s['kind'] == 'slit':
                    ex = _extract_slits(im, err, aps, log, names[i])
                else:
                    comps = s.get('components') if im.shape == flat.shape else None
                    ex = extract(im, aps, err=err, method='joint', components=comps)
                    # second pass with errors from the model: errors from the
                    # data weight low pixels up and bias faint fluxes low
                    model = ex.model + np.where(ex.model != 0, 0.0, np.median(im))
                    ex = extract(im, aps, err=_err(model, rn, gain), method='joint',
                                 components=ex.components)
                    s['components'] = ex.components
                R.spectra[names[i]] = ex
                log.add('extract', names[i], ex.method,
                        evidence={'napertures': len(ex), 'rejected_pixels': int(ex.rejected.sum())})
                if s['kind'] == 'fiber' and types[i] == 'science' and len(aps) >= 3:
                    from ..calib import flatfield_and_sky
                    sky_idx = overrides.get('sky_fibers')
                    R.calibrated[names[i]], used = flatfield_and_sky(
                        ex.spectra, s['throughput'], sky_idx=sky_idx, log=log, name=names[i])
            except Exception as e:      # keep going: one bad frame must not stop the night
                log.warn('extract', names[i], 'extraction failed: {}'.format(e))
        R.setups.append(s)
    # --- 7. Doppler: stars, velocities and stellar parameters -------------------
    if doppler:
        _run_doppler(R, air=air, nproc=nproc)
    if outdir is not None:
        R.write(outdir)
    if verbose:
        print(R.summary())
    return R


def _run_doppler(R, air=True, nproc=1):
    """Run the Doppler step on every wavelength-calibrated science frame.

    Fiber frames use the sky-subtracted spectra (:attr:`Reduction.calibrated`),
    slit frames the extracted object spectra.  Results go to
    :attr:`Reduction.stars`.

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
        for i in s.get('science', []):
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
                                          air=air, nproc=nproc, log=log)
            except Exception as e:     # one frame must not stop the night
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


def _pick_arc_lamp(arc_idx, ims, feats, aps, ref, rn, gain, log, tag, names):
    """Choose which arcs to combine when a setup has arcs of different lamps.

    Arcs are grouped by their spectra (correlation above 0.8 means the same
    lamp).  With one group, or without a line list, all arcs are used.
    Otherwise each group's combined arc is extracted and the aperture with
    the most lines is solved blind against the line list; the group with a
    reliable solution and the most matched lines wins.  Mixing lamps would
    put lines that are not in the line list among the ones the blind solver
    has to match.

    Parameters
    ----------
    arc_idx : list of int
        Indices of the setup's arc frames.
    ims : list of numpy.ndarray
        The detrended images.
    feats : list of dict
        Classification features (``'spec'`` is used).
    aps : ApertureSet
        The apertures.
    ref : ReferenceIndex or None
        Index of the line list.
    rn, gain : float
        Read noise (ADU) and gain (e-/ADU).
    log : DecisionLog
        The log.
    tag : str
        Setup name.
    names : list of str
        Frame names.

    Returns
    -------
    list of int
        The arc frames to combine.
    """
    from ..classify.frames import _corr
    groups = []
    for i in arc_idx:
        for g in groups:
            if _corr(feats[i]['spec'], feats[g[0]]['spec']) > 0.8:
                g.append(i)
                break
        else:
            groups.append([i])
    if len(groups) == 1 or ref is None:
        return list(arc_idx)
    from ..wavecal import find_lines, solve_blind
    scores = []
    for g in groups:
        arc = combine([ims[i] for i in g], method='median' if len(g) > 2 else 'mean')
        aex = extract(arc, aps, err=_err(arc, rn, gain)/np.sqrt(len(g)), method='boxcar')
        best = None
        tabs = []
        for sp in aex:
            ok = np.isfinite(sp.flux)
            tabs.append((sp, find_lines(np.where(ok, sp.flux, 0.0), err=np.where(ok, sp.err, np.inf),
                                        x=sp.s)))
        sp, t = max(tabs, key=lambda st: len(st[1]))
        if len(t) >= 5:
            best = solve_blind(t['x'], ref, flux=t['flux'], x_err=t['x_err'],
                               domain=(0.0, float(np.nanmax(sp.s))))
        rel = bool(best is not None and best.meta.get('reliable'))
        nm = int(best.nmatch) if best is not None else 0
        scores.append((rel, nm, -(best.meta.get('logp', 0.0) if best is not None else 0.0)))
    k = max(range(len(groups)), key=lambda j: scores[j])
    log.add('wavecal', tag, 'arc lamp: ' + ', '.join(names[i] for i in groups[k]),
            evidence={'groups': [[names[i] for i in g] for g in groups],
                      'reliable': [s_[0] for s_ in scores], 'nmatch': [s_[1] for s_ in scores]})
    return groups[k]


def _solve_all(aex, aps, ref, log, tag):
    """Solve the apertures' wavelengths.

    The aperture with the most arc lines is solved blind.  The others are
    first transferred from the solved ones (up to the first three) by
    cross-correlating their arc spectra (a small search, so fewer lines
    suffice), and solved blind only if that fails.  Apertures with fewer
    than 5 lines are skipped.  Each reliable solution is stored as the
    aperture's ``wavelength``.

    Parameters
    ----------
    aex : Extraction
        The extracted arc spectra, one per aperture.
    aps : ApertureSet
        The apertures; reliable solutions are set on them.
    ref : ReferenceIndex
        Index of the line list.
    log : DecisionLog
        The log.
    tag : str
        Setup name for the log.

    Returns
    -------
    dict
        Aperture index -> wavelength solution, or None where none was
        found.
    """
    from ..wavecal import find_lines, solve_blind, transfer_solution
    lines = []
    for sp in aex:
        ok = np.isfinite(sp.flux)
        t = find_lines(np.where(ok, sp.flux, 0.0), err=np.where(ok, sp.err, np.inf), x=sp.s)
        lines.append(t)
    order = list(np.argsort([-len(t) for t in lines]))
    sols = {}
    solved = []                       # (index, solution) of reliable apertures
    for j in order:
        t = lines[j]
        ap = aps[j]
        subj = '{:s}/ap{:d}'.format(tag, j)
        if len(t) < 5:
            log.warn('wavecal', subj, 'only {:d} arc lines'.format(len(t)))
            sols[j] = None
            continue
        sol, method = None, None
        for r, rsol in solved[:3]:
            cand = transfer_solution(aex[r].s, aex[r].flux, rsol.function, aex[j].s, aex[j].flux,
                                     t['x'], ref, (0.0, ap.length), x_err=t['x_err'])
            if cand is not None and cand.meta.get('reliable') and \
                    (sol is None or cand.meta['logp'] < sol.meta['logp']):
                sol, method = cand, 'transfer from ap{:d}'.format(r)
        if sol is None:
            sol = solve_blind(t['x'], ref, flux=t['flux'], x_err=t['x_err'], domain=(0.0, ap.length))
            method = 'blind'
        sols[j] = sol
        if sol is None:
            log.warn('wavecal', subj, 'no solution')
            continue
        rel = bool(sol.meta.get('reliable'))
        w0, w1 = float(sol(0.0)), float(sol(ap.length))
        log.add('wavecal', subj, [w0, w1], confidence=1 - sol.meta.get('p_false', 1.0),
                evidence={'method': method, 'nmatch': sol.nmatch, 'nlines': sol.nlines,
                          'rms_pix': sol.rms_pix, 'p_false': sol.meta.get('p_false')})
        if rel:
            ap.wavelength = sol.function
            solved.append((j, sol))
        else:
            log.warn('wavecal', subj, 'solution not reliable (p_false {:.2g})'.format(
                sol.meta.get('p_false', 1.0)))
    return sols


def _extract_slits(im, err, aps, log, name):
    """Find the object in each slit and extract it optimally with sky.

    The object is the peak of the slit's median profile if it stands
    5 sigma above the sky (the profile median); its center and width come
    from the moments near the peak.  If no slit has an object, all slits
    are boxcar extracted.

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

    Returns
    -------
    Extraction
        Optimal extraction with sky of the objects found, or a boxcar
        extraction of the slits.
    """
    objs = []
    for j, ap in enumerate(aps):
        prof = _slit_profile(im, ap)
        if prof is None:
            continue
        u, p, e = prof
        sky = np.median(p)
        q = p - sky
        sig = 1.4826*np.median(np.abs(q - np.median(q)))
        k = int(np.argmax(q))
        if sig <= 0 or q[k] < 5*sig:
            log.add('objects', '{:s}/ap{:d}'.format(name, j), 'none', evidence={'peak_snr': float(q[k]/max(sig, 1e-9))})
            continue
        # Gaussian center and width from the moments near the peak
        w = (np.abs(u - u[k]) < 6) & (q > 0)
        c = float(np.sum(u[w]*q[w])/np.sum(q[w]))
        sg = float(np.sqrt(max(np.sum((u[w] - c)**2*q[w])/np.sum(q[w]) - 1/12, 0.3)))
        sg = min(max(sg, 0.6), 0.25*(ap.upper(0.0) - ap.lower(0.0)))
        o = Aperture(ap.centerline, profile=GaussianProfile(sg, center=c), lower=ap.lower,
                     upper=ap.upper, tilt=ap.tilt, wavelength=ap.wavelength, id=ap.id, kind='object')
        objs.append(o)
        log.add('objects', '{:s}/ap{:d}'.format(name, j), {'u': c, 'sigma': sg},
                evidence={'peak_snr': float(q[k]/sig)})
    if not objs:
        return extract(im, aps, err=err, method='boxcar')
    return extract(im, objs, err=err, method='optimal', sky=True)


def _slit_profile(im, ap, du=1.0):
    """Median profile across a slit (in u), from the pixels inside it.

    Pixels more than 1 pixel inside the slit edges are binned in `u`;
    bins with fewer than 10 pixels are dropped.

    Parameters
    ----------
    im : numpy.ndarray
        The image.
    ap : Aperture
        The slit.
    du : float, optional
        Bin width in u.  Default 1.0.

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
    bins = np.arange(np.floor(u.min()), np.ceil(u.max()) + du, du)
    k = np.digitize(u, bins) - 1
    uc, pc, ec = [], [], []
    for b in range(bins.size - 1):
        sel = k == b
        if sel.sum() < 10:
            continue
        uc.append(0.5*(bins[b] + bins[b+1]))
        pc.append(np.median(v[sel]))
        ec.append(1.2533*np.std(v[sel])/np.sqrt(sel.sum()))
    if len(uc) < 5:
        return None
    return np.array(uc), np.array(pc), np.array(ec)
